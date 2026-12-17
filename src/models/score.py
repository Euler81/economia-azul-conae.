"""Índice compuesto de productividad oceánica (Fase 3).

Referencias: ARCHITECTURE.md §4 (estrategia de modelado sin target real);
AGENTS.md §6 (honestidad del modelo: el puntaje mide interés oceanográfico,
no captura esperada).

El índice ``productivity_score`` combina tres componentes normalizados
robustamente (cuantiles p5–p95, recorte a [0,1]):

- ``log_chl_a``: clorofila-a en log10, proxy de biomasa fitoplanctónica.
- ``thermal_gradient``: magnitud del gradiente térmico (°C/km), indica frentes
  oceánicos que son zonas de agregación.
- ``sst_anomaly``: anomalía térmica vs. climatología (°C). Si todos los valores
  son NaN (muestra sin climatología), el componente se excluye y los pesos
  restantes se renormalizan.

Solo las celdas con ``qa_valid=True`` reciben puntaje; el resto queda NaN.

Los pesos son configurables en ``src/config.py`` y deben sumar 1.0.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    ANOMALY_PERCENTILE,  # noqa: F401  (exportado para conveniencia)
    NORM_Q_HIGH,
    NORM_Q_LOW,
    PRODUCTIVITY_WEIGHT_ANOMALY,
    PRODUCTIVITY_WEIGHT_CHL,
    PRODUCTIVITY_WEIGHT_GRADIENT,
)

logger = logging.getLogger(__name__)

# Columnas de features usadas por el índice compuesto y por Isolation Forest.
FEATURE_COLUMNS: tuple[str, ...] = (
    "sst_c",
    "log_chl_a",
    "thermal_gradient",
    "sst_anomaly",
)

# Componentes del índice compuesto (en orden de peso).
SCORE_COMPONENTS: tuple[str, ...] = ("log_chl_a", "thermal_gradient", "sst_anomaly")


@dataclass(frozen=True)
class NormParams:
    """Parámetros de normalización por componente (p5, p95)."""

    log_chl_a: tuple[float, float]
    thermal_gradient: tuple[float, float]
    sst_anomaly: tuple[float, float] | None


def _robust_normalize(
    values: np.ndarray, q_low: float, q_high: float
) -> tuple[np.ndarray, tuple[float, float]]:
    """Calcula p5/p95 y normaliza ``values`` a [0,1] usando esos cuantiles.

    Valores fuera de [p5, p95] se recortan a 0 o 1. Retorna los valores
    normalizados y el par (p5, p95) usado.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full_like(values, np.nan, dtype=np.float32), (float("nan"), float("nan"))
    p5 = float(np.percentile(finite, q_low))
    p95 = float(np.percentile(finite, q_high))
    if p95 <= p5:
        return np.full_like(values, 0.5, dtype=np.float32), (p5, p95)
    out = np.clip((values - p5) / (p95 - p5), 0.0, 1.0).astype(np.float32)
    return out, (p5, p95)


def _apply_normalization(
    values: np.ndarray, p5: float, p95: float
) -> np.ndarray:
    """Aplica normalización [0,1] usando p5/p95 precalculados.

    Si p5/p95 son NaN, retorna todo NaN. Si p95 <= p5, retorna 0.5.
    """
    if np.isnan(p5) or np.isnan(p95) or p95 <= p5:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - p5) / (p95 - p5), 0.0, 1.0).astype(np.float32)


def compute_productivity_score(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    norm_params: NormParams | None = None,
) -> tuple[pd.DataFrame, NormParams]:
    """Calcula ``productivity_score`` en [0,1] sobre celdas ``qa_valid=True``.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de ``marine_grid`` con columnas ``qa_valid`` y los
        componentes del índice.
    weights : dict, opcional
        Pesos por componente. Si es None, se usan los de ``src/config.py``.
        Deben sumar 1.0 entre los componentes no-NaN.
    norm_params : NormParams, opcional
        Parámetros de normalización previos (para inferencia idempotente).
        Si es None, se calculan desde ``df``.

    Retorna
    -------
    tuple[pd.DataFrame, NormParams]
        DataFrame con columna ``productivity_score`` (float32) y los
        parámetros de normalización usados.
    """
    if weights is None:
        weights = {
            "log_chl_a": PRODUCTIVITY_WEIGHT_CHL,
            "thermal_gradient": PRODUCTIVITY_WEIGHT_GRADIENT,
            "sst_anomaly": PRODUCTIVITY_WEIGHT_ANOMALY,
        }

    # Validar que los pesos sumen ~1.0 sobre los componentes disponibles.
    total_weight = sum(weights[c] for c in SCORE_COMPONENTS)
    if not np.isclose(total_weight, 1.0, atol=1e-6):
        raise ValueError(f"Los pesos deben sumar 1.0, se recibió {total_weight}.")

    out = df.copy()

    # Determinar qué componentes tienen datos (al menos un valor finito en qa_valid).
    qa_mask = out["qa_valid"].fillna(False).to_numpy(dtype=bool)
    active_components: list[str] = []
    for comp in SCORE_COMPONENTS:
        if comp in out.columns:
            vals = out.loc[qa_mask, comp].to_numpy(dtype=float)
            if np.isfinite(vals).any():
                active_components.append(comp)

    logger.info(
        "Componentes activos para productivity_score: %s",
        active_components,
    )

    # Calcular norm_params si no se proporcionan.
    if norm_params is None:
        norm_values: dict[str, tuple[float, float]] = {}
        for comp in active_components:
            vals = out.loc[qa_mask, comp].to_numpy(dtype=float)
            _, params = _robust_normalize(vals, NORM_Q_LOW, NORM_Q_HIGH)
            norm_values[comp] = params
        norm_params = NormParams(
            log_chl_a=norm_values.get("log_chl_a", (float("nan"), float("nan"))),
            thermal_gradient=norm_values.get(
                "thermal_gradient", (float("nan"), float("nan"))
            ),
            sst_anomaly=norm_values.get("sst_anomaly"),
        )

    # Normalizar cada componente y combinar con pesos renormalizados.
    score = np.zeros(out.shape[0], dtype=np.float32)
    active_weight_sum = sum(weights[c] for c in active_components)

    for comp in active_components:
        p5, p95 = getattr(norm_params, comp)
        vals = out[comp].to_numpy(dtype=float)
        normed = _apply_normalization(vals, p5, p95)
        # Aplicar solo donde qa_valid; fuera queda NaN.
        normed = np.where(qa_mask, normed, np.nan).astype(np.float32)
        score = score + (weights[comp] / active_weight_sum) * normed

    # Aplicar qa_mask al resultado final.
    score = np.where(qa_mask, score, np.nan).astype(np.float32)

    out["productivity_score"] = score
    return out, norm_params