"""Explicación exacta del puntaje por celda (Fase 4A).

``productivity_score`` es una combinación determinista de componentes
normalizados (``src/models/score.py``): para cada celda,

    puntaje = suma sobre componentes de (peso efectivo x valor normalizado)

Por eso la explicación por celda NO usa el modelo sustituto LightGBM (que
aproxima el puntaje y no se guarda en disco): se recalcula la contribución de
cada componente con la MISMA normalización (``_apply_normalization``, cuantiles
p5-p95 con recorte a [0, 1]) y los parámetros guardados en ``metrics.json``. La
suma reproduce ``productivity_score`` hasta el error de redondeo de float32.

Una celda sin puntaje ("sin evaluar") tiene contribuciones NaN: no se
rellenan con 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models.score import SCORE_COMPONENTS, _apply_normalization

COMPONENT_LABELS: dict[str, str] = {
    "log_chl_a": "Clorofila-a (log10)",
    "thermal_gradient": "Gradiente térmico (frentes)",
    "sst_anomaly": "Anomalía térmica",
}
_HINT = "Volvé a correr: python -m src.models.run --source sample"


def score_breakdown(
    df: pd.DataFrame,
    norm_params: Mapping[str, Sequence[float] | None],
    effective_weights: Mapping[str, float],
) -> pd.DataFrame:
    """Contribución exacta de cada componente al ``productivity_score``.

    Parámetros
    ----------
    df : celdas (salida de ``load_day``) con las columnas de los componentes
        y, si existe, ``qa_valid``.
    norm_params : ``{componente: (p5, p95)}`` como en ``metrics.json``.
    effective_weights : pesos realmente usados (sin componentes inactivos,
        renormalizados), como en ``metrics.json``.

    Devuelve un DataFrame con ``cell_id`` (si existe), ``<comp>_norm`` y
    ``<comp>_contrib`` por componente activo, ``score_reconstructed`` y
    ``productivity_score`` (el original, si existe) para poder compararlos.
    """
    unknown = [c for c in effective_weights if c not in SCORE_COMPONENTS]
    if unknown:
        raise ValueError(f"Componentes desconocidos en los pesos: {unknown}.")
    components = [c for c in SCORE_COMPONENTS if c in effective_weights]
    if not components:
        raise ValueError("No hay componentes activos para explicar el puntaje.")

    if "qa_valid" in df.columns:
        valid = df["qa_valid"].fillna(False).astype(bool).to_numpy()
    else:
        valid = np.ones(len(df), dtype=bool)

    out = pd.DataFrame(index=df.index)
    if "cell_id" in df.columns:
        out["cell_id"] = df["cell_id"]

    total = np.zeros(len(df), dtype=np.float32)
    for comp in components:
        if comp not in df.columns:
            raise ValueError(f"Falta la columna {comp!r} para explicar el puntaje.")
        params = norm_params.get(comp)
        if params is None:
            raise ValueError(f"Faltan los parámetros de normalización de {comp!r}.")
        p5, p95 = (float(v) for v in params)
        values = df[comp].to_numpy(dtype=float)
        normed = np.where(valid, _apply_normalization(values, p5, p95), np.nan)
        contrib = (effective_weights[comp] * normed.astype(np.float32)).astype(np.float32)
        out[f"{comp}_norm"] = normed.astype(np.float32)
        out[f"{comp}_contrib"] = contrib
        total = total + contrib

    out["score_reconstructed"] = np.where(valid, total, np.nan).astype(np.float32)
    if "productivity_score" in df.columns:
        out["productivity_score"] = df["productivity_score"]
    return out


def breakdown_from_metrics(df: pd.DataFrame, metrics: Mapping[str, Any]) -> pd.DataFrame:
    """``score_breakdown`` leyendo ``norm_params`` y ``effective_weights`` de metrics.json."""
    missing = [k for k in ("norm_params", "effective_weights") if not metrics.get(k)]
    if missing:
        raise ValueError(f"metrics.json no trae {', '.join(missing)}. {_HINT}")
    return score_breakdown(df, metrics["norm_params"], metrics["effective_weights"])


def components_in(breakdown: pd.DataFrame) -> list[str]:
    """Componentes presentes en un desglose, en el orden de ``SCORE_COMPONENTS``."""
    return [c for c in SCORE_COMPONENTS if f"{c}_contrib" in breakdown.columns]


def breakdown_is_exact(breakdown: pd.DataFrame, atol: float = 1e-5) -> bool:
    """``True`` si la suma de contribuciones reproduce el puntaje original.

    Exige que las celdas sin puntaje coincidan en ambos y que la diferencia
    máxima entre las demás sea menor o igual a ``atol``.
    """
    if "productivity_score" not in breakdown.columns:
        raise ValueError("El desglose no incluye productivity_score para comparar.")
    rebuilt = breakdown["score_reconstructed"].to_numpy(dtype="float64")
    original = breakdown["productivity_score"].to_numpy(dtype="float64")
    if not np.array_equal(np.isnan(rebuilt), np.isnan(original)):
        return False
    both = ~np.isnan(rebuilt)
    return bool(not both.any() or np.abs(rebuilt[both] - original[both]).max() <= atol)


def contributions_for_cell(breakdown: pd.DataFrame, cell_id: int) -> dict[str, float] | None:
    """``{componente: contribución}`` de una celda, o ``None`` si no está en el desglose."""
    if "cell_id" not in breakdown.columns:
        raise ValueError("El desglose no tiene cell_id.")
    rows = breakdown[breakdown["cell_id"] == cell_id]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {c: float(row[f"{c}_contrib"]) for c in components_in(breakdown)}
