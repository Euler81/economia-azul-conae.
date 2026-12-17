"""Detección de anomalías con Isolation Forest (Fase 3).

Referencias: ARCHITECTURE.md §4; AGENTS.md §6 (no hay target real;
baseline no supervisado).

Entrena un :class:`sklearn.ensemble.IsolationForest` sobre las features
disponibles (``sst_c``, ``log_chl_a``, ``thermal_gradient`` y
``sst_anomaly`` si tiene datos), solo con celdas ``qa_valid=True``.

- ``anomaly_score`` continuo: mayor valor = más anómalo (sklearn devuelve
  scoring opuesto; se invierte para que mayor sea más anómalo).
- ``anomaly_flag`` int8: 1 si el puntuaje está por encima del percentil
  configurable (default 99), 0 en otro caso.
- NaN se manejan explícitamente: se descartan celdas con NaN en las features
  elegidas, con aviso en el log. No hay imputación silenciosa.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import ANOMALY_PERCENTILE, MODEL_VERSION

logger = logging.getLogger(__name__)

# Features candidatas para Isolation Forest (sst_anomaly opcional).
IF_FEATURE_COLUMNS: tuple[str, ...] = (
    "sst_c",
    "log_chl_a",
    "thermal_gradient",
    "sst_anomaly",
)


@dataclass(frozen=True)
class IFArtifact:
    """Artefacto serializable de Isolation Forest."""

    model: IsolationForest
    features: tuple[str, ...]
    anomaly_threshold: float
    model_version: str


def train_isolation_forest(
    df: pd.DataFrame,
    features: tuple[str, ...] | None = None,
    contamination: float | None = None,
    random_state: int = 42,
    percentile: float = ANOMALY_PERCENTILE,
) -> tuple[pd.DataFrame, IFArtifact]:
    """Entrena Isolation Forest y calcula ``anomaly_score`` / ``anomaly_flag``.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame con columnas de features y ``qa_valid``.
    features : tuple, opcional
        Columnas de features a usar. Si es None, se usan las de
        :data:`IF_FEATURE_COLUMNS` que existan y tengan datos no-NaN.
    contamination : float, opcional
        Parámetro ``contamination`` de Isolation Forest. Si None, sklearn lo
        estima ("auto").
    random_state : int
        Semilla para reproducibilidad.
    percentile : float
        Percentil para el umbral de ``anomaly_flag`` (default 99).

    Retorna
    -------
    tuple[pd.DataFrame, IFArtifact]
        DataFrame con columnas ``anomaly_score`` (float32) y
        ``anomaly_flag`` (int8), y el artefacto del modelo.
    """
    if features is None:
        features = IF_FEATURE_COLUMNS

    # Seleccionar solo features que existan y tengan al menos un valor no-NaN
    # entre celdas qa_valid.
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    available_features: list[str] = []
    for f in features:
        if f in df.columns:
            vals = df.loc[qa_mask, f].to_numpy(dtype=float)
            if np.isfinite(vals).any():
                available_features.append(f)
            else:
                logger.warning(
                    "Feature '%s' excluida de Isolation Forest: todos NaN en qa_valid.",
                    f,
                )

    if not available_features:
        raise ValueError("No hay features válidas para entrenar Isolation Forest.")

    # Filtrar celdas qa_valid sin NaN en las features elegidas.
    feature_matrix = df.loc[qa_mask, available_features].to_numpy(dtype=float)
    valid_rows = np.all(np.isfinite(feature_matrix), axis=1)
    n_dropped = int((~valid_rows).sum())
    if n_dropped > 0:
        logger.warning(
            "Isolation Forest: %d celdas qa_valid descartadas por NaN en features.",
            n_dropped,
        )

    train_idx = np.where(qa_mask)[0][valid_rows]
    X_train = feature_matrix[valid_rows]

    # Entrenar Isolation Forest.
    if contamination is None:
        model = IsolationForest(
            n_estimators=200,
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        model = IsolationForest(
            n_estimators=200,
            max_samples="auto",
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
    model.fit(X_train)

    # decision_function: mayor = más normal (menos anómalo). Invertir para
    # que mayor = más anómalo.
    raw_scores = model.decision_function(X_train)
    anomaly_scores = -raw_scores  # mayor = más anómalo

    # Umbral por percentil sobre los scores de entrenamiento.
    threshold = float(np.percentile(anomaly_scores, percentile))

    # Asignar scores a todas las celdas qa_valid (incluido NaN-features → NaN score).
    out = df.copy()
    out["anomaly_score"] = np.nan
    out.loc[out.index[train_idx], "anomaly_score"] = anomaly_scores.astype(np.float32)

    # anomaly_flag: int8, 1 si score >= threshold (solo donde hay score).
    out["anomaly_flag"] = pd.array(
        [pd.NA] * len(out), dtype="Int8"
    )
    flag_mask = qa_mask & out["anomaly_score"].notna().to_numpy(dtype=bool)
    out.loc[out.index[flag_mask], "anomaly_flag"] = (
        (out.loc[out.index[flag_mask], "anomaly_score"].to_numpy(dtype=float) >= threshold)
        .astype(np.int8)
    )

    artifact = IFArtifact(
        model=model,
        features=tuple(available_features),
        anomaly_threshold=threshold,
        model_version=MODEL_VERSION,
    )

    logger.info(
        "Isolation Forest entrenado: %d features, %d celdas de entrenamiento, "
        "umbral percentil %.1f = %.4f",
        len(available_features),
        len(train_idx),
        percentile,
        threshold,
    )
    return out, artifact


def save_artifact(artifact: IFArtifact, path: str | object) -> None:
    """Guarda el artefacto IFArtifact con joblib."""
    joblib.dump(artifact, path)