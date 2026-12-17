"""Punto de entrada del pipeline de modelos (Fase 3).

Uso:
    python -m src.models.run --source sample [--out-dir data/processed/predictions]

Lee ``marine_grid`` con :func:`src.export.read_marine_grid`, calcula
``productivity_score``, entrena Isolation Forest, genera explicabilidad con
LightGBM/SHAP, exporta ``data/processed/predictions/`` (Parquet particionado
por ``date``, idempotente) y escribe ``models/metrics.json``.

Puede ejecutarse N veces con el mismo resultado (idempotente).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ANOMALY_PERCENTILE,
    MODEL_VERSION,
    PRODUCTIVITY_WEIGHT_ANOMALY,
    PRODUCTIVITY_WEIGHT_CHL,
    PRODUCTIVITY_WEIGHT_GRADIENT,
)
from src.export import PREDICTIONS_DIR, read_marine_grid, write_predictions
from src.models.explain import (
    FEATURE_COLUMNS,
    SHAP_MAX_CELLS,
    explain_cell,
    permutation_importance_if,
    shap_global_importance,
    train_surrogate,
)
from src.models.score import (
    FEATURE_COLUMNS as SCORE_FEATURE_COLUMNS,
    SCORE_COMPONENTS,
    NormParams,
    compute_productivity_score,
)
from src.models.train import IFArtifact, train_isolation_forest, save_artifact

logger = logging.getLogger(__name__)


def run_pipeline(source: str = "sample", out_dir: str | Path = PREDICTIONS_DIR) -> dict:
    """Ejecuta el pipeline completo de modelos.

    Parámetros
    ----------
    source : str
        Solo ``"sample``" está soportado (sin credenciales).
    out_dir : str | Path
        Directorio de salida para predictions Parquet.

    Retorna
    -------
    dict
        Resumen con rutas y métricas principales.
    """
    if source != "sample":
        raise NotImplementedError(
            "source='remote' requiere credenciales y fuentes confirmadas "
            "[A CONFIRMAR] (ver DATA_SOURCES.md)."
        )

    # 1. Leer marine_grid (siempre con read_marine_grid, nunca pd.read_parquet pelado).
    df = read_marine_grid()
    logger.info("marine_grid leído: %d filas, %d fechas", len(df), df["date"].nunique())

    # 2. Índice compuesto de productividad.
    weights = {
        "log_chl_a": PRODUCTIVITY_WEIGHT_CHL,
        "thermal_gradient": PRODUCTIVITY_WEIGHT_GRADIENT,
        "sst_anomaly": PRODUCTIVITY_WEIGHT_ANOMALY,
    }
    df, norm_params = compute_productivity_score(df, weights=weights)
    n_scored = int(df["productivity_score"].notna().sum())
    logger.info(
        "productivity_score calculado: %d celdas con puntaje (de %d)",
        n_scored,
        len(df),
    )

    # 3. Isolation Forest.
    df, if_artifact = train_isolation_forest(
        df,
        percentile=ANOMALY_PERCENTILE,
        random_state=42,
    )
    n_flags = int((df["anomaly_flag"] == 1).sum()) if "anomaly_flag" in df.columns else 0
    logger.info(
        "Isolation Forest: %d celdas con anomaly_flag=1 (de %d con score)",
        n_flags,
        int(df["anomaly_score"].notna().sum()),
    )

    # 4. Explicabilidad: sustituto LightGBM + SHAP.
    surrogate = train_surrogate(df, random_state=42)
    shap_imp = shap_global_importance(surrogate, df, random_state=42)

    # Importancia de Isolation Forest por permutación (sobre qa_valid y sin NaN).
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    avail_feats = [f for f in SCORE_FEATURE_COLUMNS if f in df.columns]
    mask = qa_mask.copy()
    for f in avail_feats:
        mask = mask & df[f].notna().to_numpy(dtype=bool)
    X_if = df.loc[mask, avail_feats].to_numpy(dtype=float)
    if_perm = permutation_importance_if(
        tuple(avail_feats), X_if, X_if.std(axis=0), random_state=42
    )

    # 5. Exportar predictions (solo qa_valid, idempotente).
    df_pred = df[df["qa_valid"].fillna(False)].copy()
    df_pred["model_version"] = MODEL_VERSION
    # Seleccionar solo columnas del esquema de predictions.
    pred_cols = [
        "cell_id",
        "date",
        "productivity_score",
        "anomaly_score",
        "anomaly_flag",
        "model_version",
    ]
    df_pred = df_pred[pred_cols]
    write_predictions(df_pred, out_dir)
    logger.info(
        "predictions exportado: %d filas en %s", len(df_pred), out_dir
    )

    # 6. Guardar artefacto Isolation Forest.
    model_path = Path("models") / "isolation_forest.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_artifact(if_artifact, model_path)
    logger.info("Artefacto Isolation Forest guardado en %s", model_path)

    # 7. Escribir metrics.json.
    metrics = _build_metrics(
        df, df_pred, norm_params, weights, shap_imp, if_perm, if_artifact
    )
    metrics_path = Path("models") / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
    logger.info("metrics.json escrito en %s", metrics_path)

    return {
        "df": df,
        "df_pred": df_pred,
        "metrics": metrics,
        "out_dir": Path(out_dir),
        "model_path": model_path,
        "metrics_path": metrics_path,
    }


def _build_metrics(
    df: pd.DataFrame,
    df_pred: pd.DataFrame,
    norm_params: NormParams,
    weights: dict[str, float],
    shap_imp: pd.DataFrame,
    if_perm: pd.DataFrame,
    artifact: IFArtifact,
) -> dict:
    """Construye el diccionario de métricas para metrics.json."""
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    n_qa_valid = int(qa_mask.sum())

    # Componentes activos (con al menos un valor finito en qa_valid).
    active_components = []
    for comp in SCORE_COMPONENTS:
        if comp in df.columns:
            vals = df.loc[qa_mask, comp].to_numpy(dtype=float)
            if bool((~pd.isna(vals)).any()):
                active_components.append(comp)

    # Distribución del puntaje (cuantiles).
    scores = df_pred["productivity_score"].dropna().to_numpy(dtype=float)
    score_quantiles = {
        "min": float(scores.min()) if scores.size else None,
        "p25": float(pd.Series(scores).quantile(0.25)) if scores.size else None,
        "median": float(pd.Series(scores).quantile(0.5)) if scores.size else None,
        "p75": float(pd.Series(scores).quantile(0.75)) if scores.size else None,
        "max": float(scores.max()) if scores.size else None,
    }

    # Tasa de anomalías.
    n_flags = int((df_pred["anomaly_flag"] == 1).sum())
    n_with_score = int(df_pred["anomaly_score"].notna().sum())
    anomaly_rate = float(n_flags / n_with_score) if n_with_score > 0 else 0.0

    # Normalización serializable.
    norm_serializable = {
        "log_chl_a": norm_params.log_chl_a,
        "thermal_gradient": norm_params.thermal_gradient,
        "sst_anomaly": norm_params.sst_anomaly,
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "sample_is_synthetic": True,
        "n_cells_total": int(len(df)),
        "n_cells_qa_valid": n_qa_valid,
        "n_cells_predictions": int(len(df_pred)),
        "n_dates": int(df["date"].nunique()),
        "active_components": active_components,
        "weights": weights,
        "norm_params": norm_serializable,
        "anomaly_percentile": ANOMALY_PERCENTILE,
        "n_anomaly_flags": n_flags,
        "anomaly_rate": anomaly_rate,
        "productivity_score_quantiles": score_quantiles,
        "shap_global_importance": shap_imp.to_dict("records"),
        "isolation_forest_feature_importance": if_perm.to_dict("records"),
        "isolation_forest_features": list(artifact.features),
        "isolation_forest_threshold": artifact.anomaly_threshold,
        "honesty_note": (
            "El productivity_score mide INTERÉS OCEANOGRÁFICO, no captura "
            "esperada. No hay target real (captura/esfuerzo pesquero) en el MVP."
        ),
        "surrogate_note": (
            "LightGBM es un modelo SUSTITUTO para explicar productivity_score, "
            "no un predictor de captura. Su R² alto es esperable porque el "
            "puntaje es una función determinista de las features; no se reporta "
            "como validación del modelo."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI del pipeline de modelos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=["sample", "remote"], default="sample"
    )
    parser.add_argument(
        "--out-dir", default=str(PREDICTIONS_DIR)
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run_pipeline(source=args.source, out_dir=args.out_dir)


if __name__ == "__main__":
    main()