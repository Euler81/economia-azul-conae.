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
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ANOMALY_PERCENTILE,
    MARINE_GRID_DIR,
    MODEL_VERSION,
    PRODUCTIVITY_WEIGHT_ANOMALY,
    PRODUCTIVITY_WEIGHT_CHL,
    PRODUCTIVITY_WEIGHT_GRADIENT,
)
from src.export import PREDICTIONS_DIR, read_marine_grid, write_predictions
from src.models.explain import (
    permutation_importance_if,
    shap_global_importance,
    train_surrogate,
)
from src.models.score import (
    SCORE_COMPONENTS,
    NormParams,
    compute_productivity_score,
)
from src.models.train import IFArtifact, save_artifact, train_isolation_forest

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("models")


def run_pipeline(
    source: str = "sample",
    out_dir: str | Path = PREDICTIONS_DIR,
    grid_dir: str | Path = MARINE_GRID_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict:
    """Ejecuta el pipeline completo de modelos.

    Parámetros
    ----------
    source : str
        Solo ``"sample"`` está soportado (sin credenciales).
    out_dir : str | Path
        Directorio de salida para predictions Parquet.
    grid_dir : str | Path
        Directorio de entrada con ``marine_grid`` (Parquet particionado).
    model_dir : str | Path
        Directorio de salida para ``isolation_forest.joblib`` y
        ``metrics.json``.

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

    model_dir = Path(model_dir)

    # 1. Leer marine_grid (siempre con read_marine_grid, nunca pd.read_parquet pelado).
    df = read_marine_grid(grid_dir)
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

    # Importancia del Isolation Forest por permutación, usando solo las
    # features con las que el modelo se entrenó realmente (sin sst_anomaly si
    # es todo NaN) y celdas qa_valid sin NaN.
    if_features = tuple(if_artifact.features)
    if_model = getattr(if_artifact, "model", None)
    if if_model is None:
        raise AttributeError(
            "IFArtifact no expone el modelo en el atributo 'model'; "
            "ajustar run.py al nombre real (ver src/models/train.py)."
        )
    ok = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    for f in if_features:
        ok = ok & df[f].notna().to_numpy(dtype=bool)
    X_if = df.loc[ok, list(if_features)].to_numpy(dtype=float)
    if_perm = permutation_importance_if(
        lambda a: -if_model.score_samples(a),
        X_if,
        if_features,
        random_state=42,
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
    logger.info("predictions exportado: %d filas en %s", len(df_pred), out_dir)

    # 6. Guardar artefacto Isolation Forest.
    model_path = model_dir / "isolation_forest.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_artifact(if_artifact, model_path)
    logger.info("Artefacto Isolation Forest guardado en %s", model_path)

    # 7. Escribir metrics.json.
    metrics = _build_metrics(
        df, df_pred, norm_params, weights, shap_imp, if_perm, if_artifact
    )
    metrics_path = model_dir / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(metrics), f, indent=2, ensure_ascii=False, default=str)
    logger.info("metrics.json escrito en %s", metrics_path)

    return {
        "df": df,
        "df_pred": df_pred,
        "metrics": metrics,
        "out_dir": Path(out_dir),
        "model_path": model_path,
        "metrics_path": metrics_path,
    }


def _json_safe(obj):
    """Convierte NaN/inf a ``None`` para que el JSON sea válido (sin 'NaN')."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float | np.floating):
        return float(obj) if np.isfinite(obj) else None
    return obj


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

    # Pesos efectivos: los configurados, sin componentes inactivos (todo NaN) y renormalizados.
    active_w = {k: v for k, v in weights.items() if k in active_components}
    total_w = sum(active_w.values())
    effective_weights = (
        {k: v / total_w for k, v in active_w.items()} if total_w > 0 else {}
    )

    # Normalización serializable.
    norm_serializable = {
        "log_chl_a": norm_params.log_chl_a,
        "thermal_gradient": norm_params.thermal_gradient,
        "sst_anomaly": norm_params.sst_anomaly,
    }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_version": MODEL_VERSION,
        "sample_is_synthetic": True,
        "n_cells_total": len(df),
        "n_cells_qa_valid": n_qa_valid,
        "n_cells_predictions": len(df_pred),
        "n_dates": int(df["date"].nunique()),
        "active_components": active_components,
        "weights": weights,
        "effective_weights": effective_weights,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["sample", "remote"], default="sample")
    parser.add_argument("--out-dir", default=str(PREDICTIONS_DIR))
    parser.add_argument("--grid-dir", default=str(MARINE_GRID_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run_pipeline(
        source=args.source,
        out_dir=args.out_dir,
        grid_dir=args.grid_dir,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()
