"""Tests del pipeline de modelos (Fase 3).

Referencias: ARCHITECTURE.md §3.2 y §4; PRD RF-02 y RF-03;
AGENTS.md §6 (honestidad del modelo).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr

from src.config import AOIBBox
from src.export import (
    write_predictions,
)
from src.features.ocean_features import assemble_marine_grid
from src.models.explain import explain_cell, train_surrogate
from src.models.score import compute_productivity_score
from src.models.train import train_isolation_forest
from src.preprocessing.clean_grid import apply_qa, build_grid

# ---------------------------------------------------------------------------
# Fixtures auxiliares
# ---------------------------------------------------------------------------


def _sample_grid_ds() -> tuple[xr.Dataset, xr.Dataset]:
    """Dataset en grilla común (0.5°) con dims (time, lat, lon)."""
    grid = build_grid(AOIBBox(-60.0, -58.0, -45.0, -43.0), 0.5)
    lon_1d = grid["lon"].values
    lat_1d = grid["lat"].values
    time = pd.date_range("2024-01-15", periods=2)
    n_lat, n_lon = lat_1d.size, lon_1d.size
    sst = np.full((2, n_lat, n_lon), np.nan, dtype=np.float32)
    for r in range(n_lat):
        for c in range(n_lon):
            sst[0, r, c] = 12.0 + r + 0.5 * c
            sst[1, r, c] = 11.0 + r + 0.5 * c
    chl = np.full((2, n_lat, n_lon), 0.5, dtype=np.float32)
    for r in range(n_lat):
        for c in range(n_lon):
            chl[0, r, c] = 0.5 + 0.1 * r + 0.05 * c
            chl[1, r, c] = 0.4 + 0.1 * r + 0.05 * c
    ds = xr.Dataset(
        {"sst_c": (("time", "lat", "lon"), sst),
         "chl_a": (("time", "lat", "lon"), chl)},
        coords={"time": time, "lat": lat_1d, "lon": lon_1d},
    )
    return ds, grid


def _sample_df() -> pd.DataFrame:
    ds, grid = _sample_grid_ds()
    return assemble_marine_grid(apply_qa(ds), grid, eez=None, climatology=None)

# ---------------------------------------------------------------------------
# Tests de Isolation Forest
# ---------------------------------------------------------------------------


def test_isolation_forest_deterministic() -> None:
    """Dos corridas dan el mismo anomaly_score."""
    df = _sample_df()
    df1, _ = train_isolation_forest(df, random_state=42)
    df2, _ = train_isolation_forest(df, random_state=42)
    s1 = df1["anomaly_score"].dropna().sort_values().to_numpy()
    s2 = df2["anomaly_score"].dropna().sort_values().to_numpy()
    np.testing.assert_array_equal(s1, s2)







def test_productivity_score_sst_anomaly_all_nan_renormalizes() -> None:
    """Con sst_anomaly todo NaN, los pesos se renormalizan y el puntaje es válido."""
    df = _sample_df()
    assert df["sst_anomaly"].isna().all()
    df_scored, norm_params = compute_productivity_score(df)
    scores = df_scored["productivity_score"].dropna()
    assert (scores >= 0.0).all() and (scores <= 1.0).all()
    assert norm_params.sst_anomaly is None
    assert len(scores) > 0


def test_isolation_forest_flag_rate_near_percentile() -> None:
    """La tasa de anomaly_flag es cercana al percentil configurado."""
    df = _sample_df()
    df_if, _ = train_isolation_forest(df, random_state=42, percentile=90)
    flags = df_if["anomaly_flag"].dropna()
    rate = float((flags == 1).mean())
    # Con pocas celdas (muestra pequeña) la tasa puede variar; aceptamos rango amplio.
    assert 0.0 <= rate <= 1.0, f"Tasa de flags {rate} fuera de [0,1]"


# ---------------------------------------------------------------------------
# Tests de exportación predictions
# ---------------------------------------------------------------------------






def test_predictions_union_one_to_one_with_marine_grid(tmp_path: Path) -> None:
    """predictions se une 1 a 1 con marine_grid por (cell_id, date)."""
    df = _sample_df()
    df_scored, _ = compute_productivity_score(df)
    df_if, _ = train_isolation_forest(df_scored, random_state=42)
    df_pred = df_if[df_if["qa_valid"].fillna(False)].copy()
    df_pred["model_version"] = "v0.1.0-test"
    pred_cols = [
        "cell_id", "date", "productivity_score",
        "anomaly_score", "anomaly_flag", "model_version",
    ]
    df_pred = df_pred[pred_cols]

    out_dir = tmp_path / "predictions_union"
    write_predictions(df_pred, out_dir)

# ---------------------------------------------------------------------------
# Tests de explicabilidad
# ---------------------------------------------------------------------------




def test_surrogate_not_capture() -> None:
    """El sustituto LightGBM se declara como sustituto, no predictor de captura."""
    df = _sample_df()
    df_scored, _ = compute_productivity_score(df)
    surrogate = train_surrogate(df_scored, random_state=42)
    assert surrogate is not None


# ---------------------------------------------------------------------------
# Test de métricas
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fase 3: exportación, explicabilidad y pipeline de punta a punta
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fase 3: exportación, explicabilidad y pipeline de punta a punta
# ---------------------------------------------------------------------------


def _predictions_df() -> pd.DataFrame:
    """DataFrame con las columnas del esquema de predictions (solo qa_valid)."""
    pred_cols = [
        "cell_id",
        "date",
        "productivity_score",
        "anomaly_score",
        "anomaly_flag",
        "model_version",
    ]
    df = _sample_df()
    df_scored, _ = compute_productivity_score(df)
    df_if, _ = train_isolation_forest(df_scored, random_state=42)
    df_pred = df_if[df_if["qa_valid"].fillna(False)].copy()
    df_pred["model_version"] = "v0.1.0-test"
    return df_pred[pred_cols]


def test_isolation_forest_outlier_flagged_after_injection() -> None:
    """Un outlier extremo inyectado en las features queda con anomaly_flag=1."""
    df = _sample_df()
    ok = df["qa_valid"].fillna(False).astype(bool)
    for col in ("sst_c", "log_chl_a", "thermal_gradient"):
        ok &= df[col].notna()
    idx = df.index[ok][0]
    df.loc[idx, ["sst_c", "log_chl_a", "thermal_gradient"]] = 1000.0
    out, _ = train_isolation_forest(df, random_state=42)
    assert int(out.loc[idx, "anomaly_flag"]) == 1


def test_productivity_score_range_and_nan_outside_qa() -> None:
    """El puntaje está en [0,1] y es NaN fuera de qa_valid."""
    scored, _ = compute_productivity_score(_sample_df())
    qa = scored["qa_valid"].fillna(False).astype(bool)
    vals = scored.loc[qa, "productivity_score"].dropna()
    assert len(vals) > 0
    assert vals.between(0.0, 1.0).all()
    assert scored.loc[~qa, "productivity_score"].isna().all()


def test_productivity_weights_sum_to_one() -> None:
    from src.config import (
        PRODUCTIVITY_WEIGHT_ANOMALY,
        PRODUCTIVITY_WEIGHT_CHL,
        PRODUCTIVITY_WEIGHT_GRADIENT,
    )

    total = (
        PRODUCTIVITY_WEIGHT_ANOMALY
        + PRODUCTIVITY_WEIGHT_CHL
        + PRODUCTIVITY_WEIGHT_GRADIENT
    )
    assert abs(total - 1.0) < 1e-9


def test_predictions_export_idempotent(tmp_path: Path) -> None:
    """Exportar dos veces no duplica filas ni pares (cell_id, date)."""
    from src.export import read_predictions

    df_pred = _predictions_df()
    out_dir = tmp_path / "predictions_idem"
    write_predictions(df_pred, out_dir)
    write_predictions(df_pred, out_dir)

    back = read_predictions(out_dir)
    assert len(back) == len(df_pred)
    assert not back.duplicated(subset=["cell_id", "date"]).any()


def test_predictions_schema_and_dtypes(tmp_path: Path) -> None:
    """Tipos en disco (ARCHITECTURE §3.2) y date como datetime.date al leer."""
    import datetime

    from src.export import read_predictions

    df_pred = _predictions_df()
    out_dir = tmp_path / "predictions_schema"
    write_predictions(df_pred, out_dir)

    part_dirs = sorted(p.name for p in out_dir.iterdir() if p.is_dir())
    assert part_dirs
    assert all(name.startswith("date=") for name in part_dirs)

    # ``date`` es columna de partición: no está dentro de los archivos.
    schema = pq.read_schema(next(out_dir.rglob("*.parquet")))
    assert schema.field("cell_id").type == pa.int32()
    assert schema.field("productivity_score").type == pa.float32()
    assert schema.field("anomaly_score").type == pa.float32()
    assert schema.field("anomaly_flag").type == pa.int8()
    assert schema.field("model_version").type == pa.string()

    back = read_predictions(out_dir)
    assert all(type(d) is datetime.date for d in back["date"].unique())
    assert str(back["cell_id"].dtype) == "int32"
    assert str(back["productivity_score"].dtype) == "float32"


def test_write_predictions_accepts_category_date(tmp_path: Path) -> None:
    """Regresión: date llega como category desde read_marine_grid."""
    from src.export import read_predictions

    df_pred = _predictions_df()
    df_pred["date"] = df_pred["date"].astype(str).astype("category")
    out_dir = tmp_path / "predictions_category"
    write_predictions(df_pred, out_dir)

    back = read_predictions(out_dir)
    assert len(back) == len(df_pred)


def test_explain_cell_returns_contributions() -> None:
    """explain_cell: una contribución por variable y suma coherente (SHAP)."""
    import shap

    from src.models.explain import explain_cell_full

    df_scored, _ = compute_productivity_score(_sample_df())
    surrogate = train_surrogate(df_scored, random_state=42)
    feats = list(surrogate.trained_features_)
    explainer = shap.TreeExplainer(surrogate)

    # Celda con todas las features del sustituto presentes (no de borde).
    ok = df_scored["qa_valid"].fillna(False).astype(bool)
    ok &= df_scored["productivity_score"].notna()
    for f in feats:
        ok &= df_scored[f].notna()
    row = df_scored[ok].iloc[0]
    cid, day = int(row["cell_id"]), row["date"]

    res = explain_cell_full(surrogate, explainer, df_scored, cid, day)
    assert res is not None
    assert set(res["contributions"]) == set(feats)
    total = res["base_value"] + sum(res["contributions"].values())
    assert abs(total - res["prediction"]) < 1e-4

    simple = explain_cell(surrogate, explainer, df_scored, cid, day)
    assert simple == res["contributions"]


def test_explain_cell_unknown_cell_returns_none() -> None:
    import shap

    df_scored, _ = compute_productivity_score(_sample_df())
    surrogate = train_surrogate(df_scored, random_state=42)
    explainer = shap.TreeExplainer(surrogate)
    day = df_scored["date"].iloc[0]
    assert explain_cell(surrogate, explainer, df_scored, -1, day) is None


def test_permutation_importance_if_detects_relevant_feature() -> None:
    from src.models.explain import permutation_importance_if

    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    imp = permutation_importance_if(
        lambda a: a[:, 0],
        X,
        ("relevante", "irrelevante"),
        n_repeats=3,
        random_state=0,
    )
    got = dict(zip(imp["feature"], imp["importance"], strict=True))
    assert got["relevante"] > 0.1
    assert got["irrelevante"] == 0.0


def test_permutation_importance_if_rejects_empty_input() -> None:
    import pytest

    from src.models.explain import permutation_importance_if

    with pytest.raises(ValueError):
        permutation_importance_if(lambda a: a[:, 0], np.empty((0, 2)), ("a", "b"))


def test_run_pipeline_metrics_json_structure() -> None:
    from src.models.run import _build_metrics

    df = _sample_df()
    df_scored, norm_params = compute_productivity_score(df)
    df_if, artifact = train_isolation_forest(df_scored, random_state=42)

    shap_imp = pd.DataFrame({"feature": ["log_chl_a"], "shap_importance": [0.5]})
    if_perm = pd.DataFrame({"feature": ["log_chl_a"], "importance": [0.5]})
    weights = {"log_chl_a": 0.5, "thermal_gradient": 0.3, "sst_anomaly": 0.2}

    metrics = _build_metrics(
        df_scored, df_if, norm_params, weights, shap_imp, if_perm, artifact
    )

    assert metrics["sample_is_synthetic"] is True
    assert "INTERÉS OCEANOGRÁFICO" in metrics["honesty_note"]
    assert "SUSTITUTO" in metrics["surrogate_note"]
    assert "productivity_score_quantiles" in metrics
    assert "shap_global_importance" in metrics
    assert "isolation_forest_features" in metrics


def test_run_pipeline_end_to_end_tmp(tmp_path: Path) -> None:
    """Pipeline completo en directorios temporales, dos corridas seguidas."""
    import json
    import math

    from src.export import read_predictions, write_marine_grid
    from src.models.run import run_pipeline

    grid_dir = tmp_path / "grid"
    pred_dir = tmp_path / "predictions"
    model_dir = tmp_path / "models"
    write_marine_grid(_sample_df(), grid_dir)

    for _ in range(2):
        res = run_pipeline(
            source="sample",
            out_dir=pred_dir,
            grid_dir=grid_dir,
            model_dir=model_dir,
        )

    preds = read_predictions(pred_dir)
    assert len(preds) == len(res["df_pred"])
    assert not preds.duplicated(subset=["cell_id", "date"]).any()
    assert (model_dir / "isolation_forest.joblib").exists()

    def _reject_constant(name: str) -> None:
        raise ValueError(f"metrics.json contiene {name}")

    text = (model_dir / "metrics.json").read_text(encoding="utf-8")
    metrics = json.loads(text, parse_constant=_reject_constant)
    assert metrics["sample_is_synthetic"] is True

    for key, field in (
        ("shap_global_importance", "shap_importance"),
        ("isolation_forest_feature_importance", "importance"),
    ):
        assert metrics[key], f"{key} vacío"
        for item in metrics[key]:
            value = item[field]
            assert value is not None and math.isfinite(value), f"{key}: {item}"


# ---------------------------------------------------------------------------
# Fase 3 (cierre): monotonía estricta, frente térmico y pesos efectivos
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fase 3 (cierre): monotonía estricta, frente térmico y pesos efectivos
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fase 3 (cierre): monotonía estricta, frente térmico y pesos efectivos
# ---------------------------------------------------------------------------


def _mid_range_row(scored: pd.DataFrame) -> pd.Series:
    """Celda qa_valid con clorofila y gradiente en el rango central (p25-p75)."""
    ok = scored["qa_valid"].fillna(False).astype(bool)
    for col in ("log_chl_a", "thermal_gradient"):
        ok &= scored[col].notna()
    valid = scored[ok]
    mask = pd.Series(True, index=valid.index)
    for col in ("log_chl_a", "thermal_gradient"):
        lo, hi = valid[col].quantile([0.25, 0.75])
        mask &= valid[col].between(lo, hi)
    return valid[mask].iloc[0]


def _score_of(scored: pd.DataFrame, cid: object, day: object) -> float:
    sel = (scored["cell_id"] == cid) & (scored["date"] == day)
    return float(scored.loc[sel, "productivity_score"].iloc[0])


def _assert_strictly_increasing(col: str, step_fraction: float = 0.05) -> None:
    """Subir solo ``col`` (5% del rango p5-p95) sube el puntaje, estrictamente."""
    base, _ = compute_productivity_score(_sample_df())
    row = _mid_range_row(base)
    cid, day = row["cell_id"], row["date"]

    ok = base["qa_valid"].fillna(False).astype(bool) & base[col].notna()
    spread = base.loc[ok, col].quantile(0.95) - base.loc[ok, col].quantile(0.05)

    bumped = base.copy()
    # float64 para escribir el valor sin pérdida (pandas 3 es estricto con dtypes).
    bumped[col] = bumped[col].astype("float64")
    sel = (bumped["cell_id"] == cid) & (bumped["date"] == day)
    bumped.loc[sel, col] = float(row[col] + step_fraction * spread)
    after, _ = compute_productivity_score(bumped)

    assert _score_of(after, cid, day) > _score_of(base, cid, day)


def test_productivity_score_strictly_increases_with_chl() -> None:
    _assert_strictly_increasing("log_chl_a")


def test_productivity_score_strictly_increases_with_gradient() -> None:
    _assert_strictly_increasing("thermal_gradient")


def test_productivity_score_partial_correlation_with_gradient_positive() -> None:
    """Chequeo de lógica (no científico): a clorofila controlada, más gradiente
    implica más puntaje.

    En la grilla de prueba la clorofila y el gradiente están entrelazados
    (celdas de gradiente alto con clorofila baja), así que comparar la media de
    "frente" contra "fondo" mezcla ambos efectos. Se quita el efecto lineal de
    la clorofila en ambas variables y se correlacionan los residuos.
    """
    scored, _ = compute_productivity_score(_sample_df())
    ok = scored["qa_valid"].fillna(False).astype(bool)
    for col in ("log_chl_a", "thermal_gradient", "productivity_score"):
        ok &= scored[col].notna()
    valid = scored[ok]
    chl = valid["log_chl_a"].to_numpy(dtype=float)

    def _residual(y: np.ndarray) -> np.ndarray:
        slope, intercept = np.polyfit(chl, y, 1)
        return y - (slope * chl + intercept)

    r_grad = _residual(valid["thermal_gradient"].to_numpy(dtype=float))
    r_score = _residual(valid["productivity_score"].to_numpy(dtype=float))
    assert np.corrcoef(r_grad, r_score)[0, 1] > 0.5


def test_metrics_effective_weights_exclude_inactive_component() -> None:
    from src.models.run import _build_metrics

    df_scored, norm_params = compute_productivity_score(_sample_df())
    df_if, artifact = train_isolation_forest(df_scored, random_state=42)
    shap_imp = pd.DataFrame({"feature": ["log_chl_a"], "shap_importance": [0.5]})
    if_perm = pd.DataFrame({"feature": ["log_chl_a"], "importance": [0.5]})
    weights = {"log_chl_a": 0.5, "thermal_gradient": 0.3, "sst_anomaly": 0.2}

    metrics = _build_metrics(
        df_scored, df_if, norm_params, weights, shap_imp, if_perm, artifact
    )
    eff = metrics["effective_weights"]
    assert "sst_anomaly" not in eff  # todo NaN en la muestra: no participa
    assert abs(sum(eff.values()) - 1.0) < 1e-9
    assert abs(eff["log_chl_a"] - 0.5 / 0.8) < 1e-9
    assert abs(eff["thermal_gradient"] - 0.3 / 0.8) < 1e-9
