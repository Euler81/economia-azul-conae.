"""Fixtures compartidas de los tests del dashboard (Fase 4B).

Arma un almacén temporal (marine_grid, predictions y metrics.json) con 2 fechas y
12 celdas por fecha, coherente con el índice real: los puntajes salen de
``compute_productivity_score`` y ``metrics.json`` lleva sus parámetros, así la
explicación por celda reproduce el puntaje.

- celda 100 (borde): sin gradiente, queda "sin evaluar".
- celdas 110 y 111: ``qa_valid = False``.
- celdas 108 y 109: anomalías (la más fuerte es la 109).
- celdas 100 a 105 dentro de la ZEE; el resto, fuera.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.export import write_marine_grid, write_predictions
from src.models.score import compute_productivity_score

DASH_DATES = (datetime.date(2024, 1, 15), datetime.date(2024, 2, 15))
DASH_LATS = (-45.0, -44.95, -44.90)
DASH_LONS = (-60.0, -59.95, -59.90, -59.85)
BORDER_ID = 100
STRONGEST_ANOMALY_ID = 109


def _grid(day: datetime.date, shift: int) -> pd.DataFrame:
    lat, lon = np.meshgrid(DASH_LATS, DASH_LONS, indexing="ij")
    n = lat.size
    chl = (0.2 + np.arange(n) * 0.01 + shift * 0.01).astype("float32")
    grad = (0.01 + np.arange(n) * 0.0015).astype("float32")
    grad[0] = np.nan
    qa = np.ones(n, dtype=bool)
    qa[10:] = False
    return pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": day,
            "lat": lat.ravel(),
            "lon": lon.ravel(),
            "sst_c": (14.0 + shift + np.arange(n) * 0.1).astype("float32"),
            "sst_anomaly": np.full(n, np.nan, dtype="float32"),
            "chl_a": chl,
            "log_chl_a": np.log10(chl).astype("float32"),
            "thermal_gradient": grad,
            "depth_m": np.full(n, np.nan, dtype="float32"),
            "in_eez": pd.array([True] * 6 + [False] * 6, dtype="boolean"),
            "in_mpa": pd.array([pd.NA] * n, dtype="boolean"),
            "qa_valid": qa,
        }
    )


@pytest.fixture
def dashboard_store(tmp_path: Path) -> dict[str, Any]:
    grid = pd.concat([_grid(d, i) for i, d in enumerate(DASH_DATES)], ignore_index=True)
    scored, params = compute_productivity_score(grid)

    n = len(grid)
    pos = np.tile(np.arange(12), len(DASH_DATES))
    anomaly_score = np.where(scored["productivity_score"].notna(), pos * 0.01 - 0.05, np.nan)
    flag = np.where(np.isin(pos, (8, 9)), 1, 0)
    preds = pd.DataFrame(
        {
            "cell_id": grid["cell_id"],
            "date": grid["date"],
            "productivity_score": scored["productivity_score"],
            "anomaly_score": anomaly_score.astype("float32"),
            "anomaly_flag": pd.array(
                np.where(np.isnan(anomaly_score), pd.NA, flag), dtype="Int8"
            ),
            "model_version": "v-test",
            "qa_valid": grid["qa_valid"],
        }
    )
    assert len(preds) == n

    grid_dir, pred_dir = tmp_path / "marine_grid", tmp_path / "predictions"
    write_marine_grid(grid, grid_dir)
    write_predictions(preds, pred_dir)

    metrics = {
        "sample_is_synthetic": True,
        "model_version": "v-test",
        "generated_at": "2026-12-18T12:00:00+00:00",
        "anomaly_percentile": 99.0,
        "effective_weights": {"log_chl_a": 0.625, "thermal_gradient": 0.375},
        "norm_params": {
            "log_chl_a": list(params.log_chl_a),
            "thermal_gradient": list(params.thermal_gradient),
            "sst_anomaly": None,
        },
        "shap_global_importance": [
            {"feature": "log_chl_a", "shap_importance": 0.12},
            {"feature": "thermal_gradient", "shap_importance": 0.09},
        ],
        "isolation_forest_feature_importance": [
            {"feature": "log_chl_a", "importance": 0.039, "std": 0.0002},
            {"feature": "thermal_gradient", "importance": 0.026, "std": 0.0002},
        ],
    }
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    return {
        "grid_dir": grid_dir,
        "pred_dir": pred_dir,
        "metrics_path": metrics_path,
        "metrics": metrics,
        "dates": list(DASH_DATES),
    }
