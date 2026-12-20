"""Tests de src/visualization/preview.py (Fase 4A)."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.export import write_marine_grid, write_predictions
from src.visualization.preview import main, run_preview

DAY = datetime.date(2024, 2, 15)
LATS = [-45.0, -44.95, -44.90]
LONS = [-60.0, -59.95, -59.90, -59.85]


def _grid_df() -> pd.DataFrame:
    lat, lon = np.meshgrid(LATS, LONS, indexing="ij")
    n = lat.size
    chl = (0.2 + np.arange(n) * 0.01).astype("float32")
    grad = (0.01 + np.arange(n) * 0.001).astype("float32")
    grad[0] = np.nan
    return pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": DAY,
            "lat": lat.ravel(),
            "lon": lon.ravel(),
            "sst_c": (14.0 + np.arange(n) * 0.1).astype("float32"),
            "sst_anomaly": np.full(n, np.nan, dtype="float32"),
            "chl_a": chl,
            "log_chl_a": np.log10(chl).astype("float32"),
            "thermal_gradient": grad,
            "depth_m": np.full(n, np.nan, dtype="float32"),
            "in_eez": pd.array([pd.NA] * n, dtype="boolean"),
            "in_mpa": pd.array([pd.NA] * n, dtype="boolean"),
            "qa_valid": np.ones(n, dtype=bool),
        }
    )


def _pred_df() -> pd.DataFrame:
    n = len(LATS) * len(LONS)
    score = np.linspace(0.1, 0.9, n).astype("float32")
    score[0] = np.nan
    flags = np.zeros(n, dtype="int8")
    flags[3] = 1
    return pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": DAY,
            "productivity_score": score,
            "anomaly_score": np.linspace(-0.1, 0.1, n).astype("float32"),
            "anomaly_flag": pd.array(flags, dtype="Int8"),
            "model_version": "v-test",
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> dict[str, Path]:
    grid_dir, pred_dir = tmp_path / "marine_grid", tmp_path / "predictions"
    write_marine_grid(_grid_df(), grid_dir)
    write_predictions(_pred_df(), pred_dir)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"sample_is_synthetic": True, "model_version": "v-test"}), encoding="utf-8"
    )
    return {"grid_dir": grid_dir, "pred_dir": pred_dir, "metrics_path": metrics}


def test_run_preview_writes_html_with_labels(store: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "salida" / "preview.html"
    path = run_preview("2024-02-15", "productivity_score", out=out, eez_path=None, **store)
    assert path == out
    html = out.read_text(encoding="utf-8")
    assert "leaflet" in html.lower()
    assert "DATOS SINTÉTICOS" in html
    assert "Puntaje de interés oceanográfico" in html


def test_run_preview_unknown_layer_fails_before_reading_anything(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="desconocida"):
        run_preview("2024-02-15", "no_existe", out=tmp_path / "x.html", grid_dir=tmp_path / "no")


def test_run_preview_requires_metrics(store: dict[str, Path], tmp_path: Path) -> None:
    store["metrics_path"] = tmp_path / "no_existe.json"
    with pytest.raises(FileNotFoundError, match=r"models\.run"):
        run_preview("2024-02-15", "sst_c", out=tmp_path / "x.html", eez_path=None, **store)


def test_run_preview_unknown_date(store: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no disponible"):
        run_preview("2030-01-01", "sst_c", out=tmp_path / "x.html", eez_path=None, **store)


def test_main_cli_writes_file_and_reports_path(
    store: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cli.html"
    code = main(
        [
            "--date",
            "2024-02-15",
            "--layer",
            "sst_c",
            "--out",
            str(out),
            "--eez",
            "",
            "--grid-dir",
            str(store["grid_dir"]),
            "--pred-dir",
            str(store["pred_dir"]),
            "--metrics",
            str(store["metrics_path"]),
        ]
    )
    assert code == 0
    assert out.is_file()
    assert "Mapa escrito en" in capsys.readouterr().out
