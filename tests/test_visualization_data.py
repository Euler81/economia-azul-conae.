"""Tests de src/visualization/data.py (Fase 4A).

Usan Parquet temporales escritos con ``write_marine_grid`` y
``write_predictions`` a partir de una grilla chica construida a mano
(12 celdas por fecha, 2 fechas), sin depender de los datos de muestra.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.export import write_marine_grid, write_predictions
from src.visualization.data import (
    filter_region,
    list_dates,
    load_day,
    load_metrics,
    load_series,
    summarize,
)

DATES = [datetime.date(2024, 1, 15), datetime.date(2024, 2, 15)]
N_ROWS, N_COLS = 4, 3  # 12 celdas por fecha
BORDER_ID = 100  # celda de borde: sin gradiente y sin puntaje
INVALID_IDS = (110, 111)  # qa_valid = False


def _grid_df(day: datetime.date, shift: float) -> pd.DataFrame:
    n = N_ROWS * N_COLS
    chl = (0.2 + np.arange(n) * 0.01).astype("float32")
    grad = (0.01 + np.arange(n) * 0.001).astype("float32")
    grad[0] = np.nan
    qa = np.ones(n, dtype=bool)
    qa[10:] = False
    return pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": day,
            "lat": np.repeat(np.linspace(-45.0, -42.0, N_ROWS), N_COLS),
            "lon": np.tile(np.linspace(-60.0, -58.0, N_COLS), N_ROWS),
            "sst_c": (14.0 + shift + np.arange(n) * 0.1).astype("float32"),
            "sst_anomaly": np.full(n, np.nan, dtype="float32"),
            "chl_a": chl,
            "log_chl_a": np.log10(chl).astype("float32"),
            "thermal_gradient": grad,
            "depth_m": np.full(n, np.nan, dtype="float32"),
            "in_eez": pd.array([True] * 6 + [False] * 4 + [pd.NA] * 2, dtype="boolean"),
            "in_mpa": pd.array([pd.NA] * n, dtype="boolean"),
            "qa_valid": qa,
        }
    )


def _pred_df(day: datetime.date) -> pd.DataFrame:
    score = np.linspace(0.1, 0.9, 10).astype("float32")
    score[0] = np.nan
    anomaly = np.linspace(-0.1, 0.1, 10).astype("float32")
    anomaly[0] = np.nan
    return pd.DataFrame(
        {
            "cell_id": np.arange(100, 110, dtype="int32"),
            "date": day,
            "productivity_score": score,
            "anomaly_score": anomaly,
            "anomaly_flag": pd.array([pd.NA, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype="Int8"),
            "model_version": "v-test",
        }
    )


@pytest.fixture()
def store(tmp_path: Path) -> tuple[Path, Path]:
    grid_dir = tmp_path / "marine_grid"
    pred_dir = tmp_path / "predictions"
    write_marine_grid(
        pd.concat([_grid_df(d, float(i)) for i, d in enumerate(DATES)]), grid_dir
    )
    write_predictions(pd.concat([_pred_df(d) for d in DATES]), pred_dir)
    return grid_dir, pred_dir


# --- list_dates --------------------------------------------------------------


def test_list_dates_sorted(store: tuple[Path, Path]) -> None:
    grid_dir, _ = store
    assert list_dates(grid_dir) == DATES


def test_list_dates_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="pipeline"):
        list_dates(tmp_path / "nada")


# --- load_day ----------------------------------------------------------------


def test_load_day_filters_date_columns_and_valid_cells(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(
        "2024-02-15",
        columns=["sst_c", "productivity_score"],
        grid_dir=grid_dir,
        pred_dir=pred_dir,
    )
    assert list(df.columns) == ["cell_id", "date", "sst_c", "productivity_score"]
    assert len(df) == 10  # 12 celdas, 2 sin QA válido
    assert set(df["date"]) == {DATES[1]}
    assert df["cell_id"].is_unique
    assert not set(INVALID_IDS) & set(df["cell_id"])
    # la segunda fecha tiene shift +1.0 en la temperatura
    first = df.sort_values("cell_id")["sst_c"].iloc[0]
    assert first == pytest.approx(15.0)


@pytest.mark.parametrize(
    "value", [DATES[0], "2024-01-15", pd.Timestamp("2024-01-15")]
)
def test_load_day_accepts_several_date_types(
    store: tuple[Path, Path], value: object
) -> None:
    grid_dir, pred_dir = store
    df = load_day(value, columns=["sst_c"], grid_dir=grid_dir, pred_dir=pred_dir)
    assert set(df["date"]) == {DATES[0]}


def test_load_day_unknown_date_raises(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    with pytest.raises(ValueError, match="no disponible"):
        load_day("2030-01-01", grid_dir=grid_dir, pred_dir=pred_dir)


def test_load_day_unknown_column_raises(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    with pytest.raises(ValueError, match="desconocidas"):
        load_day(DATES[0], columns=["no_existe"], grid_dir=grid_dir, pred_dir=pred_dir)


def test_unscored_cells_stay_nan_not_zero(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(
        DATES[0],
        columns=["productivity_score", "anomaly_flag"],
        grid_dir=grid_dir,
        pred_dir=pred_dir,
    )
    border = df[df["cell_id"] == BORDER_ID].iloc[0]
    assert pd.isna(border["productivity_score"])
    assert pd.isna(border["anomaly_flag"])
    assert int(df["productivity_score"].isna().sum()) == 1
    assert (df["productivity_score"].dropna() > 0).all()


def test_load_day_only_valid_false_returns_all_cells(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(
        DATES[0],
        columns=["qa_valid", "productivity_score"],
        only_valid=False,
        grid_dir=grid_dir,
        pred_dir=pred_dir,
    )
    assert len(df) == 12
    assert int(df["qa_valid"].sum()) == 10
    invalid = df[~df["qa_valid"].astype(bool)]
    assert invalid["productivity_score"].isna().all()


def test_load_day_dtypes(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(DATES[0], grid_dir=grid_dir, pred_dir=pred_dir)
    assert str(df["in_eez"].dtype) == "boolean"
    assert str(df["in_mpa"].dtype) == "boolean"
    assert str(df["anomaly_flag"].dtype) == "Int8"
    assert str(df["cell_id"].dtype) == "int32"
    assert type(df["date"].iloc[0]) is datetime.date


def test_load_day_missing_predictions(store: tuple[Path, Path], tmp_path: Path) -> None:
    grid_dir, _ = store
    empty = tmp_path / "vacio"
    # Solo features: no hace falta leer predictions.
    df = load_day(DATES[0], columns=["sst_c"], grid_dir=grid_dir, pred_dir=empty)
    assert len(df) == 10
    # Pedir columnas de predictions sin tenerlas: error con instrucción clara.
    with pytest.raises(FileNotFoundError, match="models.run"):
        load_day(DATES[0], grid_dir=grid_dir, pred_dir=empty)


# --- load_metrics ------------------------------------------------------------


def test_load_metrics_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"sample_is_synthetic": True, "model_version": "v-test"}),
        encoding="utf-8",
    )
    assert load_metrics(path)["sample_is_synthetic"] is True


def test_load_metrics_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="models.run"):
        load_metrics(tmp_path / "nada.json")


# --- filter_region -----------------------------------------------------------


def test_filter_region_bbox(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(DATES[0], columns=["lat", "lon"], grid_dir=grid_dir, pred_dir=pred_dir)
    out = filter_region(df, bbox=(-60.0, -59.0, -45.0, -44.0))
    assert len(out) == 4
    assert out["lon"].between(-60.0, -59.0).all()
    assert out["lat"].between(-45.0, -44.0).all()
    with pytest.raises(ValueError, match="bbox"):
        filter_region(df, bbox=(-59.0, -60.0, -45.0, -44.0))


def test_filter_region_only_in_eez_nullable(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(DATES[0], columns=["in_eez"], grid_dir=grid_dir, pred_dir=pred_dir)
    out = filter_region(df, only_in_eez=True)
    assert len(out) == 6  # in_eez True en las celdas 100..105
    assert out["in_eez"].astype(bool).all()


def test_filter_region_eez_unknown_is_not_inside() -> None:
    df = pd.DataFrame(
        {"cell_id": [1, 2], "in_eez": pd.array([pd.NA, pd.NA], dtype="boolean")}
    )
    assert filter_region(df, only_in_eez=True).empty
    with pytest.raises(ValueError, match="in_eez"):
        filter_region(df[["cell_id"]], only_in_eez=True)


# --- summarize ---------------------------------------------------------------


def test_summarize_known_values(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(DATES[0], grid_dir=grid_dir, pred_dir=pred_dir)
    s = summarize(df, {"sample_is_synthetic": True, "model_version": "v-test"})
    scores = np.linspace(0.1, 0.9, 10).astype("float32")[1:].astype("float64")
    assert s["n_cells"] == 10
    assert s["n_scored"] == 9
    assert s["n_unscored"] == 1  # "sin evaluar", no cero
    assert s["n_anomalies"] == 1
    assert s["anomaly_pct"] == pytest.approx(100.0 / 9.0)
    assert s["score_mean"] == pytest.approx(float(scores.mean()), abs=1e-6)
    assert s["score_median"] == pytest.approx(float(np.median(scores)), abs=1e-6)
    assert s["sample_is_synthetic"] is True
    assert s["model_version"] == "v-test"


def test_summarize_without_predictions(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    df = load_day(DATES[0], columns=["sst_c"], grid_dir=grid_dir, pred_dir=pred_dir)
    s = summarize(df)
    assert s["n_cells"] == 10
    assert s["n_scored"] == 0
    assert s["n_unscored"] == 10
    assert s["score_mean"] is None
    assert s["anomaly_pct"] is None
    assert s["sample_is_synthetic"] is None


# --- load_series -------------------------------------------------------------


def test_load_series_mean_and_percentiles(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    s = load_series("sst_c", grid_dir=grid_dir, pred_dir=pred_dir)
    assert list(s["date"]) == DATES
    assert list(s["n"]) == [10, 10]
    base = (14.0 + np.arange(10) * 0.1).astype("float32").astype("float64")
    assert s["mean"].iloc[0] == pytest.approx(float(base.mean()), abs=1e-5)
    assert s["mean"].iloc[1] == pytest.approx(float(base.mean()) + 1.0, abs=1e-5)
    assert (s["p10"] < s["mean"]).all()
    assert (s["mean"] < s["p90"]).all()


def test_load_series_all_nan_variable_has_zero_n(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    s = load_series("sst_anomaly", grid_dir=grid_dir, pred_dir=pred_dir)
    assert (s["n"] == 0).all()
    assert s["mean"].isna().all()


def test_load_series_region_eez_and_predictions(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    region = load_series(
        "sst_c", region=(-60.0, -59.0, -45.0, -44.0), grid_dir=grid_dir, pred_dir=pred_dir
    )
    assert list(region["n"]) == [4, 4]
    eez = load_series("sst_c", only_in_eez=True, grid_dir=grid_dir, pred_dir=pred_dir)
    assert list(eez["n"]) == [6, 6]
    score = load_series("productivity_score", grid_dir=grid_dir, pred_dir=pred_dir)
    assert list(score["n"]) == [9, 9]  # la celda de borde no tiene puntaje


def test_load_series_rejects_non_numeric_variable(store: tuple[Path, Path]) -> None:
    grid_dir, pred_dir = store
    with pytest.raises(ValueError, match="no soportada"):
        load_series("in_eez", grid_dir=grid_dir, pred_dir=pred_dir)
