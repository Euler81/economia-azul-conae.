"""Tests de src/visualization/charts.py (Fase 4A)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.visualization.charts import (
    VARIABLE_INFO,
    breakdown_figure,
    importance_figure,
    score_hist_figure,
    timeseries_figure,
)

SYNTHETIC = {"sample_is_synthetic": True}
DATES = [datetime.date(2024, 1, 15), datetime.date(2024, 2, 15), datetime.date(2024, 3, 15)]

METRICS = {
    "sample_is_synthetic": True,
    "shap_global_importance": [
        {"feature": "log_chl_a", "shap_importance": 0.12},
        {"feature": "thermal_gradient", "shap_importance": 0.09},
        {"feature": "sst_c", "shap_importance": 0.0},
    ],
    "isolation_forest_feature_importance": [
        {"feature": "log_chl_a", "importance": 0.039, "std": 0.0002},
        {"feature": "sst_c", "importance": 0.028, "std": 0.0002},
        {"feature": "thermal_gradient", "importance": 0.026, "std": 0.0002},
    ],
}


def _series(empty: bool = False) -> pd.DataFrame:
    if empty:
        return pd.DataFrame(
            {
                "date": DATES,
                "n": [0, 0, 0],
                "mean": [np.nan] * 3,
                "p10": [np.nan] * 3,
                "p90": [np.nan] * 3,
            }
        )
    return pd.DataFrame(
        {
            "date": DATES,
            "n": [100, 100, 90],
            "mean": [14.0, 15.0, 13.5],
            "p10": [12.0, 13.0, 11.5],
            "p90": [16.0, 17.0, 15.5],
        }
    )


# --- timeseries_figure -------------------------------------------------------


def test_timeseries_has_band_and_mean_with_units() -> None:
    fig = timeseries_figure(_series(), "sst_c", metrics=SYNTHETIC)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3  # p90 (borde), p10 (relleno) y media
    assert [t.name for t in fig.data][1:] == ["Rango p10 a p90", "Media"]
    assert fig.data[1].fill == "tonexty"
    assert "Temperatura superficial del mar" in fig.layout.title.text
    assert "°C" in fig.layout.title.text
    assert "(datos sintéticos)" in fig.layout.title.text
    assert fig.layout.yaxis.title.text == "Temperatura superficial del mar (°C)"
    assert fig.layout.xaxis.title.text == "Fecha"
    assert list(fig.data[2].y) == [14.0, 15.0, 13.5]


def test_timeseries_without_synthetic_flag_has_no_suffix() -> None:
    fig = timeseries_figure(_series(), "chl_a", metrics={"sample_is_synthetic": False})
    assert "sintéticos" not in fig.layout.title.text
    assert "mg/m³" in fig.layout.title.text


def test_timeseries_empty_variable_explains_instead_of_filling() -> None:
    fig = timeseries_figure(_series(empty=True), "sst_anomaly", metrics=SYNTHETIC)
    assert len(fig.data) == 0
    text = fig.layout.annotations[0].text
    assert "Sin datos de Anomalía térmica" in text
    assert "climatología" in text


def test_timeseries_errors() -> None:
    with pytest.raises(ValueError, match="desconocida"):
        timeseries_figure(_series(), "no_existe")
    with pytest.raises(ValueError, match="columnas"):
        timeseries_figure(_series().drop(columns="p90"), "sst_c")


# --- importance_figure -------------------------------------------------------


def test_importance_figure_has_two_bar_panels_and_notes() -> None:
    fig = importance_figure(METRICS)
    assert len(fig.data) == 2
    assert all(isinstance(t, go.Bar) for t in fig.data)
    assert fig.data[0].orientation == "h"
    # las barras se ordenan de menor a mayor: la más importante queda arriba
    assert list(fig.data[0].x) == sorted(fig.data[0].x)
    assert fig.data[0].y[-1] == "Clorofila-a (log10)"
    assert list(fig.data[1].error_x.array) == [0.0002, 0.0002, 0.0002]
    assert "(datos sintéticos)" in fig.layout.title.text
    notes = " ".join(a.text for a in fig.layout.annotations)
    assert "explica, no valida" in notes


def test_importance_figure_requires_metrics_keys() -> None:
    with pytest.raises(ValueError, match=r"shap_global_importance.*models\.run"):
        importance_figure({"sample_is_synthetic": True})
    broken = {**METRICS, "isolation_forest_feature_importance": [{"feature": "sst_c"}]}
    with pytest.raises(ValueError, match="columnas"):
        importance_figure(broken)


# --- score_hist_figure -------------------------------------------------------


def test_score_hist_counts_unscored_cells_apart() -> None:
    df = pd.DataFrame(
        {
            "productivity_score": [0.1, 0.5, 0.9, np.nan, np.nan],
            "qa_valid": [True, True, True, True, False],
        }
    )
    fig = score_hist_figure(df, metrics=SYNTHETIC)
    assert isinstance(fig.data[0], go.Histogram)
    assert len(fig.data[0].x) == 3  # solo las celdas con puntaje
    assert tuple(fig.layout.xaxis.range) == (0, 1)
    # qa_valid=False no cuenta como observada: queda 1 celda sin evaluar, no 2
    assert "sin evaluar (no incluidas): 1" in fig.layout.annotations[0].text
    assert "(datos sintéticos)" in fig.layout.title.text


def test_score_hist_without_scores_is_an_explained_empty_figure() -> None:
    df = pd.DataFrame({"productivity_score": [np.nan, np.nan]})
    fig = score_hist_figure(df)
    assert len(fig.data) == 0
    assert "Ninguna celda tiene puntaje" in fig.layout.annotations[0].text
    with pytest.raises(ValueError, match="productivity_score"):
        score_hist_figure(pd.DataFrame({"x": [1]}))


# --- breakdown_figure --------------------------------------------------------


def test_breakdown_waterfall_sums_to_total() -> None:
    contributions = {"log_chl_a": 0.40, "thermal_gradient": 0.15}
    fig = breakdown_figure(contributions, cell_id=123, metrics=SYNTHETIC)
    wf = fig.data[0]
    assert isinstance(wf, go.Waterfall)
    assert list(wf.measure) == ["relative", "relative", "total"]
    assert wf.y[-1] == pytest.approx(0.55)
    assert list(wf.x)[-1] == "Puntaje total"
    assert "Contribución exacta" in fig.layout.title.text
    assert "celda 123" in fig.layout.title.text


def test_breakdown_rejects_unscored_cell() -> None:
    with pytest.raises(ValueError, match="sin evaluar"):
        breakdown_figure({"log_chl_a": 0.4, "thermal_gradient": float("nan")})
    with pytest.raises(ValueError, match="contribuciones"):
        breakdown_figure({})


def test_variable_info_has_units() -> None:
    assert VARIABLE_INFO["chl_a"][1] == "mg/m³"
    assert VARIABLE_INFO["thermal_gradient"][1] == "°C/km"
    assert VARIABLE_INFO["sst_c"][1] == "°C"
