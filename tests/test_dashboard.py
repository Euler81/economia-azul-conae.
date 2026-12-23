"""Tests de src/visualization/dashboard.py (Fase 4B)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from src.visualization import dashboard as dash
from src.visualization.data import load_day

BORDER_ID = 100
STRONGEST_ID = 109


@pytest.fixture
def day_df(dashboard_store) -> pd.DataFrame:
    return load_day(
        dashboard_store["dates"][1],
        grid_dir=dashboard_store["grid_dir"],
        pred_dir=dashboard_store["pred_dir"],
    )


def test_fmt_int_uses_dots_as_thousands_separator() -> None:
    assert dash.fmt_int(16800) == "16.800"
    assert dash.fmt_int(7) == "7"
    assert dash.fmt_int(1234567) == "1.234.567"


def test_layer_status_explains_empty_layers(day_df: pd.DataFrame) -> None:
    status = dash.layer_status(day_df)
    assert status["productivity_score"] == (True, "")
    assert status["sst_c"][0] is True
    ok, reason = status["sst_anomaly"]
    assert ok is False
    assert "climatología" in reason


def test_layer_status_log_layer_needs_positive_values(day_df: pd.DataFrame) -> None:
    status = dash.layer_status(day_df.assign(chl_a=np.float32(0.0)))
    assert status["chl_a"][0] is False
    assert "Clorofila-a" in status["chl_a"][1]


def test_layer_status_missing_column(day_df: pd.DataFrame) -> None:
    ok, reason = dash.layer_status(day_df.drop(columns="sst_c"))["sst_c"]
    assert ok is False
    assert "no está cargada" in reason


def test_coverage_stats_counts_valid_cells(dashboard_store) -> None:
    stats = dash.coverage_stats(dashboard_store["dates"][0], dashboard_store["grid_dir"])
    assert stats["total_cells"] == 12
    assert stats["valid_cells"] == 10  # las celdas 110 y 111 no tienen QA válido
    assert stats["valid_pct"] == pytest.approx(100.0 * 10 / 12)


def test_period_text() -> None:
    d1, d2 = datetime.date(2024, 1, 15), datetime.date(2024, 3, 15)
    assert dash.period_text([d2, d1]) == "2024-01-15 a 2024-03-15 (2 fechas)"
    assert dash.period_text([d1]) == "2024-01-15 a 2024-01-15 (1 fecha)"
    assert dash.period_text([]) == "sin fechas"


def test_sources_synthetic_and_not(dashboard_store) -> None:
    metrics, dates = dashboard_store["metrics"], dashboard_store["dates"]
    info = dash.sources(metrics, dates)
    assert "SINTÉTICA" in info["Datos"]
    assert info["Versión del modelo"] == "v-test"
    assert info["Modelos generados"] == "2026-12-18 12:00:00 UTC"
    assert "Clorofila-a (log10) (0.625)" in info["Componentes del puntaje"]
    assert info["Período"].endswith("(2 fechas)")

    real = dash.sources({**metrics, "sample_is_synthetic": False}, dates)
    assert "A CONFIRMAR" in real["Datos"]
    assert "SINTÉTICA" not in real["Datos"]


def test_alerts_table_sorted_spanish_headers_and_cap(day_df: pd.DataFrame) -> None:
    table = dash.alerts_table(day_df, 20)
    assert list(table["Celda"]) == [STRONGEST_ID, 108]  # de la más fuerte a la más débil
    for header in ("Puntaje de anomalía", "TSM (°C)", "Clorofila-a (mg/m³)", "Gradiente (°C/km)"):
        assert header in table.columns
    assert len(dash.alerts_table(day_df, 1)) == 1
    quiet = day_df.assign(anomaly_flag=pd.array([0] * len(day_df), dtype="Int8"))
    assert dash.alerts_table(quiet).empty


def test_default_cell_id_is_strongest_anomaly(day_df: pd.DataFrame) -> None:
    assert dash.default_cell_id(day_df) == STRONGEST_ID
    no_anomalies = day_df.assign(anomaly_flag=pd.array([0] * len(day_df), dtype="Int8"))
    assert dash.default_cell_id(no_anomalies) == int(day_df["cell_id"].iloc[0])


def test_region_text_and_extent(day_df: pd.DataFrame) -> None:
    assert dash.region_text(None, False) == "Toda el área con datos"
    assert dash.region_text((-60.0, -59.0, -45.0, -44.0), True) == (
        "lon -60 a -59, lat -45 a -44 (solo dentro de la ZEE)"
    )
    assert dash.data_extent(day_df) == (-60.0, -59.85, -45.0, -44.9)


def test_limitations_mention_not_catch_and_missing_climatology(
    day_df: pd.DataFrame, dashboard_store
) -> None:
    text = " ".join(dash.limitations(day_df, dashboard_store["metrics"]))
    assert "no es captura esperada" in text
    assert "sintéticos" in text
    assert "[A DEFINIR]" in text


# --- explicación de una celda ------------------------------------------------


def test_cell_explanation_ok_is_exact(day_df: pd.DataFrame, dashboard_store) -> None:
    result = dash.cell_explanation(day_df, dashboard_store["metrics"], 105)
    assert result.status == "ok"
    assert result.exact is True
    assert set(result.contributions) == {"log_chl_a", "thermal_gradient"}
    assert sum(result.contributions.values()) == pytest.approx(result.score, abs=1e-5)


def test_cell_explanation_unscored_cell_is_not_zero(day_df: pd.DataFrame, dashboard_store) -> None:
    result = dash.cell_explanation(day_df, dashboard_store["metrics"], BORDER_ID)
    assert result.status == "unscored"
    assert result.contributions is None
    assert "sin evaluar" in result.message
    assert "No se cuenta como cero" in result.message


def test_cell_explanation_not_found_and_unavailable(day_df: pd.DataFrame, dashboard_store) -> None:
    missing = dash.cell_explanation(day_df, dashboard_store["metrics"], 99999)
    assert missing.status == "not_found"
    assert "99999" in missing.message
    no_params = dash.cell_explanation(day_df, {"sample_is_synthetic": True}, 105)
    assert no_params.status == "unavailable"
    assert "models.run" in no_params.message
