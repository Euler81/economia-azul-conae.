"""Tests de src/visualization/report.py (Fase 4A)."""

from __future__ import annotations

import datetime
import io
import re

import numpy as np
import pandas as pd
import pytest

from src.visualization.report import TOP_N, build_csv, build_html, build_report

DAY = datetime.date(2024, 2, 15)
STAMP = datetime.datetime(2026, 12, 18, 12, 0, tzinfo=datetime.UTC)
METRICS = {
    "sample_is_synthetic": True,
    "model_version": "v-test",
    "anomaly_percentile": 99.0,
    "effective_weights": {"log_chl_a": 0.625, "thermal_gradient": 0.375},
}


def _df(n: int = 12, flagged: tuple[int, ...] = (2, 7, 10)) -> pd.DataFrame:
    flags = np.zeros(n, dtype="int8")
    flags[list(flagged)] = 1
    df = pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": DAY,
            "lat": np.linspace(-45.0, -44.0, n),
            "lon": np.linspace(-60.0, -59.0, n),
            "sst_c": np.linspace(12.0, 16.0, n).astype("float32"),
            "sst_anomaly": np.full(n, np.nan, dtype="float32"),
            "chl_a": np.linspace(0.1, 2.0, n).astype("float32"),
            "thermal_gradient": np.linspace(0.002, 0.03, n).astype("float32"),
            "productivity_score": np.linspace(0.05, 0.95, n).astype("float32"),
            "anomaly_score": np.linspace(0.0, 0.2, n).astype("float32"),
            "anomaly_flag": pd.array(flags, dtype="Int8"),
        }
    )
    df.loc[0, "productivity_score"] = np.nan
    df.loc[0, "anomaly_score"] = np.nan
    df["anomaly_flag"] = df["anomaly_flag"].astype("Int8")
    df.loc[0, "anomaly_flag"] = pd.NA
    return df


# --- CSV ---------------------------------------------------------------------


def test_csv_columns_rows_and_blank_for_unscored() -> None:
    df = _df()
    csv = pd.read_csv(io.BytesIO(build_csv(df)))
    assert len(csv) == len(df)
    for col in ("cell_id", "lat", "lon", "sst_c", "productivity_score", "anomaly_flag"):
        assert col in csv.columns
    assert "sst_anomaly" not in csv.columns  # sin climatología: columna vacía omitida
    first = csv.iloc[0]
    assert np.isnan(first["productivity_score"])  # en blanco, no 0
    assert first["score_status"] == "sin evaluar"
    assert (csv.loc[1:, "score_status"] == "evaluada").all()


def test_csv_keeps_sst_anomaly_when_it_has_data() -> None:
    df = _df()
    df["sst_anomaly"] = np.linspace(-1, 1, len(df)).astype("float32")
    assert "sst_anomaly" in pd.read_csv(io.BytesIO(build_csv(df))).columns


def test_csv_is_utf8_bytes_with_unix_newlines() -> None:
    data = build_csv(_df())
    assert isinstance(data, bytes)
    assert b"\r\n" not in data
    assert data.decode("utf-8").startswith("cell_id,date,lat,lon")


# --- HTML --------------------------------------------------------------------


def _html(**kwargs) -> str:
    return build_html(_df(), METRICS, day=DAY, generated_at=STAMP, **kwargs)


def test_html_is_self_contained() -> None:
    html = _html()
    lowered = html.lower()
    assert "http" not in lowered
    assert "<script" not in lowered
    assert "<img" not in lowered
    assert "<link" not in lowered
    assert "<style>" in lowered
    assert html.startswith("<!DOCTYPE html>")


def test_html_has_labels_summary_and_limitations() -> None:
    html = _html(region=(-60.0, -59.0, -45.0, -44.0))
    assert "DATOS SINTÉTICOS" in html
    assert "2024-02-15" in html
    assert "2026-12-18 12:00 UTC" in html
    assert "v-test" in html
    assert "lon -60 a -59, lat -45 a -44" in html
    assert "no es captura esperada" in html
    assert "Celdas sin evaluar</th><td>1<" in html  # la celda 100 no tiene puntaje
    assert "Anomalías detectadas</th><td>3 " in html
    assert "[A DEFINIR]" in html  # sin climatología
    assert "AMP" in html
    assert "ZEE de la muestra es sintética" in html
    assert "percentil 99" in html
    assert "0.625 x Clorofila-a (log10)" in html


def test_html_without_synthetic_flag_has_no_banner() -> None:
    metrics = {**METRICS, "sample_is_synthetic": False}
    html = build_html(_df(), metrics, day=DAY, generated_at=STAMP)
    assert "DATOS SINTÉTICOS" not in html
    assert "sintéticos" not in html
    assert "polígono oficial de la ZEE" in html


def test_html_top_anomalies_sorted_and_capped() -> None:
    n = 40
    df = _df(n=n, flagged=tuple(range(1, 16)))  # 15 anomalías
    html = build_html(df, METRICS, day=DAY, generated_at=STAMP)
    rows = re.findall(r'<tr class="anomaly-row"><td>(\d+)</td>', html)
    assert len(rows) == TOP_N
    # el puntaje de anomalía crece con el índice: la celda más alta va primera
    assert rows[0] == str(100 + 15)
    assert [int(r) for r in rows] == sorted((int(r) for r in rows), reverse=True)


def test_html_without_anomalies_says_so() -> None:
    df = _df(flagged=())
    html = build_html(df, METRICS, day=DAY, generated_at=STAMP)
    assert "No hay anomalías detectadas" in html
    assert 'class="anomaly-row"' not in html


def test_html_escapes_user_text() -> None:
    html = build_html(_df(), METRICS, day=DAY, region="<b>Zona</b> & más", generated_at=STAMP)
    assert "&lt;b&gt;Zona&lt;/b&gt; &amp; más" in html
    assert "<b>Zona</b>" not in html


def test_html_without_metrics_still_builds() -> None:
    html = build_html(_df(), None, day=DAY, generated_at=STAMP)
    assert "DATOS SINTÉTICOS" not in html
    assert "sin dato" in html  # versión del modelo desconocida


def test_html_takes_day_from_dataframe_when_not_given() -> None:
    html = build_html(_df(), METRICS, generated_at=STAMP)
    assert "2024-02-15" in html


# --- build_report ------------------------------------------------------------


def test_build_report_returns_csv_and_html() -> None:
    csv_bytes, html = build_report(_df(), METRICS, day="2024-02-15", generated_at=STAMP)
    assert isinstance(csv_bytes, bytes)
    assert isinstance(html, str)
    assert len(pd.read_csv(io.BytesIO(csv_bytes))) == 12
    assert "Reporte de interés oceanográfico" in html


def test_report_rejects_bad_region() -> None:
    with pytest.raises(ValueError, match="bbox"):
        build_html(_df(), METRICS, day=DAY, region=(1.0, 0.0, 0.0, 1.0))
