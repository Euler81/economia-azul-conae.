"""Reporte resumido de una fecha y región (Fase 4A).

``build_report`` devuelve ``(csv_bytes, html_str)``:

- CSV: una fila por celda con ``cell_id``, ``lat``, ``lon``, las variables, el
  puntaje y el indicador de anomalía. Las celdas sin puntaje quedan en blanco
  (nunca 0) y ``score_status`` dice "sin evaluar".
- HTML autocontenido: estilos en línea, sin scripts, imágenes ni enlaces
  externos, para poder abrirlo o enviarlo sin conexión.

Rótulos obligatorios (AGENTS.md §6): el puntaje mide interés oceanográfico y
no captura esperada; con datos sintéticos el reporte lo declara en un cartel.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from html import escape
from typing import Any

import numpy as np
import pandas as pd

from src.visualization.data import _bbox_values, parse_date, summarize
from src.visualization.explain_view import COMPONENT_LABELS

CSV_COLUMNS: tuple[str, ...] = (
    "cell_id",
    "date",
    "lat",
    "lon",
    "sst_c",
    "sst_anomaly",
    "chl_a",
    "thermal_gradient",
    "productivity_score",
    "anomaly_score",
    "anomaly_flag",
)
_ALWAYS_IN_CSV = frozenset({"cell_id", "date", "lat", "lon", "productivity_score", "anomaly_flag"})
TOP_N = 10

# (columna, encabezado, decimales)
_ANOMALY_TABLE: tuple[tuple[str, str, int], ...] = (
    ("cell_id", "Celda", 0),
    ("lat", "Lat (°)", 3),
    ("lon", "Lon (°)", 3),
    ("anomaly_score", "Puntaje de anomalía", 3),
    ("productivity_score", "Puntaje de interés (0 a 1)", 3),
    ("sst_c", "TSM (°C)", 2),
    ("chl_a", "Clorofila-a (mg/m³)", 3),
    ("thermal_gradient", "Gradiente (°C/km)", 4),
)

_CSS = (
    "body{font-family:Arial,Helvetica,sans-serif;max-width:900px;margin:24px auto;"
    "padding:0 16px;color:#222;line-height:1.45}"
    "h1{font-size:22px;margin-bottom:4px}h2{font-size:16px;margin-top:24px;"
    "border-bottom:1px solid #ccc;padding-bottom:3px}"
    "table{border-collapse:collapse;width:100%;font-size:13px}"
    "th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}"
    "th{background:#f0f0f0}td.l,th.l{text-align:left}"
    ".warn{background:#b00020;color:#fff;font-weight:bold;padding:8px 12px;border-radius:4px}"
    ".meta td{text-align:left}.muted{color:#666;font-size:12px}li{margin-bottom:3px}"
)


def build_csv(df: pd.DataFrame) -> bytes:
    """CSV (UTF-8) de las celdas.

    Omite las columnas sin ningún dato (``sst_anomaly`` sin climatología).
    """
    cols = [
        c for c in CSV_COLUMNS if c in df.columns and (c in _ALWAYS_IN_CSV or df[c].notna().any())
    ]
    out = df[cols].copy()
    if "productivity_score" in out.columns:
        scored = out["productivity_score"].notna()
        out["score_status"] = np.where(scored, "evaluada", "sin evaluar")
    return out.to_csv(index=False, float_format="%.6g", lineterminator="\n").encode("utf-8")


def _describe_region(region: Any) -> str:
    if region is None:
        return "Toda el área con datos"
    if isinstance(region, str):
        return region
    min_lon, max_lon, min_lat, max_lat = _bbox_values(region)
    return f"lon {min_lon:g} a {max_lon:g}, lat {min_lat:g} a {max_lat:g}"


def _num(value: Any, digits: int) -> str:
    if value is None or pd.isna(value):
        return "sin dato"
    return str(int(value)) if digits == 0 else f"{float(value):.{digits}f}"


def _top_anomalies(df: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    if "anomaly_flag" not in df.columns:
        return df.iloc[0:0]
    flagged = df[df["anomaly_flag"].eq(1).fillna(False).astype(bool)]
    if "anomaly_score" in flagged.columns:
        flagged = flagged.sort_values("anomaly_score", ascending=False)
    return flagged.head(n)


def _anomaly_table(df: pd.DataFrame) -> str:
    top = _top_anomalies(df)
    if top.empty:
        return "<p>No hay anomalías detectadas en esta fecha y región.</p>"
    cols = [(c, h, d) for c, h, d in _ANOMALY_TABLE if c in top.columns]
    head = "".join(f"<th>{escape(h)}</th>" for _, h, _ in cols)
    rows = []
    for rec in top.to_dict("records"):
        cells = "".join(f"<td>{_num(rec[c], d)}</td>" for c, _, d in cols)
        rows.append(f'<tr class="anomaly-row">{cells}</tr>')
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def _limitations(df: pd.DataFrame, metrics: Mapping[str, Any] | None, synthetic: bool) -> list[str]:
    items = [
        (
            "El puntaje mide interés oceanográfico (clorofila-a y frentes térmicos); "
            "no es captura esperada ni esfuerzo pesquero. El MVP no tiene datos de captura."
        ),
        "Las celdas sin evaluar (por ejemplo, sin gradiente térmico) no se cuentan como cero.",
    ]
    if synthetic:
        items.insert(
            0,
            "Los datos de esta muestra son sintéticos: sirven para validar la lógica del "
            "sistema y no tienen valor científico.",
        )
    if "sst_anomaly" not in df.columns or not df["sst_anomaly"].notna().any():
        items.append(
            "No hay climatología: la anomalía térmica no se calcula, no se imputa y no "
            "entra en el puntaje (período base [A DEFINIR])."
        )
    items.append("Las Áreas Marinas Protegidas (AMP) no están incorporadas: fuente [A CONFIRMAR].")
    if synthetic:
        items.append("La ZEE de la muestra es sintética (sin valor legal).")
    else:
        items.append("El polígono oficial de la ZEE debe confirmarse con la fuente [A CONFIRMAR].")
    pct = (metrics or {}).get("anomaly_percentile")
    if pct is not None:
        items.append(
            f"Una anomalía es una celda por encima del percentil {pct:g} del puntaje de "
            "anomalía del Isolation Forest. El umbral es global (no por fecha), por eso el "
            "porcentaje de un día puede diferir del global."
        )
    return items


def _formula(metrics: Mapping[str, Any] | None) -> str:
    weights = (metrics or {}).get("effective_weights")
    if not weights:
        return ""
    terms = " + ".join(
        f"{float(w):.3f} x {escape(COMPONENT_LABELS.get(c, c))}" for c, w in weights.items()
    )
    return (
        f"<p>Puntaje = {terms}. Cada componente se normaliza entre los percentiles 5 y 95 "
        "(con recorte a 0 y 1).</p>"
    )


def build_html(
    df: pd.DataFrame,
    metrics: Mapping[str, Any] | None,
    day: str | date | None = None,
    region: Any = None,
    generated_at: datetime | None = None,
) -> str:
    """Reporte HTML autocontenido (sin recursos externos)."""
    synthetic = bool(metrics and metrics.get("sample_is_synthetic") is True)
    if day is None and "date" in df.columns and df["date"].nunique() == 1:
        day = df["date"].iloc[0]
    day_text = parse_date(day).isoformat() if day is not None else "sin fecha"
    stamp = (generated_at or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    summary = summarize(df, dict(metrics) if metrics else None)
    pct = summary["anomaly_pct"]
    pct_text = "sin dato" if pct is None else f"{pct:.2f} %"
    mean = _num(summary["score_mean"], 3)
    median = _num(summary["score_median"], 3)
    version = escape(str(summary["model_version"] or "sin dato"))

    banner = (
        '<p class="warn">DATOS SINTÉTICOS: muestra de desarrollo, sin valor científico.</p>'
        if synthetic
        else ""
    )
    limits = "".join(f"<li>{escape(item)}</li>" for item in _limitations(df, metrics, synthetic))
    return (
        '<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">'
        "<title>Reporte de interés oceanográfico</title>"
        f"<style>{_CSS}</style></head><body>"
        "<h1>Reporte de interés oceanográfico: Mar Argentino</h1>"
        f"{banner}"
        '<table class="meta">'
        f"<tr><th class=\"l\">Fecha</th><td>{escape(day_text)}</td></tr>"
        f"<tr><th class=\"l\">Región</th><td>{escape(_describe_region(region))}</td></tr>"
        f"<tr><th class=\"l\">Versión del modelo</th><td>{version}</td></tr>"
        f"<tr><th class=\"l\">Generado</th><td>{escape(stamp)}</td></tr></table>"
        "<h2>Resumen</h2><table>"
        f"<tr><th class=\"l\">Celdas con observación</th><td>{summary['n_cells']}</td></tr>"
        f"<tr><th class=\"l\">Celdas con puntaje</th><td>{summary['n_scored']}</td></tr>"
        f"<tr><th class=\"l\">Celdas sin evaluar</th><td>{summary['n_unscored']}</td></tr>"
        f"<tr><th class=\"l\">Anomalías detectadas</th><td>{summary['n_anomalies']} "
        f"({pct_text} de las celdas con puntaje de anomalía)</td></tr>"
        f"<tr><th class=\"l\">Puntaje medio (0 a 1)</th><td>{mean}</td></tr>"
        f"<tr><th class=\"l\">Puntaje mediano (0 a 1)</th><td>{median}</td></tr></table>"
        f"{_formula(metrics)}"
        f"<h2>Las {TOP_N} anomalías más fuertes</h2>{_anomaly_table(df)}"
        f"<h2>Limitaciones</h2><ul>{limits}</ul>"
        '<p class="muted">Reporte generado automáticamente. Las unidades son: TSM en °C, '
        "clorofila-a en mg/m³, gradiente térmico en °C/km.</p>"
        "</body></html>"
    )


def build_report(
    df: pd.DataFrame,
    metrics: Mapping[str, Any] | None,
    day: str | date | None = None,
    region: Any = None,
    generated_at: datetime | None = None,
) -> tuple[bytes, str]:
    """``(csv_bytes, html_str)`` de las celdas de ``df`` (una fecha, una región)."""
    return build_csv(df), build_html(df, metrics, day, region, generated_at)
