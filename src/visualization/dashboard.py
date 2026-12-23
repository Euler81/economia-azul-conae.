"""Lógica del dashboard (Fase 4B), sin dependencias de Streamlit.

``app/main.py`` solo arma la interfaz; todo lo que se puede probar sin
navegador vive acá: qué capas tienen datos, la cobertura, la tabla de
alertas, el texto de fuentes y limitaciones, y la explicación de una celda.

Reglas (AGENTS.md §6): una celda sin puntaje es "sin evaluar", nunca 0; una
capa sin datos se explica, no se rellena.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MARINE_GRID_DIR
from src.visualization.data import load_day
from src.visualization.explain_view import (
    COMPONENT_LABELS,
    breakdown_from_metrics,
    breakdown_is_exact,
    contributions_for_cell,
)
from src.visualization.maps import LAYERS
from src.visualization.report import _limitations, _top_anomalies

_ALERT_COLUMNS: dict[str, str] = {
    "cell_id": "Celda",
    "lat": "Lat (°)",
    "lon": "Lon (°)",
    "anomaly_score": "Puntaje de anomalía",
    "productivity_score": "Puntaje de interés (0 a 1)",
    "sst_c": "TSM (°C)",
    "chl_a": "Clorofila-a (mg/m³)",
    "thermal_gradient": "Gradiente (°C/km)",
}


def fmt_int(value: int) -> str:
    """Entero con punto como separador de miles (16800 -> '16.800')."""
    return f"{int(value):,}".replace(",", ".")


def layer_status(df: pd.DataFrame) -> dict[str, tuple[bool, str]]:
    """Para cada capa del mapa: (tiene datos, motivo si no los tiene)."""
    status: dict[str, tuple[bool, str]] = {}
    for key, spec in LAYERS.items():
        if spec.column not in df.columns:
            status[key] = (False, f"La capa {spec.label} no está cargada.")
            continue
        values = pd.to_numeric(df[spec.column], errors="coerce")
        has_data = bool((values > 0).any()) if spec.log else bool(values.notna().any())
        reason = "" if has_data else spec.empty_reason
        if not has_data and not reason:
            reason = f"No hay datos de {spec.label} para esta fecha o región."
        status[key] = (has_data, reason)
    return status


def coverage_stats(
    day: str | date, grid_dir: str | Path = MARINE_GRID_DIR
) -> dict[str, float | int]:
    """Celdas del área en la fecha y cuántas tienen observación válida (QA)."""
    frame = load_day(day, columns=["qa_valid"], only_valid=False, grid_dir=grid_dir)
    total = len(frame)
    valid = int(frame["qa_valid"].fillna(False).astype(bool).sum())
    return {
        "total_cells": total,
        "valid_cells": valid,
        "valid_pct": 100.0 * valid / total if total else 0.0,
    }


def period_text(dates: Sequence[date]) -> str:
    if not dates:
        return "sin fechas"
    plural = "s" if len(dates) != 1 else ""
    return f"{min(dates).isoformat()} a {max(dates).isoformat()} ({len(dates)} fecha{plural})"


def sources(metrics: Mapping[str, Any], dates: Sequence[date]) -> dict[str, str]:
    """Textos de fuente, período y modelo para el panel 'Acerca de'."""
    synthetic = metrics.get("sample_is_synthetic") is True
    out = {
        "Datos": (
            "Muestra SINTÉTICA generada por src/ingestion/make_sample.py (sin valor científico)."
            if synthetic
            else "Fuente por confirmar [A CONFIRMAR]: ver DATA_SOURCES.md."
        ),
        "Período": period_text(dates),
        "Versión del modelo": str(metrics.get("model_version") or "sin dato"),
    }
    generated = metrics.get("generated_at")
    if generated:
        out["Modelos generados"] = str(generated)[:19].replace("T", " ") + " UTC"
    weights = metrics.get("effective_weights")
    if weights:
        out["Componentes del puntaje"] = ", ".join(
            f"{COMPONENT_LABELS.get(c, c)} ({float(w):.3f})" for c, w in weights.items()
        )
    return out


def limitations(df: pd.DataFrame, metrics: Mapping[str, Any]) -> list[str]:
    """Limitaciones vigentes (las mismas que lleva el reporte)."""
    return _limitations(df, metrics, metrics.get("sample_is_synthetic") is True)


def alerts_table(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Las ``n`` anomalías más fuertes, con encabezados en español y unidades."""
    top = _top_anomalies(df, n)
    present = [c for c in _ALERT_COLUMNS if c in top.columns]
    return top[present].rename(columns=_ALERT_COLUMNS).round(4).reset_index(drop=True)


def region_text(bbox: Sequence[float] | None, only_in_eez: bool) -> str:
    """Descripción de la región seleccionada para el reporte."""
    if bbox is None:
        text = "Toda el área con datos"
    else:
        min_lon, max_lon, min_lat, max_lat = bbox
        text = f"lon {min_lon:g} a {max_lon:g}, lat {min_lat:g} a {max_lat:g}"
    return text + (" (solo dentro de la ZEE)" if only_in_eez else "")


def data_extent(df: pd.DataFrame) -> tuple[float, float, float, float]:
    """(min_lon, max_lon, min_lat, max_lat) de las celdas, para la caja inicial."""
    return (
        round(float(df["lon"].min()), 3),
        round(float(df["lon"].max()), 3),
        round(float(df["lat"].min()), 3),
        round(float(df["lat"].max()), 3),
    )


def default_cell_id(df: pd.DataFrame) -> int:
    """Celda con la anomalía más fuerte; si no hay, la primera."""
    top = _top_anomalies(df, 1)
    if not top.empty:
        return int(top["cell_id"].iloc[0])
    return int(df["cell_id"].iloc[0]) if len(df) else 0


@dataclass(frozen=True)
class CellExplanation:
    """Resultado de explicar una celda: ``status`` es ok, unscored, not_found o unavailable."""

    status: str
    message: str
    contributions: dict[str, float] | None = None
    score: float | None = None
    exact: bool | None = None


def cell_explanation(
    df: pd.DataFrame, metrics: Mapping[str, Any], cell_id: int
) -> CellExplanation:
    """Contribución exacta de cada componente al puntaje de una celda."""
    rows = df[df["cell_id"] == cell_id]
    if rows.empty:
        return CellExplanation(
            "not_found", f"La celda {cell_id} no está en la fecha y región seleccionadas."
        )
    try:
        breakdown = breakdown_from_metrics(rows, metrics)
    except ValueError as exc:
        return CellExplanation("unavailable", str(exc))
    contributions = contributions_for_cell(breakdown, cell_id)
    if contributions is None or any(np.isnan(v) for v in contributions.values()):
        return CellExplanation(
            "unscored",
            "La celda no tiene puntaje (sin evaluar): le falta al menos un componente, por "
            "ejemplo el gradiente térmico en las celdas de borde. No se cuenta como cero.",
        )
    if "productivity_score" in breakdown.columns:
        score = float(breakdown["productivity_score"].iloc[0])
        exact: bool | None = breakdown_is_exact(breakdown)
    else:
        score, exact = float(sum(contributions.values())), None
    return CellExplanation("ok", "", contributions, score, exact)
