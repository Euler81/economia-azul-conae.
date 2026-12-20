"""Gráficos del dashboard con Plotly (Fase 4A). Textos en español, con unidades.

Reglas (AGENTS.md §6, PRD RF-04):

- Si ``metrics['sample_is_synthetic']`` es ``True`` el título lo aclara.
- Una serie sin datos (por ejemplo ``sst_anomaly`` sin climatología) no se
  rellena: la figura queda vacía con un cartel que explica el motivo.
- Las celdas sin puntaje se cuentan aparte ("sin evaluar"), nunca como 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.explain_view import COMPONENT_LABELS

# variable -> (nombre, unidad)
VARIABLE_INFO: dict[str, tuple[str, str]] = {
    "sst_c": ("Temperatura superficial del mar", "°C"),
    "sst_anomaly": ("Anomalía térmica", "°C"),
    "chl_a": ("Clorofila-a", "mg/m³"),
    "log_chl_a": ("Clorofila-a (log10)", "log10(mg/m³)"),
    "thermal_gradient": ("Gradiente térmico", "°C/km"),
    "depth_m": ("Profundidad", "m"),
    "productivity_score": ("Puntaje de interés oceanográfico", "0 a 1"),
    "anomaly_score": ("Puntaje de anomalía", "sin unidad"),
}
_EMPTY_NOTES: dict[str, str] = {
    "sst_anomaly": " Falta la climatología (período base [A DEFINIR]) y no se imputa.",
}
_TEMPLATE = "plotly_white"
_HINT = "Volvé a correr: python -m src.models.run --source sample"


def _synthetic(metrics: Mapping[str, Any] | None) -> bool:
    return bool(metrics and metrics.get("sample_is_synthetic") is True)


def _suffix(metrics: Mapping[str, Any] | None) -> str:
    return " (datos sintéticos)" if _synthetic(metrics) else ""


def _empty_figure(message: str, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14},
    )
    fig.update_layout(
        title=title,
        template=_TEMPLATE,
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def _info(variable: str) -> tuple[str, str]:
    try:
        return VARIABLE_INFO[variable]
    except KeyError:
        raise ValueError(
            f"Variable desconocida: {variable!r}. Disponibles: {', '.join(VARIABLE_INFO)}."
        ) from None


def timeseries_figure(
    series: pd.DataFrame, variable: str, metrics: Mapping[str, Any] | None = None
) -> go.Figure:
    """Media con banda p10 a p90 por fecha (salida de ``load_series``)."""
    label, unit = _info(variable)
    missing = [c for c in ("date", "n", "mean", "p10", "p90") if c not in series.columns]
    if missing:
        raise ValueError(f"La serie no tiene las columnas {missing}.")
    title = f"{label}: evolución temporal ({unit}){_suffix(metrics)}"

    if not (series["n"] > 0).any():
        note = f"Sin datos de {label} en el período y la región seleccionados."
        return _empty_figure(note + _EMPTY_NOTES.get(variable, ""), title)

    dates = pd.to_datetime(series["date"].astype(str).str[:10])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates, y=series["p90"], mode="lines", line={"width": 0},
            showlegend=False, hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates, y=series["p10"], mode="lines", line={"width": 0},
            fill="tonexty", fillcolor="rgba(31,119,180,0.2)", name="Rango p10 a p90",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["mean"],
            mode="lines+markers",
            name="Media",
            line={"color": "#1f77b4"},
            customdata=series["n"],
            hovertemplate=f"%{{y:.3g}} {unit}<br>%{{customdata}} celdas<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=_TEMPLATE,
        xaxis_title="Fecha",
        yaxis_title=f"{label} ({unit})",
        hovermode="x unified",
    )
    return fig


def _records(metrics: Mapping[str, Any], key: str, value: str) -> pd.DataFrame:
    rows = metrics.get(key)
    if not rows:
        raise ValueError(f"metrics.json no trae {key}. {_HINT}")
    frame = pd.DataFrame(rows)
    if value not in frame.columns or "feature" not in frame.columns:
        raise ValueError(f"{key} no tiene las columnas feature y {value}. {_HINT}")
    frame["label"] = [VARIABLE_INFO.get(f, (f, ""))[0] for f in frame["feature"]]
    return frame.sort_values(value, ascending=True)


def importance_figure(metrics: Mapping[str, Any]) -> go.Figure:
    """Importancia de variables: SHAP del sustituto y permutación del Isolation Forest."""
    shap_df = _records(metrics, "shap_global_importance", "shap_importance")
    perm_df = _records(metrics, "isolation_forest_feature_importance", "importance")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Aporte al puntaje (SHAP, modelo sustituto)",
            "Peso en la detección de anomalías (permutación)",
        ),
        horizontal_spacing=0.22,
    )
    fig.add_trace(
        go.Bar(
            x=shap_df["shap_importance"], y=shap_df["label"], orientation="h",
            name="SHAP", marker_color="#2a9d8f",
        ),
        row=1,
        col=1,
    )
    error = perm_df["std"] if "std" in perm_df.columns else None
    fig.add_trace(
        go.Bar(
            x=perm_df["importance"], y=perm_df["label"], orientation="h",
            name="Permutación", marker_color="#e76f51",
            error_x={"type": "data", "array": error} if error is not None else None,
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Importancia media absoluta (unidades del puntaje)", row=1, col=1)
    fig.update_xaxes(title_text="Cambio medio del puntaje de anomalía", row=1, col=2)
    fig.add_annotation(
        text=(
            "SHAP explica cuánto aporta cada variable al puntaje según el modelo sustituto "
            "(explica, no valida).<br>La permutación mide cuánto cambia el puntaje de "
            "anomalía al mezclar cada variable."
        ),
        xref="paper", yref="paper", x=0, y=-0.28, showarrow=False, align="left",
        font={"size": 11},
    )
    fig.update_layout(
        title=f"Importancia de variables{_suffix(metrics)}",
        template=_TEMPLATE,
        showlegend=False,
        margin={"b": 130},
    )
    return fig


def score_hist_figure(df: pd.DataFrame, metrics: Mapping[str, Any] | None = None) -> go.Figure:
    """Histograma del puntaje (0 a 1) y cuenta de celdas sin evaluar."""
    if "productivity_score" not in df.columns:
        raise ValueError("Falta la columna productivity_score.")
    scores = pd.to_numeric(df["productivity_score"], errors="coerce").dropna()
    if "qa_valid" in df.columns:
        n_cells = int(df["qa_valid"].fillna(False).astype(bool).sum())
    else:
        n_cells = len(df)
    n_unscored = n_cells - len(scores)
    title = f"Distribución del puntaje de interés oceanográfico{_suffix(metrics)}"

    if scores.empty:
        return _empty_figure("Ninguna celda tiene puntaje para esta fecha o región.", title)

    fig = go.Figure(
        go.Histogram(
            x=scores.astype("float64"),
            xbins={"start": 0.0, "end": 1.0, "size": 0.05},
            marker_color="#2a9d8f",
            name="Celdas con puntaje",
        )
    )
    fig.add_annotation(
        text=f"Celdas sin evaluar (no incluidas): {n_unscored}",
        xref="paper", yref="paper", x=1, y=1.08, showarrow=False, xanchor="right",
    )
    fig.update_layout(
        title=title,
        template=_TEMPLATE,
        xaxis={"title": "Puntaje de interés oceanográfico (0 a 1)", "range": [0, 1]},
        yaxis_title="Celdas",
        bargap=0.05,
    )
    return fig


def breakdown_figure(
    contributions: Mapping[str, float],
    cell_id: int | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> go.Figure:
    """Cascada con la contribución exacta de cada componente al puntaje de una celda."""
    if not contributions:
        raise ValueError("No hay contribuciones para graficar.")
    values = [float(v) for v in contributions.values()]
    if any(np.isnan(v) for v in values):
        raise ValueError("La celda no tiene puntaje (sin evaluar): no hay desglose.")
    names = [COMPONENT_LABELS.get(c, c) for c in contributions]
    total = float(sum(values))
    cell = f" - celda {cell_id}" if cell_id is not None else ""
    fig = go.Figure(
        go.Waterfall(
            x=[*names, "Puntaje total"],
            y=[*values, total],
            measure=["relative"] * len(values) + ["total"],
            text=[f"{v:.3f}" for v in [*values, total]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Contribución exacta al puntaje de interés oceanográfico{cell}{_suffix(metrics)}",
        template=_TEMPLATE,
        yaxis={"title": "Contribución al puntaje (0 a 1)", "range": [0, max(1.0, total * 1.1)]},
        showlegend=False,
    )
    return fig
