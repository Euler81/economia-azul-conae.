"""Dashboard de Streamlit (Fase 4B).

Solo interfaz: la lógica vive en ``src/visualization/``. Ejecutar con::

    streamlit run app/main.py

Lee ``marine_grid`` y ``predictions`` (generados por ``python -m src.pipeline`` y
``python -m src.models.run``) en modo solo lectura.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run app/main.py` solo agrega app/ al path: se agrega la raíz del repo
# (una sola vez) para poder importar el paquete src.
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.config import MARINE_GRID_DIR
from src.export import PREDICTIONS_DIR
from src.visualization import dashboard as dash
from src.visualization.charts import (
    VARIABLE_INFO,
    breakdown_figure,
    importance_figure,
    score_hist_figure,
    timeseries_figure,
)
from src.visualization.data import (
    filter_region,
    list_dates,
    load_day,
    load_metrics,
    load_series,
    summarize,
)
from src.visualization.maps import LAYERS, build_map, map_to_html
from src.visualization.report import build_report

DEFAULT_EEZ = Path("data/sample/zee_simplified.geojson")
SERIES_VARIABLES = (
    "sst_c",
    "chl_a",
    "thermal_gradient",
    "productivity_score",
    "sst_anomaly",
)
REGION_ALL = "Toda el área con datos"
REGION_BOX = "Caja geográfica"
TAB_NAMES = [
    "Mapa",
    "Series temporales",
    "Alertas y explicación",
    "Modelo",
    "Reporte",
    "Acerca de",
]


@st.cache_data(show_spinner=False)
def _cached_metrics(path: str | None) -> dict:
    return load_metrics(path)


@st.cache_data(show_spinner=False)
def _cached_day(day: str, grid_dir: str, pred_dir: str) -> pd.DataFrame:
    return load_day(day, grid_dir=grid_dir, pred_dir=pred_dir)


@st.cache_data(show_spinner=False)
def _cached_series(
    variable: str,
    bbox: tuple[float, float, float, float] | None,
    only_in_eez: bool,
    grid_dir: str,
    pred_dir: str,
) -> pd.DataFrame:
    return load_series(
        variable, region=bbox, only_in_eez=only_in_eez, grid_dir=grid_dir, pred_dir=pred_dir
    )


@st.cache_data(show_spinner=False)
def _cached_eez(path: str):
    import geopandas as gpd

    return gpd.read_file(path)


def render(
    grid_dir: str | Path = MARINE_GRID_DIR,
    pred_dir: str | Path = PREDICTIONS_DIR,
    metrics_path: str | Path | None = None,
    eez_path: str | Path | None = DEFAULT_EEZ,
) -> None:
    """Dibuja el dashboard completo."""
    st.set_page_config(page_title="Economía azul: inteligencia satelital", layout="wide")
    st.title("Inteligencia satelital para la economía azul argentina")

    grid_dir, pred_dir = str(grid_dir), str(pred_dir)
    try:
        metrics = _cached_metrics(None if metrics_path is None else str(metrics_path))
        dates = list_dates(grid_dir)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    if not dates:
        st.error("No hay fechas disponibles. Ejecutá: python -m src.pipeline --source sample")
        st.stop()

    synthetic = metrics.get("sample_is_synthetic") is True
    if synthetic:
        st.warning(
            "DATOS SINTÉTICOS: muestra de desarrollo sin valor científico. El puntaje mide "
            "interés oceanográfico, no captura esperada."
        )

    # --- barra lateral ---------------------------------------------------------
    sb = st.sidebar
    sb.header("Controles")
    day = sb.selectbox(
        "Fecha",
        dates,
        index=len(dates) - 1,
        format_func=lambda d: d.isoformat(),
        key="day",
    )
    try:
        df = _cached_day(day.isoformat(), grid_dir, pred_dir)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    status = dash.layer_status(df)
    layers = list(LAYERS)
    layer = sb.selectbox(
        "Capa del mapa",
        layers,
        index=layers.index("productivity_score"),
        format_func=lambda k: LAYERS[k].label + ("" if status[k][0] else " (sin datos)"),
        key="layer",
    )
    region_mode = sb.radio("Región", [REGION_ALL, REGION_BOX], key="region_mode")
    bbox = None
    if region_mode == REGION_BOX:
        lon_min, lon_max, lat_min, lat_max = dash.data_extent(df)
        left, right = sb.columns(2)
        min_lon = left.number_input("Lon mínima", value=lon_min, step=0.05, key="min_lon")
        max_lon = right.number_input("Lon máxima", value=lon_max, step=0.05, key="max_lon")
        min_lat = left.number_input("Lat mínima", value=lat_min, step=0.05, key="min_lat")
        max_lat = right.number_input("Lat máxima", value=lat_max, step=0.05, key="max_lat")
        if min_lon >= max_lon or min_lat >= max_lat:
            sb.error("Caja inválida: cada mínimo debe ser menor que su máximo.")
            st.stop()
        bbox = (min_lon, max_lon, min_lat, max_lat)

    has_eez = bool(df["in_eez"].eq(True).fillna(False).any())
    if has_eez:
        eez_help = (
            "La ZEE de la muestra es sintética (sin valor legal)."
            if synthetic
            else "Polígono de la ZEE pendiente de confirmar [A CONFIRMAR]."
        )
    else:
        eez_help = "No hay ZEE cargada: sin polígono, la pertenencia queda 'desconocida'."
    only_eez = sb.checkbox(
        "Solo celdas dentro de la ZEE",
        value=False,
        disabled=not has_eez,
        help=eez_help,
        key="only_eez",
    )
    show_anomalies = sb.checkbox("Mostrar anomalías en el mapa", value=True, key="show_anoms")
    max_anomalies = sb.slider(
        "Máximo de anomalías dibujadas", 50, 500, 300, step=50, key="max_anoms"
    )
    if sb.button("Recargar datos", key="reload"):
        st.cache_data.clear()
        st.rerun()

    view = filter_region(df, bbox, only_eez)
    if view.empty:
        st.warning("No hay celdas con observación en la región seleccionada.")
        st.stop()

    # --- métricas --------------------------------------------------------------
    summary = summarize(view, metrics)
    columns = st.columns(4)
    columns[0].metric("Celdas con observación", dash.fmt_int(summary["n_cells"]))
    columns[1].metric("Con puntaje", dash.fmt_int(summary["n_scored"]))
    columns[2].metric(
        "Sin evaluar",
        dash.fmt_int(summary["n_unscored"]),
        help="Celdas observadas a las que les falta algún componente del puntaje. "
        "No se cuentan como cero.",
    )
    pct = summary["anomaly_pct"]
    columns[3].metric(
        "Anomalías",
        dash.fmt_int(summary["n_anomalies"]),
        delta=None if pct is None else f"{pct:.2f} % de las evaluadas",
        delta_color="off",
    )

    tab_map, tab_series, tab_alerts, tab_model, tab_report, tab_about = st.tabs(TAB_NAMES)

    with tab_map:
        has_data, reason = status[layer]
        if not has_data:
            st.info(reason)
        else:
            eez = None
            if eez_path is not None and Path(eez_path).is_file():
                eez = _cached_eez(str(eez_path))
            try:
                fmap = build_map(
                    view,
                    layer,
                    eez=eez,
                    show_anomalies=show_anomalies,
                    max_anomalies=max_anomalies,
                    metrics=metrics,
                )
            except ValueError as exc:
                st.info(str(exc))
            else:
                st.iframe(map_to_html(fmap), height=680, alt="Mapa interactivo")
                st.caption(
                    "Hacé clic en una celda para ver sus valores. Gris: celdas observadas "
                    "sin dato o sin evaluar."
                )

    with tab_series:
        variable = st.selectbox(
            "Variable",
            SERIES_VARIABLES,
            format_func=lambda v: f"{VARIABLE_INFO[v][0]} ({VARIABLE_INFO[v][1]})",
            key="series_var",
        )
        series = _cached_series(variable, bbox, only_eez, grid_dir, pred_dir)
        st.plotly_chart(timeseries_figure(series, variable, metrics), width="stretch")
        if len(dates) < 5:
            st.caption(f"La serie tiene solo {len(dates)} fechas: no permite estimar tendencias.")

    with tab_alerts:
        st.subheader("Anomalías más fuertes")
        table = dash.alerts_table(view, 20)
        if table.empty:
            st.info("No hay anomalías detectadas en esta fecha y región.")
        else:
            st.dataframe(table, hide_index=True, width="stretch")
        st.subheader("Explicación del puntaje de una celda")
        cell_id = int(
            st.number_input(
                "ID de celda",
                min_value=0,
                value=dash.default_cell_id(view),
                step=1,
                key="cell_id",
                help="Por defecto, la anomalía más fuerte de la selección.",
            )
        )
        explanation = dash.cell_explanation(view, metrics, cell_id)
        if explanation.status == "ok":
            st.plotly_chart(
                breakdown_figure(explanation.contributions, cell_id, metrics), width="stretch"
            )
            if explanation.exact:
                st.caption(
                    "La suma de las contribuciones reproduce el puntaje de la celda "
                    "(diferencia menor a 1e-5)."
                )
            else:
                st.warning(
                    "La suma de las contribuciones no coincide con el puntaje guardado: "
                    "revisá que metrics.json corresponda a estos datos."
                )
        else:
            st.info(explanation.message)

    with tab_model:
        try:
            st.plotly_chart(importance_figure(metrics), width="stretch")
        except ValueError as exc:
            st.info(str(exc))
        st.plotly_chart(score_hist_figure(view, metrics), width="stretch")

    with tab_report:
        region = dash.region_text(bbox, only_eez)
        csv_bytes, html = build_report(view, metrics, day=day, region=region)
        left, right = st.columns(2)
        left.download_button(
            "Descargar CSV",
            csv_bytes,
            file_name=f"reporte_{day.isoformat()}.csv",
            mime="text/csv",
            key="dl_csv",
        )
        right.download_button(
            "Descargar reporte HTML",
            html,
            file_name=f"reporte_{day.isoformat()}.html",
            mime="text/html",
            key="dl_html",
        )
        st.iframe(html, height=520, alt="Vista previa del reporte")

    with tab_about:
        for name, text in dash.sources(metrics, dates).items():
            st.markdown(f"**{name}:** {text}")
        coverage = dash.coverage_stats(day, grid_dir)
        st.markdown(
            f"**Cobertura:** {dash.fmt_int(coverage['valid_cells'])} de "
            f"{dash.fmt_int(coverage['total_cells'])} celdas del área tienen observación "
            f"válida ({coverage['valid_pct']:.1f} %)."
        )
        st.subheader("Limitaciones")
        for item in dash.limitations(view, metrics):
            st.markdown(f"- {item}")


if __name__ == "__main__":
    render()
