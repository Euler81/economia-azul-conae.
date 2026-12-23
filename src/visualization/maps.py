"""Mapas interactivos del dashboard (Fase 4A).

Dibuja UNA fecha de ``marine_grid`` / ``predictions`` como imagen raster sobre
un mapa de folium (no un marcador por celda), con leyenda, ZEE y anomalías.

Reglas (AGENTS.md §6, PRD RF-04):

- Celdas con observación pero sin valor en la capa (por ejemplo sin puntaje)
  se dibujan en gris y se cuentan aparte: "sin dato / sin evaluar", nunca 0.
- Celdas que no están en el DataFrame quedan transparentes.
- Si ``metrics['sample_is_synthetic']`` es ``True`` el mapa lo rotula en la
  leyenda y rotula la ZEE como "sintética (sin valor legal)".
- Una capa sin datos (por ejemplo ``sst_anomaly`` sin climatología) lanza
  ``ValueError`` con la explicación; no se rellena ni se imputa.
- Sin llamadas de red al construir el mapa (los mosaicos se piden al abrirlo).

La imagen se codifica con ``numpy`` + ``zlib`` (PNG RGBA), sin dependencias
nuevas. Las filas se remuestrean a Web Mercator para que la imagen coincida
con la grilla en latitud.
"""

from __future__ import annotations

import base64
import functools
import json
import struct
import zlib
from dataclasses import dataclass
from html import escape
from typing import Any

import folium
import numpy as np
import pandas as pd
from branca.element import MacroElement
from jinja2 import Template

from src.config import GRID_RES_DEG

GRAY_RGBA: tuple[int, int, int, int] = (160, 160, 160, 220)
_MAX_POPUP_CELLS = 60_000

# (proveedor de xyzservices, nombre en el control de capas). El primero es el inicial.
# OpenStreetMap bloquea los pedidos sin Referer (por ejemplo un HTML abierto desde el
# disco) y CartoDB ahora exige clave de API, por eso el mapa base inicial es el de Esri.
BASEMAPS: tuple[tuple[str, str], ...] = (
    ("Esri.WorldGrayCanvas", "Mapa claro (Esri)"),
    ("OpenStreetMap", "Calles (OpenStreetMap)"),
    ("Esri.WorldImagery", "Satélite (Esri)"),
)

_STOPS: dict[str, tuple[str, ...]] = {
    "viridis": (
        "#440154",
        "#482878",
        "#3e4a89",
        "#31688e",
        "#26828e",
        "#1f9e89",
        "#35b779",
        "#6ece58",
        "#b5de2b",
        "#fde725",
    ),
    "plasma": ("#0d0887", "#6a00a8", "#b12a90", "#e16462", "#fca636", "#f0f921"),
    "magma": ("#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"),
    "ylgn": ("#ffffe5", "#d9f0a3", "#78c679", "#238443", "#004529"),
    "rdbu": ("#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"),
}


@dataclass(frozen=True)
class LayerSpec:
    """Cómo se dibuja una capa."""

    column: str
    label: str
    unit: str
    cmap: str
    log: bool = False
    value_range: tuple[float, float] | None = None
    diverging: bool = False
    empty_reason: str = ""
    note: str = ""


LAYERS: dict[str, LayerSpec] = {
    "sst_c": LayerSpec("sst_c", "Temperatura superficial del mar", "°C", "plasma"),
    "chl_a": LayerSpec(
        "chl_a", "Clorofila-a (escala logarítmica)", "mg/m³", "ylgn", log=True
    ),
    "thermal_gradient": LayerSpec(
        "thermal_gradient", "Gradiente térmico (frentes)", "°C/km", "magma"
    ),
    "productivity_score": LayerSpec(
        "productivity_score",
        "Puntaje de interés oceanográfico",
        "0 a 1",
        "viridis",
        value_range=(0.0, 1.0),
        note="Mide interés oceanográfico, no captura esperada.",
    ),
    "sst_anomaly": LayerSpec(
        "sst_anomaly",
        "Anomalía térmica",
        "°C",
        "rdbu",
        diverging=True,
        empty_reason=(
            "La anomalía térmica no está disponible: falta la climatología "
            "(período base [A DEFINIR]) y no se imputa."
        ),
    ),
}

# (columna, etiqueta, unidad, decimales, texto si falta el dato)
_POPUP_FIELDS: tuple[tuple[str, str, str, int, str], ...] = (
    ("sst_c", "Temperatura superficial", "°C", 2, "sin dato"),
    ("chl_a", "Clorofila-a", "mg/m³", 3, "sin dato"),
    ("thermal_gradient", "Gradiente térmico", "°C/km", 4, "sin dato"),
    ("sst_anomaly", "Anomalía térmica", "°C", 2, "sin climatología"),
    ("productivity_score", "Puntaje de interés oceanográfico", "", 3, "sin evaluar"),
    ("anomaly_flag", "Anomalía detectada", "", 0, "sin evaluar"),
)


@dataclass(frozen=True, eq=False)
class LayerRaster:
    """Resultado de rasterizar una capa."""

    png: bytes
    bounds: tuple[tuple[float, float], tuple[float, float]]  # (sur, oeste), (norte, este)
    vmin: float  # límites de la escala en las unidades de la capa
    vmax: float
    n_cells: int  # celdas con observación
    n_valid: int  # con valor en la capa
    n_gray: int  # con observación pero sin valor ("sin dato / sin evaluar")
    nx: int
    ny: int
    lon0: float  # longitud del centro de la columna 0 (oeste)
    lat0: float  # latitud del centro de la fila 0 (norte)
    res: float
    observed: np.ndarray  # máscara sobre las filas del DataFrame
    flat_index: np.ndarray  # iy * nx + ix de cada fila observada


def _get_spec(layer: str) -> LayerSpec:
    try:
        return LAYERS[layer]
    except KeyError:
        raise ValueError(
            f"Capa desconocida: {layer!r}. Capas disponibles: {', '.join(LAYERS)}."
        ) from None


@functools.cache
def _lut(name: str) -> np.ndarray:
    """Tabla de 256 colores RGB (uint8) interpolando las paradas del mapa de color."""
    stops = _STOPS[name]
    rgb = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in stops], float)
    pos = np.linspace(0.0, 1.0, len(stops))
    grid = np.linspace(0.0, 1.0, 256)
    return np.stack([np.interp(grid, pos, rgb[:, k]) for k in range(3)], axis=1).round().astype(
        np.uint8
    )


def _scale(finite: np.ndarray, spec: LayerSpec) -> tuple[float, float]:
    """Límites de la escala de color (en log10 si la capa es logarítmica)."""
    if spec.value_range is not None:
        return float(spec.value_range[0]), float(spec.value_range[1])
    data = np.log10(finite) if spec.log else finite
    lo, hi = (float(v) for v in np.percentile(data, [2, 98]))
    if spec.diverging:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    if not hi > lo:
        pad = max(abs(hi) * 0.05, 1e-6)
        lo, hi = lo - pad, hi + pad
    return lo, hi


def _colorize(
    values: np.ndarray, observed: np.ndarray, spec: LayerSpec, vmin: float, vmax: float
) -> np.ndarray:
    """RGBA uint8: color donde hay valor, gris donde hay observación sin valor."""
    v = np.log10(np.where(values > 0, values, np.nan)) if spec.log else values
    finite = np.isfinite(v)
    t = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = np.where(finite, np.rint(t * 255), 0).astype(np.intp)
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    rgba[finite, :3] = _lut(spec.cmap)[idx][finite]
    rgba[finite, 3] = 255
    rgba[observed & ~finite] = GRAY_RGBA
    return rgba


def _mercator_y(lat_deg: np.ndarray | float) -> np.ndarray:
    phi = np.radians(np.clip(lat_deg, -85.0, 85.0))
    return np.log(np.tan(np.pi / 4.0 + phi / 2.0))


def _mercator_row_index(lat_top: float, lat_bottom: float, ny: int) -> np.ndarray:
    """Fila de la grilla (lineal en latitud) para cada fila de una imagen lineal en Mercator.

    ``lat_top`` y ``lat_bottom`` son los bordes (grados) de la imagen.
    """
    y_top, y_bottom = _mercator_y(lat_top), _mercator_y(lat_bottom)
    k = (np.arange(ny) + 0.5) / ny
    lat = np.degrees(2.0 * np.arctan(np.exp(y_top + k * (y_bottom - y_top))) - np.pi / 2.0)
    row_height = (lat_top - lat_bottom) / ny
    return np.clip(np.floor((lat_top - lat) / row_height).astype(np.intp), 0, ny - 1)


def _encode_png(rgba: np.ndarray) -> bytes:
    """PNG RGBA de 8 bits sin dependencias externas."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def render_layer_png(
    df: pd.DataFrame, layer: str, res_deg: float | None = None, mercator: bool = True
) -> LayerRaster:
    """Rasteriza una capa de UNA fecha a PNG RGBA.

    ``df`` necesita ``lat``, ``lon`` y la columna de la capa. Si trae
    ``qa_valid`` solo cuentan como observadas las celdas con ``True``.
    """
    spec = _get_spec(layer)
    for col in ("lat", "lon", spec.column):
        if col not in df.columns:
            raise ValueError(f"Falta la columna {col!r} en el DataFrame del mapa.")
    if df.empty:
        raise ValueError("No hay celdas para dibujar.")
    if "date" in df.columns and df["date"].nunique() > 1:
        raise ValueError("El mapa muestra una sola fecha: filtrá el DataFrame por fecha.")

    res = float(res_deg) if res_deg else float(GRID_RES_DEG)
    if "qa_valid" in df.columns:
        observed = df["qa_valid"].fillna(False).astype(bool).to_numpy()
    else:
        observed = np.ones(len(df), dtype=bool)

    values = pd.to_numeric(df[spec.column], errors="coerce").to_numpy(dtype="float64")
    plottable = np.isfinite(values) & observed
    if spec.log:
        plottable &= values > 0
    if not plottable.any():
        raise ValueError(
            spec.empty_reason or f"La capa {spec.label} no tiene datos para esta fecha o región."
        )

    lon = df["lon"].to_numpy(dtype="float64")[observed]
    lat = df["lat"].to_numpy(dtype="float64")[observed]
    obs_values = values[observed]
    obs_plot = plottable[observed]

    lon0, lat0 = float(lon.min()), float(lat.max())
    fx, fy = (lon - lon0) / res, (lat0 - lat) / res
    ix, iy = np.rint(fx).astype(np.intp), np.rint(fy).astype(np.intp)
    if (np.abs(fx - ix) > 0.1).any() or (np.abs(fy - iy) > 0.1).any():
        raise ValueError(f"Las celdas no están alineadas a una grilla de {res} grados.")
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    flat = iy * nx + ix
    if pd.Series(flat).duplicated().any():
        raise ValueError("Hay celdas repetidas en la misma posición de la grilla.")

    grid = np.full(nx * ny, np.nan)
    grid[flat[obs_plot]] = obs_values[obs_plot]
    obs_grid = np.zeros(nx * ny, dtype=bool)
    obs_grid[flat] = True

    vmin, vmax = _scale(obs_values[obs_plot], spec)
    rgba = _colorize(grid.reshape(ny, nx), obs_grid.reshape(ny, nx), spec, vmin, vmax)

    north, south = lat0 + res / 2.0, lat0 - (ny - 1) * res - res / 2.0
    west, east = lon0 - res / 2.0, lon0 + (nx - 1) * res + res / 2.0
    if mercator:
        rgba = rgba[_mercator_row_index(north, south, ny)]

    shown = (10.0**vmin, 10.0**vmax) if spec.log else (vmin, vmax)
    return LayerRaster(
        png=_encode_png(np.ascontiguousarray(rgba)),
        bounds=((south, west), (north, east)),
        vmin=shown[0],
        vmax=shown[1],
        n_cells=int(obs_grid.sum()),
        n_valid=int(obs_plot.sum()),
        n_gray=int(obs_grid.sum() - obs_plot.sum()),
        nx=nx,
        ny=ny,
        lon0=lon0,
        lat0=lat0,
        res=res,
        observed=observed,
        flat_index=flat,
    )


def _fmt(value: float) -> str:
    return f"{value:.3g}"


def _legend_html(
    spec: LayerSpec, raster: LayerRaster, day: str, synthetic: bool, n_anomalies: int | None
) -> str:
    stops = ", ".join(_STOPS[spec.cmap])
    lo, hi = raster.vmin, raster.vmax
    if spec.log:
        mid = (lo * hi) ** 0.5
    elif spec.diverging:
        mid = 0.0
    else:
        mid = (lo + hi) / 2.0
    unit = f" ({escape(spec.unit)})" if spec.unit else ""
    box_style = (
        "position:fixed;bottom:24px;left:12px;z-index:9999;"
        "background:rgba(255,255,255,.93);padding:8px 10px;border-radius:6px;"
        "box-shadow:0 1px 4px rgba(0,0,0,.35);font:12px/1.35 sans-serif;max-width:270px;"
    )
    parts = [f'<div style="{box_style}">', f"<b>{escape(spec.label)}</b>{unit}"]
    if day:
        parts.append(f"<br>Fecha: {escape(day)}")
    gradient = f"linear-gradient(to right,{stops})"
    parts.append(
        f"<div style=\"height:10px;margin:5px 0 2px;background:{gradient};\"></div>"
        "<div style=\"display:flex;justify-content:space-between;\">"
        f"<span>{_fmt(lo)}</span><span>{_fmt(mid)}</span><span>{_fmt(hi)}</span></div>"
    )
    parts.append(
        "<div style=\"margin-top:5px;\"><span style=\"display:inline-block;width:10px;"
        "height:10px;background:#a0a0a0;margin-right:4px;\"></span>"
        f"Sin dato / sin evaluar ({raster.n_gray} de {raster.n_cells} celdas)</div>"
    )
    if spec.note:
        parts.append(f"<div style=\"margin-top:4px;\">{escape(spec.note)}</div>")
    if n_anomalies is not None:
        parts.append(
            f"<div style=\"margin-top:4px;\"><span style=\"color:#d60000;\">&#9679;</span> "
            f"Anomalías detectadas: {n_anomalies}</div>"
        )
    if synthetic:
        parts.append(
            "<div style=\"margin-top:6px;padding:3px 5px;background:#b00020;color:#fff;"
            "font-weight:bold;\">DATOS SINTÉTICOS: sin valor científico</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _clean(value: Any, digits: int) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _popup_payload(df: pd.DataFrame, raster: LayerRaster) -> dict[str, Any] | None:
    """Datos compactos para el popup por clic (None si hay demasiadas celdas)."""
    if raster.n_cells > _MAX_POPUP_CELLS:
        return None
    fields = [f for f in _POPUP_FIELDS if f[0] in df.columns]
    sub = df.loc[raster.observed]
    columns = {name: sub[name].tolist() for name in ("cell_id", "lat", "lon")}
    for key, *_ in fields:
        columns[key] = sub[key].tolist()
    cells: dict[str, list[Any]] = {}
    for pos, flat in enumerate(raster.flat_index.tolist()):
        row = [int(columns["cell_id"][pos]) if "cell_id" in df.columns else pos]
        row += [_clean(columns["lat"][pos], 4), _clean(columns["lon"][pos], 4)]
        row += [_clean(columns[key][pos], digits) for key, _, _, digits, _ in fields]
        cells[str(flat)] = row
    return {
        "lon0": raster.lon0,
        "lat0": raster.lat0,
        "res": raster.res,
        "nx": raster.nx,
        "ny": raster.ny,
        "fields": [
            {"key": k, "label": lbl, "unit": u, "digits": d, "missing": miss}
            for k, lbl, u, d, miss in fields
        ],
        "cells": cells,
    }


class _CellPopup(MacroElement):
    """Popup por clic: busca la celda en los datos embebidos (sin un marcador por celda)."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        const popup_{{ this._parent.get_name() }} = {{ this.payload_json }};
        {{ this._parent.get_name() }}.on("click", function (e) {
          var P = popup_{{ this._parent.get_name() }};
          var ix = Math.round((e.latlng.lng - P.lon0) / P.res);
          var iy = Math.round((P.lat0 - e.latlng.lat) / P.res);
          if (ix < 0 || iy < 0 || ix >= P.nx || iy >= P.ny) { return; }
          var row = P.cells[String(iy * P.nx + ix)];
          if (!row) { return; }
          var html = "<b>Celda " + row[0] + "</b><br>lat " + row[1].toFixed(3)
            + ", lon " + row[2].toFixed(3);
          for (var i = 0; i < P.fields.length; i++) {
            var f = P.fields[i];
            var v = row[3 + i];
            var text;
            if (v === null) { text = "<i>" + f.missing + "</i>"; }
            else if (f.key === "anomaly_flag") { text = (v === 1 ? "sí" : "no"); }
            else { text = v.toFixed(f.digits) + (f.unit ? " " + f.unit : ""); }
            html += "<br>" + f.label + ": " + text;
          }
          L.popup().setLatLng(e.latlng).setContent(html).openOn({{ this._parent.get_name() }});
        });
        {% endmacro %}
        """
    )

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__()
        self._name = "CellPopup"
        self.payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
            "</", "<\\/"
        )


class _AutoFit(MacroElement):
    """Re-encuadra el mapa cuando cambia el tamaño real del contenedor.

    Leaflet mide el contenedor una sola vez al iniciar. Dentro de un iframe (por
    ejemplo el de Streamlit) el tamaño puede cambiar después, y entonces el mapa
    queda con el zoom bien pero desplazado. Se vuelve a medir y encuadrar con
    ``ResizeObserver`` y con los eventos ``load`` y ``resize``, hasta que la persona
    mueve o hace zoom: desde ahí se respeta su vista.
    """

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        (function () {
          var map = {{ this._parent.get_name() }};
          var bounds = {{ this.bounds_json }};
          var el = map.getContainer();
          var userMoved = false;
          ["mousedown", "wheel", "touchstart", "keydown"].forEach(function (name) {
            el.addEventListener(name, function () { userMoved = true; }, { passive: true });
          });
          function refit() {
            if (userMoved) { return; }
            map.invalidateSize({ animate: false });
            map.fitBounds(bounds, { animate: false });
          }
          if (typeof ResizeObserver !== "undefined") { new ResizeObserver(refit).observe(el); }
          window.addEventListener("resize", refit);
          window.addEventListener("load", function () { setTimeout(refit, 100); });
        })();
        {% endmacro %}
        """
    )

    def __init__(self, bounds: list[list[float]]) -> None:
        super().__init__()
        self._name = "AutoFit"
        self.bounds_json = json.dumps(bounds)


def _eez_geojson(eez: Any) -> dict[str, Any] | None:
    """GeoJSON en EPSG:4326 desde un GeoDataFrame (o algo con ``crs`` y ``to_json``)."""
    if eez is None:
        return None
    gdf = eez
    crs = getattr(gdf, "crs", None)
    if crs is not None and crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return json.loads(gdf.to_json())


def _add_basemaps(m: folium.Map, default: str) -> None:
    """Agrega los mapas base; ``default`` es el que se muestra al abrir."""
    labels = dict(BASEMAPS)
    order = [default, *[name for name, _ in BASEMAPS if name != default]]
    for position, name in enumerate(order):
        folium.TileLayer(
            tiles=name,
            name=labels.get(name, name),
            overlay=False,
            control=True,
            show=position == 0,
        ).add_to(m)


def build_map(
    df: pd.DataFrame,
    layer: str,
    eez: Any = None,
    show_anomalies: bool = True,
    max_anomalies: int = 300,
    metrics: dict[str, Any] | None = None,
    res_deg: float | None = None,
    tiles: str = BASEMAPS[0][0],
) -> folium.Map:
    """Mapa de folium con la capa pedida de UNA fecha.

    Parámetros
    ----------
    df : salida de ``load_day`` (``lat``, ``lon``, columna de la capa y,
        opcionalmente, ``anomaly_flag`` / ``anomaly_score``).
    layer : una de ``LAYERS`` (``sst_c``, ``chl_a``, ``thermal_gradient``,
        ``productivity_score``, ``sst_anomaly``).
    eez : GeoDataFrame con la ZEE (cualquier CRS) o ``None``.
    metrics : contenido de ``metrics.json``; si ``sample_is_synthetic`` es
        ``True`` el mapa lo rotula.
    tiles : mapa base inicial (proveedor de xyzservices); ver ``BASEMAPS``.
    """
    spec = _get_spec(layer)
    raster = render_layer_png(df, layer, res_deg=res_deg)
    synthetic = bool(metrics and metrics.get("sample_is_synthetic") is True)
    day = ""
    if "date" in df.columns and df["date"].nunique() == 1:
        day = str(df["date"].iloc[0])[:10]

    (south, west), (north, east) = raster.bounds
    m = folium.Map(
        location=[(south + north) / 2.0, (west + east) / 2.0],
        zoom_start=5,
        tiles=None,
        control_scale=True,
    )
    _add_basemaps(m, tiles)

    data_uri = "data:image/png;base64," + base64.b64encode(raster.png).decode("ascii")
    folium.raster_layers.ImageOverlay(
        image=data_uri,
        bounds=[[south, west], [north, east]],
        opacity=0.85,
        name=f"{spec.label}" + (f" ({spec.unit})" if spec.unit else ""),
    ).add_to(m)

    eez_json = _eez_geojson(eez)
    if eez_json is not None:
        label = "ZEE sintética (sin valor legal)" if synthetic else "ZEE (fuente por confirmar)"
        folium.GeoJson(
            eez_json,
            name=label,
            tooltip=label,
            style_function=lambda _feature: {
                "color": "#1f4e79",
                "weight": 2,
                "fill": False,
                "dashArray": "6 4",
            },
        ).add_to(m)

    n_anomalies: int | None = None
    if show_anomalies and "anomaly_flag" in df.columns:
        mask = df["anomaly_flag"].eq(1).fillna(False).astype(bool) & raster.observed
        flagged = df[mask]
        n_anomalies = len(flagged)
        if "anomaly_score" in flagged.columns:
            flagged = flagged.sort_values("anomaly_score", ascending=False)
        shown = flagged.head(max(int(max_anomalies), 0))
        if n_anomalies:
            name = (
                f"Anomalías ({n_anomalies})"
                if len(shown) == n_anomalies
                else f"Anomalías (top {len(shown)} de {n_anomalies})"
            )
            group = folium.FeatureGroup(name=name, show=True)
            for row in shown.itertuples(index=False):
                folium.CircleMarker(
                    location=[float(row.lat), float(row.lon)],
                    radius=4,
                    color="#d60000",
                    weight=1,
                    fill=True,
                    fill_opacity=0.9,
                    tooltip=f"Anomalía · celda {getattr(row, 'cell_id', '')}",
                ).add_to(group)
            group.add_to(m)

    payload = _popup_payload(df, raster)
    if payload is not None:
        _CellPopup(payload).add_to(m)

    m.get_root().html.add_child(
        folium.Element(_legend_html(spec, raster, day, synthetic, n_anomalies))
    )
    m.fit_bounds([[south, west], [north, east]])
    _AutoFit([[south, west], [north, east]]).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def map_to_html(m: folium.Map) -> str:
    """HTML completo del mapa (los mosaicos de fondo se piden al abrirlo)."""
    return m.get_root().render()
