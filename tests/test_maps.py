"""Tests de src/visualization/maps.py (Fase 4A).

Grilla de prueba de 3 filas x 4 columnas (0.05 grados):

- una celda falta del DataFrame (queda transparente),
- una celda tiene observación pero no tiene puntaje (queda gris, no 0),
- tres celdas están marcadas como anomalía.
"""

from __future__ import annotations

import datetime
import json
import re
import struct
import warnings
import zlib

import folium
import numpy as np
import pandas as pd
import pytest

from src.visualization.maps import (
    GRAY_RGBA,
    LAYERS,
    _lut,
    _mercator_row_index,
    build_map,
    map_to_html,
    render_layer_png,
)

DAY = datetime.date(2024, 2, 15)
RES = 0.05
LATS = [-45.0, -44.95, -44.90]  # la fila 0 de la imagen es la más al norte (-44.90)
LONS = [-60.0, -59.95, -59.90, -59.85]
SYNTHETIC = {"sample_is_synthetic": True, "model_version": "v-test"}


class _FakeEez:
    """Imita un GeoDataFrame ya en EPSG:4326 (solo ``crs`` y ``to_json``)."""

    crs = None

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[-60, -45], [-59.8, -45], [-59.8, -44.9], [-60, -44.9], [-60, -45]]
                            ],
                        },
                    }
                ],
            }
        )


def _layer_df() -> pd.DataFrame:
    lat, lon = np.meshgrid(LATS, LONS, indexing="ij")
    n = lat.size
    df = pd.DataFrame(
        {
            "cell_id": np.arange(100, 100 + n, dtype="int32"),
            "date": DAY,
            "lat": lat.ravel(),
            "lon": lon.ravel(),
            "sst_c": np.linspace(12.0, 16.0, n).astype("float32"),
            "chl_a": np.linspace(0.1, 2.0, n).astype("float32"),
            "thermal_gradient": np.linspace(0.002, 0.03, n).astype("float32"),
            "sst_anomaly": np.full(n, np.nan, dtype="float32"),
            "productivity_score": np.linspace(0.05, 0.95, n).astype("float32"),
            "anomaly_score": np.linspace(0.0, 0.2, n).astype("float32"),
            "anomaly_flag": pd.array([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0], dtype="Int8"),
        }
    )
    df.loc[0, "productivity_score"] = np.nan  # (-45.0, -60.0): observada, sin puntaje
    return df.drop(index=5).reset_index(drop=True)  # (-44.95, -59.95): no existe


def _decode_png(png: bytes) -> np.ndarray:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        tag, data = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        if tag == b"IHDR":
            w, h = struct.unpack(">II", data[:8])
        elif tag == b"IDAT":
            idat += data
        pos += 12 + length
    raw = zlib.decompress(idat)
    stride = 1 + 4 * w
    rows = [
        np.frombuffer(raw[y * stride + 1 : (y + 1) * stride], dtype=np.uint8).reshape(w, 4)
        for y in range(h)
    ]
    return np.stack(rows)


def _layer_names(m: folium.Map) -> list[str]:
    """Nombres del control de capas (en el HTML folium los escapa como \\uXXXX)."""
    return [c.layer_name for c in m._children.values() if hasattr(c, "layer_name")]


def _html_sin_imagenes(html: str) -> str:
    return re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "data:image", html)


# --- raster ------------------------------------------------------------------


def test_raster_gray_transparent_and_colored_cells() -> None:
    r = render_layer_png(_layer_df(), "productivity_score", res_deg=RES, mercator=False)
    img = _decode_png(r.png)
    assert img.shape == (3, 4, 4)  # filas, columnas, RGBA
    assert tuple(img[2, 0]) == GRAY_RGBA  # observada sin puntaje: gris, no 0
    assert img[1, 1, 3] == 0  # celda ausente: transparente
    assert img[0, 0, 3] == 255  # celda con puntaje: coloreada
    assert tuple(img[0, 0]) != GRAY_RGBA
    assert (r.n_cells, r.n_valid, r.n_gray) == (11, 10, 1)


def test_raster_row_zero_is_north_and_score_colors_follow_values() -> None:
    r = render_layer_png(_layer_df(), "productivity_score", res_deg=RES, mercator=False)
    img = _decode_png(r.png)
    lut = _lut("viridis")
    # (-44.90, -59.85) tiene el puntaje más alto -> extremo superior de la escala
    assert tuple(img[0, 3, :3]) == tuple(lut[np.rint(0.95 * 255).astype(int)])
    # (-45.0, -59.95) tiene el puntaje 0.05 + 1 * (0.9 / 11) -> color de escala baja
    low = tuple(img[2, 1, :3])
    assert low == tuple(lut[np.rint((0.05 + 0.9 / 11) * 255).astype(int)])


def test_raster_scale_ranges() -> None:
    df = _layer_df()
    score = render_layer_png(df, "productivity_score", res_deg=RES)
    assert (score.vmin, score.vmax) == (0.0, 1.0)  # rango fijo del puntaje
    chl = render_layer_png(df, "chl_a", res_deg=RES)  # escala logarítmica, mg/m3
    assert 0.1 <= chl.vmin < chl.vmax <= 2.0
    sst = render_layer_png(df, "sst_c", res_deg=RES)
    assert 12.0 <= sst.vmin < sst.vmax <= 16.0


def test_raster_mercator_keeps_size_and_has_content() -> None:
    df = _layer_df()
    plain = _decode_png(render_layer_png(df, "sst_c", res_deg=RES, mercator=False).png)
    merc = _decode_png(render_layer_png(df, "sst_c", res_deg=RES, mercator=True).png)
    assert merc.shape == plain.shape
    assert (merc[..., 3] > 0).any()


def test_mercator_row_index_properties() -> None:
    idx = _mercator_row_index(-34.025, -58.025, 480)
    assert idx[0] == 0
    assert idx[-1] == 479
    assert (np.diff(idx) >= 0).all()
    # En el hemisferio sur la fila central de una imagen lineal en Mercator
    # corresponde a una latitud mas al sur que la mitad geométrica (fila 240).
    assert 260 <= idx[240] <= 275


def test_png_bounds_cover_cell_edges() -> None:
    r = render_layer_png(_layer_df(), "sst_c", res_deg=RES)
    (south, west), (north, east) = r.bounds
    assert south == pytest.approx(-45.0 - RES / 2)
    assert north == pytest.approx(-44.90 + RES / 2)
    assert west == pytest.approx(-60.0 - RES / 2)
    assert east == pytest.approx(-59.85 + RES / 2)


def test_raster_errors() -> None:
    df = _layer_df()
    with pytest.raises(ValueError, match="desconocida"):
        render_layer_png(df, "no_existe")
    with pytest.raises(ValueError, match="climatología"):
        render_layer_png(df, "sst_anomaly")  # todo NaN: la capa está vacía
    with pytest.raises(ValueError, match="Falta la columna"):
        render_layer_png(df.drop(columns="sst_c"), "sst_c")
    two_days = pd.concat([df, df.assign(date=datetime.date(2024, 3, 15))])
    with pytest.raises(ValueError, match="una sola fecha"):
        render_layer_png(two_days, "sst_c")
    shifted = df.assign(lon=df["lon"] + 0.02)
    shifted.loc[0, "lon"] = df["lon"].iloc[0]
    with pytest.raises(ValueError, match="alineadas"):
        render_layer_png(shifted, "sst_c", res_deg=RES)


def test_all_zero_chlorophyll_is_an_empty_log_layer() -> None:
    df = _layer_df().assign(chl_a=np.float32(0.0))
    with pytest.raises(ValueError, match="no tiene datos"):
        render_layer_png(df, "chl_a")


# --- mapa --------------------------------------------------------------------


def test_build_map_has_expected_layers_labels_and_no_nan() -> None:
    m = build_map(_layer_df(), "productivity_score", eez=_FakeEez(), metrics=SYNTHETIC)
    assert isinstance(m, folium.Map)
    html = map_to_html(m)
    assert isinstance(html, str)
    assert "Puntaje de interés oceanográfico" in html
    assert "DATOS SINTÉTICOS" in html
    assert "Sin dato / sin evaluar (1 de 11 celdas)" in html
    assert "no captura esperada" in html
    names = _layer_names(m)
    assert "Puntaje de interés oceanográfico (0 a 1)" in names
    assert "ZEE sintética (sin valor legal)" in names
    assert "Anomalías (3)" in names
    assert {"Mapa claro (Esri)", "Calles (OpenStreetMap)", "Satélite (Esri)"} <= set(names)
    assert "NaN" not in _html_sin_imagenes(html)


def test_build_map_not_synthetic_has_no_synthetic_label() -> None:
    m = build_map(
        _layer_df(), "sst_c", eez=_FakeEez(), metrics={"sample_is_synthetic": False}
    )
    html = map_to_html(m)
    assert "DATOS SINTÉTICOS" not in html
    names = _layer_names(m)
    assert "ZEE (fuente por confirmar)" in names
    assert not any("sintética" in n for n in names)


def test_build_map_caps_anomalies_and_can_hide_them() -> None:
    df = _layer_df()
    capped = build_map(df, "sst_c", max_anomalies=2, metrics=SYNTHETIC)
    assert "Anomalías (top 2 de 3)" in _layer_names(capped)
    hidden = build_map(df, "sst_c", show_anomalies=False, metrics=SYNTHETIC)
    assert not any(n.startswith("Anomalías") for n in _layer_names(hidden))
    assert "Anomalías detectadas" not in map_to_html(hidden)


def test_build_map_empty_layer_raises_with_explanation() -> None:
    with pytest.raises(ValueError, match="climatología"):
        build_map(_layer_df(), "sst_anomaly", metrics=SYNTHETIC)


def test_popup_payload_matches_cells_and_unscored_is_null() -> None:
    html = map_to_html(build_map(_layer_df(), "productivity_score", metrics=SYNTHETIC))
    found = re.search(r"const popup_\w+ = (\{.*\});", html)
    assert found is not None
    payload = json.loads(found.group(1))
    assert payload["nx"] == 4
    assert payload["ny"] == 3
    assert len(payload["cells"]) == 11  # 12 celdas menos la ausente
    keys = [f["key"] for f in payload["fields"]]
    assert "productivity_score" in keys
    assert "sst_anomaly" in keys
    # (-45.0, -60.0) es la fila 2, columna 0: indice plano 2 * 4 + 0 = 8
    row = payload["cells"]["8"]
    assert row[0] == 100  # cell_id
    assert row[3 + keys.index("productivity_score")] is None  # sin evaluar, no 0
    assert row[3 + keys.index("sst_anomaly")] is None
    assert "5" not in payload["cells"]  # la celda ausente no tiene datos


def test_layers_registry_has_units_and_labels() -> None:
    assert set(LAYERS) == {
        "sst_c",
        "chl_a",
        "thermal_gradient",
        "productivity_score",
        "sst_anomaly",
    }
    assert LAYERS["chl_a"].unit == "mg/m³"
    assert LAYERS["thermal_gradient"].unit == "°C/km"
    assert LAYERS["sst_c"].unit == "°C"


def test_build_map_refits_when_the_container_is_resized() -> None:
    """Regresión: dentro de un iframe el contenedor puede cambiar de tamaño tras iniciar."""
    html = map_to_html(build_map(_layer_df(), "sst_c", metrics=SYNTHETIC))
    assert "ResizeObserver" in html
    assert "invalidateSize" in html
    assert "userMoved" in html  # deja de re-encuadrar cuando la persona mueve el mapa
    assert "[[-45.025, -60.025], [-44.875, -59.825]]" in html


def test_default_basemap_needs_no_api_key_and_is_not_openstreetmap() -> None:
    """Regresión: OSM bloquea archivos locales (sin Referer) y CartoDB exige clave."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # el aviso "requieren una API key" sería un error
        m = build_map(_layer_df(), "sst_c", metrics=SYNTHETIC)
    html = map_to_html(m)
    names = _layer_names(m)
    assert names.index("Mapa claro (Esri)") < names.index("Calles (OpenStreetMap)")
    assert html.index("World_Light_Gray_Base") < html.index("tile.openstreetmap.org")
    assert "cartocdn" not in html.lower()
    assert "Esri" in html  # atribución del proveedor


def test_basemap_can_be_changed() -> None:
    m = build_map(_layer_df(), "sst_c", tiles="Esri.WorldImagery", metrics=SYNTHETIC)
    names = _layer_names(m)
    assert names.index("Satélite (Esri)") < names.index("Mapa claro (Esri)")
