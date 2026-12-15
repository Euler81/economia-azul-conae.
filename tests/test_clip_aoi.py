"""Tests de recorte AOI y validación contra ZEE (clip_aoi)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from src.config import AOIBBox
from src.preprocessing.clip_aoi import (
    build_cell_centroids,
    cells_within_eez,
    clip_to_aoi,
)


def _fake_ds(
    min_lon: float = -75.0,
    max_lon: float = -40.0,
    min_lat: float = -60.0,
    max_lat: float = -30.0,
    res: float = 0.5,
) -> xr.Dataset:
    """Dataset sintético con coordenadas 1D lon/lat y 2 fechas."""
    lon = np.arange(min_lon, max_lon + 1e-9, res)
    lat = np.arange(min_lat, max_lat + 1e-9, res)
    time = pd.date_range("2024-01-15", periods=2, freq="D")
    sst = np.broadcast_to(
        np.arange(lon.size, dtype=np.float32), (time.size, lat.size, lon.size)
    )
    return xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst)},
        coords={"time": time, "lat": lat, "lon": lon},
    )


def test_clip_to_aoi_filters_coordinates() -> None:
    bbox = AOIBBox(-60.0, -54.0, -45.0, -38.0)
    out = clip_to_aoi(_fake_ds(), bbox)

    assert out.sizes["time"] == 2
    assert out["lon"].min().item() >= -60.0
    assert out["lon"].max().item() <= -54.0
    assert out["lat"].min().item() >= -45.0
    assert out["lat"].max().item() <= -38.0
    assert -60.0 in out["lon"].values
    assert -38.0 in out["lat"].values


def test_clip_to_aoi_requires_lon_lat_coords() -> None:
    ds = _fake_ds().drop_vars(["lon", "lat"])
    with pytest.raises(ValueError):
        clip_to_aoi(ds, AOIBBox(-60.0, -54.0, -45.0, -38.0))


def test_build_cell_centroids_spacing_and_bounds() -> None:
    bbox = AOIBBox(-60.0, -54.0, -45.0, -38.0)
    res = 0.5
    lon2d, lat2d = build_cell_centroids(bbox, res)

    assert lon2d.shape == lat2d.shape
    # espaciado constante e igual a res (en grados)
    assert np.allclose(np.diff(lon2d, axis=1), res)
    assert np.allclose(np.diff(lat2d, axis=0), res)
    # primer centroide en min + res/2
    assert np.isclose(lon2d[0, 0], bbox.min_lon + res / 2)
    assert np.isclose(lat2d[0, 0], bbox.min_lat + res / 2)
    # todos los centroides dentro del bbox
    assert lon2d.min() >= bbox.min_lon
    assert lon2d.max() <= bbox.max_lon
    assert lat2d.min() >= bbox.min_lat
    assert lat2d.max() <= bbox.max_lat


def test_build_cell_centroids_rejects_bad_resolution() -> None:
    with pytest.raises(ValueError):
        build_cell_centroids(AOIBBox(-60.0, -54.0, -45.0, -38.0), 0.0)


def test_cells_within_eez_mask_correct() -> None:
    bbox = AOIBBox(-60.0, -54.0, -45.0, -38.0)
    lon2d, lat2d = build_cell_centroids(bbox, 0.5)

    geom = gpd.GeoSeries([box(-58.0, -44.0, -56.0, -42.0)], crs="EPSG:4326")
    gdf = gpd.GeoDataFrame({"geometry": geom}, crs="EPSG:4326")

    df = cells_within_eez(lon2d, lat2d, gdf)
    assert list(df.columns) == ["lon", "lat", "in_eez"]
    assert pd.api.types.is_bool_dtype(df["in_eez"])

    expected = (
        (df["lon"] > -58.0)
        & (df["lon"] < -56.0)
        & (df["lat"] > -44.0)
        & (df["lat"] < -42.0)
    ).astype("boolean")
    pd.testing.assert_series_equal(df["in_eez"], expected, check_names=False)


def test_cells_within_eez_none_returns_none_with_warning() -> None:
    """Interfaz lista aunque el polígono oficial siga [A CONFIRMAR]."""
    lon2d, lat2d = build_cell_centroids(AOIBBox(-60.0, -54.0, -45.0, -38.0), 0.5)
    with pytest.warns(UserWarning, match="A CONFIRMAR"):
        df = cells_within_eez(lon2d, lat2d, None)
    assert df["in_eez"].isna().all()


def test_cells_within_eez_rejects_invalid_type() -> None:
    lon2d, lat2d = build_cell_centroids(AOIBBox(-60.0, -54.0, -45.0, -38.0), 0.5)
    with pytest.raises(TypeError):
        cells_within_eez(lon2d, lat2d, "esto-no-es-un-poligono")


def test_cells_within_eez_reprojects_input_to_4326() -> None:
    """Un polígono en otra CRS (3857) se valida igual en EPSG:4326."""
    bbox = AOIBBox(-60.0, -54.0, -45.0, -38.0)
    lon2d, lat2d = build_cell_centroids(bbox, 0.5)

    square_4326 = gpd.GeoSeries([box(-58.0, -44.0, -56.0, -42.0)], crs="EPSG:4326")
    gdf_3857 = gpd.GeoDataFrame(
        {"geometry": square_4326.to_crs("EPSG:3857")},
        crs="EPSG:3857",
    )

    df = cells_within_eez(lon2d, lat2d, gdf_3857)

    def _inside(lon: float, lat: float) -> bool:
        return -57.5 <= lon <= -56.5 and -43.5 <= lat <= -42.5

    def _outside(lon: float, lat: float) -> bool:
        return lon <= -58.5 or lon >= -55.5 or lat <= -44.5 or lat >= -41.5

    for lon, lat, flag in df.itertuples(index=False, name=None):
        if _inside(lon, lat):
            assert flag == True  # booleano nulable de pandas
        if _outside(lon, lat):
            assert flag == False
