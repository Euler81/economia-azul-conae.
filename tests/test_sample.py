"""Tests de la muestra SINTÉTICA de ``data/sample/`` (Fase 1)."""

from __future__ import annotations

import geopandas as gpd
import xarray as xr

from src.config import (
    CHL_A_RANGE,
    SAMPLE_BBOX,
    SAMPLE_CHL_PATH,
    SAMPLE_SST_PATH,
    SAMPLE_ZEE_PATH,
    SST_C_RANGE,
)


def test_sample_netcdf_files_exist() -> None:
    assert SAMPLE_SST_PATH.is_file(), "correr: python -m src.ingestion.make_sample"
    assert SAMPLE_CHL_PATH.is_file(), "correr: python -m src.ingestion.make_sample"
    assert SAMPLE_ZEE_PATH.is_file(), "correr: python -m src.ingestion.make_sample"


def test_sample_flagged_as_synthetic() -> None:
    """La muestra debe estar etiquetada como sintética (regla de honestidad)."""
    for path in (SAMPLE_SST_PATH, SAMPLE_CHL_PATH):
        ds = xr.open_dataset(path)
        try:
            assert ds.attrs.get("sample_is_synthetic") == "true"
        finally:
            ds.close()


def test_sample_sst_in_physical_range() -> None:
    ds = xr.open_dataset(SAMPLE_SST_PATH)
    try:
        sst = ds["sst"].values
        assert sst.min() >= SST_C_RANGE[0]
        assert sst.max() <= SST_C_RANGE[1]
    finally:
        ds.close()


def test_sample_chl_in_physical_range() -> None:
    ds = xr.open_dataset(SAMPLE_CHL_PATH)
    try:
        chl = ds["chl_a"].values
        # tolerancia para aritmética float32 en el límite inferior
        assert chl.min() >= CHL_A_RANGE[0] - 1e-6
        assert chl.max() <= CHL_A_RANGE[1]
    finally:
        ds.close()


def test_sample_grid_within_subdomain() -> None:
    ds = xr.open_dataset(SAMPLE_SST_PATH)
    try:
        assert ds["lon"].min().item() >= SAMPLE_BBOX.min_lon
        assert ds["lon"].max().item() <= SAMPLE_BBOX.max_lon
        assert ds["lat"].min().item() >= SAMPLE_BBOX.min_lat
        assert ds["lat"].max().item() <= SAMPLE_BBOX.max_lat
        assert ds.sizes["time"] == 3
        assert ds.sizes["lat"] > 10
        assert ds.sizes["lon"] > 10
    finally:
        ds.close()


def test_sample_zee_is_synthetic_and_4326() -> None:
    gdf = gpd.read_file(SAMPLE_ZEE_PATH)
    assert gdf.crs is not None
    assert gdf.crs.to_string() == "EPSG:4326"
    row = gdf.iloc[0]
    assert str(row["id"]) == "zee_arg_simplified"
    assert str(row["synthetic"]) == "true"
