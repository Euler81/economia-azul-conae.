"""Tests de grilla común, remuestreo y QA (src/preprocessing/clean_grid.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.config import AOIBBox
from src.preprocessing.clean_grid import (
    apply_qa,
    build_grid,
    coverage_stats,
    resample_continuous_to_grid,
    resample_mask_to_grid,
    to_common_grid,
)

BBOX = AOIBBox(-60.0, -58.0, -45.0, -43.0)


def test_build_grid_cell_id_unique_and_formula() -> None:
    grid = build_grid(BBOX, 0.5)
    cell_id = grid["cell_id"].values
    assert cell_id.dtype == np.int32
    n_lat, n_lon = cell_id.shape
    assert grid.sizes["lat"] == n_lat
    assert grid.sizes["lon"] == n_lon

    rows = np.arange(n_lat, dtype=np.int32)[:, None]
    cols = np.arange(n_lon, dtype=np.int32)[None, :]
    assert np.array_equal(cell_id, rows * n_lon + cols)  # row*n_cols+col
    assert np.array_equal(np.unique(cell_id), np.arange(n_lat * n_lon))
    assert cell_id[0, 0] == 0
    assert cell_id[-1, -1] == n_lat * n_lon - 1


def test_build_grid_bounds_crs_and_resolution() -> None:
    grid = build_grid(BBOX, 0.5)
    assert grid.attrs["crs"] == "EPSG:4326"
    assert grid["lon"].min() >= BBOX.min_lon
    assert grid["lon"].max() <= BBOX.max_lon
    assert grid["lat"].min() >= BBOX.min_lat
    assert grid["lat"].max() <= BBOX.max_lat
    assert np.allclose(np.diff(grid["lon"].values), 0.5)
    assert np.allclose(np.diff(grid["lat"].values), 0.5)


def test_build_grid_stable_between_calls() -> None:
    g1 = build_grid(BBOX, 0.5)
    g2 = build_grid(BBOX, 0.5)
    assert np.array_equal(g1["cell_id"].values, g2["cell_id"].values)
    assert np.array_equal(g1["lon"].values, g2["lon"].values)


def test_resample_continuous_identity_on_same_grid() -> None:
    lon = np.arange(BBOX.min_lon + 0.05, BBOX.max_lon + 1e-9, 0.1)
    lat = np.arange(BBOX.min_lat + 0.05, BBOX.max_lat + 1e-9, 0.1)
    da = xr.DataArray(
        np.random.default_rng(0).normal(size=(lat.size, lon.size)),
        dims=["lat", "lon"],
        coords={"lat": lat, "lon": lon},
    )
    out = resample_continuous_to_grid(da, lon, lat)
    xr.testing.assert_identical(out, da)


def test_resample_continuous_mean_downsample() -> None:
    """0.1° → 0.5°: promedio de bloque de un campo lineal = valor central."""
    lon_n = np.arange(BBOX.min_lon + 0.05, BBOX.max_lon + 1e-9, 0.1)  # 20
    lat_n = np.arange(BBOX.min_lat + 0.05, BBOX.max_lat + 1e-9, 0.1)  # 20
    lon_t = np.arange(BBOX.min_lon + 0.25, BBOX.max_lon + 1e-9, 0.5)  # 4
    lat_t = np.arange(BBOX.min_lat + 0.25, BBOX.max_lat + 1e-9, 0.5)  # 4

    lon_2d, lat_2d = np.meshgrid(lon_n, lat_n)
    field = (lon_2d + 2.0 * lat_2d).astype(np.float32)
    da = xr.DataArray(
        field, dims=["lat", "lon"], coords={"lat": lat_n, "lon": lon_n}
    )
    out = resample_continuous_to_grid(da, lon_t, lat_t)
    assert out.sizes["lon"] == lon_t.size
    assert out.sizes["lat"] == lat_t.size

    lon_t2, lat_t2 = np.meshgrid(lon_t, lat_t)
    expected = (lon_t2 + 2.0 * lat_t2).astype(np.float32)
    np.testing.assert_allclose(out.values, expected, rtol=1e-5)


def test_resample_continuous_same_res_subset_keeps_coverage() -> None:
    """Recorte nativo dentro de la grilla del AOI: no extrapola fuera."""
    lon_native = np.arange(-60.0 + 0.05, -58.0 + 1e-9, 0.1)
    lat_native = np.arange(-45.0 + 0.05, -43.0 + 1e-9, 0.1)
    lon_target = np.arange(-60.0 + 0.05, -57.0 + 1e-9, 0.1)
    lat_target = np.arange(-45.0 + 0.05, -42.0 + 1e-9, 0.1)

    lon_2d, _lat_2d = np.meshgrid(lon_native, lat_native)
    field = (7.0 + lon_2d).astype(np.float32)
    da = xr.DataArray(
        field, dims=["lat", "lon"], coords={"lat": lat_native, "lon": lon_native}
    )
    out = resample_continuous_to_grid(da, lon_target, lat_target)

    # cobertura nativa: valores preservados
    assert out.sel(lat=-44.95, lon=-59.95).item() == pytest.approx(7.0 - 59.95)
    # fuera de la cobertura nativa → NaN (no extrapolar).
    # Usar argmin porque np.arange acumula error de punto flotante en los
    # bordes del eje objetivo.
    ilon = int(np.argmin(np.abs(out["lon"].values - (-57.95))))
    ilat = int(np.argmin(np.abs(out["lat"].values - (-44.95))))
    assert np.isnan(out.isel(lat=ilat, lon=ilon).item())  # lon fuera
    ilon2 = int(np.argmin(np.abs(out["lon"].values - (-59.95))))
    ilat2 = int(np.argmin(np.abs(out["lat"].values - (-42.95))))
    assert np.isnan(out.isel(lat=ilat2, lon=ilon2).item())  # lat fuera


def test_resample_continuous_unsupported_raises() -> None:
    lon_n = np.arange(BBOX.min_lon + 0.05, BBOX.max_lon + 1e-9, 0.1)
    lat_n = np.arange(BBOX.min_lat + 0.05, BBOX.max_lat + 1e-9, 0.1)
    lon_t = np.arange(BBOX.min_lon + 0.015, BBOX.max_lon + 1e-9, 0.03)
    da = xr.DataArray(
        np.zeros((lat_n.size, lon_n.size)),
        dims=["lat", "lon"],
        coords={"lat": lat_n, "lon": lon_n},
    )
    with pytest.raises(NotImplementedError, match="A CONFIRMAR"):
        resample_continuous_to_grid(da, lon_t, lon_t)


def test_resample_mask_nearest() -> None:
    lon_n = np.arange(BBOX.min_lon + 0.25, BBOX.max_lon + 1e-9, 0.5)
    lat_n = np.arange(BBOX.min_lat + 0.25, BBOX.max_lat + 1e-9, 0.5)
    lon_t = np.arange(BBOX.min_lon + 0.05, BBOX.max_lon + 1e-9, 0.1)
    lat_t = np.arange(BBOX.min_lat + 0.05, BBOX.max_lat + 1e-9, 0.1)

    values = np.arange(1, lat_n.size * lon_n.size + 1, dtype=np.int16).reshape(
        lat_n.size, lon_n.size
    )
    mask = xr.DataArray(
        values, dims=["lat", "lon"], coords={"lat": lat_n, "lon": lon_n}
    )
    out = resample_mask_to_grid(mask, lon_t, lat_t)
    assert out.sizes["lon"] == lon_t.size
    assert out.sizes["lat"] == lat_t.size
    assert int(out.sel(lat=-44.95, lon=-59.95).item()) == 1


def test_to_common_grid_aligns_variables() -> None:
    grid = build_grid(BBOX, 0.5)
    lon = grid["lon"].values
    lat = grid["lat"].values
    time = pd.date_range("2024-01-15", periods=2)
    sst = xr.DataArray(
        np.full((2, lat.size, lon.size), 15.0, np.float32),
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": lat, "lon": lon},
    )
    chl = xr.DataArray(
        np.full((2, lat.size, lon.size), 0.5, np.float32),
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": lat, "lon": lon},
    )
    ds = xr.Dataset({"sst_c": sst, "chl_a": chl})
    out = to_common_grid(ds, grid, continuous_vars=("sst_c", "chl_a"))
    assert out.sizes["lon"] == grid.sizes["lon"]
    assert out.sizes["lat"] == grid.sizes["lat"]
    assert out.sizes["time"] == 2
    assert np.allclose(out["sst_c"].isel(time=0).values, 15.0)
    xr.testing.assert_identical(out["lon"], grid["lon"])


def test_apply_qa_ranges_and_nan() -> None:
    lon = np.array([-60.0])
    lat = np.array([-45.0, -44.0, -43.0, -42.0])
    sst = np.array([[[12.0], [30.0], [40.0], [np.nan]]], dtype=np.float32)
    chl = np.array([[[0.5], [0.001], [0.5], [0.5]]], dtype=np.float32)
    ds = xr.Dataset(
        {"sst_c": (("time", "lat", "lon"), sst), "chl_a": (("time", "lat", "lon"), chl)},
        coords={
            "lon": lon,
            "lat": lat,
            "time": pd.date_range("2024-01-15", periods=1),
        },
    )
    out = apply_qa(ds)
    qa = out["qa_valid"].values[0, :, 0]
    assert qa.tolist() == [True, False, False, False]


def test_coverage_stats_pct_per_date() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-01-15"] * 4 + ["2024-02-15"] * 4,
            "qa_valid": [True, True, False, False, True, True, True, False],
            "sst_c": [15.0, 15.0, 15.0, np.nan] * 2,
            "chl_a": [0.5, 0.5, 0.5, 0.5] * 2,
        }
    )
    out = coverage_stats(df)
    assert set(out.columns) == {"date", "n_valid", "n_total", "pct_valid"}
    row1 = out[out["date"] == "2024-01-15"].iloc[0]
    assert row1["n_valid"] == 2
    assert row1["n_total"] == 4  # todas las filas tienen algún dato no nulo
    assert row1["pct_valid"] == pytest.approx(100.0 * 2 / 4)

