"""Tests de features oceánicas (src/features/ocean_features.py) y exportación."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr
from shapely.geometry import box

from src.config import AOIBBox
from src.export import (
    read_marine_grid,
    write_marine_grid,
)
from src.features.ocean_features import (
    assemble_marine_grid,
    build_climatology,
    log_chl_a,
    sst_anomaly,
    thermal_gradient,
)
from src.preprocessing.clean_grid import apply_qa, build_grid

R_EARTH_KM = 6371.0
DEG_TO_RAD = np.pi / 180.0


def test_log_chl_a_transform() -> None:
    chl = np.array([1.0, 10.0, 0.01, -1.0, np.nan], dtype=np.float32)
    out = log_chl_a(chl)
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(1.0)
    assert out[2] == pytest.approx(-2.0)
    assert np.isnan(out[3])
    assert np.isnan(out[4])
    assert out.dtype == np.float32


def test_thermal_gradient_linear_known_value() -> None:
    """Campo lineal en longitud a latitud fija: dT/dlon = 1 °C/°.

    A lat=-40°: dx_km = 6371·π/180·cos(-40°) ≈ 85.3 km por grado.
    Esperado: gradiente ≈ 1/85.3 ≈ 0.01172 °C/km.
    """
    lat0 = -40.0
    lon_1d = np.array([-60.0, -59.0])
    lat_1d = np.array([-40.0, -39.0])
    # dT/dlon = 1 °C/grado (constante en lat), dT/dlat = 0
    sst = np.array([[6.0, 7.0], [6.0, 7.0]], dtype=float)
    grad = thermal_gradient(sst, lon_1d, lat_1d)
    dx_km = R_EARTH_KM * DEG_TO_RAD * np.cos(np.radians(lat0))
    expected = 1.0 / dx_km
    assert grad[0, 0] == pytest.approx(expected, rel=1e-3)
    expected_lat1 = 1.0 / (R_EARTH_KM * DEG_TO_RAD * np.cos(np.radians(lat_1d[1])))
    assert grad[1, 0] == pytest.approx(expected_lat1, rel=1e-3)


def test_thermal_gradient_latitude_comparison() -> None:
    """El mismo campo (1 °C/°lon) da gradiente mayor en km a latitud alta
    porque 1° de longitud mide menos km cerca de los polos."""
    lon_1d = np.array([-60.0, -59.0])
    lat_1d = np.array([-40.0, -39.0])
    sst_low = np.array([[6.0, 7.0], [6.0, 7.0]], dtype=float)
    grad_low = thermal_gradient(sst_low, lon_1d, lat_1d)[0, 0]

    lat_1d_high = np.array([-58.0, -57.0])
    sst_high = np.array([[6.0, 7.0], [6.0, 7.0]], dtype=float)
    grad_high = thermal_gradient(sst_high, lon_1d, lat_1d_high)[0, 0]

    assert grad_high > grad_low  # cos(-58°) < cos(-40°) → dx menor → gradiente mayor


def test_thermal_gradient_meridional() -> None:
    """Campo que varía solo en latitud: dT/dlat = 2 °C/° → 2 / (R·π/180) °C/km."""
    lon_1d = np.array([-60.0, -59.0])
    lat_1d = np.array([-40.0, -39.0])
    sst = np.array([[6.0, 6.0], [8.0, 8.0]], dtype=float)  # dT/dlat = 2 °C/grados lat
    grad = thermal_gradient(sst, lon_1d, lat_1d)
    dy_km = R_EARTH_KM * DEG_TO_RAD
    expected = 2.0 / dy_km
    assert grad[0, 0] == pytest.approx(expected, rel=1e-3)


def test_thermal_gradient_rejects_bad_shape() -> None:
    lon_1d = np.array([-60.0, -59.0])
    lat_1d = np.array([-40.0])
    with pytest.raises(ValueError):
        thermal_gradient(np.zeros((2, 2)), lon_1d, lat_1d)


def test_build_climatology_dayofyear() -> None:
    time = pd.date_range("2010-01-01", periods=365 * 3, freq="D")
    # sst = 15 °C + 5·sin(doy·2π/365) + ruido determinista
    doy = time.day_of_year
    vals = 15.0 + 5.0 * np.sin(2.0 * np.pi * np.asarray(doy) / 365.0)
    sst = xr.DataArray(
        np.asarray(vals)[:, None, None],
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": [0.0], "lon": [0.0]},
    )
    climo = build_climatology(sst)
    # doy 1 (2010-01-01): sin(2π·1/365) ≈ 0.0172 → ~15.086
    assert float(climo.sel(dayofyear=1).values[0, 0]) == pytest.approx(
        15.0 + 5.0 * np.sin(2.0 * np.pi / 365.0), abs=1e-4
    )
    # 366 doy disponibles
    assert set(climo["dayofyear"].values) == set(range(1, 367))


def test_build_climatology_warns_short_series() -> None:
    time = pd.date_range("2024-01-01", periods=10, freq="D")
    sst = xr.DataArray(
        np.zeros((10, 1, 1), np.float32),
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": [0.0], "lon": [0.0]},
    )
    with pytest.warns(UserWarning, match="A DEFINIR"):
        build_climatology(sst)


def test_sst_anomaly_known() -> None:
    time = pd.date_range("2010-01-01", periods=365 * 3, freq="D")
    base = 15.0
    vals = base + 5.0 * np.sin(2.0 * np.pi * np.asarray(time.day_of_year) / 365.0)
    sst_series = xr.DataArray(
        np.asarray(vals)[:, None, None],
        dims=["time", "lat", "lon"],
        coords={"time": time, "lat": [0.0], "lon": [0.0]},
    )
    climo = build_climatology(sst_series)

    # fecha de 2024 con doy 15: sst_c = base + 1 °C → anomaly = +1 °C
    sst_new = xr.DataArray(
        np.full((1, 1, 1), base + 1.0, np.float32),
        dims=["time", "lat", "lon"],
        coords={
            "time": [pd.Timestamp("2024-01-15")],
            "lat": [0.0],
            "lon": [0.0],
        },
    )
    anom = sst_anomaly(sst_new, climo)
    clim15 = float(climo.sel(dayofyear=15).values[0, 0])
    assert float(anom.values[0, 0, 0]) == pytest.approx(
        16.0 - clim15, abs=1e-3
    )  # sst_c(2024-01-15)=16.0 = base+1; anomaly = 16.0 - clim(doy=15)


def test_sst_anomaly_absent_when_no_climatology() -> None:
    """Sin climatología (período base [A DEFINIR]), assemble deja sst_anomaly NaN."""
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)
    assert df["sst_anomaly"].isna().all()


def _sample_grid_ds() -> tuple[xr.Dataset, xr.Dataset]:
    """Dataset en grilla común (0.5°) con dims (time, lat, lon).

    Las coordenadas de ``ds`` coinciden exactamente con las del ``grid`` para
    que ``cell_id`` (16 celdas) encaje con las variables (time, lat, lon).
    """
    grid = build_grid(AOIBBox(-60.0, -58.0, -45.0, -43.0), 0.5)
    lon_1d = grid["lon"].values
    lat_1d = grid["lat"].values
    time = pd.date_range("2024-01-15", periods=2)
    n_lat, n_lon = lat_1d.size, lon_1d.size
    sst = np.full((2, n_lat, n_lon), np.nan, dtype=np.float32)
    # campo creciente en lon y lat (no NaN, para tests de rango y gradiente)
    for r in range(n_lat):
        for c in range(n_lon):
            sst[0, r, c] = 12.0 + r + 0.5 * c
            sst[1, r, c] = 11.0 + r + 0.5 * c
    chl = np.full((2, n_lat, n_lon), 0.5, dtype=np.float32)
    for r in range(n_lat):
        for c in range(n_lon):
            chl[0, r, c] = 0.5 + 0.1 * r + 0.05 * c
            chl[1, r, c] = 0.4 + 0.1 * r + 0.05 * c
    ds = xr.Dataset(
        {"sst_c": (("time", "lat", "lon"), sst),
         "chl_a": (("time", "lat", "lon"), chl)},
        coords={"time": time, "lat": lat_1d, "lon": lon_1d},
    )
    return ds, grid


def test_assemble_marine_grid_schema_and_types() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)

    assert list(df.columns) == [
        "cell_id", "date", "lat", "lon", "sst_c", "sst_anomaly",
        "chl_a", "log_chl_a", "thermal_gradient", "depth_m",
        "in_eez", "in_mpa", "qa_valid",
    ]
    assert df["cell_id"].dtype == np.int32
    assert df["qa_valid"].dtype == bool
    assert df["in_eez"].dtype == "boolean"
    assert df["in_mpa"].dtype == "boolean"
    assert df["date"].dt.tz is None
    assert df["sst_c"].dtype == np.float32
    assert df["thermal_gradient"].dtype == np.float32


def test_assemble_marine_grid_cell_id_unique_and_stable() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)
    n_cells = grid["cell_id"].size
    n_dates = ds.sizes["time"]

    for date in df["date"].unique():
        sub = df[df["date"] == date]
        assert sorted(sub["cell_id"].tolist()) == sorted(range(n_cells))
        assert sub["cell_id"].is_unique

    d1 = df[df["date"] == df["date"].unique()[0]].sort_values("cell_id")
    d2 = df[df["date"] == df["date"].unique()[1]].sort_values("cell_id")
    assert np.array_equal(d1["cell_id"].values, d2["cell_id"].values)
    assert len(df) == n_cells * n_dates


def test_assemble_marine_grid_ranges_and_no_critical_nan_when_qa() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)

    qa_ok = df[df["qa_valid"]]
    assert ((qa_ok["sst_c"] >= -2.0) & (qa_ok["sst_c"] <= 35.0)).all()
    assert ((qa_ok["chl_a"] >= 0.01) & (qa_ok["chl_a"] <= 100.0)).all()
    assert qa_ok["sst_c"].notna().all()
    assert qa_ok["chl_a"].notna().all()


def test_assemble_marine_grid_coordinates_within_aoi() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)
    assert (df["lon"] >= -60.0).all() and (df["lon"] <= -58.0).all()
    assert (df["lat"] >= -45.0).all() and (df["lat"] <= -43.0).all()


def test_assemble_marine_grid_in_eez_none_is_null() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)
    assert df["in_eez"].isna().all()
    assert df["in_mpa"].isna().all()


def test_assemble_marine_grid_in_eez_with_polygon() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    square = gpd.GeoDataFrame(
        geometry=[box(-59.5, -44.5, -58.5, -43.5)], crs="EPSG:4326"
    )
    df = assemble_marine_grid(ds, grid, eez=square, climatology=None)

    def _inside(lon: float, lat: float) -> bool:
        return -59.5 <= lon <= -58.5 and -44.5 <= lat <= -43.5

    expected = pd.array(
        [_inside(float(lon), float(lat)) for lon, lat in zip(df["lon"], df["lat"])],
        dtype="boolean",
    )
    # Comparar valores (BooleanArray no expone .index directamente en esta pandas).
    assert df["in_eez"].to_numpy(dtype=object).tolist() == expected.to_numpy(
        dtype=object
    ).tolist()
    assert not df["in_eez"].isna().any()


def test_assemble_marine_grid_log_chl_and_gradient() -> None:
    ds, grid = _sample_grid_ds()
    ds = apply_qa(ds)
    df = assemble_marine_grid(ds, grid, eez=None, climatology=None)
    assert np.allclose(
        df["log_chl_a"].values,
        np.log10(df["chl_a"].values),
        atol=1e-5,
    )
    assert (df["thermal_gradient"] >= 0).all()


def _sample_df() -> pd.DataFrame:
    ds, grid = _sample_grid_ds()
    return assemble_marine_grid(apply_qa(ds), grid, eez=None, climatology=None)


def test_export_parquet_scheme_and_dtypes(tmp_path: Path) -> None:
    df = _sample_df()
    out_dir = tmp_path / "marine_grid"
    write_marine_grid(df, out_dir)

    part_file = next(out_dir.rglob("*.parquet"))
    # date es columna de partición (directorio date=...), no columna interna
    # del archivo Parquet individual.
    assert "date=" in str(part_file.parent)
    schema = pq.read_schema(part_file)
    assert schema.field("cell_id").type == pa.int32()
    assert schema.field("qa_valid").type == pa.bool_()
    assert schema.field("in_eez").type == pa.bool_()
    assert schema.field("in_mpa").type == pa.bool_()

    leído = read_marine_grid(out_dir, dates=[str(df["date"].min().date())])
    assert len(leído) == len(df[df["date"] == df["date"].min()])
    assert pd.api.types.is_bool_dtype(leído["qa_valid"])
    # in_mpa (todas nulas) e in_eez deben leerse como "boolean" (nulable)
    assert leído["in_mpa"].dtype == "boolean"
    assert leído["in_eez"].dtype == "boolean"


def test_read_marine_grid_partition_by_date(tmp_path: Path) -> None:
    df = _sample_df()
    out_dir = tmp_path / "marine_grid2"
    write_marine_grid(df, out_dir)

    dates = sorted(df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    leído = read_marine_grid(out_dir, dates=[dates[0]])
    assert leído["date"].astype(str).str[:10].nunique() == 1
    assert set(leído["date"].astype(str).str[:10].unique()) == {dates[0]}


def test_write_marine_grid_idempotent(tmp_path: Path) -> None:
    """Exportar dos veces el mismo DataFrame no duplica filas (regresión)."""
    df = _sample_df()
    out_dir = tmp_path / "marine_grid_idem"
    write_marine_grid(df, out_dir)
    write_marine_grid(df, out_dir)  # segunda corrida sobre las mismas particiones

    leído = read_marine_grid(out_dir)
    assert len(leído) == len(df), f"esperado {len(df)} filas, se leyó {len(leído)}"
    # (cell_id, date) debe ser único
    assert leído.astype({"date": str}).groupby(["cell_id", "date"]).size().max() == 1

