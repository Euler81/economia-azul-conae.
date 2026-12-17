"""Features oceánicas (Fase 2): log_chl_a, thermal_gradient, climatología, anomalías.

Referencias: ARCHITECTURE.md §3.1 (esquema) y §5 (climatología); AGENTS.md §6.

Unidades y convenciones:
- ``sst_c``: °C; ``chl_a``: mg/m³; ``log_chl_a = log10(chl_a)``; lat/lon en grados.
- ``thermal_gradient``: °C/km geodésico (AGENTS.md §6): dx = R·cos(lat)·Δlon,
  dy = R·Δlat con R = R_EARTH_KM = 6371 km. Nunca dividir por grados.
- ``sst_anomaly``: °C, desvío vs. climatología del día del año (ARCHITECTURE §5).
  El período base de climatología está [A DEFINIR].
- ``depth_m`` (GEBCO) e ``in_mpa`` (AMP): sin fuente confirmada [A CONFIRMAR];
  se exportan como columnas nulas hasta confirmar fuente (AGENTS.md).
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from src.config import R_EARTH_KM
from src.preprocessing.clip_aoi import cells_within_eez

DEG_TO_RAD: float = np.pi / 180.0
# ARCHITECTURE §5: climatología robusta requiere series largas (ideal ≥ 10 años).
MIN_YEARS_FOR_CLIMATOLOGY: int = 10

# Orden y unidades del esquema ARCHITECTURE.md §3.1
MARINE_GRID_COLUMNS: list[str] = [
    "cell_id",
    "date",
    "lat",
    "lon",
    "sst_c",
    "sst_anomaly",
    "chl_a",
    "log_chl_a",
    "thermal_gradient",
    "depth_m",
    "in_eez",
    "in_mpa",
    "qa_valid",
]
COLUMN_UNITS: dict[str, str] = {
    "cell_id": "int32",
    "date": "fecha UTC (date32)",
    "lat": "grados (EPSG:4326)",
    "lon": "grados (EPSG:4326)",
    "sst_c": "°C",
    "sst_anomaly": "°C",
    "chl_a": "mg m-3",
    "log_chl_a": "log10(mg m-3)",
    "thermal_gradient": "°C km-1",
    "depth_m": "m (negativo bajo el nivel del mar)",
    "in_eez": "bool (nulable)",
    "in_mpa": "bool (nulable)",
    "qa_valid": "bool",
}


def log_chl_a(chl_a: np.ndarray) -> np.ndarray:
    """``log10(chl_a)`` (float32). ``chl_a <= 0`` → NaN (evita log(0)).

    La clorofila-a es log-normal (AGENTS.md §6 > Datos): esta transformación
    es la que se usa para estadísticas y modelos.
    """
    chl = np.asarray(chl_a, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(chl > 0, np.log10(chl), np.nan)
    return out.astype(np.float32)


def thermal_gradient(
    sst_c: np.ndarray, lon_1d: np.ndarray, lat_1d: np.ndarray
) -> np.ndarray:
    """Magnitud del gradiente térmico en °C/km (geodésico, float32).

    Parámetros
    ----------
    sst_c : np.ndarray
        Campo 2D (lat, lon) en °C sobre la grilla común.
    lon_1d, lat_1d : np.ndarray
        Ejes de coordenadas en grados decimales (EPSG:4326).

    Fórmula (AGENTS.md §6 > CRS):
        dT/dx = (dT/dlon) / (R·cos(lat)·Δlon_rad)
        dT/dy = (dT/dlat) / (R·Δlat_rad)
        magnitud = hypot(dT/dx, dT/dy), con R = 6371 km.

    Nunca se divide por grados: se convierte a km con la geometría esférica.
    """
    sst = np.asarray(sst_c, dtype=float)
    lon = np.asarray(lon_1d, dtype=float)
    lat = np.asarray(lat_1d, dtype=float)
    if sst.ndim != 2:
        raise ValueError("sst_c debe ser 2D (lat, lon).")
    if sst.shape != (lat.size, lon.size):
        raise ValueError("La forma de sst_c no coincide con lon_1d/lat_1d.")

    dT_dlat, dT_dlon = np.gradient(sst, lat, lon)
    lat_rad = np.radians(lat)[:, None]
    dx_km = R_EARTH_KM * DEG_TO_RAD * np.cos(lat_rad)  # km por ° de longitud
    dy_km = R_EARTH_KM * DEG_TO_RAD  # km por ° de latitud
    grad_x = dT_dlon / dx_km
    grad_y = dT_dlat / dy_km
    return np.hypot(grad_x, grad_y).astype(np.float32)


def build_climatology(sst_series: xr.DataArray) -> xr.DataArray:
    """Climatología de TSM por día del año y celda (ARCHITECTURE §5).

    Parámetros
    ----------
    sst_series : xr.DataArray
        Serie con dims ``(time, lat, lon)`` y coordenada ``time``.

    Retorna
    -------
    xr.DataArray
        Media histórica por ``dayofyear`` (1–366); los doy sin datos quedan NaN.

    El período base oficial está [A DEFINIR]. Si la serie tiene menos de
    ``MIN_YEARS_FOR_CLIMATOLOGY`` años se emite un warning de robustez.
    """
    time = sst_series["time"]
    years = time.dt.year
    n_years = int(years.max().values) - int(years.min().values) + 1
    if n_years < MIN_YEARS_FOR_CLIMATOLOGY:
        warnings.warn(
            f"Serie de {n_years} año(s) < {MIN_YEARS_FOR_CLIMATOLOGY}: "
            "climatología poco robusta. Período base oficial [A DEFINIR].",
            stacklevel=2,
        )

    climo = sst_series.groupby("time.day_of_year").mean("time")
    return climo.rename({"day_of_year": "dayofyear"}).reindex(
        {"dayofyear": np.arange(1, 367)}
    )


def sst_anomaly(sst_c: xr.DataArray, climatology: xr.DataArray) -> xr.DataArray:
    """``sst_anomaly = sst_c − climatología(día del año, celda)`` en °C.

    ``climatology``: DataArray con dim ``(dayofyear, lat, lon)`` como el que
    devuelve :func:`build_climatology`. Si el doy no tiene climatología (NaN),
    la anomalía queda NaN (no se inventan valores).
    """
    doy = sst_c["time"].dt.day_of_year.values
    climo_t = climatology.sel(dayofyear=doy).rename({"dayofyear": "time"})
    climo_t = climo_t.assign_coords(time=sst_c["time"].values)
    return (sst_c - climo_t).assign_attrs(units="Celsius")


def assemble_marine_grid(
    ds: xr.Dataset,
    grid: xr.Dataset,
    eez: gpd.GeoDataFrame | gpd.GeoSeries | None = None,
    climatology: xr.DataArray | None = None,
) -> pd.DataFrame:
    """Construye la tabla ``marine_grid`` (esquema ARCHITECTURE §3.1).

    Parámetros
    ----------
    ds : xr.Dataset
        Dataset en grilla común con dims ``(time, lat, lon)`` y vars
        ``sst_c`` (float32, °C), ``chl_a`` (float32, mg/m³) y ``qa_valid`` (bool).
    grid : xr.Dataset
        Salida de ``build_grid`` con ``cell_id``, ``lon_2d`` y ``lat_2d``.
    eez : opcional
        Polígono(s) de ZEE. Si es ``None``, ``in_eez`` queda nulo [A CONFIRMAR].
    climatology : opcional
        Climatología por doy. Si es ``None``, ``sst_anomaly`` queda NaN
        (período base [A DEFINIR]).

    Notas
    -----
    - ``depth_m`` (GEBCO) e ``in_mpa`` (AMP) quedan nulos [A CONFIRMAR]:
      sin fuente confirmada no se inventan valores (AGENTS.md).
    - ``in_eez``: True/False con polígono; nunca se asume True por defecto.
    """
    required = {"sst_c", "chl_a", "qa_valid"}
    missing = required - set(ds.data_vars)
    if missing:
        raise KeyError(f"Faltan variables en ds: {sorted(missing)}")

    lon_1d = ds["lon"].values
    lat_1d = ds["lat"].values
    lon_2d = grid["lon_2d"].values
    lat_2d = grid["lat_2d"].values
    cell_id = np.asarray(grid["cell_id"].values, dtype=np.int32)
    if cell_id.shape != lon_2d.shape:
        raise ValueError("grid['cell_id'] no coincide con lon_2d/lat_2d.")
    n_pix = cell_id.size

    # in_eez: no depende de la fecha → se calcula una vez sobre la grilla.
    eez_df = cells_within_eez(lon_2d, lat_2d, eez)
    in_eez = pd.array(eez_df["in_eez"].to_numpy(), dtype="boolean")

    anomaly_da = (
        sst_anomaly(ds["sst_c"], climatology) if climatology is not None else None
    )

    frames: list[pd.DataFrame] = []
    dates = ds["time"].values
    for i, date in enumerate(dates):
        sst_2d = np.asarray(ds["sst_c"].isel(time=i).values, dtype=np.float32)
        chl = np.asarray(ds["chl_a"].isel(time=i).values, dtype=np.float32).ravel()
        qa = np.asarray(ds["qa_valid"].isel(time=i).values, dtype=bool).ravel()
        anom = (
            np.asarray(anomaly_da.isel(time=i).values, dtype=np.float32).ravel()
            if anomaly_da is not None
            else np.full(n_pix, np.nan, dtype=np.float32)
        )
        frames.append(
            pd.DataFrame(
                {
                    "cell_id": cell_id.ravel(),
                    "date": np.full(n_pix, np.datetime64(date)),
                    "lat": lat_2d.ravel().astype(np.float64),
                    "lon": lon_2d.ravel().astype(np.float64),
                    "sst_c": sst_2d.ravel(),
                    "sst_anomaly": anom,
                    "chl_a": chl,
                    "log_chl_a": log_chl_a(chl),
                    "thermal_gradient": thermal_gradient(
                        sst_2d, lon_1d, lat_1d
                    ).ravel(),
                    "depth_m": np.full(n_pix, np.nan, dtype=np.float32),
                    "in_eez": in_eez,
                    "in_mpa": pd.array([pd.NA] * n_pix, dtype="boolean"),
                    "qa_valid": qa,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[MARINE_GRID_COLUMNS]
