"""Genera la muestra de datos SINTÉTICA para tests y demo sin credenciales.

Advertencia: los datos generados son 100% sintéticos y quedan etiquetados
como tales (atributo ``sample_is_synthetic=true``). Sirven solo para correr
pytest, el pipeline y la UI en modo desarrollo. NO usar para resultados
científicos ni métricas del dashboard (ver DATA_SOURCES.md > Plan B).

Genera (bajo ``data/sample/``):
- ``sst_synthetic.nc``           TSM sintética en °C (grilla regular, 3 fechas)
- ``chl_synthetic.nc``           Clorofila-a sintética en mg/m³ (misma grilla)
- ``zee_simplified.geojson``     Polígono simplificado de ZEE, SINTÉTICO y sin
                                 valor legal. Reemplazar por la fuente oficial
                                 de la ZEE argentina [A CONFIRMAR].

Uso:
    python -m src.ingestion.make_sample
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Polygon

from src.config import (
    CHL_A_RANGE,
    GRID_RES_DEG,
    SAMPLE_BBOX,
    SAMPLE_CHL_PATH,
    SAMPLE_SST_PATH,
    SAMPLE_ZEE_PATH,
    SST_C_RANGE,
)
from src.preprocessing.clip_aoi import build_cell_centroids

N_DATES = 3
DATES: list[dt.date] = [
    dt.date(2024, 1, 15),
    dt.date(2024, 2, 15),
    dt.date(2024, 3, 15),
]
RNG_SEED = 42

COMMON_ATTRS: dict[str, str] = {
    "sample_is_synthetic": "true",
    "source": "sintético (src/ingestion/make_sample.py)",
    "grid_res_deg": str(GRID_RES_DEG),
    "bbox": str(SAMPLE_BBOX.to_dict()),
    "license": "Synthetic test data - sin valor científico ni legal",
    "processing_date": dt.date.today().isoformat(),
    "note": "Solo para tests/demo. Reemplazar con datos reales "
    "(CMEMS/Nasa OceanColor) al confirmar acceso.",
}


def _seasonal_term(date: dt.date) -> float:
    """Onda anual simple para verano austral (fase en días).

    Enero-marzo es verano austral tardío → inicio de otoño: ligero enfriamiento
    estacional respecto del pico de verano.
    """
    doy = date.timetuple().tm_yday
    return 0.8 * np.cos(2.0 * np.pi * (doy - 15) / 365.25)


def _background_sst(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Fondo de TSM para verano austral: 12–20 °C, gradiente norte-sur.

    Norte (lat ≈ -38 °C) más cálido que sur (lat ≈ -45 °C). Gradiente
    meridional ≈ -0.7 °C/°lat (hacia el sur se enfría) y gradiente zonal
    suave hacia el este.
    """
    return (
        16.0
        + 0.25 * (lon - SAMPLE_BBOX.min_lon)   # +0.25 °C/°lon hacia el este
        - 0.65 * (lat - SAMPLE_BBOX.min_lat)   # -0.65 °C/°lat hacia el sur
    )


def _thermal_front(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Frente diagonal ~shelf break: ±1.5 °C a través de una banda angosta."""
    front_lat = -41.0 + 0.10 * (lon - SAMPLE_BBOX.min_lon + 3.0)
    return 1.5 * np.tanh((lat - front_lat) / 0.7)


def _chl_field(
    lon: np.ndarray,
    lat: np.ndarray,
    date: dt.date,
    rng: np.random.Generator,
) -> np.ndarray:
    """Clorofila-a sintética log-normal con dos núcleos de productividad."""
    doy = date.timetuple().tm_yday
    seasonal = 0.50 + 0.25 * np.sin(2.0 * np.pi * (doy - 80) / 365.25)

    dist_a = (lon + 57.0) ** 2 / 1.2 + (lat + 40.5) ** 2 / 0.8
    dist_b = (lon + 58.8) ** 2 / 0.9 + (lat + 38.6) ** 2 / 0.7
    hotspots = 0.9 * np.exp(-dist_a) + 0.5 * np.exp(-dist_b)

    base = 0.06 * seasonal + 0.02 * (lon - SAMPLE_BBOX.min_lon) + hotspots
    noisy = base * np.exp(rng.normal(0.0, 0.15, size=base.shape))
    return np.clip(noisy, CHL_A_RANGE[0], CHL_A_RANGE[1])


def _centroid_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ejes 1D y grillas 2D de centroides para el bbox de la muestra."""
    lon_2d, lat_2d = build_cell_centroids(SAMPLE_BBOX, GRID_RES_DEG)
    lon_1d = np.unique(np.round(lon_2d[0, :], decimals=6))
    lat_1d = np.unique(np.round(lat_2d[:, 0], decimals=6))
    return lon_1d, lat_1d, lon_2d, lat_2d


def _sst_dataset() -> xr.Dataset:
    """Dataset sintético de TSM (dims: time, lat, lon). Unidades: °C."""
    lon_1d, lat_1d, lon_2d, lat_2d = _centroid_axes()
    rng = np.random.default_rng(RNG_SEED)

    sst = np.empty((N_DATES, lat_1d.size, lon_1d.size), dtype=np.float32)
    for i, date in enumerate(DATES):
        field = (
            _background_sst(lon_2d, lat_2d)
            + _thermal_front(lon_2d, lat_2d)
            + _seasonal_term(date)
            + rng.normal(0.0, 0.05, size=lon_2d.shape)
        )
        sst[i, :, :] = np.clip(field, SST_C_RANGE[0], SST_C_RANGE[1])

    da = xr.DataArray(
        sst,
        dims=["time", "lat", "lon"],
        coords={
            "time": pd.to_datetime(DATES),
            "lat": lat_1d,
            "lon": lon_1d,
        },
        name="sst",
        attrs={
            "units": "Celsius",
            "long_name": "Temperatura superficial del mar (sintética)",
            "valid_min": SST_C_RANGE[0],
            "valid_max": SST_C_RANGE[1],
        },
    )
    return xr.Dataset({"sst": da}, attrs=COMMON_ATTRS)


def _chl_dataset() -> xr.Dataset:
    """Dataset sintético de clorofila-a (dims: time, lat, lon). mg/m³."""
    lon_1d, lat_1d, lon_2d, lat_2d = _centroid_axes()
    rng = np.random.default_rng(RNG_SEED)

    chl = np.empty((N_DATES, lat_1d.size, lon_1d.size), dtype=np.float32)
    for i, date in enumerate(DATES):
        chl[i, :, :] = _chl_field(lon_2d, lat_2d, date, rng)

    da = xr.DataArray(
        chl,
        dims=["time", "lat", "lon"],
        coords={
            "time": pd.to_datetime(DATES),
            "lat": lat_1d,
            "lon": lon_1d,
        },
        name="chl_a",
        attrs={
            "units": "mg m-3",
            "long_name": "Clorofila-a (sintética)",
            "valid_min": CHL_A_RANGE[0],
            "valid_max": CHL_A_RANGE[1],
        },
    )
    return xr.Dataset({"chl_a": da}, attrs=COMMON_ATTRS)


def _zee_gdf() -> gpd.GeoDataFrame:
    """Polígono SINTÉTICO y simplificado de ZEE, solo para tests/demo."""
    coords = [
        (-60.0, -38.0),
        (-59.4, -38.15),
        (-58.6, -39.1),
        (-57.6, -39.6),
        (-56.6, -40.6),
        (-55.7, -42.0),
        (-55.0, -43.4),
        (-54.7, -44.2),
        (-54.6, -45.0),
        (-60.0, -45.0),
    ]
    return gpd.GeoDataFrame(
        {
            "id": ["zee_arg_simplified"],
            "name": ["ZEE Argentina (simplificada - SINTÉTICA)"],
            "synthetic": ["true"],
            "description": [
                (
                    "Polígono sintético solo para tests/demo, sin valor legal. "
                    "Reemplazar por la fuente oficial [A CONFIRMAR] "
                    "(IGN/Cancillería/Marine Regions)."
                ),
            ],
        },
        geometry=[Polygon(coords)],
        crs="EPSG:4326",
    )


def _write_netcdf(ds: xr.Dataset, path: Path) -> None:
    """Escribe NetCDF con compresión; prueba netCDF4 y cae a h5netcdf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {name: {"zlib": True, "complevel": 4} for name in ds.data_vars}
    last_exc: Exception | None = None
    for engine in ("netcdf4", "h5netcdf"):
        try:
            ds.to_netcdf(path, engine=engine, encoding=encoding)
            return
        except (ImportError, OSError, ValueError) as exc:
            last_exc = exc
            path.unlink(missing_ok=True)
    raise RuntimeError(
        "No se pudo escribir NetCDF (probados: netcdf4 y h5netcdf)."
    ) from last_exc


def generate_sample() -> dict[str, Path]:
    """Genera la muestra sintética y retorna las rutas generadas."""
    paths = {
        "sst": SAMPLE_SST_PATH,
        "chl": SAMPLE_CHL_PATH,
        "zee": SAMPLE_ZEE_PATH,
    }
    _write_netcdf(_sst_dataset(), paths["sst"])
    _write_netcdf(_chl_dataset(), paths["chl"])
    paths["zee"].parent.mkdir(parents=True, exist_ok=True)
    _zee_gdf().to_file(paths["zee"], driver="GeoJSON")
    return paths


def main() -> None:
    """CLI: regenera la muestra sintética en data/sample/."""
    generated = generate_sample()
    for name, path in generated.items():
        size_kb = path.stat().st_size / 1024
        print(f"{name:>4} -> {path} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()

