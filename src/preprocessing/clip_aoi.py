"""Recorte al AOI y validación contra el polígono de la ZEE (Fase 1).

El recorte por bounding box es solo un *prefiltro rápido*: la validez final
de una celda la define el polígono oficial de la ZEE argentina (+ plataforma
continental extendida).

Estado del polígono oficial:
    Fuente oficial [A CONFIRMAR] (IGN / Cancillería / Marine Regions...).
    Mientras no exista, ``cells_within_eez`` acepta ``eez=None`` y devuelve
    ``in_eez`` sin valor (con warning). Para tests/demo hay un polígono
    SINTÉTICO y simplificado en ``data/sample/zee_simplified.geojson``
    (sin valor legal).

Referencias espaciales:
    - EPSG:4326 para almacenamiento, validación y visualización.
    - Las geometrías de entrada se reproyectan a EPSG:4326 si hace falta.
    - Distancias y gradientes NO se calculan acá (features, geodésico).
"""

from __future__ import annotations

import logging
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.ops import unary_union

from src.config import GRID_RES_DEG, TARGET_CRS, AOIBBox

logger = logging.getLogger(__name__)


def clip_to_aoi(ds: xr.Dataset, bbox: AOIBBox) -> xr.Dataset:
    """Recorta un ``xr.Dataset`` al bounding box de trabajo.

    Requiere coordenadas 1D ``lon``/``lat`` en grados (EPSG:4326); si el
    dataset tiene una dimensión temporal (``time``), se conserva intacta.

    Parámetros
    ----------
    ds : xr.Dataset
        Dataset con coordenadas ``lon`` y ``lat`` 1D en grados.
    bbox : AOIBBox
        Caja de trabajo (prefiltro rápido, sin validez legal).

    Retorna
    -------
    xr.Dataset
        Subdataset con las celdas cuyo centroide cae dentro del bbox.
    """
    if "lon" not in ds.coords or "lat" not in ds.coords:
        raise ValueError("Se requieren coordenadas 'lon' y 'lat' (EPSG:4326).")
    if ds["lon"].ndim != 1 or ds["lat"].ndim != 1:
        raise NotImplementedError(
            "El clip con coordenadas 2D todavía no está soportado [A CONFIRMAR]."
        )
    return ds.sel(
        lon=slice(bbox.min_lon, bbox.max_lon),
        lat=slice(bbox.min_lat, bbox.max_lat),
    )


def build_cell_centroids(
    bbox: AOIBBox, res_deg: float = GRID_RES_DEG
) -> tuple[np.ndarray, np.ndarray]:
    """Centroides de una grilla regular que cubre ``bbox``.

    Los centroides empiezan en ``min + res/2`` (celdas centradas en el bbox)
    y avanzan cada ``res_deg`` grados. Retorna ``(lon_2d, lat_2d)`` con forma
    ``(n_lat, n_lon)`` en grados EPSG:4326.

    Nota: ``cell_id`` y el diccionario de grilla estable se consolidan en
    ``src/preprocessing/clean_grid.py`` (Fase 2).

    Parámetros
    ----------
    bbox : AOIBBox
        Caja de trabajo en grados decimales.
    res_deg : float
        Resolución de la grilla en grados (> 0); por defecto ``GRID_RES_DEG``.

    Retorna
    -------
    tuple[np.ndarray, np.ndarray]
        Arrays 2D de longitudes y latitudes de los centroides de cada celda.
    """
    if res_deg <= 0.0:
        raise ValueError(f"res_deg debe ser > 0, se recibió {res_deg!r}")

    tol = res_deg * 1e-3
    lon_centers = np.arange(bbox.min_lon + res_deg / 2, bbox.max_lon + tol, res_deg)
    lat_centers = np.arange(bbox.min_lat + res_deg / 2, bbox.max_lat + tol, res_deg)

    lon_centers = lon_centers[
        (lon_centers >= bbox.min_lon - tol) & (lon_centers <= bbox.max_lon + tol)
    ]
    lat_centers = lat_centers[
        (lat_centers >= bbox.min_lat - tol) & (lat_centers <= bbox.max_lat + tol)
    ]

    lon_2d, lat_2d = np.meshgrid(lon_centers, lat_centers)
    return lon_2d, lat_2d


def cells_within_eez(
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    eez: gpd.GeoDataFrame | gpd.GeoSeries | None = None,
) -> pd.DataFrame:
    """Marca cada celda como dentro/fuera del polígono de la ZEE.

    Parámetros
    ----------
    lon_2d, lat_2d : np.ndarray
        Arrays 2D de centroides en grados (EPSG:4326), misma forma.
    eez : gpd.GeoDataFrame | gpd.GeoSeries | None
        Polígono(s) de la ZEE. Si la CRS no es EPSG:4326 se reproyecta.
        Si es ``None``: ``in_eez`` queda con todos ``None`` y se emite un
        warning (polígono oficial pendiente [A CONFIRMAR]).

    Retorna
    -------
    pd.DataFrame
        Columnas ``lon``, ``lat`` (EPSG:4326) y ``in_eez`` como ``boolean``
        nulable de pandas (True/False/``pd.NA``) para que Parquet guarde los
        tres estados correctamente.
    """
    lon = np.asarray(lon_2d, dtype=float).ravel()
    lat = np.asarray(lat_2d, dtype=float).ravel()
    if lon.size != lat.size:
        raise ValueError("lon_2d y lat_2d deben tener la misma forma.")

    df = pd.DataFrame({"lon": lon, "lat": lat})

    if eez is None:
        warnings.warn(
            "Polígono oficial de la ZEE pendiente [A CONFIRMAR]; 'in_eez' queda "
            "sin valor. Usar data/sample/zee_simplified.geojson solo para "
            "tests/demo (sin valor legal).",
            stacklevel=2,
        )
        df["in_eez"] = pd.array([None] * len(df), dtype="boolean")
        return df

    geom_4326 = _as_4326_geometry(eez)
    union = unary_union(list(geom_4326))
    pts_gs = gpd.GeoSeries(
        gpd.points_from_xy(df["lon"], df["lat"]), crs=TARGET_CRS
    )
    # covers: la unión cubre cada punto (incluye puntos sobre el borde).
    inside = np.asarray(
        gpd.GeoSeries([union] * len(pts_gs), crs=TARGET_CRS).covers(pts_gs)
    )
    df["in_eez"] = pd.array(inside, dtype="boolean")

    return df


def _as_4326_geometry(
    eez: gpd.GeoDataFrame | gpd.GeoSeries,
) -> gpd.GeoSeries:
    """Normaliza la geometría de la ZEE a un GeoSeries en EPSG:4326."""
    if isinstance(eez, gpd.GeoDataFrame):
        geom, crs = eez.geometry, eez.crs
    elif isinstance(eez, gpd.GeoSeries):
        geom, crs = eez, eez.crs
    else:
        raise TypeError("'eez' debe ser GeoDataFrame, GeoSeries o None.")

    if crs is None:
        warnings.warn(
            "ZEE sin CRS definido; se asume EPSG:4326.",
            stacklevel=3,
        )
    elif crs.to_string() != TARGET_CRS:
        logger.info("ZEE en %s; reproyectando a %s.", crs.to_string(), TARGET_CRS)
        geom = geom.to_crs(TARGET_CRS)

    return geom
