"""Grilla común, remuestreo y control de calidad (Fase 2).

Referencias: ARCHITECTURE.md §2 (grilla común y ``cell_id``) y §6
(validación); AGENTS.md §6 (CRS y rangos físicos).

Unidades y umbrales de QA:
- ``lon``/``lat`` en grados decimales, EPSG:4326 (almacenamiento/visualización).
- ``sst_c`` en °C, rango válido SST_C_RANGE = [-2, 35] °C.
- ``chl_a`` en mg/m³, rango válido CHL_A_RANGE = [0.01, 100] mg/m³.
- Máscaras de tierra/nube: si la muestra/las fuentes las traen, se pasan por
  nombre (la muestra sintética de ``data/sample/`` no las incluye).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from src.config import CHL_A_RANGE, GRID_RES_DEG, SST_C_RANGE, AOIBBox
from src.preprocessing.clip_aoi import build_cell_centroids

# Variables QA "críticas": deben estar en rango físico y sin NaN para qa_valid.
CRITICAL_QA_VARS: tuple[str, ...] = ("sst_c", "chl_a")


def build_grid(bbox: AOIBBox, res_deg: float = GRID_RES_DEG) -> xr.Dataset:
    """Grilla común 2D con ``cell_id`` estable entre fechas.

    ``cell_id`` (int32) = ``row * n_cols + col`` (ARCHITECTURE §2). Las filas
    van de lat mínima a máxima y las columnas de lon mínima a máxima, por lo
    que el mismo bbox + resolución genera siempre los mismos ``cell_id``.

    Retorna un Dataset con coords 1D ``lon``/``lat`` (grados EPSG:4326) y
    variables 2D ``lon_2d``, ``lat_2d`` y ``cell_id`` (int32).
    """
    lon_2d, lat_2d = build_cell_centroids(bbox, res_deg)
    lon = np.unique(np.round(lon_2d[0, :], decimals=6))
    lat = np.unique(np.round(lat_2d[:, 0], decimals=6))
    n_lat, n_lon = lat_2d.shape
    rows = np.arange(n_lat, dtype=np.int32)[:, None]
    cols = np.arange(n_lon, dtype=np.int32)[None, :]
    cell_id = rows * n_lon + cols  # int32

    return xr.Dataset(
        data_vars={
            "lon_2d": (("lat", "lon"), lon_2d),
            "lat_2d": (("lat", "lon"), lat_2d),
            "cell_id": (("lat", "lon"), cell_id),
        },
        coords={"lon": lon, "lat": lat},
        attrs={
            "grid_res_deg": str(res_deg),
            "crs": "EPSG:4326",
            "cell_id_formula": "row * n_cols + col",
        },
    )


def resample_continuous_to_grid(
    da: xr.DataArray, lon_target: np.ndarray, lat_target: np.ndarray
) -> xr.DataArray:
    """Remuestrea una variable continua a la grilla común (promedio de bloque).

    Casos:
    - Grilla nativa == objetivo → devuelve ``da`` sin cambios.
    - Misma resolución pero distinta extensión (p. ej. un recorte dentro del
      AOI) → cada celda nativa se coloca en su posición de la grilla común
      (nearest exacto); las celdas objetivo fuera de la cobertura nativa
      quedan NaN. No se inventan valores fuera de la cobertura del sensor.
    - Grilla objetivo más gruesa por un factor entero → promedio por bloque
      (``coarsen``), el caso "promedio para continuos" de ARCHITECTURE §2.
    - Otros casos (p. ej. objetivo más fina que la nativa) → ``NotImplementedError``
      [A CONFIRMAR]: no hay consigna oficial de interpolación.

    Unidades: se preservan (``sst_c`` en °C, ``chl_a`` en mg/m³).
    """
    try:
        same = np.allclose(da["lon"], lon_target, atol=1e-9) and np.allclose(
            da["lat"], lat_target, atol=1e-9
        )
    except ValueError:
        same = False  # tamaños distintos: no son iguales
    if same:
        return da

    if _same_resolution(
        np.asarray(da["lon"]), np.asarray(da["lat"]), lon_target, lat_target
    ):
        return _reindex_same_res(da, lon_target, lat_target)

    lon_factor = _integer_factor(np.asarray(da["lon"]), lon_target)
    lat_factor = _integer_factor(np.asarray(da["lat"]), lat_target)
    if lon_factor is None or lat_factor is None:
        raise NotImplementedError(
            "Remuestreo general no soportado [A CONFIRMAR]: se requiere que la "
            "grilla objetivo sea un múltiplo entero más grueso de la nativa."
        )
    return da.coarsen(lon=lon_factor, lat=lat_factor, boundary="trim").mean()


def resample_mask_to_grid(
    da: xr.DataArray, lon_target: np.ndarray, lat_target: np.ndarray
) -> xr.DataArray:
    """Remuestrea una máscara (0/1 o booleana) a la grilla común (nearest).

    - Grilla nativa == objetivo → devuelve ``da``.
    - Misma resolución, distinta extensión → posicionamiento exacto con NaN
      fuera de la cobertura nativa (igual que las variables continuas).
    - Distinta resolución → ``reindex(method='nearest')`` por eje; fuera del
      rango nativo queda NaN.
    """
    try:
        same = np.allclose(da["lon"], lon_target, atol=1e-9) and np.allclose(
            da["lat"], lat_target, atol=1e-9
        )
    except ValueError:
        same = False
    if same:
        return da
    if _same_resolution(
        np.asarray(da["lon"]), np.asarray(da["lat"]), lon_target, lat_target
    ):
        return _reindex_same_res(da, lon_target, lat_target)
    return da.reindex(lon=lon_target, method="nearest").reindex(
        lat=lat_target, method="nearest"
    )


def to_common_grid(
    ds: xr.Dataset,
    grid: xr.Dataset,
    continuous_vars: tuple[str, ...] = ("sst_c", "chl_a"),
    mask_vars: tuple[str, ...] = (),
) -> xr.Dataset:
    """Remuestrea variables del dataset a la grilla común de ``grid``.

    Las variables continuas se promedian por bloque; las máscaras se
    remuestrean con nearest. Se conserva la dimensión temporal si existe.
    """
    lon = grid["lon"].values
    lat = grid["lat"].values
    data_vars: dict[str, xr.DataArray] = {}
    for name in continuous_vars:
        if name not in ds:
            raise KeyError(f"Variable continua requerida ausente: {name}")
        data_vars[name] = resample_continuous_to_grid(ds[name], lon, lat)
    for name in mask_vars:
        if name in ds:
            data_vars[name] = resample_mask_to_grid(ds[name], lon, lat)

    out = xr.Dataset(data_vars=data_vars)
    out = out.assign_coords({"lon": lon, "lat": lat})
    if "time" in ds.coords:
        out = out.assign_coords(time=ds["time"])
    return out


def apply_qa(
    ds: xr.Dataset,
    land_mask_var: str | None = None,
    cloud_mask_var: str | None = None,
) -> xr.Dataset:
    """Marca ``qa_valid`` por celda/fecha según QA (AGENTS.md §6 > Datos).

    ``qa_valid`` = True si ``sst_c`` y ``chl_a`` están dentro de sus rangos
    físicos, no son NaN, y (si existen) las máscaras de tierra/nube valen 0.
    La muestra sintética no trae máscaras: se activan por nombre cuando las
    fuentes reales las provean [A CONFIRMAR].
    """
    out = ds.copy(deep=False)
    sst_ok = (out["sst_c"] >= SST_C_RANGE[0]) & (out["sst_c"] <= SST_C_RANGE[1])
    chl_ok = (out["chl_a"] >= CHL_A_RANGE[0]) & (out["chl_a"] <= CHL_A_RANGE[1])
    valid = sst_ok & chl_ok & out["sst_c"].notnull() & out["chl_a"].notnull()
    for name in (land_mask_var, cloud_mask_var):
        if name is not None and name in out:
            valid = valid & (out[name] == 0)
    out = out.assign(qa_valid=valid)
    out["qa_valid"].attrs["description"] = (
        "Pasó QA: rangos físicos y sin NaN en sst_c/chl_a; sin máscaras de "
        "tierra/nube activas (si existieran)."
    )
    return out


def coverage_stats(
    df: pd.DataFrame,
    date_col: str = "date",
    valid_col: str = "qa_valid",
    data_cols: tuple[str, ...] = ("sst_c", "chl_a"),
) -> pd.DataFrame:
    """Porcentaje de celdas válidas por fecha (trazabilidad, DATA_SOURCES.md).

    ``n_total`` = celdas con alguna observación en ``data_cols`` (cobertura
    real del sensor; evita que las celdas fuera de la extensión del dato se
    cuenten como "inválidas"). ``pct_valid`` = 100 · n_valid / n_total.

    Retorna columnas ``date``, ``n_valid``, ``n_total`` y ``pct_valid`` (%).
    """
    has_data = pd.Series(False, index=df.index)
    for col in data_cols:
        if col in df:
            has_data = has_data | df[col].notna()

    tmp = df.assign(_has_data=has_data)
    grouped = tmp.groupby(date_col)
    out = pd.DataFrame(
        {
            "n_valid": grouped[valid_col].sum(),
            "n_total": grouped["_has_data"].sum(),
        }
    )
    out["pct_valid"] = 100.0 * out["n_valid"] / out["n_total"]
    return out.reset_index()


def _same_resolution(
    src_lon: np.ndarray, src_lat: np.ndarray, tgt_lon: np.ndarray, tgt_lat: np.ndarray
) -> bool:
    """True si ambas grillas son regulares y con la misma resolución (0.05° etc.)."""
    for axis in (src_lon, src_lat, tgt_lon, tgt_lat):
        if axis.size < 2:
            return False
    src_lon_res = np.diff(src_lon)
    src_lat_res = np.diff(src_lat)
    tgt_lon_res = np.diff(tgt_lon)
    tgt_lat_res = np.diff(tgt_lat)
    return (
        np.allclose(src_lon_res, src_lon_res[0])
        and np.allclose(src_lat_res, src_lat_res[0])
        and np.allclose(tgt_lon_res, tgt_lon_res[0])
        and np.allclose(tgt_lat_res, tgt_lat_res[0])
        and np.isclose(src_lon_res[0], tgt_lon_res[0])
        and np.isclose(src_lat_res[0], tgt_lat_res[0])
    )


def _reindex_same_res(
    da: xr.DataArray, lon_target: np.ndarray, lat_target: np.ndarray
) -> xr.DataArray:
    """Posiciona una variable en la grilla común a la misma resolución.

    Usa nearest (las coords nativas están alineadas con la grilla objetivo) y
    luego enmascara a NaN las celdas objetivo que no existen en la cobertura
    nativa (no se extrapola).
    """
    native_lon = np.asarray(da["lon"])
    native_lat = np.asarray(da["lat"])
    lon_keep = np.array(
        [np.any(np.isclose(native_lon, v, atol=1e-9)) for v in lon_target]
    )
    lat_keep = np.array(
        [np.any(np.isclose(native_lat, v, atol=1e-9)) for v in lat_target]
    )
    out = da.reindex(lon=lon_target, method="nearest").reindex(
        lat=lat_target, method="nearest"
    )
    keep_2d = np.outer(lat_keep, lon_keep)  # (n_lat, n_lon)
    return out.where(keep_2d, other=np.nan)


def _integer_factor(src: np.ndarray, dst: np.ndarray) -> int | None:
    """Factor entero si ``dst`` es cada k-ésimo centroide de ``src``."""
    if src.size < 2 or dst.size < 2:
        return None
    src_res = np.diff(src)
    dst_res = np.diff(dst)
    if not (np.allclose(src_res, src_res[0]) and np.allclose(dst_res, dst_res[0])):
        return None
    k = dst_res[0] / src_res[0]
    if k < 1 or not np.isclose(k, round(k)):
        return None
    k = round(k)
    for value in dst:
        if not np.any(np.isclose(src, value, atol=src_res[0] / 2)):
            return None
    return k

