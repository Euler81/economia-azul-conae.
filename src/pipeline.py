"""Pipeline batch: ingesta → preprocesamiento → features → exportación (Fase 2).

Uso:
    python -m src.pipeline --source sample [--out-dir data/processed/marine_grid]

- ``--source sample``: corre con los datos SINTÉTICOS de ``data/sample/``
  (etiquetados como tales, sin valor científico) y con el polígono de ZEE
  también sintético (sin valor legal).
- ``--source remote``: requiere credenciales y fuentes confirmadas
  [A CONFIRMAR] (ver DATA_SOURCES.md).

Etapas: ingesta (muestra) → recorte AOI → grilla común (GRID_RES_DEG) →
QA (rangos físicos, ``qa_valid``) → features → exportación Parquet.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import xarray as xr

from src.config import (
    AOI,
    GRID_RES_DEG,
    MARINE_GRID_DIR,
    SAMPLE_CHL_PATH,
    SAMPLE_SST_PATH,
    SAMPLE_ZEE_PATH,
    AOIBBox,
)
from src.export import write_marine_grid
from src.features.ocean_features import assemble_marine_grid
from src.preprocessing.clean_grid import (
    apply_qa,
    build_grid,
    coverage_stats,
    to_common_grid,
)
from src.preprocessing.clip_aoi import clip_to_aoi

logger = logging.getLogger(__name__)


def _load_sample() -> xr.Dataset:
    """Carga TSM y clorofila de data/sample/ y las fusiona (muestra sintética)."""
    sst = xr.open_dataset(SAMPLE_SST_PATH)
    chl = xr.open_dataset(SAMPLE_CHL_PATH)
    ds = xr.merge([sst, chl]).rename({"sst": "sst_c"})
    logger.info(
        "Muestra sintética cargada: %d fecha(s), grilla %s°.",
        ds.sizes["time"],
        GRID_RES_DEG,
    )
    return ds


def _load_sample_eez() -> gpd.GeoDataFrame | None:
    """Polígono SINTÉTICO de ZEE de data/sample/ (solo demo/tests).

    Siempre emite el warning de modo sintético cuando se llama, para que el
    mensaje sea independiente de si el archivo GeoJSON ya existe o no.
    """
    logger.warning(
        "Usando ZEE SINTÉTICA de data/sample/ (sin valor legal) [A CONFIRMAR]."
    )
    if not SAMPLE_ZEE_PATH.is_file():
        logger.warning(
            "Archivo data/sample/zee_simplified.geojson no encontrado; "
            "'in_eez' quedará nulo. Generar con: python -m src.ingestion.make_sample"
        )
        return None
    eez = gpd.read_file(SAMPLE_ZEE_PATH)
    return eez


def run(
    source: str = "sample",
    out_dir: str | Path = MARINE_GRID_DIR,
    use_sample_eez: bool = True,
    bbox: AOIBBox | None = None,
) -> dict:
    """Ejecuta el pipeline completo y devuelve un resumen.

    ``bbox``: bounding box de la grilla común (por defecto el AOI de config).
    """
    if source != "sample":
        raise NotImplementedError(
            "source='remote' requiere credenciales y fuentes confirmadas "
            "[A CONFIRMAR] (ver DATA_SOURCES.md)."
        )

    bbox = bbox if bbox is not None else AOI
    ds = clip_to_aoi(_load_sample(), bbox)
    grid = build_grid(bbox, GRID_RES_DEG)
    ds_grid = to_common_grid(ds, grid, continuous_vars=("sst_c", "chl_a"))
    ds_grid = apply_qa(ds_grid)

    # Climatología: la muestra tiene pocas fechas → no hay climatología real.
    climo = None
    logger.warning(
        "Climatología no disponible con %d fecha(s); sst_anomaly queda NaN. "
        "Período base [A DEFINIR].",
        ds_grid.sizes["time"],
    )

    eez = _load_sample_eez() if use_sample_eez else None
    df = assemble_marine_grid(ds_grid, grid, eez=eez, climatology=climo)

    stats = coverage_stats(df)
    for row in stats.itertuples(index=False):
        logger.info(
            "Fecha %s: %d/%d celdas válidas (%.2f%%)",
            row.date.date(),
            row.n_valid,
            row.n_total,
            row.pct_valid,
        )

    write_marine_grid(df, out_dir)
    logger.info(
        "marine_grid exportado en %s (%d filas, %d fechas).",
        out_dir,
        len(df),
        df["date"].nunique(),
    )
    return {"df": df, "coverage": stats, "out_dir": Path(out_dir)}


def main(argv: list[str] | None = None) -> None:
    """CLI del pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["sample", "remote"], default="sample")
    parser.add_argument("--out-dir", default=str(MARINE_GRID_DIR))
    parser.add_argument(
        "--no-eez",
        action="store_true",
        help="No usar el polígono sintético de ZEE (in_eez quedará nulo).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run(
        source=args.source,
        out_dir=args.out_dir,
        use_sample_eez=not args.no_eez,
    )


if __name__ == "__main__":
    main()
