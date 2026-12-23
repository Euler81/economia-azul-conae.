"""Vista previa del mapa sin Streamlit (Fase 4A).

Uso:
    python -m src.visualization.preview --date 2024-02-15 --layer productivity_score

Escribe ``data/processed/preview_map.html`` (ignorado por Git) para abrirlo en
el navegador. Requiere ``models/metrics.json``: sin él no se puede saber si los
datos son sintéticos y el mapa no debe omitir ese rótulo.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from src.config import MARINE_GRID_DIR, PROCESSED_DIR
from src.export import PREDICTIONS_DIR
from src.visualization.data import load_day, load_metrics
from src.visualization.maps import LAYERS, build_map, map_to_html

DEFAULT_OUT: Path = PROCESSED_DIR / "preview_map.html"
DEFAULT_EEZ: Path = Path("data/sample/zee_simplified.geojson")


def _load_eez(path: str | Path | None) -> Any:
    """GeoDataFrame de la ZEE, o ``None`` si no hay archivo."""
    if path is None or not Path(path).is_file():
        return None
    import geopandas as gpd

    return gpd.read_file(path)


def run_preview(
    day: str,
    layer: str,
    out: str | Path = DEFAULT_OUT,
    eez_path: str | Path | None = DEFAULT_EEZ,
    grid_dir: str | Path = MARINE_GRID_DIR,
    pred_dir: str | Path = PREDICTIONS_DIR,
    metrics_path: str | Path | None = None,
    max_anomalies: int = 300,
) -> Path:
    """Construye el mapa de una fecha y lo escribe como HTML. Devuelve la ruta."""
    if layer not in LAYERS:
        raise ValueError(f"Capa desconocida: {layer!r}. Capas disponibles: {', '.join(LAYERS)}.")
    metrics = load_metrics(metrics_path)
    df = load_day(day, grid_dir=grid_dir, pred_dir=pred_dir)
    fmap = build_map(
        df, layer, eez=_load_eez(eez_path), metrics=metrics, max_anomalies=max_anomalies
    )
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(map_to_html(fmap), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vista previa del mapa de una fecha.")
    parser.add_argument("--date", required=True, help="Fecha YYYY-MM-DD")
    parser.add_argument("--layer", default="productivity_score", choices=list(LAYERS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--eez", default=str(DEFAULT_EEZ), help="GeoJSON de la ZEE ('' para omitir)"
    )
    parser.add_argument("--grid-dir", default=str(MARINE_GRID_DIR))
    parser.add_argument("--pred-dir", default=str(PREDICTIONS_DIR))
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args(argv)

    start = time.perf_counter()
    path = run_preview(
        args.date,
        args.layer,
        out=args.out,
        eez_path=args.eez or None,
        grid_dir=args.grid_dir,
        pred_dir=args.pred_dir,
        metrics_path=args.metrics,
    )
    print(f"Mapa escrito en: {path.resolve()} ({time.perf_counter() - start:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
