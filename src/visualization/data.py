"""Capa de datos del dashboard (Fase 4A).

Lectura de solo lectura de ``marine_grid`` y ``predictions`` (Parquet
particionado por ``date``), de ``models/metrics.json``, más utilidades para
filtrar por región y resumir resultados. No depende de Streamlit.

Reglas (AGENTS.md §6 y PRD RF-04):

- Se lee UNA partición ``date=YYYY-MM-DD`` por vez y solo las columnas
  pedidas: cargar una fecha no toca las 720.000 filas del AOI.
- Una celda sin puntaje (``productivity_score`` nulo) es "sin evaluar": queda
  como NaN y nunca se convierte en 0.
- ``in_eez`` / ``in_mpa`` son booleanos nulables: nulo significa "desconocido"
  (sin polígono oficial), no ``False``.

Unidades: ``sst_c`` y ``sst_anomaly`` en °C, ``chl_a`` en mg/m³,
``log_chl_a`` en log10(mg/m³), ``thermal_gradient`` en °C/km,
``depth_m`` en m, ``productivity_score`` en [0, 1].
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import MARINE_GRID_DIR, MODEL_DIR
from src.export import PREDICTIONS_DIR

# Columnas dentro de los archivos de cada dataset (``date`` es la partición).
GRID_COLUMNS: tuple[str, ...] = (
    "cell_id",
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
)
PREDICTION_COLUMNS: tuple[str, ...] = (
    "productivity_score",
    "anomaly_score",
    "anomaly_flag",
    "model_version",
)
BOOLEAN_COLUMNS: tuple[str, ...] = ("in_eez", "in_mpa", "qa_valid")
# Variables numéricas que tiene sentido resumir en una serie temporal.
NUMERIC_VARIABLES: tuple[str, ...] = (
    "sst_c",
    "sst_anomaly",
    "chl_a",
    "log_chl_a",
    "thermal_gradient",
    "depth_m",
    "productivity_score",
    "anomaly_score",
)

_HINT_PIPELINE = "Ejecutá: python -m src.pipeline --source sample"
_HINT_MODELS = "Ejecutá: python -m src.models.run --source sample"


def parse_date(value: str | date | datetime | pd.Timestamp) -> date:
    """Convierte ``str`` (YYYY-MM-DD), ``date``, ``datetime`` o ``Timestamp`` a ``date``."""
    if isinstance(value, datetime):  # incluye pd.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(
            f"Fecha inválida: {value!r} (formato esperado YYYY-MM-DD)."
        ) from exc


def metrics_path() -> Path:
    """Ruta de ``models/metrics.json`` según ``MODEL_DIR``."""
    return Path(MODEL_DIR) / "metrics.json"


def list_dates(grid_dir: str | Path = MARINE_GRID_DIR) -> list[date]:
    """Fechas disponibles en ``marine_grid`` (particiones ``date=YYYY-MM-DD``)."""
    root = Path(grid_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"No existe {root}. {_HINT_PIPELINE}")
    days = [
        parse_date(p.name.removeprefix("date="))
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("date=")
    ]
    return sorted(days)


def _read_partition(
    root: Path, day: date, columns: list[str], hint: str, label: str
) -> pd.DataFrame:
    """Lee una sola partición ``date=...`` y solo ``columns``."""
    part = root / f"date={day.isoformat()}"
    if not part.is_dir():
        raise FileNotFoundError(f"No hay {label} para {day.isoformat()} en {root}. {hint}")
    return pq.read_table(str(part), columns=columns).to_pandas()


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Tipos de ARCHITECTURE §3: booleanos nulables, Int8 y string."""
    for col in BOOLEAN_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("boolean")
    if "anomaly_flag" in df.columns:
        df["anomaly_flag"] = df["anomaly_flag"].astype("Int8")
    if "model_version" in df.columns:
        df["model_version"] = df["model_version"].astype("string")
    return df


def load_day(
    day: str | date | datetime | pd.Timestamp,
    columns: list[str] | None = None,
    only_valid: bool = True,
    grid_dir: str | Path = MARINE_GRID_DIR,
    pred_dir: str | Path = PREDICTIONS_DIR,
) -> pd.DataFrame:
    """Features y predicciones de UNA fecha, unidas por ``cell_id``.

    Parámetros
    ----------
    day : fecha (``YYYY-MM-DD``, ``date`` o ``Timestamp``). Si no existe se
        lanza ``ValueError`` con las fechas disponibles.
    columns : columnas a devolver (de ``marine_grid`` y/o ``predictions``).
        ``None`` devuelve todas. ``cell_id`` y ``date`` siempre se incluyen.
        Si no se pide ninguna columna de ``predictions`` no se lee ese dataset.
    only_valid : solo celdas con ``qa_valid=True`` (celdas con observación).

    Las celdas sin puntaje conservan NaN / NA (nunca 0). ``date`` se devuelve
    como ``datetime.date``.
    """
    day = parse_date(day)
    available = list_dates(grid_dir)
    if day not in available:
        shown = ", ".join(d.isoformat() for d in available) or "ninguna"
        raise ValueError(
            f"Fecha {day.isoformat()} no disponible. Fechas disponibles: {shown}."
        )

    wanted = list(columns) if columns is not None else [*GRID_COLUMNS, *PREDICTION_COLUMNS]
    unknown = [
        c for c in wanted if c not in GRID_COLUMNS + PREDICTION_COLUMNS and c != "date"
    ]
    if unknown:
        valid = ", ".join(GRID_COLUMNS + PREDICTION_COLUMNS)
        raise ValueError(f"Columnas desconocidas: {unknown}. Disponibles: {valid}.")
    wanted = [c for c in wanted if c != "date"]

    grid_cols = [c for c in wanted if c in GRID_COLUMNS]
    pred_cols = [c for c in wanted if c in PREDICTION_COLUMNS]

    read_cols = list(
        dict.fromkeys(["cell_id", *grid_cols, *(["qa_valid"] if only_valid else [])])
    )
    df = _coerce_types(
        _read_partition(Path(grid_dir), day, read_cols, _HINT_PIPELINE, "marine_grid")
    )
    if only_valid:
        df = df[df["qa_valid"].fillna(False).astype(bool)]
        if "qa_valid" not in grid_cols:
            df = df.drop(columns="qa_valid")

    if pred_cols:
        pred = _coerce_types(
            _read_partition(
                Path(pred_dir),
                day,
                ["cell_id", *pred_cols],
                _HINT_MODELS,
                "predictions",
            )
        )
        if not pred["cell_id"].is_unique:
            raise ValueError(f"predictions tiene cell_id repetidos para {day}.")
        df = df.merge(pred, on="cell_id", how="left")

    df["date"] = day
    ordered = ["cell_id", "date", *[c for c in wanted if c != "cell_id"]]
    return df[ordered].reset_index(drop=True)


def load_metrics(path: str | Path | None = None) -> dict[str, Any]:
    """Lee ``models/metrics.json`` (o ``path``)."""
    target = Path(path) if path is not None else metrics_path()
    if not target.is_file():
        raise FileNotFoundError(f"No existe {target}. {_HINT_MODELS}")
    with target.open(encoding="utf-8") as fh:
        return json.load(fh)


def _bbox_values(bbox: Any) -> tuple[float, float, float, float]:
    """(min_lon, max_lon, min_lat, max_lat) desde tupla, dict u objeto con esos atributos."""
    names = ("min_lon", "max_lon", "min_lat", "max_lat")
    if isinstance(bbox, dict):
        raw = tuple(bbox[n] for n in names)
    elif all(hasattr(bbox, n) for n in names):
        raw = tuple(getattr(bbox, n) for n in names)
    else:
        raw = tuple(bbox)
        if len(raw) != 4:
            raise ValueError(
                "bbox debe ser (min_lon, max_lon, min_lat, max_lat), un dict o un objeto."
            )
    min_lon, max_lon, min_lat, max_lat = (float(v) for v in raw)
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f"bbox inválido (min >= max): {(min_lon, max_lon, min_lat, max_lat)}"
        )
    return min_lon, max_lon, min_lat, max_lat


def filter_region(
    df: pd.DataFrame, bbox: Any = None, only_in_eez: bool = False
) -> pd.DataFrame:
    """Filtra por caja geográfica y/o por pertenencia a la ZEE.

    ``bbox`` = (min_lon, max_lon, min_lat, max_lat) en grados (límites
    incluidos), dict o un objeto con esos atributos. Con ``only_in_eez=True``
    se conservan solo las celdas con ``in_eez == True``; las desconocidas
    (nulo) no se consideran dentro de la ZEE.
    """
    out = df
    if bbox is not None:
        if "lat" not in out.columns or "lon" not in out.columns:
            raise ValueError("Para filtrar por bbox hacen falta las columnas lat y lon.")
        min_lon, max_lon, min_lat, max_lat = _bbox_values(bbox)
        out = out[
            out["lon"].between(min_lon, max_lon) & out["lat"].between(min_lat, max_lat)
        ]
    if only_in_eez:
        if "in_eez" not in out.columns:
            raise ValueError("Para only_in_eez hace falta la columna in_eez.")
        out = out[out["in_eez"].fillna(False).astype(bool)]
    return out.copy()


def summarize(df: pd.DataFrame, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resumen de un día (o región) para el panel de métricas.

    Devuelve ``n_cells`` (celdas con observación), ``n_scored`` (con puntaje),
    ``n_unscored`` (sin evaluar: no son cero), ``n_anomalies`` y
    ``anomaly_pct`` (sobre las celdas con puntaje de anomalía), media y
    mediana del puntaje, y ``sample_is_synthetic`` / ``model_version`` tomados
    de ``metrics``.
    """
    if "qa_valid" in df.columns:
        n_cells = int(df["qa_valid"].fillna(False).astype(bool).sum())
    else:
        n_cells = len(df)

    score = df["productivity_score"].dropna() if "productivity_score" in df.columns else None
    n_scored = 0 if score is None else len(score)

    n_anomalies = 0
    if "anomaly_flag" in df.columns:
        n_anomalies = int(df["anomaly_flag"].eq(1).fillna(False).sum())
    if "anomaly_score" in df.columns:
        n_evaluated = int(df["anomaly_score"].notna().sum())
    else:
        n_evaluated = n_scored

    stats = score.astype("float64") if score is not None and n_scored else None
    return {
        "n_cells": n_cells,
        "n_scored": n_scored,
        "n_unscored": n_cells - n_scored,
        "n_anomalies": n_anomalies,
        "anomaly_pct": 100.0 * n_anomalies / n_evaluated if n_evaluated else None,
        "score_mean": float(stats.mean()) if stats is not None else None,
        "score_median": float(stats.median()) if stats is not None else None,
        "sample_is_synthetic": metrics.get("sample_is_synthetic") if metrics else None,
        "model_version": metrics.get("model_version") if metrics else None,
    }


def load_series(
    variable: str,
    region: Any = None,
    only_in_eez: bool = False,
    grid_dir: str | Path = MARINE_GRID_DIR,
    pred_dir: str | Path = PREDICTIONS_DIR,
) -> pd.DataFrame:
    """Serie temporal de una variable: media y percentiles p10/p90 por fecha.

    Lee partición por partición y solo las columnas necesarias. Devuelve las
    columnas ``date``, ``n`` (celdas con dato), ``mean``, ``p10`` y ``p90``.
    Una fecha sin datos (por ejemplo ``sst_anomaly`` sin climatología) tiene
    ``n = 0`` y estadísticas NaN: no se rellena ni se imputa.
    """
    if variable not in NUMERIC_VARIABLES:
        raise ValueError(
            f"Variable no soportada: {variable!r}. Disponibles: {', '.join(NUMERIC_VARIABLES)}."
        )
    extra = [*(["lat", "lon"] if region is not None else []), *(["in_eez"] if only_in_eez else [])]
    cols = list(dict.fromkeys([variable, *extra]))

    rows = []
    for day in list_dates(grid_dir):
        df = load_day(day, columns=cols, only_valid=True, grid_dir=grid_dir, pred_dir=pred_dir)
        df = filter_region(df, bbox=region, only_in_eez=only_in_eez)
        vals = pd.to_numeric(df[variable], errors="coerce").dropna().astype("float64")
        n = len(vals)
        rows.append(
            {
                "date": day,
                "n": n,
                "mean": float(vals.mean()) if n else np.nan,
                "p10": float(vals.quantile(0.10)) if n else np.nan,
                "p90": float(vals.quantile(0.90)) if n else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=["date", "n", "mean", "p10", "p90"])
