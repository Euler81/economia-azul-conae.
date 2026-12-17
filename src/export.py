"""Exportación de artefactos livianos (Parquet particionado por fecha).

Referencias: ARCHITECTURE.md §3.1 (esquema de ``marine_grid``), §3.2
(esquema de ``predictions``) y §6 (Parquet particionado; lector de solo
lectura para el dashboard).

Tipos del esquema (ARCHITECTURE §3.1): cell_id int32, date date32, lat/lon
float64, sst_c/sst_anomaly/chl_a/log_chl_a/thermal_gradient/depth_m float32,
in_eez/in_mpa bool (nulable), qa_valid bool.

Tipos del esquema (ARCHITECTURE §3.2): cell_id int32, date date32,
productivity_score float32, anomaly_score float32, anomaly_flag int8,
model_version string.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import MARINE_GRID_DIR, PROCESSED_DIR

PREDICTIONS_DIR: Path = PROCESSED_DIR / "predictions"

MARINE_GRID_SCHEMA = pa.schema(
    [
        pa.field("cell_id", pa.int32()),
        pa.field("date", pa.date32()),
        pa.field("lat", pa.float64()),
        pa.field("lon", pa.float64()),
        pa.field("sst_c", pa.float32()),
        pa.field("sst_anomaly", pa.float32()),
        pa.field("chl_a", pa.float32()),
        pa.field("log_chl_a", pa.float32()),
        pa.field("thermal_gradient", pa.float32()),
        pa.field("depth_m", pa.float32()),
        pa.field("in_eez", pa.bool_()),
        pa.field("in_mpa", pa.bool_()),
        pa.field("qa_valid", pa.bool_()),
    ]
)

PREDICTIONS_SCHEMA = pa.schema(
    [
        pa.field("cell_id", pa.int32()),
        pa.field("date", pa.date32()),
        pa.field("productivity_score", pa.float32()),
        pa.field("anomaly_score", pa.float32()),
        pa.field("anomaly_flag", pa.int8()),
        pa.field("model_version", pa.string()),
    ]
)


def _normalize_date(values: pd.Series) -> pd.Series:
    """Convierte fechas (category, str, Timestamp o date) a ``datetime.date``.

    ``read_marine_grid`` devuelve ``date`` como ``category`` (viene de la
    partición Hive); pyarrow no puede convertir eso a ``date32`` directamente.
    Solo se usan los primeros 10 caracteres (``YYYY-MM-DD``).
    """
    parsed = pd.to_datetime(values.astype(str).str[:10], errors="coerce")
    if parsed.isna().any():
        raise ValueError("La columna 'date' tiene valores nulos o no parseables.")
    return parsed.dt.date


def write_marine_grid(df: pd.DataFrame, out_dir: str | Path = MARINE_GRID_DIR) -> Path:
    """Escribe ``marine_grid`` particionado por ``date`` (Hive: date=YYYY-MM-DD).

    Requiere que ``df`` respete las columnas y tipos de ARCHITECTURE §3.1
    (ver :data:`MARINE_GRID_SCHEMA`); las fechas se guardan como ``date32``.

    Es *idempotente*: las particiones ``date=`` que se vuelven a escribir se
    reemplazan completamente (``existing_data_behavior="delete_matching"``),
    por lo que correr el pipeline N veces produce siempre el mismo resultado.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False, schema=MARINE_GRID_SCHEMA)
    pq.write_to_dataset(
        table,
        root_path=str(out_dir),
        partition_cols=["date"],
        schema=MARINE_GRID_SCHEMA,
        existing_data_behavior="delete_matching",
    )
    return out_dir


def write_predictions(
    df: pd.DataFrame, out_dir: str | Path = PREDICTIONS_DIR
) -> Path:
    """Escribe ``predictions`` particionado por ``date`` (Hive: date=YYYY-MM-DD).

    Solo escribe celdas con ``qa_valid=True`` (documentado en ARCHITECTURE §3.2).
    Es *idempotente*: las particiones ``date=`` se reemplazan completamente.

    ``date`` puede llegar como ``category``, ``str``, ``Timestamp`` o ``date``:
    se normaliza a ``datetime.date`` antes de aplicar el esquema.

    El esquema de Parquet es explícito (:data:`PREDICTIONS_SCHEMA`) para
    garantizar que ``anomaly_flag`` se guarde como ``int8`` y
    ``model_version`` como ``string``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Solo celdas qa_valid (si la columna existe; si no, se asume todas válidas).
    if "qa_valid" in df.columns:
        df_valid = df[df["qa_valid"].fillna(False).astype(bool)].copy()
    else:
        df_valid = df.copy()

    # Normalizar tipos antes de convertir a PyArrow.
    df_valid["date"] = _normalize_date(df_valid["date"])
    df_valid["anomaly_flag"] = df_valid["anomaly_flag"].astype("Int8")
    df_valid["model_version"] = df_valid["model_version"].astype("string")
    df_valid = df_valid[[field.name for field in PREDICTIONS_SCHEMA]]

    table = pa.Table.from_pandas(
        df_valid, preserve_index=False, schema=PREDICTIONS_SCHEMA
    )
    pq.write_to_dataset(
        table,
        root_path=str(out_dir),
        partition_cols=["date"],
        schema=PREDICTIONS_SCHEMA,
        existing_data_behavior="delete_matching",
    )
    return out_dir


# Columnas que deben leerse siempre como boolean nulable de pandas, incluso
# cuando la partición tiene solo nulos (pyarrow puede devolver ``object`` o
# ``bool`` no nulable según el contenido).
BOOLEAN_COLUMNS: tuple[str, ...] = ("in_eez", "in_mpa", "qa_valid")


def read_marine_grid(
    in_dir: str | Path = MARINE_GRID_DIR, dates: list[str] | None = None
) -> pd.DataFrame:
    """Lee ``marine_grid``; opcionalmente filtra por fechas 'YYYY-MM-DD'.

    Nota: ``date`` es columna de partición (directorio ``date=YYYY-MM-DD``);
    ``pq.read_table`` reconstruye las columnas de partición al leer el
    dataset, y el filtro por fecha se aplica en pandas.

    Las columnas booleanas se fuerzan a ``boolean`` (nulable de pandas) para
    que ``in_mpa`` totalmente nulo se lea como ``boolean`` y no como
    ``object``/``bool``.
    """
    df = pq.read_table(str(in_dir)).to_pandas()
    for col in BOOLEAN_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("boolean")
    if dates is not None:
        df = df[df["date"].astype(str).str[:10].isin(dates)]
    return df


def read_predictions(
    in_dir: str | Path = PREDICTIONS_DIR, dates: list[str] | None = None
) -> pd.DataFrame:
    """Lee ``predictions`` (solo lectura) con los tipos de ARCHITECTURE §3.2.

    ``date`` es columna de partición Hive y se devuelve como ``datetime.date``
    (equivalente a ``date32``). ``anomaly_flag`` se devuelve como ``Int8``
    nulable de pandas (``int8`` en disco): una celda sin puntaje de anomalía
    queda como nulo y no se confunde con ``0``.
    """
    df = pq.read_table(str(in_dir)).to_pandas()
    df["date"] = _normalize_date(df["date"])
    df = df.astype(
        {
            "cell_id": "int32",
            "productivity_score": "float32",
            "anomaly_score": "float32",
            "anomaly_flag": "Int8",
            "model_version": "string",
        }
    )
    if dates is not None:
        wanted = {str(d)[:10] for d in dates}
        df = df[df["date"].astype(str).isin(wanted)]
    return df.reset_index(drop=True)
