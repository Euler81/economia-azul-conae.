"""Configuración central del proyecto.

Lee variables desde ``.env`` (ver ``.env.example``) y expone constantes
tipadas: AOI, CRS, resolución de grilla, rangos físicos y rutas de datos.

Reglas (AGENTS.md):
- El bounding box es un *prefiltro* rápido; la validez final de una celda la
  da el polígono de la ZEE (fuente oficial: [A CONFIRMAR]).
- Almacenamiento/visualización: EPSG:4326. Áreas: EPSG:6933.
  No usar EPSG:5347 (POSGAR 2007 Faja 5).
- Los valores viven en ``.env`` / acá; no hardcodear en otros módulos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Entorno y modo de datos -----------------------------------------------------
APP_ENV: str = os.getenv("APP_ENV", "development")
DATA_SOURCE: str = os.getenv("DATA_SOURCE", "sample")  # "sample" | "remote"

# Rutas de datos ---------------------------------------------------------------
DATA_DIR: Path = Path(os.getenv("DATA_DIR", "./data")).resolve()
MODEL_DIR: Path = Path(os.getenv("MODEL_DIR", "./models")).resolve()

RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DIR: Path = DATA_DIR / "external"
SAMPLE_DIR: Path = DATA_DIR / "sample"

# Artefactos del pipeline (ARCHITECTURE.md §3.1 / §3.2)
MARINE_GRID_DIR: Path = PROCESSED_DIR / "marine_grid"


def _env_float(name: str, default: str) -> float:
    """Lee una variable de entorno y la parsea como float."""
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class AOIBBox:
    """Bounding box de trabajo en grados decimales (EPSG:4326).

    Es un prefiltro rápido, no una frontera legal: la validez de una celda
    la define el polígono de la ZEE [A CONFIRMAR].
    """

    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float

    def __post_init__(self) -> None:
        if not (self.min_lon < self.max_lon and self.min_lat < self.max_lat):
            raise ValueError(f"AOIBBox inválido (min >= max): {self}")
        for name, value, lo, hi in (
            ("min_lon", self.min_lon, -180.0, 180.0),
            ("max_lon", self.max_lon, -180.0, 180.0),
            ("min_lat", self.min_lat, -90.0, 90.0),
            ("max_lat", self.max_lat, -90.0, 90.0),
        ):
            if not (lo <= value <= hi):
                raise ValueError(f"AOIBBox.{name}={value} fuera de rango [{lo}, {hi}]")

    def to_dict(self) -> dict[str, float]:
        """Devuelve el bbox como dict (útil para metadatos/atributos)."""
        return {
            "min_lon": self.min_lon,
            "max_lon": self.max_lon,
            "min_lat": self.min_lat,
            "max_lat": self.max_lat,
        }

    @classmethod
    def from_dict(cls, values: dict[str, float]) -> AOIBBox:
        """Construye un bbox desde un dict (inverso de :meth:`to_dict`)."""
        return cls(
            min_lon=values["min_lon"],
            max_lon=values["max_lon"],
            min_lat=values["min_lat"],
            max_lat=values["max_lat"],
        )


# AOI por defecto (AGENTS.md). Ajustar al confirmar el polígono oficial. --------
AOI: AOIBBox = AOIBBox(
    _env_float("AOI_MIN_LON", "-70.0"),
    _env_float("AOI_MAX_LON", "-45.0"),
    _env_float("AOI_MIN_LAT", "-58.0"),
    _env_float("AOI_MAX_LAT", "-34.0"),
)

# Grilla común ------------------------------------------------------------------
GRID_RES_DEG: float = _env_float("GRID_RES_DEG", "0.05")  # ~5 km en el AOI

# CRS ----------------------------------------------------------------------------
TARGET_CRS: str = os.getenv("TARGET_CRS", "EPSG:4326")  # almacenamiento/visualización
AREA_CRS: str = os.getenv("AREA_CRS", "EPSG:6933")  # áreas (cilíndrica equivalente)

# Rangos físicos válidos (AGENTS.md > Datos) ------------------------------------
SST_C_RANGE: tuple[float, float] = (-2.0, 35.0)  # °C
CHL_A_RANGE: tuple[float, float] = (0.01, 100.0)  # mg/m³

# Constantes geométricas (gradientes geodésicos, AGENTS.md > CRS) ----------------
R_EARTH_KM: float = 6371.0  # radio medio terrestre para dx = R·cos(lat)·Δlon

# Muestra sintética (solo tests/demo, sin credenciales) -------------------------
SAMPLE_BBOX: AOIBBox = AOIBBox(-60.0, -54.0, -45.0, -38.0)
SAMPLE_SST_PATH: Path = SAMPLE_DIR / "sst_synthetic.nc"
SAMPLE_CHL_PATH: Path = SAMPLE_DIR / "chl_synthetic.nc"
SAMPLE_ZEE_PATH: Path = SAMPLE_DIR / "zee_simplified.geojson"

# Modelo -------------------------------------------------------------------------
# Versión del artefacto de modelos (se registra en metrics.json y en el Parquet).
MODEL_VERSION: str = os.getenv("MODEL_VERSION", "v0.1.0-fase3")

# Pesos del índice compuesto de productividad (ARCHITECTURE.md §4).
# Justificación científica:
#   - clorofila-a (log10): proxy de biomasa fitoplanctónica → mayor productividad.
#   - gradiente térmico: frentes son zonas de agregación de organismos.
#   - anomalía SST: desviaciones térmicas indican condiciones inusuales de interés.
# Los pesos deben sumar 1.0.
PRODUCTIVITY_WEIGHT_CHL: float = float(os.getenv("PRODUCTIVITY_WEIGHT_CHL", "0.5"))
PRODUCTIVITY_WEIGHT_GRADIENT: float = float(
    os.getenv("PRODUCTIVITY_WEIGHT_GRADIENT", "0.3")
)
PRODUCTIVITY_WEIGHT_ANOMALY: float = float(
    os.getenv("PRODUCTIVITY_WEIGHT_ANOMALY", "0.2")
)

# Umbral (percentil) para anomaly_flag de Isolation Forest.
ANOMALY_PERCENTILE: float = float(os.getenv("ANOMALY_PERCENTILE", "99"))

# Cuantiles para normalización robusta (p5–p95, recorte a [0,1]).
NORM_Q_LOW: float = float(os.getenv("NORM_Q_LOW", "5"))
NORM_Q_HIGH: float = float(os.getenv("NORM_Q_HIGH", "95"))
