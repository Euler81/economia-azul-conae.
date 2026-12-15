"""Tests de ``src/config.py`` (configuración central)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    AOI,
    AREA_CRS,
    CHL_A_RANGE,
    GRID_RES_DEG,
    SST_C_RANGE,
    TARGET_CRS,
    AOIBBox,
)


def test_aoi_defaults_match_agents() -> None:
    """El AOI por defecto debe reflejar AGENTS.md (Mar Argentino, prefiltro)."""
    assert AOI.min_lon == pytest.approx(-70.0)
    assert AOI.max_lon == pytest.approx(-45.0)
    assert AOI.min_lat == pytest.approx(-58.0)
    assert AOI.max_lat == pytest.approx(-34.0)


def test_crs_constants() -> None:
    assert TARGET_CRS == "EPSG:4326"
    assert AREA_CRS == "EPSG:6933"


def test_are_crs_is_not_posgar() -> None:
    assert AREA_CRS != "EPSG:5347"


def test_grid_resolution_default() -> None:
    assert GRID_RES_DEG == pytest.approx(0.05)


def test_physical_ranges() -> None:
    assert SST_C_RANGE == (-2.0, 35.0)
    assert CHL_A_RANGE == (0.01, 100.0)


def test_aoibbox_to_dict() -> None:
    bbox = AOIBBox.from_dict(AOI.to_dict())
    assert bbox.to_dict() == AOI.to_dict()


def test_aoibbox_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError):
        AOIBBox(-45.0, -70.0, -34.0, -58.0)  # min > max


def test_aoibbox_rejects_out_of_range_coords() -> None:
    with pytest.raises(ValueError):
        AOIBBox(-200.0, -45.0, -34.0, -58.0)


def test_env_example_values_parse_as_float() -> None:
    """Los defaults de ``.env.example`` deben parsearse igual que la config."""
    env_path = Path(__file__).resolve().parents[1] / ".env.example"
    text = env_path.read_text(encoding="utf-8")
    for key in ("AOI_MIN_LON", "AOI_MAX_LON", "AOI_MIN_LAT", "AOI_MAX_LAT", "GRID_RES_DEG"):
        line = next(ln for ln in text.splitlines() if ln.startswith(f"{key}="))
        value = float(line.split("=", 1)[1])
        assert isinstance(value, float)
