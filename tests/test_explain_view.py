"""Tests de src/visualization/explain_view.py (Fase 4A).

Se contrastan contra ``compute_productivity_score`` real: la suma de las
contribuciones debe reproducir ``productivity_score``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import (
    PRODUCTIVITY_WEIGHT_ANOMALY,
    PRODUCTIVITY_WEIGHT_CHL,
    PRODUCTIVITY_WEIGHT_GRADIENT,
)
from src.models.score import NormParams, compute_productivity_score
from src.visualization.explain_view import (
    breakdown_from_metrics,
    breakdown_is_exact,
    components_in,
    contributions_for_cell,
    score_breakdown,
)

BORDER_ID = 0  # sin gradiente: sin puntaje
NO_QA_ID = 1  # qa_valid = False


def _frame(with_anomaly: bool, n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    anomaly = rng.normal(0.0, 1.0, n) if with_anomaly else np.full(n, np.nan)
    df = pd.DataFrame(
        {
            "cell_id": np.arange(n, dtype="int32"),
            "log_chl_a": rng.normal(-0.7, 0.3, n).astype("float32"),
            "thermal_gradient": rng.uniform(0.002, 0.03, n).astype("float32"),
            "sst_anomaly": anomaly.astype("float32"),
            "qa_valid": np.ones(n, dtype=bool),
        }
    )
    df.loc[BORDER_ID, "thermal_gradient"] = np.nan
    df.loc[NO_QA_ID, "qa_valid"] = False
    return df


def _norm_dict(params: NormParams) -> dict[str, list[float] | None]:
    return {
        "log_chl_a": list(params.log_chl_a),
        "thermal_gradient": list(params.thermal_gradient),
        "sst_anomaly": list(params.sst_anomaly) if params.sst_anomaly else None,
    }


def _effective(active: list[str]) -> dict[str, float]:
    weights = {
        "log_chl_a": PRODUCTIVITY_WEIGHT_CHL,
        "thermal_gradient": PRODUCTIVITY_WEIGHT_GRADIENT,
        "sst_anomaly": PRODUCTIVITY_WEIGHT_ANOMALY,
    }
    total = sum(weights[c] for c in active)
    return {c: weights[c] / total for c in active}


@pytest.fixture
def two_components() -> tuple[pd.DataFrame, dict, dict]:
    scored, params = compute_productivity_score(_frame(with_anomaly=False))
    return scored, _norm_dict(params), _effective(["log_chl_a", "thermal_gradient"])


def test_breakdown_reproduces_score_with_two_components(two_components) -> None:
    scored, norm, eff = two_components
    bd = score_breakdown(scored, norm, eff)
    assert components_in(bd) == ["log_chl_a", "thermal_gradient"]
    assert breakdown_is_exact(bd)
    valid = bd["productivity_score"].notna()
    diff = (bd.loc[valid, "score_reconstructed"] - bd.loc[valid, "productivity_score"]).abs()
    assert float(diff.max()) < 1e-5
    assert valid.sum() > 70


def test_breakdown_reproduces_score_with_three_components() -> None:
    scored, params = compute_productivity_score(_frame(with_anomaly=True))
    eff = _effective(["log_chl_a", "thermal_gradient", "sst_anomaly"])
    bd = score_breakdown(scored, _norm_dict(params), eff)
    assert components_in(bd) == ["log_chl_a", "thermal_gradient", "sst_anomaly"]
    assert breakdown_is_exact(bd)


def test_unscored_cells_have_nan_contributions_not_zero(two_components) -> None:
    scored, norm, eff = two_components
    bd = score_breakdown(scored, norm, eff)
    for cell in (BORDER_ID, NO_QA_ID):
        row = bd[bd["cell_id"] == cell].iloc[0]
        assert np.isnan(row["score_reconstructed"])
        assert np.isnan(row["productivity_score"])
    # La celda de borde pierde solo el gradiente, pero queda sin puntaje.
    border = bd[bd["cell_id"] == BORDER_ID].iloc[0]
    assert np.isnan(border["thermal_gradient_contrib"])
    assert not np.isnan(border["log_chl_a_contrib"])


def test_inactive_component_is_not_in_breakdown(two_components) -> None:
    scored, norm, eff = two_components
    bd = score_breakdown(scored, norm, eff)
    assert "sst_anomaly_contrib" not in bd.columns
    assert "sst_anomaly_norm" not in bd.columns


def test_breakdown_is_not_exact_when_score_is_tampered(two_components) -> None:
    scored, norm, eff = two_components
    bd = score_breakdown(scored, norm, eff)
    bd.loc[5, "productivity_score"] = bd.loc[5, "productivity_score"] + 0.1
    assert not breakdown_is_exact(bd)


def test_breakdown_errors(two_components) -> None:
    scored, norm, eff = two_components
    with pytest.raises(ValueError, match="desconocidos"):
        score_breakdown(scored, norm, {"otro": 1.0})
    with pytest.raises(ValueError, match="Falta la columna"):
        score_breakdown(scored.drop(columns="log_chl_a"), norm, eff)
    with pytest.raises(ValueError, match="normalización"):
        score_breakdown(scored, {**norm, "thermal_gradient": None}, eff)
    with pytest.raises(ValueError, match="activos"):
        score_breakdown(scored, norm, {})


def test_breakdown_from_metrics_roundtrip_json(two_components) -> None:
    scored, norm, eff = two_components
    metrics = json.loads(json.dumps({"norm_params": norm, "effective_weights": eff}))
    assert breakdown_is_exact(breakdown_from_metrics(scored, metrics))
    with pytest.raises(ValueError, match=r"models\.run"):
        breakdown_from_metrics(scored, {"norm_params": norm})


def test_contributions_for_cell_sum_to_score(two_components) -> None:
    scored, norm, eff = two_components
    bd = score_breakdown(scored, norm, eff)
    cell = 10
    contrib = contributions_for_cell(bd, cell)
    assert contrib is not None
    assert set(contrib) == {"log_chl_a", "thermal_gradient"}
    expected = float(scored.loc[scored["cell_id"] == cell, "productivity_score"].iloc[0])
    assert sum(contrib.values()) == pytest.approx(expected, abs=1e-5)
    assert contributions_for_cell(bd, 99999) is None
