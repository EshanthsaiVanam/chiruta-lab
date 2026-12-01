"""drawdown: underwater curve, episode durations, recovery, Ulcer Index."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.drawdown import (drawdown_episodes, pain_index, ulcer_index,
                               underwater)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.metrics import max_drawdown

REPO_ROOT = Path(__file__).resolve().parents[2]


# -- pure math, against hand-computable series --------------------------------

def test_underwater_matches_frozen_core_max_drawdown_exactly():
    """THE ANCHOR. chiruta.engine.metrics.max_drawdown is the frozen definition of depth.
    The underwater curve's minimum must BE that number, or this capability is
    publishing a second, disagreeing definition of drawdown."""
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 500)
    uw = underwater(r)
    assert uw.min() == pytest.approx(max_drawdown(r), rel=0, abs=0)


def test_underwater_is_zero_at_every_new_high_and_never_positive():
    r = np.array([0.10, 0.10, -0.05, 0.10, 0.10])
    uw = underwater(r)
    assert uw[0] == pytest.approx(0.0)          # first point is a new high
    assert (uw <= 1e-15).all()
    assert uw[2] < 0                            # the dip is underwater


def test_a_hand_computable_episode():
    """A series whose answer can be worked out on paper.

    +100% then -50% returns to exactly the starting NAV, so the episode is
    one bar deep at -50% and recovers on the next bar.
    """
    r = np.array([1.0, -0.5, 1.0])
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    eps = drawdown_episodes(r, dates)
    assert len(eps) == 1
    ep = eps[0]
    assert ep["depth"] == pytest.approx(-0.5)
    assert ep["trough_date"] == pd.Timestamp("2020-01-02")
    assert ep["recovered"] is True
    assert ep["recovery_date"] == pd.Timestamp("2020-01-03")


def test_an_unrecovered_episode_is_marked_and_has_no_recovery_date():
    """The distinction that matters most to a reader: still underwater, versus
    recovered. A capability that dated a recovery that never happened would be
    inventing the single fact a drawdown reader most needs."""
    r = np.array([0.5, -0.4, 0.01])
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    eps = drawdown_episodes(r, dates)
    assert len(eps) == 1
    assert eps[0]["recovered"] is False
    assert eps[0]["recovery_date"] is None
    assert eps[0]["recovery_days"] is None


def test_no_drawdown_yields_no_episodes():
    r = np.array([0.01, 0.02, 0.03])
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    assert drawdown_episodes(r, dates) == []


def test_ulcer_index_is_the_rms_of_percentage_drawdown():
    """Martin & McCann (1989): UI = sqrt(mean(D_i^2)) with D in PERCENT."""
    r = np.array([0.0, -0.10, 0.0])
    uw = underwater(r)
    expected = math.sqrt(np.mean((uw * 100.0) ** 2))
    assert ulcer_index(r) == pytest.approx(expected)
    assert ulcer_index(np.array([0.01, 0.01])) == pytest.approx(0.0)


def test_pain_index_is_the_mean_absolute_drawdown():
    r = np.array([0.0, -0.10, 0.0])
    assert pain_index(r) == pytest.approx(float(np.mean(np.abs(underwater(r)))))


def test_an_opening_decline_is_not_a_drawdown_under_the_frozen_definition():
    """INHERITED SEMANTICS, pinned so nobody "fixes" it into disagreement.

    The running peak starts at the FIRST nav point, so a series that opens by
    falling is never below its own peak and has zero drawdown — by
    chiruta.engine.metrics.max_drawdown's construction, which this
    capability reproduces exactly rather than improving on.

    So the Ulcer Index for `[-0.20, 0, 0, ...]` is 0.0, not positive:
    max_drawdown returns 0.0 for that series too.
    """
    opening_loss = np.array([-0.20] + [0.0] * 20)
    assert max_drawdown(opening_loss) == pytest.approx(0.0, abs=0)
    assert ulcer_index(opening_loss) == pytest.approx(0.0, abs=0)
    assert drawdown_episodes(
        opening_loss, pd.date_range("2020-01-01", periods=21)) == []


def test_ulcer_penalises_a_long_shallow_drawdown_more_than_a_brief_deep_one():
    """The reason the Ulcer Index exists at all: depth alone is not the risk.

    Both series reach the same trough from the same peak. The one that STAYS
    there must score worse, or the statistic adds nothing over max_drawdown.

    Both open with a gain, so the peak is established before the decline — see
    the test above for why that matters.
    """
    brief = np.array([0.25, -0.20, 0.25] + [0.0] * 19)
    long_ = np.array([0.25, -0.20] + [0.0] * 20)
    assert max_drawdown(brief) == pytest.approx(max_drawdown(long_), abs=1e-12)
    assert max_drawdown(long_) < -0.19
    assert ulcer_index(long_) > ulcer_index(brief) > 0


# -- the capability -----------------------------------------------------------

def _ctx(tmp_path):
    doc = {
        "spec": {"contract": "strategy_spec.v2", "schema_version": 2,
                 "name": "DDSYN", "version": 1, "symbol": "SYN",
                 "dates": {"start": "2026-01-05", "is_end": "2026-03-06",
                           "end": "2026-03-20"},
                 "params": {"or_candles": 5},
                 "costs": {"commission": {"value": 0.0005, "unit": "per_share"},
                           "slippage": {"value": 0.0, "unit": "per_share"}},
                 "signal_ref": "chiruta/examples/orb_demo/signal.py",
                 "execution": {"entry_type": "next_bar_open",
                               "stop_fill": "gap_aware", "atr_period": 14,
                               "daily_adjustment": "raw"}},
        "engine": {"setup_bars": 5, "risk": 0.01, "max_Lev": 4,
                   "AUM_0": 25000, "one_trade_per_day": True,
                   "stop_tp_conflict": "earliest_hit_wins"}}
    sdir = tmp_path / "DDSYN"
    sdir.mkdir(exist_ok=True)
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return make_context(sdir, SyntheticProvider(seed=5),
                        results_root=tmp_path / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


def test_registered_no_verdicts_is_only(tmp_path):
    cap = discover()["drawdown"]
    assert cap.stage == "sensitivity" and cap.category == "validation"
    result = run_capability("drawdown", _ctx(tmp_path))
    validate(result)
    assert result["verdicts"] == []
    assert result["status"] == "pass"


def test_the_published_depth_equals_frozen_core(tmp_path):
    """Anchored end to end, not only in the pure helper."""
    result = run_capability("drawdown", _ctx(tmp_path))
    m = result["metrics"]
    assert m["dd_max_depth"] == pytest.approx(m["dd_underwater_min"], abs=0)


def test_it_reads_no_day_at_or_past_is_end(tmp_path):
    ctx = _ctx(tmp_path)
    result = run_capability("drawdown", ctx)
    uw = pd.read_csv([a["uri"] for a in result["artifacts"]
                      if a["label"] == "underwater curve"][0])
    assert pd.to_datetime(uw["date"]).max() < pd.Timestamp(
        ctx.spec["dates"]["is_end"])


def test_episode_table_and_metrics_agree(tmp_path):
    result = run_capability("drawdown", _ctx(tmp_path))
    eps = pd.read_csv([a["uri"] for a in result["artifacts"]
                       if a["label"] == "drawdown episodes"][0])
    m = result["metrics"]
    assert m["dd_n_episodes"] == len(eps)
    if len(eps):
        assert m["dd_max_depth"] == pytest.approx(eps["depth"].min(), rel=1e-9)
