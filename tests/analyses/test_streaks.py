"""Tests for the streaks condition capability (chiruta/analyses/streaks.py).

The prior-streak condition is prior-trade-mandatory (it may read only trades
that closed earlier); the
two mandated tests are test_prior_streak_excludes_own_outcome and
test_prior_streak_flip_positive_control.
"""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.streaks import (compute_streaks, prior_streak,
                              prior_streak_bucket)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

STREAKS_DOC = copy.deepcopy(STRATEGY_DOC)
STREAKS_DOC["spec"]["dates"] = {"start": "2025-11-03",
                                "is_end": "2026-01-09",
                                "end": "2026-01-13"}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("streaks")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STREAKS_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def _hand_trades():
    """9 trades with a known outcome sequence:
    win win loss win SCRATCH loss loss loss win
    -> win streaks [2, 1, 1]; loss streaks [1, 3];
    -> prior_streak [0, +1, +2, -1, +1, 0, -1, -2, -3]
       (t4's prior is the win at t3 -> +1; t5's prior is the scratch -> 0).
    """
    return pd.DataFrame({
        "Date": pd.date_range("2026-01-05", periods=9, freq="B"),
        "pnl_R": [1.0, 0.5, -1.0, 2.0, 0.0, -0.5, -1.0, -2.0, 1.0],
    })


def test_streaks_capability(ctx):
    registry = discover()
    assert registry["streaks"].category == "condition"
    assert registry["streaks"].stage == "conditions"

    result = run_capability("streaks", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "streaks"
    m = result["metrics"]
    assert m["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "streaks"
              / "20260713_000000")
    for fname in ("01_win_streak_hist.png", "02_loss_streak_hist.png",
                  "03_top10_win_streaks.csv", "04_top10_loss_streaks.csv",
                  "05_prior_streak_pnl.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    for fname in ("03_top10_win_streaks.csv", "04_top10_loss_streaks.csv"):
        table = pd.read_csv(outdir / fname, index_col=0)
        assert list(table.columns) == ["length", "start", "end"]
        assert len(table) <= 10
        assert table.index[0] == 1  # 1-based rank index

    for key in ("n_win_streaks", "n_loss_streaks", "max_win_streak",
                "max_loss_streak", "mean_win_streak", "mean_loss_streak",
                "median_win_streak", "median_loss_streak"):
        assert key in m, key
    # observed prior-streak buckets only; 'none' (first trade) always exists
    assert "prior_streak_none_mean_pnl_r" in m
    prior_keys = {k for k in m if k.startswith("prior_streak_")}
    allowed = {f"prior_streak_{v}_{s}" for v in
               ("loss3plus", "loss2", "loss1", "none", "win1", "win2",
                "win3plus") for s in ("mean_pnl_r", "count")}
    assert prior_keys <= allowed

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_compute_streaks_hand_check():
    trades = _hand_trades()
    trades["is_win"] = trades["pnl_R"] > 0
    trades["is_loss"] = trades["pnl_R"] < 0

    wins = compute_streaks(trades, "is_win")
    assert wins["length"].tolist() == [2, 1, 1]
    assert wins["start"].tolist() == [pd.Timestamp("2026-01-05"),
                                      pd.Timestamp("2026-01-08"),
                                      pd.Timestamp("2026-01-15")]
    assert wins["end"].tolist() == [pd.Timestamp("2026-01-06"),
                                    pd.Timestamp("2026-01-08"),
                                    pd.Timestamp("2026-01-15")]

    losses = compute_streaks(trades, "is_loss")
    assert losses["length"].tolist() == [1, 3]
    assert losses["start"].tolist() == [pd.Timestamp("2026-01-07"),
                                        pd.Timestamp("2026-01-12")]
    assert losses["end"].tolist() == [pd.Timestamp("2026-01-07"),
                                      pd.Timestamp("2026-01-14")]

    # the scratch (t4, pnl_R == 0) belongs to neither side and broke the
    # win run that t3 started (t3 is a 1-length win streak)
    assert not trades.loc[4, "is_win"] and not trades.loc[4, "is_loss"]


def test_prior_streak_excludes_own_outcome():
    """MANDATED (prior-trade rule): each trade's streak value counts only
    trades that closed before it — never its own result."""
    trades = _hand_trades()
    ps = prior_streak(trades["pnl_R"])
    assert ps.tolist() == [0, 1, 2, -1, 1, 0, -1, -2, -3]
    # t3 is a +2R WIN, yet its prior streak is -1 (the loss at t2): its own
    # outcome is not counted
    assert trades.loc[3, "pnl_R"] > 0 and ps[3] == -1
    # t8 is a win after three straight losses: prior streak -3
    assert trades.loc[8, "pnl_R"] > 0 and ps[8] == -3


def test_prior_streak_flip_positive_control():
    """MANDATED (prior-trade rule): flipping the CURRENT trade's outcome must
    not move its own streak-condition value (it reads only prior trades);
    flipping a PRIOR trade's outcome must move it (exemption not vacuous).
    """
    trades = _hand_trades()
    base = prior_streak(trades["pnl_R"])
    i = 7  # inside the 3-loss run; base prior_streak[7] == -2

    # Flip trade i's own outcome (loss -> win): its value is UNCHANGED...
    flip_self = trades["pnl_R"].copy()
    flip_self[i] = -flip_self[i]
    assert prior_streak(flip_self)[i] == base[i] == -2
    # ...while the NEXT trade's value changes (it sees i's new outcome).
    assert prior_streak(flip_self)[i + 1] != base[i + 1]

    # Flip a PRIOR trade's outcome (t6 loss -> win): trade i's value CHANGES
    # (-2 -> +1, since its immediate predecessor is now a 1-win run).
    flip_prior = trades["pnl_R"].copy()
    flip_prior[i - 1] = -flip_prior[i - 1]
    assert prior_streak(flip_prior)[i] == 1
    assert prior_streak(flip_prior)[i] != base[i]


def test_prior_streak_buckets():
    assert prior_streak_bucket(-5) == "<=-3"
    assert prior_streak_bucket(-3) == "<=-3"
    assert prior_streak_bucket(-2) == "-2"
    assert prior_streak_bucket(-1) == "-1"
    assert prior_streak_bucket(0) == "0"
    assert prior_streak_bucket(1) == "+1"
    assert prior_streak_bucket(2) == "+2"
    assert prior_streak_bucket(3) == ">=+3"
    assert prior_streak_bucket(7) == ">=+3"
