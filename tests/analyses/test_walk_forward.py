"""walk_forward: rolling and anchored out-of-fold evaluation, IS-only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._trials import param_grid
from chiruta.analyses.walk_forward import build_folds, walk_forward_efficiency
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ctx(tmp_path, entry_type="next_bar_open"):
    doc = {
        "spec": {
            "contract": "strategy_spec.v2", "schema_version": 2,
            "name": "WFSYN", "version": 1, "symbol": "SYN",
            "dates": {"start": "2026-01-05", "is_end": "2026-03-06",
                      "end": "2026-03-20"},
            "params": {"or_candles": 5},
            "costs": {"commission": {"value": 0.0005, "unit": "per_share"},
                      "slippage": {"value": 0.0, "unit": "per_share"}},
            "signal_ref": "chiruta/examples/orb_demo/signal.py",
            "execution": {"entry_type": entry_type, "stop_fill": "gap_aware",
                          "atr_period": 14, "daily_adjustment": "raw"},
        },
        "engine": {"setup_bars": 5, "risk": 0.01, "max_Lev": 4,
                   "AUM_0": 25000, "one_trade_per_day": True,
                   "stop_tp_conflict": "earliest_hit_wins"},
    }
    sdir = tmp_path / "WFSYN"
    sdir.mkdir(exist_ok=True)
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return make_context(sdir, SyntheticProvider(seed=5),
                        results_root=tmp_path / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


# -- fold construction (pure) ------------------------------------------------

def test_folds_are_contiguous_non_overlapping_and_ordered():
    days = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=70, freq="D"))
    for scheme in ("anchored", "rolling"):
        folds = build_folds(days, n_folds=6, scheme=scheme)
        assert len(folds) == 6
        for f in folds:
            # A fold's test window must start strictly after its train ends.
            assert f.train_end < f.test_start
            assert f.test_start <= f.test_end
        # Test windows tile forward and never overlap.
        for a, b in zip(folds, folds[1:]):
            assert a.test_end < b.test_start


def test_anchored_trains_grow_and_rolling_trains_do_not():
    """The two schemes must actually differ, or one of them is decoration."""
    days = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=70, freq="D"))
    anch = build_folds(days, n_folds=6, scheme="anchored")
    roll = build_folds(days, n_folds=6, scheme="rolling")
    assert all(f.train_start == anch[0].train_start for f in anch), \
        "anchored folds must share one train start"
    anch_widths = [(f.train_end - f.train_start).days for f in anch]
    assert anch_widths == sorted(anch_widths) and anch_widths[-1] > anch_widths[0]
    assert len({f.train_start for f in roll}) == len(roll), \
        "rolling train starts must move"


def test_no_fold_reaches_is_end():
    days = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=70, freq="D"))
    folds = build_folds(days, n_folds=6, scheme="anchored")
    assert folds[-1].test_end <= days[-1]


# -- WFE (pure) --------------------------------------------------------------

def test_wfe_is_none_when_in_sample_return_is_not_positive():
    """Pardo's ratio divides by the in-sample result. A non-positive
    denominator makes the ratio meaningless, and emitting a number there would
    be worse than emitting nothing."""
    assert walk_forward_efficiency(0.10, 0.0) is None
    assert walk_forward_efficiency(0.10, -0.05) is None


def test_wfe_is_the_plain_ratio_when_the_denominator_is_positive():
    assert walk_forward_efficiency(0.05, 0.10) == pytest.approx(0.5)


# -- the capability ----------------------------------------------------------

def test_registered_is_only_and_emits_no_verdicts(tmp_path):
    cap = discover()["walk_forward"]
    assert cap.stage == "sensitivity"
    assert cap.category == "validation"
    result = run_capability("walk_forward", _ctx(tmp_path))
    validate(result)
    assert result["verdicts"] == [], (
        "walk_forward must not coin a rubric item; no pre-registered threshold "
        "exists for walk-forward efficiency in this repo")
    assert result["status"] == "pass"


def test_it_reads_no_day_at_or_past_is_end(tmp_path):
    """stage='sensitivity' is in IS_ONLY_STAGES; the label must not lie."""
    ctx = _ctx(tmp_path)
    result = run_capability("walk_forward", ctx)
    folds = pd.read_csv([a["uri"] for a in result["artifacts"]
                         if a["label"] == "folds"][0])
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    assert pd.to_datetime(folds["test_end"]).max() < is_end
    assert pd.to_datetime(folds["train_start"]).min() < is_end


def test_a_single_config_grid_reproduces_the_plain_engine_exactly(tmp_path):
    """THE SANITY ANCHOR.

    With the grid collapsed to the base parameter there is nothing to
    optimize, so each fold's out-of-fold run is just the frozen engine over
    that fold's days. The stitched series must therefore equal what
    chiruta.engine.engine.run_backtest produces over the same days — not approximately,
    exactly. If it does not, the stitching, the slicing or the fold arithmetic
    is wrong, and every other number this capability emits is built on it.

    "The same days" INCLUDE A WARM-UP DAY. The engine never evaluates a
    slice's first day, so the capability runs each window from the day BEFORE its declared start and
    keeps only the declared interval. The independent re-derivation here does
    exactly that, and it must: running from `test_start` gives a different AUM
    at the fold's first evaluated day — risk sizing reads the AUM level — so
    the series would disagree in the fourth decimal as well as in its length.
    """
    from chiruta.engine.engine import run_backtest
    from chiruta.engine.metrics import price2return

    ctx = _ctx(tmp_path)
    result = run_capability("walk_forward", ctx)
    # float_precision="round_trip" IS REQUIRED and is not a nicety. The
    # capability writes this CSV with float_format="%.17g", which is enough
    # decimal digits to identify every float64 exactly — but pandas' DEFAULT
    # read_csv float parser is not correctly rounded, so a plain read returns a
    # neighbouring double and the comparison below fails at ~1e-14. That is a
    # parser artifact, not a numerical disagreement, and anyone re-deriving
    # these returns to check them must read the same way or they will "find" a
    # discrepancy that does not exist.
    stitched = pd.read_csv([a["uri"] for a in result["artifacts"]
                            if a["label"] == "out-of-fold returns"][0],
                           float_precision="round_trip")
    # Re-derive fold 0 independently and compare it to the stitched head.
    # KEY IS (scheme, fold), NOT fold: both schemes emit a fold 0, and the two
    # are identical here by construction — anchored fold 0 and rolling fold 0
    # both train on block 0, so they select the same parameter and produce the
    # same test window. Filtering on `fold` alone concatenated the two and got
    # 12 rows where 6 were expected.
    folds = pd.read_csv([a["uri"] for a in result["artifacts"]
                         if a["label"] == "folds"][0])
    folds = folds[folds["scheme"] == "anchored"]
    stitched = stitched[stitched["scheme"] == "anchored"]
    f0 = folds.iloc[0]
    frame = ctx.frame
    days = pd.DatetimeIndex(sorted(frame["day"].unique()))
    start, end = pd.Timestamp(f0["test_start"]), pd.Timestamp(f0["test_end"])
    warm_up = days[int(days.searchsorted(start)) - 1]
    sub = frame[(frame["day"] >= warm_up) & (frame["day"] <= end)]
    import dataclasses
    cfg = dataclasses.replace(ctx.config,
                              setup_bars=int(f0["chosen_setup_bars"]))
    res, _ = run_backtest(sub, cfg, ctx.params, ctx.generate)
    expected = price2return(res["AUM"].values)
    dates = pd.to_datetime(res["Date"]).values[1:]
    expected = expected[~np.isnan(expected)]
    inside = (pd.DatetimeIndex(dates) >= start) & (pd.DatetimeIndex(dates) <= end)
    expected = expected[inside]
    got = stitched[stitched["fold"] == int(f0["fold"])]["ret"].values
    assert len(got) == len(expected)
    np.testing.assert_allclose(got, expected, rtol=0, atol=0)


def test_every_declared_test_day_contributes_a_return(tmp_path):
    """The engine's day loop starts at t=1 (`chiruta/engine/engine.py`), so a slice run
    in isolation reports nothing for its own first day: that day is only the
    AUM seed. Without a warm-up day every fold's DECLARED `test_start` would
    be a day with no signal, no trade and no return — a strategy that profits
    only on each test block's first day would be reported with none of those
    profits, while the per-fold table still declared the block it never
    evaluated.

    The property asserted is exact and per fold: the stitched out-of-fold dates
    for a fold are the fold's declared test block, first day included, and
    `test_n_days` counts that block rather than the block minus one.
    """
    ctx = _ctx(tmp_path)
    result = run_capability("walk_forward", ctx)
    folds = pd.read_csv([a["uri"] for a in result["artifacts"]
                         if a["label"] == "folds"][0])
    stitched = pd.read_csv([a["uri"] for a in result["artifacts"]
                            if a["label"] == "out-of-fold returns"][0])
    days = pd.DatetimeIndex(sorted(ctx.frame["day"].unique()))
    for _, row in folds.iterrows():
        block = days[(days >= pd.Timestamp(row["test_start"]))
                     & (days <= pd.Timestamp(row["test_end"]))]
        mine = stitched[(stitched["scheme"] == row["scheme"])
                        & (stitched["fold"] == row["fold"])]
        got = pd.DatetimeIndex(pd.to_datetime(mine["date"]))
        assert list(got) == list(block), (
            f"{row['scheme']} fold {row['fold']}: declared test block "
            f"{row['test_start']}..{row['test_end']} has {len(block)} days, "
            f"stitched series carries {len(got)}")
        assert int(row["test_n_days"]) == len(block)


def test_a_warm_up_day_is_prepended_and_never_reported(tmp_path):
    """The other half of the warm-up fix above: the warm-up must not leak into the fold.

    `_run_window` runs the engine from the day BEFORE the declared start so the
    declared start is evaluated, and then returns only the rows inside the
    declared interval. A warm-up day that survived into the output would move
    every fold boundary one day earlier, which is a different defect from the
    one being fixed.
    """
    from chiruta.analyses.walk_forward import _run_window

    ctx = _ctx(tmp_path)
    days = pd.DatetimeIndex(sorted(ctx.frame["day"].unique()))
    start, end = days[10], days[15]
    _results, r, dates = _run_window(ctx.frame, ctx, int(ctx.config.setup_bars),
                                     start, end, days)
    assert list(dates) == list(days[10:16])
    assert len(r) == 6
    # The very first day of the whole sample has no predecessor: it can only be
    # its own seed, and the window then reports one day fewer than it declares.
    _res0, r0, dates0 = _run_window(ctx.frame, ctx,
                                    int(ctx.config.setup_bars),
                                    days[0], days[3], days)
    assert list(dates0) == list(days[1:4])
    assert len(r0) == 3


def test_the_grid_is_shared_with_dsr_pbo_and_is_not_a_singleton(tmp_path):
    """The trial count DSR deflates by must be the grid actually evaluated."""
    ctx = _ctx(tmp_path)
    grid = param_grid(ctx.config.setup_bars)
    assert len(grid) >= 5 and ctx.config.setup_bars in grid
    assert all(v >= 1 for v in grid)
    result = run_capability("walk_forward", ctx)
    assert result["metrics"]["wf_n_configs"] == len(grid)


def test_stop_trigger_is_refused_with_a_reason(tmp_path):
    """sensitivity.py records that stop_trigger has no setup_bars analog.
    Refusing loudly beats sweeping a knob that does not mean what it means for
    next_bar_open."""
    with pytest.raises(ValueError, match="stop_trigger"):
        run_capability("walk_forward", _ctx(tmp_path, "stop_trigger"))
