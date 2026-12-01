"""cpcv: purge and embargo remove EXACTLY the observations the capability
claims they remove, the group sizes are the chapter's, and the adaptation is
stated in the served artifact rather than glossed.

THE RISKIEST ASSERTION IN THIS FILE is that purge + embargo remove what they
say. A test asserting only that "the split works" — that a training set is
non-empty, or that the sets are disjoint — would pass under a one-sided purge,
a zero-length purge, or an embargo applied to the wrong side. So the excluded
index set is asserted EXACTLY, on a hand-worked case small enough to check by
eye, and three separate controls assert that the plausible wrong
implementations land on a DIFFERENT set.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._prereg import PreregError
from chiruta.analyses.cpcv import (SUPPORTED_ENTRY_TYPE, assign_paths, group_bounds,
                           load_parameters, n_paths, purge_and_embargo, splits)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.metrics import TRADING_DAYS

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------ the chapter's group sizing

def test_group_sizes_follow_the_chapter_not_array_split():
    """Ch. 12 §12.4.2: groups 1..N-1 are of size floor(T/N) and the Nth takes
    the remainder — T - floor(T/N)*(N-1).

    `np.array_split` distributes the remainder to the FIRST groups instead, so
    it is not the chapter's partition. With T = 20 and N = 6 the chapter gives
    sizes [3, 3, 3, 3, 3, 5]; array_split gives [4, 4, 3, 3, 3, 3]. Citing the
    chapter and then using array_split would be presenting one construction
    under another's name.
    """
    bounds = group_bounds(20, 6)
    assert [stop - start for start, stop in bounds] == [3, 3, 3, 3, 3, 5]
    assert bounds[0][0] == 0 and bounds[-1][1] == 20
    # contiguous and gapless
    for (a_start, a_stop), (b_start, _b_stop) in zip(bounds, bounds[1:]):
        assert a_stop == b_start and a_stop > a_start


def test_group_sizing_is_not_the_array_split_partition():
    """DISCRIMINATION CONTROL for the test above."""
    array_split_sizes = [len(chunk)
                         for chunk in np.array_split(np.arange(20), 6)]
    chapter_sizes = [stop - start for start, stop in group_bounds(20, 6)]
    assert array_split_sizes != chapter_sizes


def test_group_bounds_refuses_more_groups_than_observations():
    with pytest.raises(ValueError, match="observations"):
        group_bounds(4, 6)


def test_split_and_path_counts_are_the_chapters():
    """Ch. 12 §12.4.1: C(6,2) = 15 splits, and φ[6,2] = k·C(N,k)/N = 5 paths."""
    assert len(splits(6, 2)) == math.comb(6, 2) == 15
    assert n_paths(6, 2) == 5
    assert n_paths(6, 1) == 1          # §12.4.3: k=1 degenerates to CV
    assert n_paths(10, 2) == 9         # §12.4.3: k=2 gives N-1 paths


# ------------------------------------- THE EXACT EXCLUDED SET (purge+embargo)

def test_purge_and_embargo_remove_exactly_the_stated_observations():
    """Hand-worked, and asserted as an exact set rather than a property.

    T = 20 observations in N = 4 groups of 5: [0-4] [5-9] [10-14] [15-19].
    The test set is group 1 alone, so test = {5,…,9}.

    PURGE horizon 2, SYMMETRIC (see the module docstring on why: here an
    observation's information window runs BACKWARD from it, so a training day
    on either side of a test day can share information with it). Training days
    within 2 of any test day: 3, 4 on the left and 10, 11 on the right.

    EMBARGO 3, applied only AFTER the contiguous test block (ch. 7 §7.4.2). The
    block ends at 9, so 10, 11, 12 are embargoed; 10 and 11 were already purged,
    leaving 12 as the observation the embargo — and only the embargo — removes.

    Training set is therefore EXACTLY {0,1,2} ∪ {13,…,19}.
    """
    bounds = group_bounds(20, 4)
    split = purge_and_embargo(20, bounds, test_groups=(1,),
                              purge_horizon=2, embargo=3)
    assert set(split.test) == {5, 6, 7, 8, 9}
    assert set(split.purged) == {3, 4, 10, 11}
    assert set(split.embargoed) == {12}
    assert set(split.train) == {0, 1, 2, 13, 14, 15, 16, 17, 18, 19}
    # the four sets partition the sample, with nothing counted twice
    assert (set(split.train) | set(split.test) | set(split.purged)
            | set(split.embargoed)) == set(range(20))
    assert len(split.train) + len(split.test) + len(split.purged) + len(
        split.embargoed) == 20


def test_a_one_sided_purge_would_give_a_different_training_set():
    """DISCRIMINATION CONTROL 1.

    Purging only observations AFTER the test block — the shape you get by
    reading ch. 7's embargo paragraph and forgetting §7.4.1's three overlap
    conditions — leaves 3 and 4 in the training set. The exact-set assertion
    above excludes that.
    """
    split = purge_and_embargo(20, group_bounds(20, 4), test_groups=(1,),
                              purge_horizon=2, embargo=3)
    one_sided_train = {i for i in range(20)
                       if i not in range(5, 10) and not (10 <= i <= 12)}
    assert set(split.train) != one_sided_train
    assert {3, 4} <= one_sided_train and not ({3, 4} & set(split.train))


def test_a_zero_purge_would_give_a_different_training_set():
    """DISCRIMINATION CONTROL 2: with the horizon at 0 the training set grows
    by exactly the four purged observations, so the horizon is load-bearing."""
    purged = purge_and_embargo(20, group_bounds(20, 4), (1,),
                               purge_horizon=2, embargo=3)
    unpurged = purge_and_embargo(20, group_bounds(20, 4), (1,),
                                 purge_horizon=0, embargo=3)
    assert set(unpurged.train) - set(purged.train) == {3, 4}
    assert set(unpurged.purged) == set()


def test_an_embargo_applied_before_the_block_would_give_a_different_set():
    """DISCRIMINATION CONTROL 3.

    Ch. 7 §7.4.2 is explicit that the embargo does NOT need to affect training
    observations PRIOR to a test set. An implementation that embargoed both
    sides would also remove 2 here. The exact-set assertion excludes it.
    """
    split = purge_and_embargo(20, group_bounds(20, 4), (1,),
                              purge_horizon=2, embargo=3)
    assert 2 in set(split.train)
    both_sided = set(split.embargoed) | {2}
    assert both_sided != set(split.embargoed)


def test_two_adjacent_test_groups_form_one_block_with_one_embargo():
    """Adjacent test groups are a single contiguous block, so the embargo runs
    once from the end of the pair, not once per group."""
    split = purge_and_embargo(20, group_bounds(20, 4), test_groups=(1, 2),
                              purge_horizon=1, embargo=2)
    assert set(split.test) == set(range(5, 15))
    assert set(split.purged) == {4, 15}
    assert set(split.embargoed) == {16}      # 15 purged, 16 embargoed
    assert set(split.train) == {0, 1, 2, 3, 17, 18, 19}


def test_two_separated_test_groups_get_an_embargo_after_each():
    """Two blocks, [0-4] and [10-14], each followed by its own embargo.

    `embargo=1` beside `purge_horizon=1` would embargo nothing: at horizon 1
    the purge already takes 5 and 15, the only days a one-day embargo could
    reach, and an observation removed by both mechanisms is counted as PURGED
    (see `purge_and_embargo`'s docstring for why that ordering, not the
    other). The two mechanisms overlap and the tallies must not double-count
    — which is exactly what this test pins.

    At `embargo=2` the embargo reaches one day past the purge on each block,
    which is the case that actually distinguishes the two mechanisms.
    """
    split = purge_and_embargo(20, group_bounds(20, 4), test_groups=(0, 2),
                              purge_horizon=1, embargo=2)
    assert set(split.test) == set(range(0, 5)) | set(range(10, 15))
    assert set(split.purged) == {5, 9, 15}
    assert set(split.embargoed) == {6, 16}
    assert set(split.train) == {7, 8, 17, 18, 19}


def test_an_observation_removed_by_both_mechanisms_is_counted_once_as_purged():
    """The tallies in the artifact must partition the sample. At horizon 1 and
    embargo 1 the single day after the block is both — it is reported as purged
    and NOT also as embargoed, so `n_purged + n_embargoed` never exceeds the
    number of observations actually removed."""
    split = purge_and_embargo(20, group_bounds(20, 4), test_groups=(0,),
                              purge_horizon=1, embargo=1)
    assert set(split.purged) == {5}
    assert set(split.embargoed) == set()
    assert len(split.train) + len(split.test) + len(split.purged) + len(
        split.embargoed) == 20


def test_an_empty_training_set_refuses_rather_than_selecting_on_nothing():
    with pytest.raises(ValueError, match="training set"):
        purge_and_embargo(20, group_bounds(20, 4), (1,),
                          purge_horizon=20, embargo=20)


# --------------------------------------------------------- path construction

def test_every_group_is_tested_in_exactly_phi_splits_and_paths_are_complete():
    """Ch. 12 §12.4.1: the tested groups are uniformly distributed across all N,
    and the φ paths together use every (group, split) test assignment once."""
    n_groups, k = 6, 2
    all_splits = splits(n_groups, k)
    paths = assign_paths(n_groups, k, all_splits)
    assert len(paths) == n_paths(n_groups, k) == 5
    for path in paths:
        assert sorted(path) == list(range(n_groups))       # every group covered
    used = sorted((g, path[g]) for path in paths for g in range(n_groups))
    expected = sorted((g, i) for i, s in enumerate(all_splits) for g in s)
    assert used == expected


# ---------------------------------- parameters live in a committed document

def test_parameters_are_read_from_the_committed_document():
    p = load_parameters()
    assert (p.n_groups, p.k) == (6, 2)
    assert p.embargo_fraction == 0.01
    assert p.purge_extra_days == 1
    assert len(p.doc_sha256) == 64


def test_parameters_are_read_not_hardcoded(tmp_path):
    """THE MUTATION-PROOF ASSERTION that parameters are read. A reader returning
    constants would pass the test above; point it at a document stating other
    numbers and it must return those."""
    doc = tmp_path / "cpcv.md"
    doc.write_text(
        "### 1. CPCV groups N = 8\n"
        "### 2. CPCV test groups per split k = 3\n"
        "### 3. CPCV embargo fraction of the in-sample window = 0.05\n"
        "### 4. CPCV purge horizon beyond the ATR window, in trading days = 4\n",
        encoding="utf-8")
    p = load_parameters(doc)
    assert (p.n_groups, p.k, p.embargo_fraction, p.purge_extra_days) == (
        8, 3, 0.05, 4)


def test_a_document_missing_a_parameter_refuses(tmp_path):
    doc = tmp_path / "cpcv.md"
    doc.write_text("### 1. CPCV groups N = 8\n", encoding="utf-8")
    with pytest.raises(PreregError):
        load_parameters(doc)


# ------------------------------------------------------------- the capability

def _ctx(tmp_path, is_end="2026-12-31"):
    doc = {"spec": {"contract": "strategy_spec.v2", "schema_version": 2,
                    "name": "CPCVSYN", "version": 1, "symbol": "SYN",
                    "dates": {"start": "2026-01-05", "is_end": is_end,
                              "end": "2027-02-05"},
                    "params": {"or_candles": 5},
                    "costs": {"commission": {"value": 0.0005,
                                             "unit": "per_share"},
                              "slippage": {"value": 0.0, "unit": "per_share"}},
                    "signal_ref": "chiruta/examples/orb_demo/signal.py",
                    "execution": {"entry_type": "next_bar_open",
                                  "stop_fill": "gap_aware", "atr_period": 14,
                                  "daily_adjustment": "raw"}},
           "engine": {"setup_bars": 5, "risk": 0.01, "max_Lev": 4,
                      "AUM_0": 25000, "one_trade_per_day": True,
                      "stop_tp_conflict": "earliest_hit_wins"}}
    sdir = tmp_path / "CPCVSYN"
    sdir.mkdir(exist_ok=True)
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return make_context(sdir, SyntheticProvider(seed=5),
                        results_root=tmp_path / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


def test_registered_as_an_is_only_validation_capability():
    cap = discover()["cpcv"]
    assert cap.category == "validation"
    assert cap.stage == "sensitivity"
    assert "adapted" in cap.description.lower()


@pytest.fixture(scope="module")
def cpcv_result(tmp_path_factory):
    return run_capability("cpcv", _ctx(tmp_path_factory.mktemp("cpcv")))


def test_capability_runs_and_emits_no_verdicts(cpcv_result):
    validate(cpcv_result)
    assert cpcv_result["status"] == "pass"
    assert cpcv_result["verdicts"] == []
    m = cpcv_result["metrics"]
    assert m["cpcv_n_groups"] == 6 and m["cpcv_k"] == 2
    assert m["cpcv_n_splits"] == 15 and m["cpcv_n_paths"] == 5
    assert m["cpcv_purge_horizon_days"] == 15        # atr_period 14 + 1
    assert m["cpcv_embargo_days"] >= 1
    assert m["cpcv_params_doc_sha256"]
    assert "hlz_t_statistic" in m


def test_every_split_purged_or_embargoed_something(cpcv_result):
    """If nothing were ever removed, the capability would be plain
    combinatorial CV wearing the word 'purged'.

    PER SPLIT, not in aggregate. Aggregates such as `cpcv_total_purged > 0`,
    `cpcv_total_embargoed >= 0` and `cpcv_min_train_days > 0` are not about
    "every split", and the second is true of every number a counter can hold:
    a `purge_and_embargo` given a horizon and an embargo of 0 for every split
    but the first would pass them while 14 of the 15 splits were plain
    combinatorial CV.

    The per-split record is the artifact that can answer the question, so it
    is read and every row is checked.

    ON THE EMBARGO BEING ZERO. It is zero on every split here, which is why
    `>= 0` would only look like a check. The reason is structural and not
    accidental: the purge in this adaptation is SYMMETRIC (module docstring,
    item 1), so it already removes the days immediately AFTER each test block,
    and `purge_and_embargo` counts an observation removed by both mechanisms
    as PURGED so the four sets stay disjoint. While the embargo is no wider
    than the purge horizon its set is empty BY CONSTRUCTION. That implication
    is what this test asserts; `>= 0` would assert nothing.
    """
    m = cpcv_result["metrics"]
    folds = [a for a in cpcv_result["artifacts"]
             if a["label"] == "per-split record"][0]
    rows = pd.read_csv(folds["uri"])

    assert len(rows) == 15 == m["cpcv_n_splits"], (
        f"{len(rows)} rows in the per-split record for "
        f"{m['cpcv_n_splits']} splits")

    removed = rows["n_purged"] + rows["n_embargoed"]
    assert (removed > 0).all(), (
        "split(s) with nothing purged and nothing embargoed -- plain "
        f"combinatorial CV: {rows.loc[removed == 0, 'split'].tolist()}")
    assert (rows["n_train"] > 0).all()

    # The aggregates are kept, and are now sums over rows each of which was
    # checked, rather than three numbers standing in for fifteen.
    assert m["cpcv_total_purged"] == int(rows["n_purged"].sum()) > 0
    assert m["cpcv_total_embargoed"] == int(rows["n_embargoed"].sum())
    assert m["cpcv_min_train_days"] == int(rows["n_train"].min()) > 0

    if m["cpcv_embargo_days"] <= m["cpcv_purge_horizon_days"]:
        assert m["cpcv_total_embargoed"] == 0
        assert (rows["n_embargoed"] == 0).all()
    else:
        # Not reachable at today's parameters. If they change so the embargo
        # reaches past the purge horizon, the branch above stops being the
        # right claim, and this test must say what the new one is rather than
        # pass quietly on an assertion that no longer means anything.
        raise AssertionError(
            f"the embargo ({m['cpcv_embargo_days']}d) now exceeds the purge "
            f"horizon ({m['cpcv_purge_horizon_days']}d), so an empty embargo "
            "is no longer implied by construction; rewrite this test")


def test_a_window_too_short_for_the_partition_refuses(tmp_path):
    with pytest.raises(ValueError):
        run_capability("cpcv", _ctx(tmp_path, is_end="2026-01-20"))


def test_stop_trigger_is_refused(tmp_path):
    """The grid this selects over is undefined for stop_trigger
    (`chiruta/analyses/_trials.py:SUPPORTED_ENTRY_TYPE`), so selecting over a grid of
    one would be a 'cross-validated parameter selection' that selected
    nothing."""
    assert SUPPORTED_ENTRY_TYPE == "next_bar_open"
    ctx = _ctx(tmp_path)
    import dataclasses
    broken = dataclasses.replace(ctx, config=dataclasses.replace(
        ctx.config, entry_type="stop_trigger"))
    with pytest.raises(ValueError, match="stop_trigger"):
        run_capability("cpcv", broken)


def test_is_only(cpcv_result):
    is_end = pd.Timestamp("2026-12-31")
    folds = [a for a in cpcv_result["artifacts"]
             if a["label"] == "per-split record"][0]
    rows = pd.read_csv(folds["uri"])
    assert pd.to_datetime(rows["test_end"]).max() < is_end


# ---------------------------------------------- THE ADAPTATION IS STATED

def test_the_note_states_the_adaptation_rather_than_glossing_it(cpcv_result):
    """The failure mode this repository cares most about is presenting an
    adapted method as if it were the published one. Every element of the
    adaptation the capability's documentation claims to state must be findable
    in the served
    artifact too."""
    note = [a for a in cpcv_result["artifacts"]
            if a["label"] == "CPCV note"][0]
    low = Path(note["uri"]).read_text(encoding="utf-8").lower()
    # what the book's setting is, and that it is not this one
    assert "classifier" in low
    assert "label" in low
    assert "this is not the setting the book describes" in low
    # what plays the role of the label window here
    assert "information window" in low
    assert "backward" in low and "forward" in low
    # what leakage means with no fitted model
    assert "no fitted model" in low
    assert "parameter selection" in low
    assert "warm-up" in low or "lookback" in low
    # why an embargo is still needed
    assert "volatility clustering" in low
    # where the analogy is imperfect, and what that licenses
    assert "lower bound" in low
    assert "optimistic" in low
    assert "does not license" in low or "do not license" in low
    # and the chapters, cited by chapter and section
    assert "chapter 7" in low
    assert "chapter 12" in low
    assert "7.4.1" in low and "7.4.2" in low and "12.4" in low


def test_the_note_records_the_single_run_slicing_residual(cpcv_result):
    """The one implementation compromise a reader could not guess: each
    configuration's daily P&L is computed ONCE over the whole in-sample window
    and then sliced by fold, because a training set here is non-contiguous and
    the engine cannot be re-run on a fragmented day list."""
    note = [a for a in cpcv_result["artifacts"]
            if a["label"] == "CPCV note"][0]
    low = Path(note["uri"]).read_text(encoding="utf-8").lower()
    assert "sliced" in low
    assert "non-contiguous" in low
    assert "max_lev" in low


def test_the_hurdle_is_computed_on_the_baseline_series_not_the_stacked_paths(
        cpcv_result):
    """The Harvey-Liu-Zhu t must not be computed on the CONCATENATION of the
    phi paths. The paths TILE the same sample — each covers every in-sample
    day exactly once — so the concatenation has phi*T rows and T days of
    information. A one-sample t divides by sqrt(n), so that would inflate the
    t by roughly sqrt(phi) while adding nothing, and can move a t below the
    hurdle to above it, purely as an arithmetic artefact.

    `n` must therefore be the number of in-sample days, NOT that times the
    number of paths — and the discrimination control is that those two numbers
    are different, so this assertion excludes the defect rather than merely
    passing.
    """
    m = cpcv_result["metrics"]
    assert m["hlz_n_observations"] == m["cpcv_n_days"]
    assert m["hlz_n_observations"] != m["cpcv_n_days"] * m["cpcv_n_paths"]


def test_per_path_t_statistics_are_emitted_on_one_paths_own_observations(
        cpcv_result):
    """The CPCV-specific figures. Each path's t is computed on that path's own
    T observations, so none borrows information from another path.

    RECOMPUTED INDEPENDENTLY. Invariants such as min <= mean <= max, or an
    above-hurdle count between 0 and the number of paths, cannot be false of
    ANY set of numbers a correct implementation could produce, and are true
    of a wrong one too — e.g. `path_ts` computed from
    `np.concatenate(path_returns)` for every path, so that every path
    borrowed all the others' observations.

    The independent side comes from `paths.csv`, the served per-path record,
    through the reconciliation `chiruta/analyses/_hurdle.py` pins between the t and
    the Sharpe: `t = SR_annualized * sqrt((n - 1) / 252)`. That is a different
    route to the number than `t_statistic(series)`, which is what the metrics
    take, so the two agreeing is evidence and not a tautology. It also makes
    the assertion sensitive to `n`: a t computed over phi paths' worth of rows
    cannot match a t derived from one path's own `n_days`.
    """
    m = cpcv_result["metrics"]
    paths = [a for a in cpcv_result["artifacts"]
             if a["label"] == "path Sharpes"][0]
    rows = pd.read_csv(paths["uri"])

    assert len(rows) == m["cpcv_n_paths"] == 5

    # ONE PATH'S OWN OBSERVATIONS: the paths tile the sample, so each covers
    # every in-sample day exactly once and no more.
    assert (rows["n_days"] == m["cpcv_n_days"]).all(), (
        f"path day counts {rows['n_days'].tolist()} against "
        f"cpcv_n_days {m['cpcv_n_days']}")

    derived = [sr * math.sqrt((n - 1) / TRADING_DAYS)
               for sr, n in zip(rows["sharpe_annualized"], rows["n_days"])]

    assert m["cpcv_path_t_min"] == pytest.approx(min(derived), rel=1e-12)
    assert m["cpcv_path_t_max"] == pytest.approx(max(derived), rel=1e-12)
    assert m["cpcv_path_t_mean"] == pytest.approx(
        sum(derived) / len(derived), rel=1e-12)
    assert m["cpcv_paths_above_hurdle"] == sum(
        1 for t in derived if t > m["hlz_hurdle"])

    # DISCRIMINATION CONTROL. The paths must not all report the same t: if
    # they did, min == mean == max would satisfy every ordering assertion
    # above while telling a reader nothing, which is exactly the shape the
    # stacked-path defect takes.
    assert len({round(t, 12) for t in derived}) > 1
    assert m["cpcv_path_t_min"] < m["cpcv_path_t_max"]


def test_the_note_records_the_stacked_path_defect(cpcv_result):
    note = [a for a in cpcv_result["artifacts"]
            if a["label"] == "CPCV note"][0]
    low = Path(note["uri"]).read_text(encoding="utf-8").lower()
    assert "tile the same sample" in low
    assert "arithmetic artefact" in low
    assert "per-path t-statistics" in low


# ------------------ residual (b): the slicing approximation, stated in full

def test_residual_b_names_integer_share_flooring_as_an_always_on_source(
        cpcv_result):
    """RESIDUAL (b) MUST NOT ATTRIBUTE THE WHOLE APPROXIMATION TO max_Lev.

    Saying only that slicing is exact "while position size stays proportional
    to AUM, and the max_Lev cap can break that proportionality on a large
    drawdown" is true but incomplete, and a served caveat that understates its
    own approximation IS the defect.

    `chiruta/engine/engine.py` wraps `math.floor` around the `min` of BOTH sizing
    terms, so the risk-based term is floored on EVERY trading day whether or not
    leverage ever binds. The note must name that as an always-on source and keep
    max_Lev as the additional, drawdown-conditional one.
    """
    note = [a for a in cpcv_result["artifacts"]
            if a["label"] == "CPCV note"][0]
    low = Path(note["uri"]).read_text(encoding="utf-8").lower()
    assert "integer share" in low or "share count" in low
    assert "math.floor" in low
    assert "chiruta/engine/engine.py" in low
    assert "every trading day" in low
    assert "always" in low
    # max_Lev must SURVIVE the correction, not be replaced by it
    assert "max_lev" in low
    # and the magnitude must be stated rather than left qualitative, MEASURED
    # on this run's own share counts rather than borrowed from another
    # strategy: a hardcoded reference figure in a second strategy's artifact
    # would be a number describing a run that did not happen.
    assert "floor" in low
    m = cpcv_result["metrics"]
    assert m["cpcv_traded_days"] > 0
    assert m["cpcv_shares_median"] > 0
    assert m["cpcv_one_share_pct_median"] == pytest.approx(
        100.0 / m["cpcv_shares_median"])
    assert 0 <= m["cpcv_maxlev_binding_days"] <= m["cpcv_traded_days"]
    assert f"{m['cpcv_one_share_pct_median']:.3f}" in low
    assert f"{m['cpcv_maxlev_binding_days']:,}" in low


def test_one_share_pct_is_a_bound_on_the_flooring_loss_and_says_so(cpcv_result):
    """`100 / median(realized shares)` is what ONE WHOLE SHARE is worth as a
    percentage of the position -- the resolution of the sizing grid. It is not
    the median percentage actually lost to `floor`, which is
    `100 * (ideal - floor(ideal)) / ideal` and depends on each day's PRE-FLOOR
    ideal share count, so it must not be served as a "rounding error"
    (`cpcv_share_rounding_pct_median`) as though it were the measurement.

    WHY THE BOUND RATHER THAN THE MEASUREMENT. The ideal count is
    `min(risk_capacity, leverage_capacity)` before flooring. The leverage
    capacity is recoverable exactly (`chiruta/analyses/cpcv.py:leverage_capacity`),
    but the risk capacity, `prev_aum * risk / (entry * stop)`, is not: the
    engine's result frame is `RESULT_CSV_COLUMNS = ["Date", "AUM", "pnl_R",
    "in_trade", "shares", "margin_pct"]` (`chiruta/engine/engine.py`) and
    carries neither the entry price nor the stop distance, and the engine is
    frozen. So the loss cannot be measured here, and the honest remedy is
    to name the number for what it is.

    IT IS A STRICT UPPER BOUND, which is what makes it worth serving at all:
    flooring discards less than one whole share, so the loss is strictly below
    one share's worth of the position. The gap is not a rounding of the
    answer -- the two examples below are 100x and infinitely apart.
    """
    import math as _math
    # Every ideal position exactly 1,000 shares: flooring loses NOTHING, and
    # the bound is 0.100%.
    assert 100.0 * (1000.0 - _math.floor(1000.0)) / 1000.0 == 0.0
    assert 100.0 / 1000.0 == pytest.approx(0.1)
    # Ideal positions of 1,000.01 shares: the loss is about 0.001%, a hundred
    # times smaller than the bound the old name claimed to be measuring.
    loss = 100.0 * (1000.01 - _math.floor(1000.01)) / 1000.01
    assert loss == pytest.approx(0.001, rel=1e-3)
    assert loss < 100.0 / _math.floor(1000.01)

    m = cpcv_result["metrics"]
    assert "cpcv_share_rounding_pct_median" not in m
    assert "cpcv_share_rounding_pct_worst" not in m
    assert m["cpcv_one_share_pct_median"] == pytest.approx(
        100.0 / m["cpcv_shares_median"])
    assert m["cpcv_one_share_pct_worst"] == pytest.approx(
        100.0 / m["cpcv_shares_min"])
    # The worst day is the SMALLEST position, so its bound is the loosest.
    assert m["cpcv_one_share_pct_worst"] >= m["cpcv_one_share_pct_median"]

    note = [a for a in cpcv_result["artifacts"]
            if a["label"] == "CPCV note"][0]
    low = Path(note["uri"]).read_text(encoding="utf-8").lower()
    # The served note must not call the bound a measured error, and must say
    # both that it is an upper bound and why the loss itself is unavailable.
    assert "rounding error" not in low
    assert "one share" in low
    assert "upper bound" in low
    assert "stop distance" in low


def test_daily_returns_are_not_exactly_scale_invariant(tmp_path):
    """THE ENGINE FACT residual (b) rests on, demonstrated against frozen core.

    This is NOT a guard on `chiruta/analyses/cpcv.py`: it asserts a property of
    the frozen engine, and no mutation of `chiruta/analyses/cpcv.py` can turn it
    red. It is here because
    residual (b) makes a claim ABOUT the engine, and a claim about a producer
    should be checkable from that producer rather than believed.

    If position size were exactly proportional to AUM, running the same frame at
    a different `AUM_0` would give a bit-identical daily return series. It does
    not, because `chiruta/engine/engine.py` floors the share count. The
    discrimination is in the second assertion: the deviation must be SMALL
    (order 1e-4 or less per day), which is what integer rounding on share counts
    of this fixture's size predicts. A large deviation would mean
    something other than rounding is in play and residual (b) would be naming
    the wrong mechanism.
    """
    import dataclasses

    from chiruta.analyses._trials import daily_returns
    from chiruta.engine.engine import run_backtest

    ctx = _ctx(tmp_path)
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]

    base, _ = run_backtest(frame, ctx.config, ctx.params, ctx.generate)
    scaled_cfg = dataclasses.replace(ctx.config, aum_0=ctx.config.aum_0 * 1000)
    scaled, _ = run_backtest(frame, scaled_cfg, ctx.params, ctx.generate)

    r0, r1 = daily_returns(base), daily_returns(scaled)
    n = min(len(r0), len(r1))
    assert n > 0
    assert not np.array_equal(r0[:n], r1[:n]), (
        "daily returns were bit-identical across a 1000x change in AUM_0, "
        "which would mean sizing is exactly proportional and residual (b)'s "
        "always-on source does not exist")
    assert np.max(np.abs(r0[:n] - r1[:n])) < 1e-2, (
        "the deviation is far larger than integer share rounding predicts; "
        "residual (b) would be naming the wrong mechanism")


