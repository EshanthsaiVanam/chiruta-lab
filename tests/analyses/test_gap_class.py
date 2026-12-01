"""gap_class: overnight gap sized in units of prior-session range and
prior-day realized variance, expanding-tercile bucketed, plus continuation-
vs-fade frequencies and conditional pnl_R -- end to end on SyntheticProvider.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import gap_class as GC
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

WEAK_SOURCE_FLAG = (
    "Primary-source support is thin (practitioner literature; anchored on "
    "Lou, Polk & Skouras 2019 overnight-return work).")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_GAPCLASS_SYN",
        "version": 1,
        "symbol": "SYN",
        "dates": {"start": "2023-01-02", "is_end": "2025-07-01",
                  "end": "2025-09-01"},
        "params": {"or_candles": 5},
        "costs": {
            "commission": {"value": 0.0005, "unit": "per_share"},
            "slippage": {"value": 0.0, "unit": "per_share"},
        },
        "signal_ref": "chiruta/examples/orb_demo/signal.py",
        "execution": {
            "entry_type": "next_bar_open",
            "stop_fill": "gap_aware",
            "atr_period": 14,
            "daily_adjustment": "raw",
        },
    },
    "engine": {
        "setup_bars": 5, "risk": 0.01, "max_Lev": 4, "AUM_0": 25000,
        "one_trade_per_day": True, "stop_tp_conflict": "earliest_hit_wins",
    },
}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gapclass")
    strategy_dir = tmp / "ORB_GAPCLASS_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=23),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("gap_class", ctx)


def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["gap_class"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "gap_class"


def test_emits_no_verdict(result):
    assert result["verdicts"] == []


def test_every_artifact_exists_is_non_empty_and_pngs_are_really_pngs(result):
    for art in result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists(), art["uri"]
        assert path.stat().st_size > 0, art["uri"]
        if path.suffix.lower() == ".png":
            assert path.read_bytes()[:8] == PNG_MAGIC, path


def test_the_result_on_disk_is_the_result_that_was_returned(ctx, result):
    on_disk = json.loads(
        (Path(ctx.results_root) / ctx.strategy / "gap_class" / ctx.timestamp
         / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("gap_class.csv"))
    table = pd.read_csv(uri, parse_dates=["day"])
    assert table["day"].max() < is_end


@pytest.fixture(scope="module")
def perturbed_result(ctx, tmp_path_factory):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])

    def perturb(bars, date_col):
        out = bars.copy()
        mask = out[date_col] >= is_end
        assert mask.any(), "perturbation is vacuous"
        for col in ("open", "high", "low", "close", "dOpen", "ATR",
                    "prev_close", "prev_day_ret"):
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * 1.37 + 11.0
        if "volume" in out.columns:
            out.loc[mask, "volume"] = out.loc[mask, "volume"] * 3
        return out

    perturbed = dataclasses.replace(
        ctx, frame=perturb(ctx.frame, "day"),
        results_root=tmp_path_factory.mktemp("gapclass_oos_perturbed"))
    return run_capability("gap_class", perturbed)


def test_reads_no_bar_at_or_past_is_end(result, perturbed_result):
    clean = json.dumps(result["metrics"], sort_keys=True)
    moved = json.dumps(perturbed_result["metrics"], sort_keys=True)
    assert clean == moved


def test_does_not_write_a_different_in_sample_csv_out_of_sample(
        result, perturbed_result):
    def csvs(r):
        return {Path(a["uri"]).name: Path(a["uri"]).read_bytes()
                for a in r["artifacts"]
                if Path(a["uri"]).suffix.lower() == ".csv"}
    clean, moved = csvs(result), csvs(perturbed_result)
    assert clean
    assert set(clean) == set(moved)
    for name, body in clean.items():
        assert body == moved[name], name


def test_prefix_invariance_of_the_expanding_tercile_labels(ctx):
    """The same property vol_regime pins for its own expanding ranks: the
    first K sessions' bucket labels must not change when later sessions are
    appended -- pinned directly on the labeling function rather than through
    a second full capability run."""
    from chiruta.analyses.realized_vol import in_sample_frame
    frame = in_sample_frame(ctx)
    full = GC.classify_gaps(frame)
    k = 250
    prefix_days = full.index[:k]
    truncated_frame = frame[frame["day"].isin(set(frame["day"].unique()[:k + 5]))]
    partial = GC.classify_gaps(truncated_frame)
    common = [d for d in prefix_days if d in partial.index]
    assert len(common) > 100
    for col in ("gap_range_bucket", "gap_rv_bucket"):
        assert (full.loc[common, col].to_numpy()
                == partial.loc[common, col].to_numpy()).all(), col


# -- the caveats are SERVED, not commented --------------------------------

def test_the_weak_source_flag_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["gap_weak_source_flag"] == WEAK_SOURCE_FLAG


def test_the_description_mentions_lou_polk_skouras():
    text = discover()["gap_class"].description
    assert "Lou" in text


# -- correctness ------------------------------------------------------------

def test_every_bucket_label_is_from_the_declared_vocabulary(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("gap_class.csv"))
    table = pd.read_csv(uri)
    for col in ("gap_range_bucket", "gap_rv_bucket"):
        labels = set(table[col].dropna().unique())
        assert labels <= set(GC.GAP_BUCKETS) | {GC.WARMUP}


def test_continuation_and_fade_frequencies_are_reported(result):
    m = result["metrics"]
    assert "gap_continuation_pct" in m
    assert "gap_fade_pct" in m
    assert 0.0 <= m["gap_continuation_pct"] <= 100.0
    assert 0.0 <= m["gap_fade_pct"] <= 100.0


def test_outcome_is_continuation_iff_gap_and_intraday_return_agree_in_sign(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("gap_class.csv"))
    table = pd.read_csv(uri)
    # Rows with an UNDEFINED outcome are excluded. Before this was handled,
    # the first session -- which has no prior
    # close, so no gap -- was labelled FADE, and this test passed on that
    # fabricated label.
    nonflat = table[(table["gap"] != 0) & (table["intraday_ret"] != 0)
                    & table["outcome"].notna()]
    assert len(nonflat) > 0
    same_sign = (nonflat["gap"] > 0) == (nonflat["intraday_ret"] > 0)
    assert (nonflat.loc[same_sign, "outcome"] == "CONTINUATION").all()
    assert (nonflat.loc[~same_sign, "outcome"] == "FADE").all()


# -- undefined outcomes and shifted conditioning -----------------------------

def test_the_first_session_has_no_gap_and_therefore_no_outcome(result):
    """NaN comparisons are all False, so a missing gap fell
    through `np.where(same_sign, "CONTINUATION", "FADE")` to FADE. The first
    session NECESSARILY has no prior close, so its gap is always NaN -- every
    run silently opened with a fabricated fade, and it was counted as one."""
    uri = next(a["uri"] for a in result["artifacts"]
              if a["uri"].endswith("gap_class.csv"))
    table = pd.read_csv(uri)
    assert pd.isna(table["gap"].iloc[0])
    assert pd.isna(table["outcome"].iloc[0])
    assert (table["outcome"] == "FADE").sum() < len(table)


def test_undefined_outcomes_are_counted_and_excluded_from_the_tally():
    outcomes = pd.Series(["CONTINUATION", "FADE", None, "FLAT", "FADE"])
    tally = GC.outcome_tally(outcomes)
    assert tally == {"n_continuation": 1, "n_fade": 2, "n_flat": 1,
                     "n_undefined": 1}


# -- the caveat states the shifted mechanism truthfully ---------------------

def test_undefined_caveat_distinguishes_own_outcome_from_shifted_outcome():
    """An earlier caveat said undefined outcomes are
    excluded from 'the conditional bins', but the bins condition on
    outcome_prev (shifted) -- an undefined session's OWN outcome excludes
    the FOLLOWING session's bin, not necessarily its own (its own bin uses
    the PRIOR session's outcome, which can be defined). The caveat must
    name both facts and count both."""
    labels = pd.DataFrame({
        "outcome": [None, "CONTINUATION", None, "FADE"],
    })
    labels["outcome_prev"] = labels["outcome"].shift(1)
    tally = GC.outcome_tally(labels["outcome"])
    n_prev_undefined = int(labels["outcome_prev"].isna().sum())
    assert tally["n_undefined"] == 2         # rows 0, 2
    assert n_prev_undefined == 3             # rows 0 (shift), 1, 3


def test_the_caveat_text_names_both_exclusions(result):
    m = result["metrics"]
    assert "gap_n_undefined_prev_excluded" in m
    assert m["gap_n_undefined_prev_excluded"] >= m["gap_n_undefined_excluded"]
    caveat = m["gap_undefined_caveat"]
    assert "excluded from the continuation/fade FREQUENCY tally" in caveat
    assert "excludes the FOLLOWING session's conditional" in caveat
