"""day_type: TREND/RANGE/REVERSAL session labels from the Kaufman efficiency
ratio, close-location-in-range and range-to-move (expanding terciles), plus
the Lo-MacKinlay variance-ratio companion measure -- end to end on
SyntheticProvider.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import day_type as DT
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

WEAK_SOURCE_FLAG = (
    "TREND/RANGE/REVERSAL is THIS REPOSITORY'S OWN operationalization of "
    "Kaufman's day-type concept (Trading Systems and Methods) -- a "
    "conceptual trading framework, not a closed-form published formula. The "
    "expanding-tercile thresholds and the priority-ordered decision rule "
    "below are this capability's own choice, stated so nobody mistakes them "
    "for a transcription.")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_DAYTYPE_SYN",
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
    tmp = tmp_path_factory.mktemp("daytype")
    strategy_dir = tmp / "ORB_DAYTYPE_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=41),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("day_type", ctx)


def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["day_type"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "day_type"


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
        (Path(ctx.results_root) / ctx.strategy / "day_type" / ctx.timestamp
         / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("day_types.csv"))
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
        results_root=tmp_path_factory.mktemp("daytype_oos_perturbed"))
    return run_capability("day_type", perturbed)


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
    """The same property vol_regime/gap_class pin for their own expanding
    ranks: the first K sessions' bucket labels must not change when later
    sessions are appended -- pinned directly on the labeling function."""
    from chiruta.analyses.realized_vol import in_sample_frame
    frame = in_sample_frame(ctx)
    full = DT.classify_day_types(frame)
    k = 250
    prefix_days = full.index[:k]
    truncated_frame = frame[frame["day"].isin(set(frame["day"].unique()[:k + 5]))]
    partial = DT.classify_day_types(truncated_frame)
    common = [d for d in prefix_days if d in partial.index]
    assert len(common) > 100
    for col in ("er_bucket", "extremity_bucket", "rtm_bucket", "day_type"):
        assert (full.loc[common, col].to_numpy()
                == partial.loc[common, col].to_numpy()).all(), col


# -- the caveats are SERVED, not commented --------------------------------

def test_the_weak_source_flag_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["daytype_weak_source_flag"] == WEAK_SOURCE_FLAG


def test_the_description_mentions_kaufman():
    text = discover()["day_type"].description
    assert "Kaufman" in text


def test_the_description_mentions_lo_mackinlay():
    text = discover()["day_type"].description
    assert "Lo" in text and "MacKinlay" in text


def test_session_caveat_is_served_verbatim(result):
    assert "chiruta/engine/data.py" in result["metrics"]["daytype_session_caveat"]


# -- correctness ------------------------------------------------------------

def test_every_day_type_label_is_from_the_declared_vocabulary(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("day_types.csv"))
    table = pd.read_csv(uri)
    labels = set(table["day_type"].dropna().unique())
    assert labels <= set(DT.DAY_TYPES) | {DT.WARMUP}


def test_the_table_carries_the_shifted_conditioning_column(result):
    """day_type_prev must be TODAY'S ROW CARRYING YESTERDAY'S LABEL, not
    today's -- the same property vol_regime pins on regime_prev. day_type_t
    needs the WHOLE of session t (close-location, range-to-move), so it
    cannot condition session t's own trade; day_type_prev is what a
    same-day backtest would actually have known."""
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("day_types.csv"))
    table = pd.read_csv(uri)
    assert {"day_type", "day_type_prev"} <= set(table.columns)
    assert table["day_type_prev"].iloc[1:].tolist() == \
        table["day_type"].iloc[:-1].tolist()
    assert pd.isna(table["day_type_prev"].iloc[0])


def test_label_frequencies_are_reported(result):
    m = result["metrics"]
    for label in DT.DAY_TYPES:
        assert f"daytype_{label.lower()}_n_days" in m


def test_variance_ratio_companion_is_reported_at_the_standard_horizons(result):
    m = result["metrics"]
    for q in (2, 4, 8, 16):
        assert f"daytype_vr_q{q}" in m
        assert f"daytype_vr_q{q}_z" in m


def test_efficiency_ratio_reuses_the_regime_modules_function(ctx):
    """The capability REUSES analyses._regime.efficiency_ratio, not a
    reimplementation -- pinned by calling it the same way the capability
    does and checking the capability's own column agrees."""
    from chiruta.analyses import _regime as G
    from chiruta.analyses import _realized as R
    from chiruta.analyses.realized_vol import in_sample_frame
    frame = in_sample_frame(ctx)
    paths = R.session_paths(frame)
    some_day = sorted(paths)[300]
    path = paths[some_day]
    expected = G.efficiency_ratio(pd.Series(path), window=len(path) - 1
                                  ).iloc[-1]
    daily = DT.classify_day_types(frame)
    got = daily.loc[some_day, "er"]
    if pd.isna(expected):
        assert pd.isna(got)
    else:
        assert got == pytest.approx(float(expected))


# -- the warm-up count's wording ---------------------------------------------

def test_the_note_does_not_claim_every_warmup_session_is_in_the_warm_up(result):
    """`_expanding_bucket` labels WARMUP for the first
    MIN_HISTORY sessions OR wherever an input is NaN, so a LATER session with
    an undefined efficiency ratio or range-to-move also counts. The note said
    all of them were 'in the 252-session warm-up', which can exceed 252."""
    uri = next(a["uri"] for a in result["artifacts"]
              if a["uri"].endswith("day_type.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "in the 252-session warm-up)" not in text
    assert "undefined input" in text
