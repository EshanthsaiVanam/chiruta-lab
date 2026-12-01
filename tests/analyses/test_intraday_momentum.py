"""intraday_momentum: the Gao-Han-Li-Zhou (2018) first/last half-hour
regression plus its net-of-declared-cost strategy return, end to end on
SyntheticProvider.

WHAT THIS FILE PINS. That the capability runs, emits a valid run_result.v1,
emits NO verdict, reads no bar at or past is_end, and serves the two
mandatory strings — the cost/decay flag and the "gross is GROSS" labeling —
in the payload a surface renders, not only in a docstring.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

DECAY_FLAG = (
    "Cost/decay flag: arXiv:2605.04004 finds OHLCV directional signals on "
    "liquid index futures fail after transaction costs; Li, Sakkas & "
    "Urquhart 2021 replicate the effect in 12 of 16 markets. Treat as a "
    "hypothesis, not an edge.")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_INTRADAYMOM_SYN",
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
    tmp = tmp_path_factory.mktemp("intramom")
    strategy_dir = tmp / "ORB_INTRADAYMOM_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=11),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("intraday_momentum", ctx)


def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["intraday_momentum"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "intraday_momentum"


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
        (Path(ctx.results_root) / ctx.strategy / "intraday_momentum"
         / ctx.timestamp / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("intraday_momentum.csv"))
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
        results_root=tmp_path_factory.mktemp("intramom_oos_perturbed"))
    return run_capability("intraday_momentum", perturbed)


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


# -- the caveats are SERVED, not commented --------------------------------

def test_the_decay_flag_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["im_cost_decay_flag"] == DECAY_FLAG


def test_gross_metrics_are_labelled_gross_in_the_note(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("intraday_momentum.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "GROSS" in text


def test_net_of_cost_is_mandatory_and_present(result):
    m = result["metrics"]
    assert "im_net_mean_return" in m
    assert "im_gross_mean_return" in m
    assert m["im_net_mean_return"] != m["im_gross_mean_return"]


def test_the_hlz_hurdle_is_reported_against_net_returns(result):
    m = result["metrics"]
    assert "hlz_t_statistic" in m
    assert "hlz_hurdle" in m
    assert m["hlz_hurdle"] == pytest.approx(3.0)


def test_the_description_declares_first_30min_measured_from_prior_close():
    text = discover()["intraday_momentum"].description.lower()
    assert "prior" in text or "previous" in text


# -- the regression is a real regression -----------------------------------

def test_the_regression_slope_and_r2_are_reported(result):
    m = result["metrics"]
    assert "im_beta" in m
    assert "im_r2" in m
    assert -1.0 <= m["im_r2"] <= 1.0 or m["im_r2"] is None


def test_position_sign_matches_first_half_hour_return_sign(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("intraday_momentum.csv"))
    table = pd.read_csv(uri)
    for _, row in table.iterrows():
        if row["r_first30"] > 0:
            assert row["position"] == 1
        elif row["r_first30"] < 0:
            assert row["position"] == -1
        else:
            assert row["position"] == 0


def test_net_return_is_gross_minus_a_nonnegative_cost_when_positioned(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("intraday_momentum.csv"))
    table = pd.read_csv(uri)
    positioned = table[table["position"] != 0]
    assert len(positioned) > 0
    assert (positioned["gross_ret"] - positioned["net_ret"] >= -1e-12).all()
    flat = table[table["position"] == 0]
    if len(flat):
        assert (flat["net_ret"] == flat["gross_ret"]).all()
        assert (flat["gross_ret"] == 0).all()
