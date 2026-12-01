"""session_decomp: close-to-open (overnight) vs open-to-close (intraday)
return and variance split (Lou, Polk & Skouras 2019 JFE 134(1)) -- end to end
on SyntheticProvider.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import session_decomp as SD
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CROSS_SECTIONAL_CAVEAT = (
    "Lou, Polk & Skouras (2019) is a CROSS-SECTIONAL EQUITY result: overnight "
    "and intraday returns are compared ACROSS many stocks. On one instrument "
    "there is no cross-section to compare against, so this capability "
    "performs an ATTRIBUTION of one instrument's own return and variance "
    "into its two legs, not a test of the paper's premium.")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_SESSIONDECOMP_SYN",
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
    tmp = tmp_path_factory.mktemp("sessiondecomp")
    strategy_dir = tmp / "ORB_SESSIONDECOMP_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=31),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("session_decomp", ctx)


def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["session_decomp"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "session_decomp"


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
        (Path(ctx.results_root) / ctx.strategy / "session_decomp"
         / ctx.timestamp / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("session_decomp.csv"))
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
        results_root=tmp_path_factory.mktemp("sessiondecomp_oos_perturbed"))
    return run_capability("session_decomp", perturbed)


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

def test_the_cross_sectional_caveat_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["sd_cross_sectional_caveat"] == CROSS_SECTIONAL_CAVEAT


def test_the_description_mentions_lou():
    text = discover()["session_decomp"].description
    assert "Lou" in text


def test_the_description_mentions_the_cross_sectional_origin():
    text = discover()["session_decomp"].description
    assert "cross-sectional" in text.lower()


# -- correctness ------------------------------------------------------------

def test_overnight_plus_intraday_equals_total_session_return(ctx):
    """log(open_t/close_{t-1}) + log(close_t/open_t) = log(close_t/close_{t-1})
    -- an algebraic identity, not a fit. Pinned directly on the pure function
    rather than through a full capability run."""
    from chiruta.analyses.realized_vol import in_sample_frame
    frame = in_sample_frame(ctx)
    daily = SD.split_session_returns(frame)
    non_first = daily.dropna(subset=["overnight_ret"])
    assert len(non_first) > 100
    lhs = non_first["overnight_ret"] + non_first["intraday_ret"]
    assert lhs.to_numpy() == pytest.approx(
        non_first["total_ret"].to_numpy(), abs=1e-9)


def test_variance_share_matches_the_realized_vol_capabilitys_own_formula(
        ctx, result):
    """sd_overnight_var_share_pct is the SAME formula realized_vol.py's
    rv_overnight_share_pct uses (chiruta/analyses/realized_vol.py), reused
    rather than redefined -- so the two numbers must agree when computed on
    the same frame."""
    from chiruta.analyses.realized_vol import in_sample_frame
    from chiruta.analyses import _realized as R
    frame = in_sample_frame(ctx)
    ohlc = R.session_ohlc(frame)
    overnight = R.overnight_log_return(ohlc)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    overnight_var = float((overnight ** 2).mean())
    intraday_var = float(rv.mean())
    expected = overnight_var / (overnight_var + intraday_var) * 100.0
    assert result["metrics"]["sd_overnight_var_share_pct"] == pytest.approx(
        expected, rel=1e-9)


def test_correlation_is_between_minus_one_and_one(result):
    corr = result["metrics"]["sd_corr_overnight_intraday"]
    assert -1.0 <= corr <= 1.0


def test_annualized_sharpe_uses_the_seasonality_convention(ctx):
    """Same convention seasonality.py's _annual_sharpe uses: mean/std(ddof=0)
    * sqrt(252), 0 when std <= 0 -- not re-derived, pinned directly."""
    from chiruta.analyses.realized_vol import in_sample_frame
    frame = in_sample_frame(ctx)
    daily = SD.split_session_returns(frame)
    overnight = daily["overnight_ret"].dropna()
    std = overnight.std(ddof=0)
    expected = (float(overnight.mean() / std * math.sqrt(252))
                if std > 0 else 0.0)
    got = SD.annualized_sharpe(overnight)
    assert got == pytest.approx(expected, rel=1e-9)


def test_session_caveat_is_served_verbatim(result):
    assert "chiruta/engine/data.py" in result["metrics"]["sd_session_caveat"]


# -- zero total variance and the leg name ------------------------------------

def test_variance_share_is_none_when_total_variance_is_zero():
    """Two or more constant-price sessions make both leg
    variances 0.0, and a naive share expression evaluates 0.0/0.0 — a
    ZeroDivisionError that would take the whole capability down instead of
    reporting an undefined share."""
    assert SD.variance_share_pct(0.0, 0.0) is None


def test_variance_share_is_none_when_a_leg_variance_is_not_finite():
    assert SD.variance_share_pct(float("nan"), 1.0) is None


def test_variance_share_is_a_percentage_when_the_total_is_positive():
    assert SD.variance_share_pct(1.0, 3.0) == pytest.approx(25.0)


def test_the_note_calls_the_intraday_leg_open_to_close(result):
    """The note must not describe the intraday leg as 'close-to-open', which
    is the OVERNIGHT leg and the opposite sign. The code computes
    log(close_t / open_t)."""
    uri = next(a["uri"] for a in result["artifacts"]
              if a["uri"].endswith("session_decomp.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "intraday leg is THIS session's own open-to-close move" in text
    assert "intraday leg is THIS session's own close-to-open move" not in text


# -- the note doesn't crash when the variance share is undefined ------------

def test_note_renders_the_undefined_variance_share_as_n_a(tmp_path):
    """`variance_share_pct` returns `None` on a zero or non-finite total, so
    `_note` must not format that value with `:.2f`; doing so raises TypeError
    and takes the capability down. Two constant-price sessions make both leg variances 0.0."""
    from chiruta.engine.plots import OLSFit
    from chiruta.analyses import make_context
    import yaml

    strategy_dir = tmp_path / "SD_DEGEN_SYN"
    strategy_dir.mkdir()
    doc = {
        "spec": {"contract": "strategy_spec.v2", "schema_version": 2,
                "name": "SD_DEGEN_SYN", "version": 1, "symbol": "SYN",
                "dates": {"start": "2026-01-05", "is_end": "2026-01-09",
                          "end": "2026-01-13"},
                "params": {"or_candles": 5},
                "costs": {"commission": {"value": 0.0005, "unit": "per_share"},
                         "slippage": {"value": 0.0, "unit": "per_share"}},
                "signal_ref": "chiruta/examples/orb_demo/signal.py",
                "execution": {"entry_type": "next_bar_open",
                             "stop_fill": "gap_aware", "atr_period": 14,
                             "daily_adjustment": "raw"}},
        "engine": {"setup_bars": 5, "risk": 0.01, "max_Lev": 4,
                  "AUM_0": 25000, "one_trade_per_day": True,
                  "stop_tp_conflict": "earliest_hit_wins"},
    }
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                encoding="utf-8")
    ctx = make_context(strategy_dir, SyntheticProvider(seed=1),
                       results_root=tmp_path / "results",
                       root=Path(__file__).resolve().parents[2],
                       timestamp="20260902_000000")
    m = {
        "sd_n_days": 2, "sd_mean_overnight_ret": 0.0,
        "sd_ann_sharpe_overnight": 0.0, "sd_mean_intraday_ret": 0.0,
        "sd_ann_sharpe_intraday": 0.0, "sd_corr_overnight_intraday": 0.0,
        "sd_overnight_var_share_pct": None,
    }
    fit = OLSFit(path="x.png", slope=None, intercept=None, r2=None, n=2,
                degenerate="constant x")
    artifact = SD._note(tmp_path, ctx, m, fit)
    text = Path(artifact["uri"]).read_text(encoding="utf-8")
    assert "n/a" in text
    assert "unavailable" in text or "n/a" in text
