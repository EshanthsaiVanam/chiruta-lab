"""The volume/spread condition-capability family, end to end on
SyntheticProvider (spread-dependent members are exercised on their decline
path, since the synthetic frame carries no `spread` column).

Modeled on tests/analyses/test_vol_capabilities.py: this file pins the
CONTRACT and the HONESTY for every member -- that it runs, emits a valid
run_result.v1, emits NO verdict (nothing here is pre-registered), reads no
bar at or past `is_end`, and serves its caveats in the DESCRIPTION a surface
will render, not only in a docstring.

A capability that needs the CFD `spread` column additionally gets its own
decline-by-name test and is listed in SPREAD_FAMILY instead of FAMILY.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import vwap as VW
from chiruta.analyses import spread_tod as ST
from chiruta.analyses import spread_proxies as SP
from chiruta.analyses import volume_profile as VP
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The members that run to `status="pass"` on ANY source (no `spread`
#: dependency).
FAMILY = ("vwap", "relative_volume", "amihud", "volume_profile",
         "volume_climax")

#: The family that DEPENDS on the `spread` column and therefore declines
#: by name on the (spread-less) SyntheticProvider `ctx` fixture. Their
#: input is a CSV loaded with --bid-quoted that carries a `spread` column.
SPREAD_FAMILY: tuple[str, ...] = ("spread_tod", "spread_proxies")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_VOLCAP_SYN",
        "version": 1,
        "symbol": "SYN",
        # Long enough for a 20-day rvol window plus enough trades to bin
        # quintiles (matches tests/analyses/test_volume.py's widened window).
        "dates": {"start": "2025-11-03", "is_end": "2026-01-09",
                  "end": "2026-01-13"},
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
    tmp = tmp_path_factory.mktemp("volcap")
    strategy_dir = tmp / "ORB_VOLCAP_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def results(ctx):
    return {name: run_capability(name, ctx) for name in FAMILY}


def test_the_whole_family_is_registered():
    registry = discover()
    assert set(FAMILY) <= set(registry)


def test_every_member_is_a_condition_capability_on_the_is_only_stage():
    from chiruta.engine.guards import IS_ONLY_STAGES
    registry = discover()
    for name in FAMILY:
        assert registry[name].category == "condition", name
        assert registry[name].stage in IS_ONLY_STAGES, name


def test_every_member_runs_and_validates_against_the_contract(results):
    for name, result in results.items():
        validate(result)
        assert result["status"] == "pass", name
        assert result["capability"] == name


def test_no_member_emits_a_verdict(results):
    for name, result in results.items():
        assert result["verdicts"] == [], name


def test_every_artifact_exists_is_non_empty_and_pngs_are_really_pngs(results):
    for name, result in results.items():
        for art in result["artifacts"]:
            path = Path(art["uri"])
            assert path.exists(), f"{name}: {art['uri']}"
            assert path.stat().st_size > 0, f"{name}: {art['uri']}"
            if path.suffix.lower() == ".png":
                assert path.read_bytes()[:8] == PNG_MAGIC, f"{name}: {path}"


def test_the_result_on_disk_is_the_result_that_was_returned(ctx, results):
    for name, result in results.items():
        on_disk = json.loads(
            (Path(ctx.results_root) / ctx.strategy / name / ctx.timestamp
             / "result.json").read_text(encoding="utf-8"))
        assert on_disk == result, name


# -- spread_tod (needs the CFD `spread` column) --------------------------

def test_spread_tod_is_registered_as_an_is_only_condition():
    from chiruta.engine.guards import IS_ONLY_STAGES
    registry = discover()
    assert "spread_tod" in registry
    assert registry["spread_tod"].category == "condition"
    assert registry["spread_tod"].stage in IS_ONLY_STAGES


def test_the_spread_tod_description_states_the_spread_caveat_and_decline():
    text = discover()["spread_tod"].description.lower()
    assert "spread_point" in text
    assert "missing" in text
    assert "declin" in text  # "declines"/"declined"


def test_spread_tod_declines_by_name_when_the_source_has_no_spread_column(ctx):
    """THE decline path: SyntheticProvider's frame has no `spread` column,
    so spread_tod must refuse to fabricate one and say so BY NAME, per
    run_result.v1's decline sub-schema (status='declined', {reason,
    requested_capability})."""
    result = run_capability("spread_tod", ctx)
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    assert result["decline"]["requested_capability"] == "spread_tod"
    reason = result["decline"]["reason"].lower()
    assert "spread" in reason
    assert "csv_source.py" in reason


def test_spread_proxies_is_registered_as_an_is_only_condition():
    from chiruta.engine.guards import IS_ONLY_STAGES
    registry = discover()
    assert "spread_proxies" in registry
    assert registry["spread_proxies"].category == "condition"
    assert registry["spread_proxies"].stage in IS_ONLY_STAGES


def test_the_spread_proxies_description_states_vendor_is_primary():
    text = discover()["spread_proxies"].description.lower()
    assert "primary" in text
    assert "reconciliation" in text
    assert "not a substitute" in text or "never a substitute" in text


def test_the_spread_proxies_description_cites_both_papers():
    text = discover()["spread_proxies"].description
    assert "Corwin" in text and "Schultz" in text and "2012" in text
    assert "Abdi" in text and "Ranaldo" in text and "2017" in text


def test_spread_proxies_declines_by_name_when_the_source_has_no_spread_column(
        ctx):
    result = run_capability("spread_proxies", ctx)
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    assert result["decline"]["requested_capability"] == "spread_proxies"
    reason = result["decline"]["reason"].lower()
    assert "spread" in reason
    assert "csv_source.py" in reason


def test_the_spread_proxies_description_states_ohlc_are_bid_prices():
    """Both estimators are literature methods designed to infer a spread
    from TRADE-price ranges; on a bid-quoted source the OHLC they are
    computed from is itself BID-quoted -- a mechanism-relevant
    limitation, not just a data-provenance footnote, so it is served in the
    description, not left to a docstring."""
    text = discover()["spread_proxies"].description
    assert "BID prices" in text
    assert "trade prices" in text.lower()


def test_corwin_schultz_matches_hand_computation():
    """Independently recompute beta/gamma/alpha/S for one pair straight from
    the Corwin & Schultz (2012) formula, sharing no code with the
    implementation (verified against a third-party reference implementation
    while drafting, per the module docstring; this test derives its expected
    value from the paper's formula directly, not from that reference)."""
    import math
    import pandas as pd
    from chiruta.analyses.spread_proxies import corwin_schultz

    ohlc = pd.DataFrame({"high": [110.0, 108.0, 90.0],
                        "low": [90.0, 92.0, 70.0],
                        "close": [100.0, 100.0, 80.0]},
                       index=pd.Index(["d0", "d1", "d2"], name="day"))
    result = corwin_schultz(ohlc)

    h1, l1, h2, l2 = 110.0, 90.0, 108.0, 92.0
    beta = math.log(h1 / l1) ** 2 + math.log(h2 / l2) ** 2
    gamma = math.log(max(h1, h2) / min(l1, l2)) ** 2
    const = 3.0 - 2.0 * math.sqrt(2.0)
    alpha = ((math.sqrt(2 * beta) - math.sqrt(beta)) / const
            - math.sqrt(gamma / const))
    expected = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))

    assert result.loc["d0"] == pytest.approx(expected, rel=1e-12)
    # the LAST day has no successor to pair with: undefined, not zero.
    assert pd.isna(result.loc["d2"])


def test_corwin_schultz_floors_negative_estimates_at_zero():
    """A large jump between two NARROW-range days (quiet, then a big gap,
    then quiet again) drives the raw estimate negative -- engineered by
    testing the unfloored formula directly against this fixture first (see
    the module docstring: this is a documented, not a hypothetical, case)."""
    import pandas as pd
    from chiruta.analyses.spread_proxies import corwin_schultz

    ohlc = pd.DataFrame({"high": [101.0, 201.0, 101.0],
                        "low": [100.0, 200.0, 100.0],
                        "close": [100.5, 200.5, 100.5]},
                       index=pd.Index(["d0", "d1", "d2"], name="day"))
    result = corwin_schultz(ohlc)
    assert (result.dropna() >= 0.0).all()
    assert result.loc["d0"] == 0.0   # the raw (unfloored) value is negative


def test_abdi_ranaldo_matches_hand_computation():
    """Independently recompute S^2 = 4*mean((c_t-eta_t)(c_t-eta_{t+1})) for a
    2-session rolling window straight from the Abdi & Ranaldo (2017)
    formula."""
    import math
    import pandas as pd
    from chiruta.analyses.spread_proxies import abdi_ranaldo

    highs = [110.0, 108.0, 112.0, 106.0]
    lows = [90.0, 92.0, 88.0, 94.0]
    closes = [95.0, 105.0, 90.0, 110.0]
    ohlc = pd.DataFrame({"high": highs, "low": lows, "close": closes},
                       index=pd.Index(["d0", "d1", "d2", "d3"], name="day"))
    result = abdi_ranaldo(ohlc, window=2)

    eta = [(math.log(h) + math.log(l)) / 2.0 for h, l in zip(highs, lows)]
    c = [math.log(x) for x in closes]
    # product_t = (c_t - eta_t) * (c_t - eta_{t+1}); rolling mean of the last
    # 2 products, evaluated at index 2 ("d2"): products at t=1 ("d1") and
    # t=2 ("d2") -- t=3 has no successor and is excluded.
    product = [(c[t] - eta[t]) * (c[t] - eta[t + 1]) for t in range(3)]
    s2 = 4.0 * ((product[1] + product[2]) / 2.0)
    expected = math.sqrt(max(s2, 0.0))

    assert result.loc["d2"] == pytest.approx(expected, rel=1e-12)


# -- vwap -----------------------------------------------------------------

def test_the_vwap_description_states_the_typical_price_approximation():
    text = discover()["vwap"].description.lower()
    assert "typical price" in text
    assert "not the true traded average" in text


def test_the_vwap_description_states_the_session_caveat():
    text = discover()["vwap"].description.lower()
    assert "chiruta/engine/data.py" in text
    assert "near-24h" in text


def test_the_vwap_description_cites_berkowitz_logue_noser():
    text = discover()["vwap"].description
    assert "Berkowitz" in text and "1988" in text


def test_the_vwap_description_states_ohlc_are_bid_prices():
    """vwap's typical price (H+L+C)/3 approximates Berkowitz, Logue &
    Noser's trade-price VWAP execution benchmark; on a bid-quoted source
    the OHLC it is built from is itself BID-quoted, the same
    mechanism-relevant limitation spread_proxies discloses."""
    text = discover()["vwap"].description
    assert "BID prices" in text


def test_vwap_note_states_ohlc_are_bid_prices(results):
    uri = next(a["uri"] for a in results["vwap"]["artifacts"]
               if a["uri"].endswith("vwap.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "BID prices" in text


def test_vwap_run_serves_distance_bin_metrics(results):
    metrics = results["vwap"]["metrics"]
    for q in ("q1", "q2", "q3", "q4", "q5"):
        assert f"vwap_dist_{q}_mean_pnl_r" in metrics, q
        assert f"vwap_dist_{q}_count" in metrics, q
    assert "vwap_n_days" in metrics
    assert "vwap_dist_mean" in metrics


def test_vwap_session_table_matches_hand_computation(ctx):
    from chiruta.analyses.vwap import session_vwap, in_sample_frame
    frame = in_sample_frame(ctx)
    vwap = session_vwap(frame)
    # Hand-recompute the FIRST session directly from the raw bars: typical
    # price (H+L+C)/3, volume-weighted, no shortcuts shared with the
    # implementation.
    first_day = frame["day"].min()
    day_bars = frame[frame["day"] == first_day]
    typical = (day_bars["high"] + day_bars["low"] + day_bars["close"]) / 3.0
    expected = float((typical * day_bars["volume"]).sum()
                     / day_bars["volume"].sum())
    assert vwap.loc[first_day] == pytest.approx(expected, rel=1e-12)


def test_vwap_distance_column_is_shifted_one_session(results):
    """`dist_prev` is the column trades are binned on -- it must be TODAY'S
    ROW CARRYING YESTERDAY'S distance, not today's (the lookahead rule every
    condition in this repository follows)."""
    uri = next(a["uri"] for a in results["vwap"]["artifacts"]
               if a["uri"].endswith("vwap_sessions.csv"))
    table = pd.read_csv(uri)
    assert {"dist", "dist_prev"} <= set(table.columns)
    valid = table["dist"].notna() & table["dist_prev"].notna()
    # row i's dist_prev equals row i-1's dist, wherever both are defined
    shifted = table["dist"].shift(1)
    both = valid & shifted.notna()
    assert both.sum() > 10
    assert np.allclose(table.loc[both, "dist_prev"], shifted[both])
    assert pd.isna(table["dist_prev"].iloc[0])


# -- relative_volume -------------------------------------------------------

def test_the_relative_volume_description_says_what_is_new_vs_volume_py():
    text = discover()["relative_volume"].description.lower()
    assert "setup window" in text
    assert "expanding historical mean" in text
    assert "same intraday" in text or "same-day" in text


def test_the_relative_volume_description_states_the_session_caveat():
    text = discover()["relative_volume"].description.lower()
    assert "chiruta/engine/data.py" in text
    assert "near-24h" in text


def test_the_relative_volume_description_cites_admati_pfleiderer():
    text = discover()["relative_volume"].description
    assert "Admati" in text and "Pfleiderer" in text and "1988" in text


def test_relative_volume_run_serves_bin_metrics(results):
    metrics = results["relative_volume"]["metrics"]
    for q in ("q1", "q2", "q3", "q4", "q5"):
        assert f"relvol_entry_{q}_mean_pnl_r" in metrics, q
    for d in [f"d{i}" for i in range(1, 11)]:
        assert f"relvol_entry_{d}_mean_pnl_r" in metrics, d
    assert "relvol_n_days" in metrics
    assert "relvol_setup_bars" in metrics


def test_relative_volume_entry_matches_hand_computation(ctx):
    """Independently recompute session 3's (index 2, so there are two prior
    sessions) entry-time relvol straight from the raw bars, sharing no code
    with the implementation."""
    from chiruta.analyses.relative_volume import (entry_relative_volume,
                                          expanding_relative_volume,
                                          session_cum_volume)
    from chiruta.analyses.vwap import in_sample_frame
    frame = in_sample_frame(ctx)
    setup_bars = ctx.config.setup_bars
    entry = entry_relative_volume(
        expanding_relative_volume(session_cum_volume(frame)), setup_bars)

    days = sorted(frame["day"].unique())
    target = days[2]
    prior_days = days[:2]

    def _cum_at_entry(day):
        day_bars = (frame[frame["day"] == day].sort_values("caldt")
                   .head(setup_bars))
        return float(day_bars["volume"].sum())

    expected_today = _cum_at_entry(target)
    expected_hist_mean = sum(_cum_at_entry(d) for d in prior_days) / 2.0
    expected_relvol = expected_today / expected_hist_mean

    row = entry[entry["day"] == target].iloc[0]
    assert row["cum_volume_at_entry"] == pytest.approx(expected_today,
                                                        rel=1e-12)
    assert row["hist_mean_at_entry"] == pytest.approx(expected_hist_mean,
                                                       rel=1e-12)
    assert row["relvol_entry"] == pytest.approx(expected_relvol, rel=1e-12)
    # the FIRST session has no prior history: undefined, not zero.
    assert pd.isna(entry.loc[entry["day"] == days[0], "relvol_entry"].iloc[0])


def test_relative_volume_baseline_never_sees_todays_own_bars():
    """Standard tamper test, with the twist this capability's own docstring
    claims: garbling ONLY the LAST session's bars must leave every earlier
    session's relvol (which needs no future data) AND that last session's
    own baseline (built from sessions strictly before it) unchanged --
    though the last session's OWN relvol necessarily changes, since its
    numerator is what was tampered."""
    from chiruta.analyses.relative_volume import (expanding_relative_volume,
                                          session_cum_volume)
    days = pd.bdate_range("2026-01-05", "2026-01-09")
    rows = []
    for i, day in enumerate(days):
        minutes = pd.date_range(f"{day.date()} 09:30", f"{day.date()} 09:39",
                                freq="min")
        for m in minutes:
            rows.append({"day": day.normalize(), "caldt": m,
                        "volume": 10.0 + i})
    frame = pd.DataFrame(rows)
    base = expanding_relative_volume(session_cum_volume(frame))

    tampered = frame.copy()
    last_day = tampered["day"].max()
    tampered.loc[tampered["day"] == last_day, "volume"] *= 50
    after = expanding_relative_volume(session_cum_volume(tampered))

    earlier = base[base["day"] != last_day].reset_index(drop=True)
    earlier_after = after[after["day"] != last_day].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, earlier_after)
    # the last session's baseline (built from EARLIER sessions) is unmoved
    # even though its own cum_volume/relvol changed.
    last_before = base.loc[base["day"] == last_day, "hist_mean_cum_volume"]
    last_after = after.loc[after["day"] == last_day, "hist_mean_cum_volume"]
    pd.testing.assert_series_equal(last_before.reset_index(drop=True),
                                   last_after.reset_index(drop=True))


def test_vwap_conditions_ignore_same_day_bars():
    """Standard tamper test: garbling the LAST in-sample session's bars must
    leave every earlier session's vwap/dist unchanged (dist_prev being a
    shift of dist, no session's OWN row can depend on a later one either)."""
    from chiruta.analyses.vwap import session_vwap
    tmp_days = pd.bdate_range("2026-01-05", "2026-01-09")
    rows = []
    for i, day in enumerate(tmp_days):
        minutes = pd.date_range(f"{day.date()} 09:30", f"{day.date()} 09:34",
                                freq="min")
        for m in minutes:
            rows.append({"day": day.normalize(), "caldt": m,
                        "high": 100.0 + i, "low": 99.0 + i,
                        "close": 99.5 + i, "volume": 10.0 + i})
    frame = pd.DataFrame(rows)
    base = session_vwap(frame)
    tampered = frame.copy()
    tampered.loc[tampered["day"] == tampered["day"].max(), "close"] *= 5
    tampered.loc[tampered["day"] == tampered["day"].max(), "volume"] *= 5
    after = session_vwap(tampered)
    pd.testing.assert_series_equal(base.iloc[:-1], after.iloc[:-1])


# -- amihud -----------------------------------------------------------------

def test_the_amihud_description_states_the_single_instrument_caveat():
    text = discover()["amihud"].description.lower()
    assert "time-series" in text
    assert "cross-section" in text or "cross-sectional" in text


def test_the_amihud_description_states_the_tick_count_notional_caveat():
    text = discover()["amihud"].description.lower()
    assert "tick count" in text
    assert "notional" in text


def test_the_amihud_description_cites_amihud_2002():
    text = discover()["amihud"].description
    assert "Amihud" in text and "2002" in text


def test_amihud_run_serves_session_and_rolling_series_and_bin_metrics(
        results):
    metrics = results["amihud"]["metrics"]
    assert "amihud_n_days" in metrics
    assert "amihud_rolling_window" in metrics
    assert "amihud_scale" in metrics
    for q in ("q1", "q2", "q3", "q4", "q5"):
        assert f"amihud_{q}_mean_pnl_r" in metrics, q


def test_amihud_illiquidity_matches_hand_computation():
    """Independently recompute session 1's ILLIQ = scale*|r_1|/notional_1
    straight from the definition, sharing no code with the implementation."""
    import numpy as np
    from chiruta.analyses.amihud import (amihud_illiquidity, session_log_return,
                                 session_notional_volume, AMIHUD_SCALE)
    from chiruta.analyses._realized import session_ohlc

    days = pd.bdate_range("2026-01-05", "2026-01-07")
    rows = []
    closes = {0: 100.0, 1: 102.0, 2: 101.0}
    for i, day in enumerate(days):
        minutes = pd.date_range(f"{day.date()} 09:30", f"{day.date()} 09:34",
                                freq="min")
        for m in minutes:
            rows.append({"day": day.normalize(), "caldt": m,
                        "high": closes[i] + 1, "low": closes[i] - 1,
                        "close": closes[i], "open": closes[i],
                        "volume": 1000.0 + i * 100})
    frame = pd.DataFrame(rows)
    ohlc = session_ohlc(frame)
    ret = session_log_return(ohlc)
    notional = session_notional_volume(frame, ohlc)
    illiq = amihud_illiquidity(ret, notional)

    day1 = sorted(frame["day"].unique())[1]
    expected_ret = np.log(102.0 / 100.0)
    # 5 one-minute bars per session (09:30..09:34 inclusive), each carrying
    # volume 1000 + i*100 -- the daily total is 5x the per-bar value.
    expected_notional = (5 * 1100.0) * 102.0
    expected_illiq = AMIHUD_SCALE * abs(expected_ret) / expected_notional
    assert illiq.loc[day1] == pytest.approx(expected_illiq, rel=1e-12)
    # the FIRST session has no predecessor close: undefined, not zero.
    assert pd.isna(illiq.loc[sorted(frame["day"].unique())[0]])


def test_amihud_condition_column_is_shifted_one_session(results):
    uri = next(a["uri"] for a in results["amihud"]["artifacts"]
              if a["uri"].endswith("amihud_sessions.csv"))
    table = pd.read_csv(uri)
    assert {"illiq_rolling", "illiq_rolling_prev"} <= set(table.columns)
    shifted = table["illiq_rolling"].shift(1)
    both = table["illiq_rolling_prev"].notna() & shifted.notna()
    assert both.sum() > 10
    assert np.allclose(table.loc[both, "illiq_rolling_prev"], shifted[both])
    assert pd.isna(table["illiq_rolling_prev"].iloc[0])


# -- volume_profile -----------------------------------------------------------

def test_the_volume_profile_description_states_the_tick_approximate_label():
    text = discover()["volume_profile"].description
    assert ("TICK-APPROXIMATE: minute bars cannot place volume within a "
           "bar.") in text


def test_the_volume_profile_description_cites_steidlmayer():
    text = discover()["volume_profile"].description
    assert "Steidlmayer" in text
    assert "1986" in text


def test_the_volume_profile_description_states_no_peer_reviewed_evidence():
    text = discover()["volume_profile"].description.lower()
    assert "no peer-reviewed" in text


def test_the_volume_profile_description_states_the_session_caveat():
    text = discover()["volume_profile"].description.lower()
    assert "chiruta/engine/data.py" in text
    assert "near-24h" in text


def test_volume_profile_run_serves_the_tick_approximate_label_in_metrics(
        results):
    metrics = results["volume_profile"]["metrics"]
    assert metrics["volume_profile_approximation_label"] == (
        "TICK-APPROXIMATE: minute bars cannot place volume within a bar.")


def test_volume_profile_run_serves_value_area_and_hvn_metrics(results):
    metrics = results["volume_profile"]["metrics"]
    # The key is `_n_bins_configured`, not `_n_bins`: a bare name would read
    # as "the bins each session has", which is false for a degenerate
    # session, so the configured count and the degenerate-session count are
    # served as two separate facts.
    for key in ("volume_profile_n_days", "volume_profile_n_bins_configured",
               "volume_profile_n_degenerate_sessions",
               "volume_profile_value_area_pct_target",
               "volume_profile_value_area_pct_actual_mean",
               "volume_profile_n_hvn_mean", "volume_profile_n_trades"):
        assert key in metrics, key
    for q in ("q1", "q2", "q3", "q4", "q5"):
        assert f"volume_profile_dist_{q}_mean_pnl_r" in metrics, q


def test_bar_volume_at_price_spreads_uniformly_by_overlap():
    """A bar spanning [100, 104] with volume 40, against bins of width 1
    from 100 to 105 (5 bins), must contribute 10 to each of the 4 bins its
    range actually overlaps (100-101..103-104) and 0 to the bin it does not
    touch (104-105) -- hand-computed independently of the implementation."""
    import numpy as np
    from chiruta.analyses.volume_profile import bar_volume_at_price, price_bin_edges

    edges = price_bin_edges(100.0, 105.0, 5)
    profile = bar_volume_at_price(np.array([100.0]), np.array([104.0]),
                                  np.array([40.0]), edges)
    assert profile == pytest.approx([10.0, 10.0, 10.0, 10.0, 0.0])


def test_bar_volume_at_price_degenerate_bar_lands_in_one_bin():
    import numpy as np
    from chiruta.analyses.volume_profile import bar_volume_at_price, price_bin_edges

    edges = price_bin_edges(100.0, 105.0, 5)
    profile = bar_volume_at_price(np.array([102.0]), np.array([102.0]),
                                  np.array([7.0]), edges)
    assert profile == pytest.approx([0.0, 0.0, 7.0, 0.0, 0.0])


def test_value_area_is_contiguous_and_captures_the_target_pct():
    import numpy as np
    from chiruta.analyses.volume_profile import value_area

    # POC at index 3 (volume 50). Expanding outward one bin at a time by
    # comparing the adjacent bin above vs below: total=100, target 70% -> 70.
    bins = np.array([2.0, 5.0, 10.0, 50.0, 20.0, 8.0, 5.0])
    lo, hi = value_area(bins, target_pct=0.70)
    # Hand-walk: start [3,3]=50 (50%). above(idx4)=20 vs below(idx2)=10 ->
    # add above: [3,4]=70 (70%) -- target met, stop.
    assert (lo, hi) == (3, 4)
    captured = bins[lo:hi + 1].sum() / bins.sum()
    assert captured >= 0.70


def test_high_volume_nodes_are_strict_interior_local_maxima():
    import numpy as np
    from chiruta.analyses.volume_profile import high_volume_nodes

    profile = np.array([1.0, 2.0, 1.0, 5.0, 2.0, 1.0, 3.0, 1.0])
    # index1 (2 > 1,1) yes; index3 (5 > 1,2) yes; index6 (3 > 1,1) yes.
    # index0 and index7 (edges) are never candidates.
    assert high_volume_nodes(profile) == [1, 3, 6]


def test_volume_profile_dist_poc_column_is_shifted_one_session(results):
    uri = next(a["uri"] for a in results["volume_profile"]["artifacts"]
              if a["uri"].endswith("volume_profile_sessions.csv"))
    table = pd.read_csv(uri)
    assert {"dist", "dist_prev"} <= set(table.columns)
    valid = table["dist"].notna() & table["dist_prev"].notna()
    shifted = table["dist"].shift(1)
    both = valid & shifted.notna()
    assert both.sum() > 10
    assert np.allclose(table.loc[both, "dist_prev"], shifted[both])
    assert pd.isna(table["dist_prev"].iloc[0])


def test_volume_profile_poc_is_within_the_session_range(ctx):
    from chiruta.analyses.volume_profile import session_profile_table
    from chiruta.analyses.vwap import in_sample_frame
    frame = in_sample_frame(ctx)
    table = session_profile_table(frame)
    merged = table.merge(
        frame.groupby("day").agg(low=("low", "min"), high=("high", "max")),
        on="day")
    valid = merged.dropna(subset=["poc"])
    assert len(valid) > 10
    assert (valid["poc"] >= valid["low"]).all()
    assert (valid["poc"] <= valid["high"]).all()


# -- volume_climax --------------------------------------------------------

def test_the_volume_climax_description_states_weak_academic_support():
    text = discover()["volume_climax"].description
    assert "weak academic support (Wyckoff tradition)" in text


def test_the_volume_climax_description_cites_wyckoff():
    text = discover()["volume_climax"].description
    assert "Wyckoff" in text


def test_the_volume_climax_description_states_the_session_caveat():
    text = discover()["volume_climax"].description.lower()
    assert "chiruta/engine/data.py" in text
    assert "near-24h" in text


def test_volume_climax_run_serves_the_weak_support_label_in_metrics(results):
    metrics = results["volume_climax"]["metrics"]
    assert metrics["volume_climax_academic_support_label"] == (
        "weak academic support (Wyckoff tradition)")


def test_volume_climax_run_serves_climax_and_dryup_metrics(results):
    metrics = results["volume_climax"]["metrics"]
    for key in ("volume_climax_window", "volume_climax_z_climax",
               "volume_climax_z_dryup", "volume_climax_n_days",
               "volume_climax_n_bars_classified",
               "volume_climax_climax_density_mean",
               "volume_climax_dryup_density_mean", "volume_climax_n_trades"):
        assert key in metrics, key
    for q in ("q1", "q2", "q3", "q4", "q5"):
        assert f"volume_climax_climax_{q}_mean_pnl_r" in metrics, q
        assert f"volume_climax_dryup_{q}_mean_pnl_r" in metrics, q


def test_rolling_volume_zscore_matches_hand_computation():
    """Hand-recompute z at index 25 straight from a window that is
    provably STRICTLY BEFORE it (indices 15..24, ddof=1), sharing no code
    with the implementation."""
    import numpy as np
    from chiruta.analyses.volume_climax import rolling_volume_zscore

    rng = np.random.default_rng(7)
    volumes = pd.Series(rng.uniform(1000.0, 5000.0, 50))
    window = 10
    z = rolling_volume_zscore(volumes, window=window)

    prior = volumes.iloc[15:25].to_numpy()
    expected_mean = float(prior.mean())
    expected_std = float(prior.std(ddof=1))
    expected_z = (float(volumes.iloc[25]) - expected_mean) / expected_std
    assert z.iloc[25] == pytest.approx(expected_z, rel=1e-12)
    # The first `window` bars have no full strictly-prior window: undefined,
    # not zero.
    assert z.iloc[:window].isna().all()


def test_rolling_volume_zscore_excludes_the_current_bar():
    """The window behind bar t is t-window..t-1: bar t's OWN volume must
    never enter its own mean/std. Checked by comparing the z-score computed
    here against one hand-built from the explicit prior slice at a point
    where the current bar's value is a large outlier -- if the window
    wrongly included it, the outlier would inflate its own denominator and
    suppress its own z-score below the strictly-prior value."""
    import numpy as np
    from chiruta.analyses.volume_climax import rolling_volume_zscore

    window = 5
    volumes = pd.Series([100.0, 102.0, 98.0, 101.0, 99.0, 100.0, 5000.0])
    z = rolling_volume_zscore(volumes, window=window)
    prior = volumes.iloc[1:6].to_numpy()  # indices 1..5, strictly before 6
    expected = (5000.0 - prior.mean()) / prior.std(ddof=1)
    assert z.iloc[6] == pytest.approx(expected, rel=1e-12)


def test_climax_dryup_flags_use_the_stated_thresholds():
    import numpy as np
    from chiruta.analyses.volume_climax import (climax_dryup_flags, Z_CLIMAX,
                                        Z_DRYUP)

    z = pd.Series([np.nan, Z_CLIMAX + 0.5, 1.0, Z_DRYUP - 0.5, -0.5])
    flags = climax_dryup_flags(z)
    assert list(flags["is_climax"]) == [False, True, False, False, False]
    assert list(flags["is_dryup"]) == [False, False, False, True, False]


def test_volume_climax_density_columns_are_shifted_one_session(results):
    uri = next(a["uri"] for a in results["volume_climax"]["artifacts"]
              if a["uri"].endswith("volume_climax_sessions.csv"))
    table = pd.read_csv(uri)
    assert {"climax_density", "climax_density_prev",
           "dryup_density", "dryup_density_prev"} <= set(table.columns)
    shifted = table["climax_density"].shift(1)
    both = table["climax_density_prev"].notna() & shifted.notna()
    assert both.sum() > 10
    assert np.allclose(table.loc[both, "climax_density_prev"], shifted[both])
    assert pd.isna(table["climax_density_prev"].iloc[0])


# -- vwap distance is in sigma units, not sqrt(sigma) -------------------------

def test_vwap_distance_divides_by_sigma_not_its_square_root():
    """The caller converts realized VARIANCE to sigma with `rv.pow(0.5)`; if
    `vwap_distance` took a second square root, the denominator would be the
    FOURTH root of realized variance — not the session volatility the
    docstring, the metric names and the served note all claim.

    Worked: rv = 0.0016 so sigma = 0.04; with vwap 100 and close 101 the
    documented distance is log(1.01)/0.04 = 0.248758, while the double root
    gives log(1.01)/sqrt(0.04) = 0.049752."""
    idx = pd.to_datetime(["2024-01-02"])
    got = VW.vwap_distance(pd.Series([100.0], index=idx),
                           pd.Series([101.0], index=idx),
                           pd.Series([0.04], index=idx))
    assert float(got.iloc[0]) == pytest.approx(0.248758, abs=5e-7)


# -- clock buckets and the mean ratio -----------------------------------------

def test_spread_buckets_follow_the_clock_not_the_row_count():
    """`cumcount()` numbers rows, so a missing minute can shift a LATER bar into the wrong window
    whenever that shift crosses a bucket boundary -- not every later bar
    necessarily moves, only the ones the shift pushes across one. Here
    09:45 is absent: the 10:00 bar is row 29, which cumcount puts in bucket
    0 (labelled 09:30). By the clock it belongs to the 10:00 bucket."""
    minutes = [t for t in range(30, 61) if t != 45]      # 09:30..10:00, no 09:45
    caldt = [pd.Timestamp("2024-01-02 09:00") + pd.Timedelta(minutes=m)
             for m in minutes]
    frame = pd.DataFrame({"caldt": caldt,
                          "day": [pd.Timestamp("2024-01-02")] * len(caldt),
                          "spread": [2.0] * len(caldt)})
    profile = ST.spread_by_time_of_day(frame, minutes=30)
    assert list(profile["bin_start"]) == ["09:30", "10:00"]
    # 09:30..09:59 minus the absent 09:45 = 29 bars; the 10:00 bar is alone.
    assert list(profile["n"]) == [29, 1]


def test_the_mean_ratio_is_defined_from_a_single_pair():
    """A mean needs one observation; only the CORRELATION needs two. They
    must not be discarded together, because a 21-session sample can
    yield exactly one defined 20-session Abdi-Ranaldo estimate."""
    corr, ratio = SP._corr_and_ratio_from(
        pd.DataFrame({"proxy": [0.02], "vendor_frac": [0.01]}), "proxy")
    assert ratio == pytest.approx(2.0)
    assert math.isnan(corr)


# -- actual bin counts and the bid-price caveat -------------------------------

def test_a_degenerate_session_reports_one_bin_not_the_configured_count():
    """`price_bin_edges` collapses a session where every bar traded at one
    price to a single zero-width bin, so reporting the CONFIGURED 24 for
    every session would let the served profile CSV have one row while
    result.json claimed 24 bins."""
    frame = pd.DataFrame({
        "day": [pd.Timestamp("2024-01-02")] * 3,
        "low": [100.0] * 3, "high": [100.0] * 3, "volume": [5.0] * 3})
    table = VP.session_profile_table(frame)
    assert int(table["n_bins_actual"].iloc[0]) == 1


def test_a_normal_session_reports_the_configured_bin_count():
    frame = pd.DataFrame({
        "day": [pd.Timestamp("2024-01-02")] * 3,
        "low": [99.0, 99.5, 100.0], "high": [101.0, 100.5, 100.2],
        "volume": [5.0, 6.0, 7.0]})
    table = VP.session_profile_table(frame)
    assert int(table["n_bins_actual"].iloc[0]) == VP.N_PRICE_BINS


@pytest.mark.parametrize("name", ["amihud", "volume_profile"])
def test_ohlc_bid_caveat_is_served_by_every_ohlc_derived_capability(name):
    """`_volume_caveats` claims any capability computing a number FROM the
    OHLC columns serves OHLC_BID_CAVEAT. amihud derives its return and
    notional from the bid close; volume_profile derives its whole price axis
    from bid highs and lows. Both must serve it."""
    from chiruta.analyses._volume_caveats import OHLC_BID_CAVEAT
    assert OHLC_BID_CAVEAT in discover()[name].description


# -- the one-producer claim, narrowed to what is true ------------------------

def test_the_caveat_modules_verbatim_claim_matches_what_it_actually_does():
    """An earlier docstring said "Every string here is quoted
    VERBATIM into a capability's `@register(..., description=...)` and into
    its `.md` note artifact". The notes interpolate the constants; the
    registered descriptions mostly PARAPHRASE them to fit their own
    sentence -- `vwap`'s says "(09:30-15:59 ET)" where SESSION_CAVEAT says
    "_MARKET_OPEN=09:30, _MARKET_CLOSE=15:59 ET". Claims match mechanisms:
    the claim is narrowed, since narrowing is the smaller diff."""
    from chiruta.analyses import _volume_caveats as VC
    doc = VC.__doc__
    assert "quoted VERBATIM into a capability's" not in doc
    assert "note" in doc and "paraphrase" in doc.lower()


def test_session_profile_table_docstring_names_n_bins_actual():
    """`session_profile_table` returns an `n_bins_actual` column, so its own
    return-shape docstring must list it; a caller unpacking a six-column
    documented shape would receive seven."""
    doc = VP.session_profile_table.__doc__
    assert "n_bins_actual" in doc


# -- the comment's claim narrowed to what it actually proves ----------------

def test_spread_tod_comment_does_not_overclaim_every_later_bar_moves():
    """'one absent bar shifts every LATER bar one window
    earlier' overclaims: cumcount() shifts every later ROW's ORDINAL
    position, but only rows crossing a bucket boundary between the two
    methods are necessarily assigned a different bucket. With 09:45
    missing, the 10:00 bar (position 29) moves bucket; the 10:01 bar
    (position 30 under cumcount, clock-minute 31) is `30 // 30 == 1` under
    cumcount AND `31 // 30 == 1` under clock time -- the SAME bucket."""
    import inspect
    src = inspect.getsource(ST.spread_by_time_of_day)
    assert "shifts every later bar one window earlier" not in src
    assert "boundary" in src.lower()


# -- the comment's magnitude claim narrowed to what always holds -----------

def test_vwap_distance_comment_does_not_overclaim_understated():
    """'understated' unconditionally is false when sigma>1:
    log(1.01)/2 (old, sigma=4) is LARGER than log(1.01)/4 (new) -- the old
    value was OVERSTATED, not understated. Only true for 0 < sigma < 1."""
    import inspect
    src = inspect.getsource(VW.vwap_distance)
    assert "every served distance was understated" not in src
    assert "fourth root" in src.lower()
