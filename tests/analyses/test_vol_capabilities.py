"""The six realized-volatility capabilities, end to end on SyntheticProvider.

WHAT THIS FILE IS FOR THAT THE MATH TESTS ARE NOT. `test_realized`,
`test_rangevol`, `test_harrv` and `test_regime` pin the statistics. This pins
the CONTRACT and the HONESTY: that every capability in the family runs, emits a
valid run_result.v1, emits NO verdict, reads no bar at or past `is_end`, and
serves its caveat in the description a surface will render rather than only in
a docstring nobody sees.

The last of those is the one worth having. Three of these capabilities carry a
caveat that changes how their number may be read — the flat volatility
signature, the required Lee-Mykland seasonality adjustment, and the variance
premium's quarterly horizon — and a caveat that lives only in a source comment
is a caveat that was not served.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import har_rv as HARCAP
from chiruta.analyses import _regime as G
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The family, in the order a reader meets it: measure, compare, forecast,
#: decompose, price, label.
FAMILY = ("realized_vol", "range_vol", "har_rv", "jump_risk",
          "variance_premium", "vol_regime")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_VOL_SYN",
        "version": 1,
        "symbol": "SYN",
        # Long enough for a 250-observation HAR training window plus folds and
        # a 252-session regime warm-up: the family's slowest-warming member
        # decides this window, not the fastest.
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
    tmp = tmp_path_factory.mktemp("volcap")
    strategy_dir = tmp / "ORB_VOL_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    # SyntheticProvider serves the aux symbol too, so variance_premium runs
    # offline exactly as a --synthetic run intends (the real CBOE transport
    # is wired only for real runs).
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260826_000000",
                        aux_symbols=("VIX",))


@pytest.fixture(scope="module")
def results(ctx):
    return {name: run_capability(name, ctx) for name in FAMILY}


# -- registration -------------------------------------------------------------

def test_the_whole_family_is_registered():
    registry = discover()
    assert set(FAMILY) <= set(registry)


def test_every_member_is_a_condition_capability_on_the_is_only_stage():
    from chiruta.engine.guards import IS_ONLY_STAGES
    registry = discover()
    for name in FAMILY:
        assert registry[name].category == "condition", name
        assert registry[name].stage in IS_ONLY_STAGES, name


def test_only_variance_premium_requires_an_aux_symbol():
    registry = discover()
    assert registry["variance_premium"].requires == ("VIX",)
    for name in set(FAMILY) - {"variance_premium"}:
        assert registry[name].requires == (), name


# -- the run ------------------------------------------------------------------

def test_every_member_runs_and_validates_against_the_contract(results):
    for name, result in results.items():
        validate(result)          # run_result.v1, dispatched on `contract`
        assert result["status"] == "pass", name
        assert result["capability"] == name


def test_no_member_emits_a_verdict(results):
    """THE HONESTY RULE, as a test. Not one threshold in this family is
    pre-registered in a committed document, so not one of them may grade
    anything."""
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


def test_no_member_publishes_a_row_dated_at_or_past_is_end(ctx, results):
    """WHAT A READER OF THE OUTPUT SEES — and only that.

    Every member calls `in_sample_frame`, but a test that asserted the frame
    was sliced would be asserting that a line of code exists. This reads every
    CSV each capability actually wrote and requires its date column to stop
    before `is_end`.

    WHAT THIS ESTABLISHES: no artifact this family publishes CARRIES a date at
    or past `is_end`.

    WHAT IT DOES NOT ESTABLISH: that no post-`is_end` bar was READ. A
    capability can compute its headline metric over the whole frame and then
    truncate its CSV to pre-`is_end` rows, and every assertion below still
    passes. That was demonstrated, not assumed: with `variance_premium` reading
    `ctx.frame` instead of `in_sample_frame(ctx)` and truncating its CSV on the
    way out, this test passed while `vspread_n_days` went from 651 to 695 and
    `vspread_mean` from 1.2369373571840154 to 1.2495107221686879.

    The reading claim is carried by
    `test_no_member_reads_a_bar_at_or_past_is_end` below, which is the test
    that would have failed on that mutation. This one is the cheap surface
    check that runs beside it.
    """
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    observed = {}
    for name, result in results.items():
        for art in result["artifacts"]:
            path = Path(art["uri"])
            if path.suffix.lower() != ".csv":
                continue
            table = pd.read_csv(path)
            for col in table.columns:
                dates = _date_bearing(table, col)
                if dates is not None:
                    observed[(name, path.name, col)] = dates

    # 1. Nothing dated may go UNRECOGNIZED. A capability that renames its date
    #    column, or grows a second one, lands here rather than slipping past a
    #    column-name allowlist that has never heard of it.
    declared = _DATED_REQUIRED_TRIPLES | _DATED_OPTIONAL
    assert set(observed) <= declared, (
        "undeclared date-bearing column(s): "
        f"{sorted(set(observed) - declared)} — add each to _DATED_REQUIRED "
        "or _DATED_OPTIONAL so it is checked by name")

    # 2. THE NON-VACUITY GUARD, counting CAPABILITIES and not columns. har_rv
    #    publishes two date columns on its own, so a count of columns reaches
    #    len(FAMILY) with one member never looked at; a set of names cannot.
    assert {name for name, _file, _col in observed} == set(FAMILY)

    # 3. And the exact declared set, so a member that stops writing one of its
    #    dated files is a failure rather than a smaller number.
    assert set(observed) >= _DATED_REQUIRED_TRIPLES, (
        "expected dated artifact(s) missing: "
        f"{sorted(_DATED_REQUIRED_TRIPLES - set(observed))}")

    # 4. Only now, the property itself, on every dated column that exists.
    for (name, filename, col), dates in sorted(observed.items()):
        assert dates.max() < is_end, f"{name}/{filename}/{col}"


#: The dated CSVs this family MUST publish, per capability, declared by name.
#: A renamed column, a dropped file, or a member that quietly stops publishing
#: a date is a failure here. The guard this replaced counted matching COLUMNS
#: against `len(FAMILY)`: `har_rv` contributes two of them by itself, so five
#: members could satisfy a threshold of six while the sixth went unchecked.
_DATED_REQUIRED = {
    "realized_vol": {"daily_realized.csv": ("day",)},
    "range_vol": {"range_estimators.csv": ("day",)},
    "har_rv": {"forecasts.csv": ("trained_through", "forecast_for")},
    "jump_risk": {"daily_jump.csv": ("day",)},
    "variance_premium": {"variance_premium.csv": ("day",)},
    "vol_regime": {"regimes.csv": ("day",)},
}

_DATED_REQUIRED_TRIPLES = frozenset(
    (name, filename, col)
    for name, files in _DATED_REQUIRED.items()
    for filename, cols in files.items()
    for col in cols)

#: Dated columns that are legitimately EMPTY on some data and so cannot be
#: required. jump_risk detects no Lee-Mykland jump on this synthetic panel, so
#: `detections.csv` is a header and no rows. If it ever gains rows they are
#: date-checked like every other dated column.
_DATED_OPTIONAL = frozenset({("jump_risk", "detections.csv", "day")})

def _date_bearing(table: pd.DataFrame, col: str):
    """The column's parsed dates, or None when it carries no date at all.

    TWO DELIBERATE RESTRICTIONS, so that the caller's "is this a date column?"
    question has one answer and not a heuristic.

    * Object dtype only. Every date this family writes is text. Handing a
      numeric column to `pd.to_datetime` reads its integers as epoch offsets
      and would invent dates for `n_train`, `minutes` or `position`.
    * `format="ISO8601"`. It accepts `2023-01-02` and a full timestamp, and
      returns NaT for everything else, so `realized_vol`'s `bin_start`
      (a clock time inside the session, "09:30") and the label columns
      `estimator` and `vol_regime` are not dates and need no exception list.
      Free-form inference would have made `bin_start` today's date.
    """
    if table[col].dtype != object:
        return None
    parsed = pd.to_datetime(table[col], format="ISO8601",
                            errors="coerce").dropna()
    return None if parsed.empty else parsed


def _perturb_after(bars: pd.DataFrame, cutoff: pd.Timestamp,
                   date_col: str) -> pd.DataFrame:
    """A copy of `bars` whose rows dated at or after `cutoff` are DIFFERENT.

    Prices are scaled and shifted, volume tripled. Rows before the cutoff are
    untouched byte for byte, so any difference a capability shows between this
    frame and the original is a difference it read from out of sample.
    """
    out = bars.copy()
    mask = out[date_col] >= cutoff
    assert mask.any(), f"perturbation is vacuous: no {date_col} >= {cutoff}"
    for col in ("open", "high", "low", "close", "dOpen", "ATR", "prev_close",
                "prev_day_ret"):
        if col in out.columns:
            out.loc[mask, col] = out.loc[mask, col] * 1.37 + 11.0
    if "volume" in out.columns:
        out.loc[mask, "volume"] = out.loc[mask, "volume"] * 3
    return out


@pytest.fixture(scope="module")
def perturbed_results(ctx, tmp_path_factory):
    """The same family run against a context identical in sample and CHANGED
    out of sample — same prepared frame object otherwise, so nothing is
    re-fetched and nothing else can drift.

    `data_coverage` is carried on the Context rather than recomputed, so it is
    identical by construction and is not what makes the comparison below pass.
    """
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    perturbed = dataclasses.replace(
        ctx,
        frame=_perturb_after(ctx.frame, is_end, "day"),
        aux={sym: _perturb_after(bars, is_end, "caldt")
             for sym, bars in ctx.aux.items()},
        results_root=tmp_path_factory.mktemp("volcap_oos_perturbed"),
    )
    return {name: run_capability(name, perturbed) for name in FAMILY}


def test_no_member_reads_a_bar_at_or_past_is_end(results, perturbed_results):
    """THE STAGE GATE, as the property it is actually named after.

    Two contexts, identical in sample, different out of sample. Every member
    of this family is registered on an IS-only stage, so every metric it
    reports must be bit-identical across the two runs. A capability that lets
    one post-`is_end` bar into a mean, a correlation, a regression or a bin
    edge moves a number here, whatever its CSV then chooses to publish.

    Compared through `json.dumps(sort_keys=True)` because metrics are
    JSON-serializable by contract and a NaN does not equal itself.
    """
    for name in FAMILY:
        clean = json.dumps(results[name]["metrics"], sort_keys=True)
        moved = json.dumps(perturbed_results[name]["metrics"], sort_keys=True)
        assert clean == moved, name


def test_no_member_writes_a_different_in_sample_csv_out_of_sample(
        results, perturbed_results):
    """The artifact half of the same property: the CSV BODIES must match too.

    Compared by file name within each capability, so the two runs' differing
    results roots do not enter. Every CSV the family emits holds in-sample
    rows only, so a byte difference is out-of-sample data reaching the page.
    """
    for name in FAMILY:
        def csvs(bundle):
            return {Path(a["uri"]).name: Path(a["uri"]).read_bytes()
                    for a in bundle[name]["artifacts"]
                    if Path(a["uri"]).suffix.lower() == ".csv"}

        clean, moved = csvs(results), csvs(perturbed_results)
        assert clean, f"{name}: no CSV artifact to compare"
        assert set(clean) == set(moved), name
        for filename, body in clean.items():
            assert body == moved[filename], f"{name}/{filename}"


# -- the caveats are SERVED, not commented ------------------------------------

def test_the_realized_vol_description_says_its_signature_is_flat():
    """The 5-minute convention is adopted for comparability, and whether a
    frame shows the bias it guards against is measured per run. A reader who
    is only ever shown the description must still learn that."""
    text = discover()["realized_vol"].description.lower()
    assert "flat" in text
    assert "comparability" in text


def test_the_realized_vol_description_does_not_blame_bar_aggregation():
    """The description must not explain the signature by saying the bars are
    "already one-minute AGGREGATES" so the noise was "averaged away".
    There is no averaging step on the data path: `AlpacaProvider.fetch_bars`
    passes vendor OHLCV through unchanged and a one-minute bar's close is the
    last trade print of that minute. This test forbids the explanation.
    """
    text = discover()["realized_vol"].description.lower()
    assert "aggregate" not in text
    assert "averaged away" not in text
    assert "autocorrelation" in text


def test_the_realized_vol_run_serves_the_autocorrelation_diagnostic(results):
    """The autocorrelation sign the explanation turns on is MEASURED per
    run, not transcribed from a document about some other instrument."""
    metrics = results["realized_vol"]["metrics"]
    assert "rv_1min_autocorr" in metrics
    assert -1.0 <= metrics["rv_1min_autocorr"] <= 1.0


def test_the_jump_description_declares_its_window_constant_unverified():
    """The disclosure requirement, as a test. K could not be checked against
    the primary source, so the description must say so where a surface will
    render it."""
    text = discover()["jump_risk"].description.lower()
    assert "unverified" in text
    assert "sweep" in text


def test_the_jump_run_prices_the_unverified_window_constant(results):
    """An unverifiable constant is disclosed AND its cost is measured.

    The sweep must contain the K actually in use, must cover more than one
    value (a one-row sweep prices nothing), and must report the spread as a
    served metric so a reader meets the uncertainty beside the headline.
    """
    from chiruta.analyses import _realized as R
    metrics = results["jump_risk"]["metrics"]
    assert metrics["jump_lm_window_verified"] is False
    assert "jump_lm_sweep_spread_ratio" in metrics

    uri = next(a["uri"] for a in results["jump_risk"]["artifacts"]
               if a["uri"].endswith("window_sensitivity.csv"))
    sweep = pd.read_csv(uri)
    assert len(sweep) == len(R.LM_WINDOW_SWEEP) >= 2
    assert int(sweep["in_use"].sum()) == 1
    assert int(sweep.loc[sweep["in_use"], "window_k"].iloc[0]) == \
        metrics["jump_lm_window"]
    assert set(sweep["window_k"]) == set(R.LM_WINDOW_SWEEP)


def test_the_jump_description_names_the_seasonal_adjustment():
    text = discover()["jump_risk"].description.lower()
    assert "seasonal" in text
    assert "unadjusted" in text


def test_the_variance_premium_description_names_the_quarterly_horizon():
    text = discover()["variance_premium"].description.lower()
    assert "quarterly" in text
    assert "extrapolation" in text


def test_the_har_description_says_a_losing_forecast_is_still_a_pass():
    text = discover()["har_rv"].description.lower()
    assert "losing" in text or "whichever way" in text


def test_the_har_headline_states_a_loss_as_plainly_as_a_win():
    """THE BRANCH THE SYNTHETIC RUN NEVER TAKES.

    On this seeded panel HAR wins, so the losing branch of the served headline
    would otherwise never execute in any test — and the losing branch is the
    one the honesty rule is about. Both are exercised directly here, and the
    losing one is required to contain the words that make it unmissable.
    """
    losing = {"har_beats_rw": False, "har_qlike": 0.9, "har_qlike_rw": 0.5,
              "har_qlike_ratio": 1.8, "har_n_forecasts": 1000}
    text = HARCAP._headline(losing)
    assert "DID NOT BEAT" in text
    assert "WORSE" in text
    winning = dict(losing, har_beats_rw=True, har_qlike=0.4,
                   har_qlike_ratio=0.8)
    assert "beat the random-walk benchmark" in HARCAP._headline(winning)
    assert "DID NOT BEAT" not in HARCAP._headline(winning)


# -- what the capabilities publish for each other ------------------------------

def test_the_regime_table_carries_the_shifted_conditioning_column(results):
    """`regime_prev` is the column another analysis would join on, so it must
    be TODAY'S ROW CARRYING YESTERDAY'S LABEL, not today's."""
    uri = next(a["uri"] for a in results["vol_regime"]["artifacts"]
               if a["uri"].endswith("regimes.csv"))
    table = pd.read_csv(uri)
    assert {"regime", "regime_prev"} <= set(table.columns)
    assert table["regime_prev"].iloc[1:].tolist() == \
        table["regime"].iloc[:-1].tolist()
    assert pd.isna(table["regime_prev"].iloc[0])


def test_every_regime_label_is_from_the_declared_vocabulary(results):
    uri = next(a["uri"] for a in results["vol_regime"]["artifacts"]
               if a["uri"].endswith("regimes.csv"))
    labels = set(pd.read_csv(uri)["regime"].dropna().unique())
    assert labels <= set(G.REGIME_NAMES) | {G.WARMUP}


def test_the_jump_run_reports_both_the_adjusted_and_unadjusted_counts(results):
    """The evidence FOR the seasonality adjustment is a served number, not a
    claim: both counts are metrics, so a reader can see how much work the
    adjustment did on their own instrument."""
    metrics = results["jump_risk"]["metrics"]
    assert "jump_lm_detections" in metrics
    assert "jump_lm_detections_raw" in metrics
    assert "jump_lm_first_bin_pct" in metrics
    assert "jump_lm_first_bin_pct_raw" in metrics


def test_the_signature_table_is_an_artifact_of_every_realized_vol_run(results):
    uri = next(a["uri"] for a in results["realized_vol"]["artifacts"]
               if a["uri"].endswith("signature.csv"))
    sig = pd.read_csv(uri)
    assert len(sig) >= 10
    assert {"minutes", "mean_rv", "median_rv", "rv_over_5min"} <= set(sig.columns)


def test_the_floored_forecast_count_is_a_metric(results):
    assert "har_n_floored" in results["har_rv"]["metrics"]
    assert "har_floored_pct" in results["har_rv"]["metrics"]
