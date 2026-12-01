"""Mechanism tests for the daily_features hook in make_context.

Toy signal modules are written to tmp dirs (signal_ref resolved against
root=tmp, mirroring the test_capabilities.py fixture shape). The hook's
validations must all fail LOUD; hook-less strategies must be untouched.
"""
import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta import analyses
from chiruta.analyses import _FRAME_COLUMNS, make_context
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.guards import LookaheadError
from tests.analyses.test_capabilities import STRATEGY_DOC

BASE_SIG = (
    "def generate(setup_bars, daily_ctx, params):\n"
    "    return 0, None, None\n"
)

HOOK_SIG = BASE_SIG + (
    "\n"
    "def daily_features(daily, params):\n"
    "    out = daily[[\"day\"]].copy()\n"
    "    out[\"toy_sma_prev\"] = (daily[\"prev_close\"]\n"
    "                             .rolling(3, min_periods=3).mean())\n"
    "    return out\n"
)


class _ExtraColumnProvider:
    """SyntheticProvider plus one extra per-bar column on the 1Min series.

    Mirrors the frame shape of a CSV provider whose file carries a `spread`
    column — BAR_COLUMNS + `spread` — without needing a CSV file. The rule
    under test is "columns the provider actually put on the frame", not any
    one data source. 1D bars pass through untouched, as
    they do there.
    """

    name = "synthetic_extra"

    def __init__(self, column: str, seed: int = 42) -> None:
        self.column = column
        self._inner = SyntheticProvider(seed=seed)

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        bars = self._inner.fetch_bars(symbol, timeframe, start_date, end_date,
                                      adjustment)
        if timeframe != "1Min" or bars.empty:
            return bars
        bars = bars.copy()
        bars[self.column] = np.arange(len(bars), dtype=float)
        return bars


class _DailyOpenPerturbingProvider:
    """SyntheticProvider with the DAILY open garbled on a chosen set of days.

    The 1D series is the target on purpose, and the precision matters: the
    hook's `prev_open` derives from `dOpen`, which `prepare_data` takes from
    the 1D bars (chiruta/engine/data.py). Garbling intraday OHLC does not move
    `prev_open` at all — a perturbation test built that way would pass while
    proving nothing.

    Only `open` is garbled: `calculate_atr` reads high/low/close
    (chiruta/engine/data.py), so ATR, prev_close and prev_day_ret are untouched
    and the comparison isolates the column under test.
    """

    name = "synthetic_daily_open_perturbed"

    def __init__(self, garble_days, seed: int = 42) -> None:
        self.garble_days = frozenset(garble_days)
        self._inner = SyntheticProvider(seed=seed)

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        bars = self._inner.fetch_bars(symbol, timeframe, start_date, end_date,
                                      adjustment)
        if timeframe != "1D" or bars.empty:
            return bars
        bars = bars.copy()
        day = pd.to_datetime(bars["caldt"]).dt.date.astype(str)
        mask = day.isin(self.garble_days).to_numpy()
        bars.loc[mask, "open"] = bars.loc[mask, "open"].to_numpy() * 1.5 + 17.0
        return bars


def _day_labels(ctx) -> list[str]:
    """The frame's trading days as ISO strings, in order."""
    return [pd.Timestamp(d).date().isoformat()
            for d in sorted(pd.unique(ctx.frame["day"]))]


def _make_ctx(tmp_path, signal_src, provider=None):
    doc = copy.deepcopy(STRATEGY_DOC)
    doc["spec"]["name"] = "HOOK_SYN"
    doc["spec"]["signal_ref"] = "signal_under_test.py"
    (tmp_path / "signal_under_test.py").write_text(signal_src,
                                                   encoding="utf-8")
    sdir = tmp_path / "HOOK_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return make_context(sdir, provider or SyntheticProvider(seed=42),
                        results_root=tmp_path / "results", root=tmp_path,
                        timestamp="20260731_000000")


def _hook_variant(body: str) -> str:
    """A signal module whose daily_features has the given body lines."""
    return BASE_SIG + "\ndef daily_features(daily, params):\n" + body


#: Surfaces the derived hook input as a feature column, so a merged frame
#: column can be compared against a hand computation.
OPEN_SIG = _hook_variant(
    "    out = daily[[\"day\"]].copy()\n"
    "    out[\"toy_open_prev\"] = daily[\"prev_open\"]\n"
    "    return out\n")

#: Reports the SHAPE of its own input as float columns, so the assertion lands
#: on a merged frame column rather than on an exception raised inside the hook
#: (the mutation must fail the assertion under test, not crash elsewhere).
PROBE_SIG = _hook_variant(
    "    out = daily[[\"day\"]].copy()\n"
    "    out[\"probe_has_dopen\"] = float(\"dOpen\" in daily.columns)\n"
    "    out[\"probe_has_prev_open\"] = float(\"prev_open\" in daily.columns)\n"
    "    out[\"probe_n_input_cols\"] = float(len(daily.columns))\n"
    "    return out\n")


def test_no_hook_frame_unchanged(tmp_path):
    """Regression: strategies without the hook keep the exact 11 baseline
    columns — existing strategies are untouched by the hook."""
    ctx = _make_ctx(tmp_path, BASE_SIG)
    assert list(ctx.frame.columns) == list(_FRAME_COLUMNS)


def test_hook_columns_merged_and_hand_computed(tmp_path):
    ctx = _make_ctx(tmp_path, HOOK_SIG)
    assert "toy_sma_prev" in ctx.frame.columns
    per_day = ctx.frame.groupby("day", sort=True)
    # Constant within each day (per-day feature broadcast onto minute rows).
    assert (per_day["toy_sma_prev"].nunique(dropna=False) == 1).all()
    # Values equal a direct hand computation from the same frame.
    daily_pc = per_day["prev_close"].first()
    expected = daily_pc.rolling(3, min_periods=3).mean()
    merged = per_day["toy_sma_prev"].first()
    pd.testing.assert_series_equal(merged, expected,
                                   check_names=False)


def test_hook_warmup_nans_survive_merge(tmp_path):
    ctx = _make_ctx(tmp_path, HOOK_SIG)
    daily = ctx.frame.groupby("day", sort=True)["toy_sma_prev"].first()
    # prev_close is NaN on day 0, so rolling(3, min_periods=3) is NaN
    # through day 2; first valid value lands on day 3.
    assert daily.iloc[:3].isna().all()
    assert daily.iloc[3:].notna().all()


def test_hook_column_collision_refused(tmp_path):
    sig = _hook_variant(
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"ATR\"] = 1.0\n"
        "    return out\n")
    with pytest.raises(ValueError, match="collide"):
        _make_ctx(tmp_path, sig)


def test_provider_column_survives_non_colliding_hook(tmp_path):
    """The widened reserved set must not become over-broad: an ordinary hook
    still merges cleanly onto a frame that carries provider columns, and the
    provider's own column keeps its name."""
    ctx = _make_ctx(tmp_path, HOOK_SIG, provider=_ExtraColumnProvider("spread"))
    assert "spread" in ctx.frame.columns
    assert "toy_sma_prev" in ctx.frame.columns
    suffixed = [c for c in ctx.frame.columns if c.endswith(("_x", "_y"))]
    assert not suffixed, f"merge renamed columns: {suffixed}"


def test_merge_refuses_overlap_even_if_precheck_bypassed(tmp_path,
                                                        monkeypatch):
    """Belt-and-braces: the pre-check exists for the readable message, but the
    merge itself must refuse an overlap, so a future gap in the check fails
    loud instead of silently renaming a column."""
    def _passthrough(fn, daily, params, *args, **kwargs):
        out = daily[["day"]].copy()
        out["spread"] = 1.0
        return out

    monkeypatch.setattr(analyses, "_validated_features", _passthrough)
    with pytest.raises(ValueError, match="columns overlap"):
        _make_ctx(tmp_path, HOOK_SIG, provider=_ExtraColumnProvider("spread"))


def test_provider_shadowing_baseline_column_refused(tmp_path):
    """The symmetric hazard, one level up: a provider emitting a per-bar
    column named like a daily feature is suffixed by prepare_data's OWN merge
    (chiruta/engine/data.py). That merge is inside the frozen engine, so the
    refusal lives here — and it fires before the hook runs at all."""
    with pytest.raises(ValueError, match="ATR_x") as excinfo:
        _make_ctx(tmp_path, BASE_SIG, provider=_ExtraColumnProvider("ATR"))
    # Names the offending column AND what to do about it: a provider author
    # must not have to read this module to act on the refusal.
    assert "Rename the provider's column" in str(excinfo.value)


def test_hook_duplicate_day_refused(tmp_path):
    sig = _hook_variant(
        "    import pandas as pd\n"
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"toy_x\"] = 1.0\n"
        "    return pd.concat([out, out.iloc[[0]]], ignore_index=True)\n")
    with pytest.raises(ValueError, match="duplicate day"):
        _make_ctx(tmp_path, sig)


def test_hook_non_numeric_column_refused(tmp_path):
    sig = _hook_variant(
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"toy_label\"] = \"up\"\n"
        "    return out\n")
    with pytest.raises(ValueError, match="float-coercible"):
        _make_ctx(tmp_path, sig)


def test_hook_shift_minus_one_is_lookahead(tmp_path):
    """Positive control for the prefix-invariance check: a hook reading the
    NEXT day's close must be refused."""
    sig = _hook_variant(
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"toy_next\"] = daily[\"prev_close\"].shift(-1)\n"
        "    return out\n")
    with pytest.raises(LookaheadError, match="not causal"):
        _make_ctx(tmp_path, sig)


# ---------------------------------------------------------------------------
# prev_open — the derived hook input
#
# guards.lookahead_audit CANNOT test any of this and is deliberately not wired
# in: it perturbs bars WITHIN ONE DAY (chiruta/engine/guards.py), while this
# feature is cross-day and its value is constant within a day. These tests go
# through the real make_context path instead.
# ---------------------------------------------------------------------------

def test_prev_open_is_prior_session_daily_open(tmp_path):
    """prev_open(t) == dOpen(t-1), against a hand computation off the frame."""
    ctx = _make_ctx(tmp_path, OPEN_SIG)
    per_day = ctx.frame.groupby("day", sort=True)
    expected = per_day["dOpen"].first().shift(1)
    actual = per_day["toy_open_prev"].first()
    pd.testing.assert_series_equal(actual, expected, check_names=False)
    # Day 0 has no prior session; every later day does.
    assert pd.isna(actual.iloc[0])
    assert actual.iloc[1:].notna().all()


def test_hook_never_sees_same_day_open(tmp_path):
    """dOpen is read only to derive prev_open and DROPPED before the call.

    The same-day open stays withheld, which is the property the hook's
    design rests on: every causal-rolling output of the hook is
    prior-day-safe by construction.
    """
    ctx = _make_ctx(tmp_path, PROBE_SIG)
    per_day = ctx.frame.groupby("day", sort=True)
    assert (per_day["probe_has_dopen"].first() == 0.0).all()
    assert (per_day["probe_has_prev_open"].first() == 1.0).all()
    # day + ATR + prev_close + prev_day_ret + prev_open, and nothing else.
    assert (per_day["probe_n_input_cols"].first() == 5.0).all()


def test_future_daily_opens_do_not_move_past_features(tmp_path):
    """INVARIANCE: garbling the daily opens of every day >= T must not move the
    feature on any day <= T. Vacuous without its positive control below."""
    (tmp_path / "clean").mkdir()
    (tmp_path / "garbled").mkdir()
    clean = _make_ctx(tmp_path / "clean", OPEN_SIG)
    days = _day_labels(clean)
    t = len(days) // 2
    garbled = _make_ctx(tmp_path / "garbled", OPEN_SIG,
                        provider=_DailyOpenPerturbingProvider(days[t:]))
    a = clean.frame.groupby("day", sort=True)["toy_open_prev"].first()
    b = garbled.frame.groupby("day", sort=True)["toy_open_prev"].first()
    upto = pd.Timestamp(days[t])
    pd.testing.assert_series_equal(a[a.index <= upto], b[b.index <= upto])


def test_prior_day_open_change_moves_the_feature(tmp_path):
    """POSITIVE CONTROL for the invariance test: garble day T-1's daily open
    alone and the feature at day T MUST change — and nothing else may."""
    (tmp_path / "clean").mkdir()
    (tmp_path / "garbled").mkdir()
    clean = _make_ctx(tmp_path / "clean", OPEN_SIG)
    days = _day_labels(clean)
    t = len(days) // 2
    garbled = _make_ctx(tmp_path / "garbled", OPEN_SIG,
                        provider=_DailyOpenPerturbingProvider([days[t - 1]]))
    a = clean.frame.groupby("day", sort=True)["toy_open_prev"].first()
    b = garbled.frame.groupby("day", sort=True)["toy_open_prev"].first()
    day_t = pd.Timestamp(days[t])
    assert a.loc[day_t] != b.loc[day_t]
    others = a.index != day_t
    pd.testing.assert_series_equal(a[others], b[others])


def test_hook_feature_named_prev_open_refused(tmp_path):
    """The reserved set is frame columns UNION the derived names: prev_open now
    has TWO producers, and a feature of that name would land a frame column
    meaning something different from the hook input it shares a name with."""
    sig = _hook_variant(
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"prev_open\"] = daily[\"prev_close\"] * 0.5\n"
        "    return out\n")
    with pytest.raises(ValueError, match="collide") as excinfo:
        _make_ctx(tmp_path, sig)
    # Provenance must be right, not merely present: prev_open is neither
    # baseline nor provider-supplied.
    assert "derived hook input" in str(excinfo.value)


def test_provider_column_named_prev_open_refused(tmp_path):
    """A provider emitting a per-bar prev_open is refused by the NEW guard.

    _assert_no_shadowed_columns is blind here and must not be read as covering
    it: nothing merges prev_open onto the frame, so there is no _x/_y rename
    to detect — just one name meaning two different quantities.
    """
    with pytest.raises(ValueError, match="prev_open") as excinfo:
        _make_ctx(tmp_path, BASE_SIG,
                  provider=_ExtraColumnProvider("prev_open"))
    assert "Rename the provider's column" in str(excinfo.value)


def test_hook_full_sample_normalizer_is_lookahead(tmp_path):
    """Positive control: a full-series mean() bakes future rows into every
    value — the classic quiet leak no per-day tamper test catches."""
    sig = _hook_variant(
        "    out = daily[[\"day\"]].copy()\n"
        "    out[\"toy_norm\"] = (daily[\"prev_close\"]\n"
        "                         / daily[\"prev_close\"].mean())\n"
        "    return out\n")
    with pytest.raises(LookaheadError, match="not causal"):
        _make_ctx(tmp_path, sig)
