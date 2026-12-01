"""The lookahead capability: wires engine.guards.lookahead_audit, emits PL05.

PL05 ("`guards.lookahead_audit` passes, including the structural trials") is
defined in docs/CHECK_IDS.md; this capability is what makes it mechanical.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

CAUSAL_SIGNAL = '''
"""A causal ORB-shaped signal: reads only the setup slice it is handed."""
import numpy as np


def generate(setup_bars, daily_ctx, params):
    ohlc = setup_bars[["open", "high", "low", "close"]].to_numpy()
    side = int(np.sign(ohlc[-1, 3] - ohlc[0, 0]))
    if side == 1:
        stop_level = np.min(ohlc[:, 2])
    elif side == -1:
        stop_level = np.max(ohlc[:, 1])
    else:
        return 0, None, None
    return side, stop_level, params.get("target_R")
'''

# WHERE A REAL LOOKAHEAD CAN ACTUALLY LIVE, established by measurement rather
# than assumed. A next_bar_open signal that scales its stop by
# `len(setup_bars)`, on the theory that the truncate/extend trials change that
# length, does not fail the audit, and the reason is structural: the composer hands `generate` exactly `day_data.iloc[:setup_bars]`
# and a `daily_ctx` whose five fields are all read from row 0
# (chiruta/engine/engine.py), and `_perturb_post_setup` perturbs only rows PAST
# setup_n. So a correctly-composed next_bar_open signal is INCAPABLE of seeing
# perturbed data — the slice is 5 rows whether the day has 30 bars or 3.
#
# That is worth stating plainly because it bounds what a green PL05 means on a
# next_bar_open strategy: there, the audit's power is against a STATEFUL signal
# (signal purity) and against composer/engine drift, not against slice-borne
# leakage, which cannot occur.
#
# The perturbation that CAN reach a signal's legitimate input is the
# stop_trigger one, and it is the case PL05 (docs/CHECK_IDS.md) names
# explicitly: "for `stop_trigger`, the last-setup-bar high/low/close
# perturbation". `_garble_last_setup_bar` rewrites the LAST SETUP BAR's
# high/low/close while preserving its open — so a stop_trigger signal that
# obeys its contract (last setup bar's OPEN only, chiruta/engine/engine.py) is
# unaffected, and one that reads that bar's CLOSE is caught. That is a real
# causality violation, so it is what this fixture does.
NONCAUSAL_SIGNAL = '''
"""A stop_trigger signal that reads the last setup bar's CLOSE.

THE BUG, and it is the one the stop_trigger contract exists to forbid: the
engine's entry scan includes the last setup bar (chiruta/engine/engine.py), so
that bar's close is not known when a stop order would have had to be resting.
Only its OPEN is. The stop_trigger signal contract states this; this violates
it.
"""
import numpy as np


def generate(setup_bars, daily_ctx, params):
    atr = daily_ctx.get("ATR")
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return []
    ref = float(setup_bars["close"].iloc[-1])   # <- must have been ["open"]
    band, stop_atr = params["band_pct"] / 100.0, params["stop_atr"]
    up, down = ref * (1 + band), ref * (1 - band)
    return [(1, up, up - stop_atr * atr, None),
            (-1, down, down + stop_atr * atr, None)]
'''

CAUSAL_STOP_TRIGGER = '''
"""The same signal obeying its contract: last setup bar's OPEN only."""
import numpy as np


def generate(setup_bars, daily_ctx, params):
    atr = daily_ctx.get("ATR")
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return []
    ref = float(setup_bars["open"].iloc[-1])
    band, stop_atr = params["band_pct"] / 100.0, params["stop_atr"]
    up, down = ref * (1 + band), ref * (1 - band)
    return [(1, up, up - stop_atr * atr, None),
            (-1, down, down + stop_atr * atr, None)]
'''

_NEXT_BAR_OPEN = {"entry_type": "next_bar_open", "stop_fill": "gap_aware",
                  "atr_period": 14, "daily_adjustment": "raw"}
_STOP_TRIGGER = {"entry_type": "stop_trigger", "stop_fill": "exact",
                 "atr_period": 5, "daily_adjustment": "raw"}


def _doc(signal_ref: str, execution: dict, setup_bars: int,
         params: dict, dates: dict = None) -> dict:
    return {
        "spec": {
            "contract": "strategy_spec.v2", "schema_version": 2,
            "name": "LOOKSYN", "version": 1, "symbol": "SYN",
            "dates": dates or {"start": "2026-01-05", "is_end": "2026-01-16",
                               "end": "2026-01-23"},
            "params": params,
            "costs": {
                "commission": {"value": 0.0005, "unit": "per_share"},
                "slippage": {"value": 0.0, "unit": "per_share"}},
            "signal_ref": signal_ref,
            "execution": dict(execution),
        },
        "engine": {"setup_bars": setup_bars, "risk": 0.01, "max_Lev": 4,
                   "AUM_0": 25000, "one_trade_per_day": True,
                   "stop_tp_conflict": "earliest_hit_wins"},
    }


def _ctx(tmp_path, source: str, execution: dict = None,
         setup_bars: int = 5, params: dict = None, dates: dict = None):
    execution = execution or _NEXT_BAR_OPEN
    params = params if params is not None else {"or_candles": 5}
    sig_dir = tmp_path / "sig"
    sig_dir.mkdir(exist_ok=True)
    (sig_dir / "s.py").write_text(textwrap.dedent(source), encoding="utf-8")
    sdir = tmp_path / "LOOKSYN"
    sdir.mkdir(exist_ok=True)
    (sdir / "strategy.yaml").write_text(
        yaml.safe_dump(_doc("sig/s.py", execution, setup_bars, params, dates)),
        encoding="utf-8")
    return make_context(sdir, SyntheticProvider(seed=11),
                        results_root=tmp_path / "results", root=tmp_path,
                        timestamp="20260712_000000")


def test_registered_with_an_is_only_stage():
    cap = discover()["lookahead"]
    assert cap.stage == "sensitivity"   # IS_ONLY_STAGES, and it must not lie
    assert cap.category == "validation"


def test_a_causal_signal_passes_pl05(tmp_path):
    result = run_capability("lookahead", _ctx(tmp_path, CAUSAL_SIGNAL))
    validate(result)
    assert result["status"] == "pass"
    pl05 = [v for v in result["verdicts"] if v["item"] == "PL05"]
    assert len(pl05) == 1, "exactly one PL05 verdict"
    assert pl05[0]["verdict"] == "pass"
    assert pl05[0]["source"] == "auto"
    # Trade-count disclosure rule: the claim must carry its own count.
    assert result["metrics"]["lookahead_n_days_audited"] >= 3
    assert f"n={result['metrics']['lookahead_n_days_audited']:,}" \
        in pl05[0]["detail"]


_ST_PARAMS = {"band_pct": 0.3, "stop_atr": 1.5}


def test_a_noncausal_stop_trigger_signal_fails_pl05_and_does_not_raise(tmp_path):
    """The capability REPORTS the defect; it does not explode.

    A capability that let LookaheadError escape would produce no result.json at
    all, so the finding would exist only in a traceback — unreadable by the
    report, the reviewer and any rendering surface alike.

    The defect is the one PL05 (docs/CHECK_IDS.md) names for stop_trigger:
    reading the last setup bar's close, which the entry scan has not yet
    passed. `_garble_last_setup_bar` is what exposes it.
    """
    ctx = _ctx(tmp_path, NONCAUSAL_SIGNAL, _STOP_TRIGGER, 1, _ST_PARAMS)
    result = run_capability("lookahead", ctx)
    validate(result)
    assert result["status"] == "fail"
    pl05 = [v for v in result["verdicts"] if v["item"] == "PL05"][0]
    assert pl05["verdict"] == "fail"
    # The detail must NAME the day and the trial, or it is not actionable.
    assert "trial" in pl05["detail"].lower()
    assert result["metrics"]["lookahead_first_failing_day"] is not None
    assert result["metrics"]["lookahead_pass"] is False


def test_the_contract_obeying_stop_trigger_signal_passes(tmp_path):
    """The control for the test above: same shape, reads OPEN not CLOSE.

    Without this, a PL05 'fail' would be consistent with the garble trial
    rejecting every stop_trigger signal, causal or not — which would make the
    verdict worthless rather than strict.
    """
    ctx = _ctx(tmp_path, CAUSAL_STOP_TRIGGER, _STOP_TRIGGER, 1, _ST_PARAMS)
    result = run_capability("lookahead", ctx)
    validate(result)
    assert result["status"] == "pass"
    pl05 = [v for v in result["verdicts"] if v["item"] == "PL05"][0]
    assert pl05["verdict"] == "pass"
    assert "garble" in pl05["detail"], (
        "a stop_trigger pass must say the last-setup-bar garble ran — that is "
        "the half of PL05 specific to this entry type")


def test_it_never_audits_a_day_at_or_past_is_end(tmp_path):
    """stage='sensitivity' is in guards.IS_ONLY_STAGES. The label must
    describe the window actually read, not merely be declared."""
    ctx = _ctx(tmp_path, CAUSAL_SIGNAL)
    result = run_capability("lookahead", ctx)
    audited = Path(result["artifacts"][0]["uri"])
    import pandas as pd
    days = pd.to_datetime(pd.read_csv(audited)["day"])
    assert len(days) > 0
    assert days.max() < pd.Timestamp(ctx.spec["dates"]["is_end"])


#: One in-sample session: `start` and `is_end` one day apart, so the sliced
#: frame is nonempty (it clears the `frame.empty` refusal) and the single day it
#: holds is the one the engine's loop never evaluates. n_available is then 0.
_ONE_IS_DAY = {"start": "2026-01-05", "is_end": "2026-01-06",
               "end": "2026-01-23"}


def test_zero_audited_days_is_never_a_pass(tmp_path):
    """Zero audited days is never a pass.

    `audit_days` can return `failure=None` because nothing was audited, not
    because everything audited was clean, and the two must be distinguishable
    at the verdict: `if summary["failure"] is None` alone would emit a passing
    PL05 either way. A check ID cannot be satisfied by an audit that never
    ran (never report an empty result as a finding — and a pass IS a finding
    here, it is the one a lock ceremony reads).
    """
    ctx = _ctx(tmp_path, CAUSAL_SIGNAL, dates=_ONE_IS_DAY)
    result = run_capability("lookahead", ctx)
    validate(result)
    assert result["metrics"]["lookahead_n_days_auditable"] == 0, (
        "fixture no longer reproduces the zero-audited-days precondition")
    assert result["metrics"]["lookahead_n_days_audited"] == 0
    assert result["status"] == "fail"
    assert result["metrics"]["lookahead_pass"] is False
    pl05 = [v for v in result["verdicts"] if v["item"] == "PL05"][0]
    assert pl05["verdict"] == "fail"
    # It must not be mistakable for the OTHER fail: no day leaked, none ran.
    assert result["metrics"]["lookahead_first_failing_day"] is None
    assert result["metrics"]["lookahead_inconclusive"] is True
    assert "no in-sample day" in pl05["detail"]


def test_the_reported_trial_count_includes_the_stop_trigger_garble(tmp_path):
    """The reported trial count includes every trial actually run.

    `N_TRIALS + 3` counts the noise trials plus 50% noise, truncate and extend.
    For `stop_trigger` the guard ALSO runs the last-setup-bar garble — the one
    trial PL05 names for that entry type, and the only one with
    teeth against the signal itself — and the metric, the verdict detail and
    the Markdown artifact once all reported one trial fewer than were run. Both
    entry types are asserted here: an off-by-one that is also wrong for
    next_bar_open would be a different defect.
    """
    st_dir, nb_dir = tmp_path / "st", tmp_path / "nb"
    st_dir.mkdir()
    nb_dir.mkdir()
    st = run_capability("lookahead", _ctx(st_dir, CAUSAL_STOP_TRIGGER,
                                          _STOP_TRIGGER, 1, _ST_PARAMS))
    assert st["metrics"]["lookahead_n_trials_per_day"] == 7
    pl05 = [v for v in st["verdicts"] if v["item"] == "PL05"][0]
    assert "7 trials each" in pl05["detail"]
    note = [a["uri"] for a in st["artifacts"]
            if a["label"] == "lookahead audit summary"][0]
    assert "Trials per day : 7 " in Path(note).read_text(encoding="utf-8")

    nb = run_capability("lookahead", _ctx(nb_dir, CAUSAL_SIGNAL))
    assert nb["metrics"]["lookahead_n_trials_per_day"] == 6
    assert "6 trials each" in [v for v in nb["verdicts"]
                               if v["item"] == "PL05"][0]["detail"]


def test_result_json_on_disk_equals_the_returned_dict(tmp_path):
    result = run_capability("lookahead", _ctx(tmp_path, CAUSAL_SIGNAL))
    path = [a["uri"] for a in result["artifacts"] if a["label"] == "RunResult"][0]
    assert json.loads(Path(path).read_text(encoding="utf-8")) == result
