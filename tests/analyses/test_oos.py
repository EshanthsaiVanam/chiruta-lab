"""Tests for the oos validation capability (chiruta/analyses/oos.py).

Covers the acceptance criteria: R29/R31 compute and emit correctly
(including fail cases), and the four lock behaviors — unlocked refuses,
config-hash mismatch refuses, second-run-same-version refuses, version bump
allows — plus the burn-at-gate regression and the
prechecks-never-burn guarantees, all at capability level.
"""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

import chiruta.analyses.oos
from chiruta import analyses
from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.oos import (R29_MIN_TRADES, degradation, locate_is_sharpe,
                          r29_verdict, r31_verdict, validate_oos_data)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.engine import run_backtest

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# IS 2025-09-01..2025-12-01 (~64 bdays), OOS 2025-12-01..2026-04-01
# (~87 bdays): the synthetic OOS window trades most days, so R29's
# >= 30 threshold has ~2.8x headroom.
OOS_DOC = copy.deepcopy(STRATEGY_DOC)
OOS_DOC["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2025-12-01",
                            "end": "2026-04-01"}
IS_END = pd.Timestamp(OOS_DOC["spec"]["dates"]["is_end"])


@pytest.fixture(scope="module")
def strategy_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("oos")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(OOS_DOC),
                                        encoding="utf-8")
    return sdir


@pytest.fixture(scope="module")
def ctx(strategy_dir):
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=strategy_dir.parent / "results",
                        root=REPO_ROOT, timestamp="20260714_000000")


@pytest.fixture(scope="module")
def is_result(ctx):
    """The honest end-to-end IS backtest result.json (data_hash ==
    ctx.data_hash), which locate_is_sharpe must find."""
    return run_capability("backtest", ctx)


def _locked_ctx(ctx, manifest_path: Path, ts: str):
    """Manifest with a provenance-matching backtest stage + a broad-hash
    lock, then a Context pointed at it (the real pre-OOS state)."""
    m = guards.load_manifest(manifest_path, ctx.strategy)
    m = guards.record_stage(m, "backtest", ctx.lock_hash, ctx.data_hash)
    m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)
    return dataclasses.replace(ctx, manifest_path=manifest_path, timestamp=ts)


def _oos_manifest(manifest_path: Path) -> dict:
    return guards.load_manifest(manifest_path)["oos"]


@pytest.fixture(scope="module")
def happy(ctx, is_result, tmp_path_factory):
    """One successful gated OOS run, shared by the read-only tests."""
    manifest_path = tmp_path_factory.mktemp("happy") / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000001")
    result = run_capability("oos", octx)
    return result, octx


# -- registry + context wiring --------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["oos"].category == "validation"
    assert registry["oos"].stage == "oos"
    # oos is the one stage that may touch dates past is_end — by design
    assert registry["oos"].stage not in guards.IS_ONLY_STAGES


def test_make_context_populates_gate_fields(ctx, strategy_dir):
    assert ctx.manifest_path == strategy_dir / "manifest.json"
    raw = yaml.safe_load((strategy_dir / "strategy.yaml").read_text(
        encoding="utf-8"))
    expected = guards.strategy_lock_hash(
        raw["spec"], raw["engine"], REPO_ROOT / raw["spec"]["signal_ref"])
    assert ctx.lock_hash == expected
    assert len(ctx.lock_hash) == 64 and int(ctx.lock_hash, 16) >= 0


# -- happy path -----------------------------------------------------------------

def test_oos_capability_happy_path(happy, ctx, is_result):
    result, octx = happy
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "oos"
    assert result["category"] == "validation"

    assert [v["item"] for v in result["verdicts"]] == ["R29", "R31"]
    assert all(v["source"] == "auto" for v in result["verdicts"])
    metrics = result["metrics"]
    assert metrics["oos_n_trades"] >= R29_MIN_TRADES
    assert result["verdicts"][0]["verdict"] == "pass"  # R29
    # the IS Sharpe is READ from the locked backtest result, not recomputed
    assert metrics["is_sharpe"] == is_result["metrics"]["sharpe"]
    assert metrics["is_source"].endswith("result.json")
    # seed-42 fixture has a negative IS Sharpe: R31 passes trivially
    # (original semantics, preserved and flagged in the verdict detail)
    assert metrics["is_sharpe"] < 0
    assert result["verdicts"][1]["verdict"] == "pass"
    assert "trivially" in result["verdicts"][1]["detail"]
    assert metrics["r29_pass"] is True and metrics["r31_pass"] is True
    assert metrics["lock_version"] == 1
    assert metrics["oos_start"] >= "2025-12-01"

    outdir = (Path(octx.results_root) / "ORB_SYN" / "oos"
              / "20260714_000001")
    for fname in ("results.csv", "equity.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname
    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result

    oos = _oos_manifest(octx.manifest_path)
    assert [r["version"] for r in oos["runs"]] == [1]
    assert oos["runs"][0]["config_hash"] == ctx.lock_hash
    assert oos["attempts"][-1]["allowed"] is True


def _last_is_day(ctx) -> pd.Timestamp:
    days = pd.DatetimeIndex(sorted(ctx.frame["day"].unique()))
    return pd.Timestamp(days[days < IS_END].max())


def test_results_csv_is_oos_window_plus_its_seed_row(happy, ctx):
    """v0.1.2: the OOS run starts one warm-up day early so the first OOS
    day is evaluated. The CSV keeps that one row: it is the engine's AUM seed
    (no trade, AUM_0), dated the last IS day, so AUM-derived returns (e.g.
    montecarlo) cover every OOS day. Nothing else before is_end may appear."""
    _result, octx = happy
    csv_path = (Path(octx.results_root) / "ORB_SYN" / "oos"
                / "20260714_000001" / "results.csv")
    df = pd.read_csv(csv_path)
    dates = pd.to_datetime(df["Date"])
    before = df[dates < IS_END]
    assert len(before) == 1, "exactly one pre-OOS row: the warm-up seed"
    assert pd.Timestamp(before["Date"].iloc[0]) == _last_is_day(ctx)
    assert before["in_trade"].iloc[0] == 0
    assert before["AUM"].iloc[0] == pytest.approx(ctx.config.aum_0)
    assert dates.iloc[1:].min() >= IS_END


def test_oos_engine_sees_oos_days_plus_one_warm_up_day(ctx, is_result, tmp_path, monkeypatch):
    """The engine runs exactly once, only on OOS days, and only AFTER the
    gate has burned the shot."""
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000002")
    real = analyses.oos.run_backtest
    calls = []

    def spy(frame, config, params, generate):
        attempts = _oos_manifest(manifest_path)["attempts"]
        calls.append({"min_day": frame["day"].min(),
                      "burned_first": bool(attempts)
                      and attempts[-1]["allowed"]})
        return real(frame, config, params, generate)

    monkeypatch.setattr(analyses.oos, "run_backtest", spy)
    run_capability("oos", octx)
    assert len(calls) == 1
    # v0.1.2: exactly one IS day reaches the engine, the warm-up seed,
    # which the engine never trades (row 0).
    assert calls[0]["min_day"] == _last_is_day(ctx)
    assert calls[0]["burned_first"], "engine must only run post-gate"
    assert ctx.frame["day"].min() < IS_END, \
        "fixture must include IS days or the window proof is vacuous"


def test_first_oos_day_is_evaluated_like_any_other(ctx, is_result, tmp_path,
                                                   monkeypatch):
    """v0.1.2, planted: the engine loop starts at t = 1, so the first day
    of the frame it is given is never traded. With the warm-up day the first
    OOS day must get the decision it gets mid-series, in one run over the
    whole frame. Before the fix it was the AUM seed: side 0."""
    full, _ = run_backtest(ctx.frame, ctx.config, ctx.params, ctx.generate)
    fdates = pd.to_datetime(full["Date"])
    first_oos = fdates[fdates >= IS_END].min()
    ref_side = int(full.loc[fdates == first_oos, "side"].iloc[0])
    assert ref_side != 0, "fixture must trade on the first OOS day or the check is vacuous"

    octx = _locked_ctx(ctx, tmp_path / "manifest.json", "20260714_000020")
    real = analyses.oos.run_backtest
    got = {}

    def spy(frame, config, params, generate):
        got["res"], diag = real(frame, config, params, generate)
        return got["res"], diag

    monkeypatch.setattr(analyses.oos, "run_backtest", spy)
    result = run_capability("oos", octx)
    res = got["res"]
    rdates = pd.to_datetime(res["Date"])
    assert int(res.loc[rdates == first_oos, "side"].iloc[0]) == ref_side
    m = result["metrics"]
    assert m["oos_first_day_evaluated"] is True
    assert m["oos_warm_up_day"] == _last_is_day(ctx).date().isoformat()
    assert m["oos_n_days"] == int((rdates >= IS_END).sum())


# -- the four lock behaviors ----------------------------------------------------

def test_oos_refuses_when_not_locked_and_logs_attempt(ctx, is_result, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    octx = dataclasses.replace(ctx, manifest_path=manifest_path,
                               timestamp="20260714_000003")
    with pytest.raises(guards.OOSLockError, match="not locked"):
        run_capability("oos", octx)
    oos = _oos_manifest(manifest_path)
    assert len(oos["attempts"]) == 1 and oos["attempts"][0]["allowed"] is False
    assert oos["runs"] == []
    # the refusal did not burn: locking now allows the run
    octx = _locked_ctx(ctx, manifest_path, "20260714_000004")
    assert run_capability("oos", octx)["status"] == "pass"


def test_oos_refuses_on_lock_hash_mismatch_no_burn(ctx, is_result, tmp_path,
                                                   strategy_dir):
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000005")
    # post-lock tamper: a Context whose recomputed broad hash differs
    # (e.g. the engine section was edited after locking)
    raw = yaml.safe_load((strategy_dir / "strategy.yaml").read_text(
        encoding="utf-8"))
    tampered = guards.strategy_lock_hash(
        raw["spec"], {**raw["engine"], "risk": 0.02},
        REPO_ROOT / raw["spec"]["signal_ref"])
    bad = dataclasses.replace(octx, lock_hash=tampered)
    with pytest.raises(guards.OOSLockError, match="does not match the lock"):
        run_capability("oos", bad)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"][-1]["allowed"] is False and oos["runs"] == []
    # the mismatch refusal did not burn: the true context still runs
    assert run_capability("oos", octx)["status"] == "pass"


def test_oos_second_run_same_version_refused(ctx, is_result, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000006")
    assert run_capability("oos", octx)["status"] == "pass"
    octx2 = dataclasses.replace(octx, timestamp="20260714_000007")
    with pytest.raises(guards.OOSLockError, match="burned"):
        run_capability("oos", octx2)
    oos = _oos_manifest(manifest_path)
    assert [a["allowed"] for a in oos["attempts"]] == [True, False]
    assert len(oos["runs"]) == 1


def test_oos_version_bump_re_lock_allows_second_run(ctx, is_result, tmp_path,
                                                    tmp_path_factory):
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000008")
    assert run_capability("oos", octx)["status"] == "pass"

    # bump version in strategy.yaml -> fresh context -> fresh IS backtest
    # (the provenance chain forces re-running backtest under the new hash)
    tmp2 = tmp_path_factory.mktemp("oos_v2")
    sdir2 = tmp2 / "ORB_SYN"
    sdir2.mkdir()
    doc2 = copy.deepcopy(OOS_DOC)
    doc2["spec"]["version"] = 2
    (sdir2 / "strategy.yaml").write_text(yaml.safe_dump(doc2),
                                         encoding="utf-8")
    ctx2 = make_context(sdir2, SyntheticProvider(seed=42),
                        results_root=tmp2 / "results", root=REPO_ROOT,
                        timestamp="20260714_000009")
    assert ctx2.lock_hash != ctx.lock_hash  # version is in the lock material
    run_capability("backtest", ctx2)

    m = guards.load_manifest(manifest_path, ctx2.strategy)
    m = guards.record_stage(m, "backtest", ctx2.lock_hash, ctx2.data_hash)
    m = guards.lock_oos(m, ctx2.spec, lock_hash=ctx2.lock_hash)  # 2 > 1: ok
    guards.save_manifest(manifest_path, m)

    octx2 = dataclasses.replace(ctx2, manifest_path=manifest_path,
                                timestamp="20260714_000010")
    assert run_capability("oos", octx2)["status"] == "pass"
    oos = _oos_manifest(manifest_path)
    assert [r["version"] for r in oos["runs"]] == [1, 2]


# -- burn-at-gate ---------------------------------------------------------------

def test_burn_at_gate_engine_crash_burns_shot(ctx, is_result, tmp_path,
                                              monkeypatch):
    """A gate pass burns the shot even if the run crashes before being
    recorded — the capability-level analog of the guards
    regression (tests/core/test_guards.py::test_oos_shot_burns_at_gate_time)."""
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000011")

    def raiser(*args, **kwargs):
        raise RuntimeError("simulated crash after the gate")

    monkeypatch.setattr(analyses.oos, "run_backtest", raiser)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_capability("oos", octx)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"][-1]["allowed"] is True  # the shot IS burned
    assert oos["runs"] == []                       # ...but never recorded

    monkeypatch.undo()
    octx2 = dataclasses.replace(octx, timestamp="20260714_000012")
    with pytest.raises(guards.OOSLockError, match="burned"):
        run_capability("oos", octx2)


# -- prechecks never burn -------------------------------------------------------

def test_missing_backtest_stage_refuses_without_burn(ctx, is_result, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    m = guards.lock_oos(guards.load_manifest(manifest_path, ctx.strategy),
                        ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)  # locked, but no backtest stage
    octx = dataclasses.replace(ctx, manifest_path=manifest_path,
                               timestamp="20260714_000013")
    with pytest.raises(ValueError, match="no completed backtest stage"):
        run_capability("oos", octx)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"] == [] and oos["runs"] == []  # nothing burned/logged
    # fix the precondition -> the shot is still available
    m = guards.record_stage(guards.load_manifest(manifest_path), "backtest",
                            ctx.lock_hash, ctx.data_hash)
    guards.save_manifest(manifest_path, m)
    assert run_capability("oos", octx)["status"] == "pass"


def test_stage_lock_hash_mismatch_refuses_without_burn(ctx, is_result,
                                                       tmp_path):
    """The recorded IS backtest must be from the LOCKED config: a stage
    recorded under a different hash (backtest ran before a config change)
    refuses pre-gate."""
    manifest_path = tmp_path / "manifest.json"
    m = guards.load_manifest(manifest_path, ctx.strategy)
    m = guards.record_stage(m, "backtest", "e" * 64, ctx.data_hash)
    m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)
    octx = dataclasses.replace(ctx, manifest_path=manifest_path,
                               timestamp="20260714_000014")
    with pytest.raises(ValueError, match="re-run backtest"):
        run_capability("oos", octx)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"] == [] and oos["runs"] == []


def test_missing_is_result_json_refuses_without_burn(ctx, is_result, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000015")
    nowhere = dataclasses.replace(octx, results_root=tmp_path / "empty")
    with pytest.raises(ValueError, match="no IS backtest result.json"):
        run_capability("oos", nowhere)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"] == [] and oos["runs"] == []
    # the real results_root still holds the shot
    assert run_capability("oos", octx)["status"] == "pass"


def test_data_validation_failure_refuses_without_burn(ctx, is_result,
                                                      tmp_path):
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000016")
    tampered = ctx.frame.copy()
    oos_rows = tampered["day"] >= IS_END
    tampered.loc[tampered[oos_rows].index[0], "volume"] = 0
    bad = dataclasses.replace(octx, frame=tampered)
    with pytest.raises(ValueError, match="zero-volume"):
        run_capability("oos", bad)
    oos = _oos_manifest(manifest_path)
    assert oos["attempts"] == [] and oos["runs"] == []
    assert run_capability("oos", octx)["status"] == "pass"


def test_is_window_tamper_does_not_block_oos(ctx, is_result, tmp_path):
    """Negative control: validation scope is the OOS slice only (original
    scope) — a garbled IS-window bar must not stop the OOS run."""
    manifest_path = tmp_path / "manifest.json"
    octx = _locked_ctx(ctx, manifest_path, "20260714_000017")
    tampered = ctx.frame.copy()
    is_rows = tampered["day"] < IS_END
    tampered.loc[tampered[is_rows].index[0], "volume"] = 0
    result = run_capability("oos",
                            dataclasses.replace(octx, frame=tampered))
    assert result["status"] == "pass"


def test_fail_closed_without_gate_fields(ctx, is_result, strategy_dir):
    for field_name in ("manifest_path", "lock_hash"):
        broken = dataclasses.replace(ctx, **{field_name: None},
                                     timestamp="20260714_000018")
        with pytest.raises(ValueError, match="make_context"):
            run_capability("oos", broken)
    assert not (strategy_dir / "manifest.json").exists(), \
        "fail-closed refusal must not create a manifest"


# -- verdict fail cases ---------------------------------------------------------

def test_r31_fail_keeps_status_pass_and_burns_shot(ctx, is_result, tmp_path):
    """A fabricated locked IS result with Sharpe 50.0 makes R31 fail while
    status stays 'pass' (sensitivity precedent) — and the verdict failure
    still legitimately consumes the shot."""
    manifest_path = tmp_path / "manifest.json"
    private_root = tmp_path / "results"
    outdir = private_root / ctx.strategy / "backtest" / "20260713_000000"
    outdir.mkdir(parents=True)
    (outdir / "result.json").write_text(json.dumps({
        "capability": "backtest", "status": "pass",
        "data_hash": ctx.data_hash, "spec_hash": ctx.spec_hash,
        "engine_sha": ctx.engine_sha,
        "metrics": {"sharpe": 50.0}}), encoding="utf-8")
    octx = _locked_ctx(ctx, manifest_path, "20260714_000019")
    octx = dataclasses.replace(octx, results_root=private_root)

    result = run_capability("oos", octx)
    validate(result)
    assert result["status"] == "pass"
    r29, r31 = result["verdicts"]
    assert r31["item"] == "R31" and r31["verdict"] == "fail"
    assert "overfit risk HIGH" in r31["detail"]
    assert result["metrics"]["r31_pass"] is False
    assert result["metrics"]["is_sharpe"] == 50.0
    assert len(_oos_manifest(manifest_path)["runs"]) == 1


def test_r29_verdict_boundary():
    assert r29_verdict(R29_MIN_TRADES)["verdict"] == "pass"
    fail = r29_verdict(R29_MIN_TRADES - 1)
    assert fail == {"item": "R29", "verdict": "fail", "source": "auto",
                    "detail": fail["detail"]}
    assert "29 vs minimum 30" in fail["detail"]


@pytest.mark.parametrize("oos_sharpe,is_sharpe,expected", [
    (1.0, 1.5, "pass"),     # kept 2/3 of the IS Sharpe
    (0.7, 1.5, "fail"),     # kept < 0.5
    (0.0, 0.0, "pass"),     # IS == 0: threshold 0 (original semantics)
    (-0.1, 0.0, "fail"),
    (-0.4, -1.0, "pass"),   # IS < 0: trivially passes (original semantics)
])
def test_r31_verdict_cases(oos_sharpe, is_sharpe, expected):
    verdict = r31_verdict(oos_sharpe, is_sharpe, 43)
    assert verdict["verdict"] == expected
    assert verdict["item"] == "R31" and verdict["source"] == "auto"
    if is_sharpe <= 0:
        assert "trivially" in verdict["detail"]


def test_r31_states_the_oos_count_and_not_the_is_count():
    """The trade-count disclosure rule, prose venue, and its one carve-out.

    The OOS Sharpe is R31's new evidence and carries its own n. The IS Sharpe
    is an ANCHORED comparison baseline restated from the backtest — its count
    is stated at its origin (the Performance Summary Trades row) and the
    anchoring is re-verified by the IS-Sharpe provenance chain — so the
    sentence does not repeat it. This
    test pins the carve-out so a later reader does not mistake it for a gap.
    """
    detail = r31_verdict(0.68, 0.90, 43)["detail"]
    assert "n=43" in detail                       # the OOS claim's own count
    assert "IS Sharpe 0.900" in detail            # anchor still stated
    assert "n=84" not in detail                   # but not ITS count


def test_r31_count_is_thousands_separated():
    assert "n=1,204" in r31_verdict(0.68, 0.90, 1204)["detail"]


def test_degradation_template_semantics():
    assert degradation(1.0, 2.0) == 0.5
    assert degradation(1.0, 0.0) == 0.0  # the original's div-by-zero guard


# -- IS-Sharpe provenance unit tests --------------------------------------------

SPEC_H = "5" * 64


def _fabricated_manifest() -> dict:
    return {"stages": {"backtest": {"config_hash": "c" * 64,
                                    "data_hash": "d" * 64}},
            "oos": {"config_hash": "c" * 64}}


def _write_is_result(root: Path, ts: str, sharpe: float,
                     engine_sha: str = "e" * 64,
                     spec_hash: str = SPEC_H) -> Path:
    outdir = root / "S" / "backtest" / ts
    outdir.mkdir(parents=True)
    path = outdir / "result.json"
    path.write_text(json.dumps({
        "capability": "backtest", "status": "pass", "data_hash": "d" * 64,
        "spec_hash": spec_hash, "engine_sha": engine_sha,
        "metrics": {"sharpe": sharpe}}), encoding="utf-8")
    return path


def test_locate_is_sharpe_picks_newest_match(tmp_path):
    _write_is_result(tmp_path, "20260713_000001", 1.0)
    newer = _write_is_result(tmp_path, "20260713_000002", 2.0)
    sharpe, source = locate_is_sharpe(_fabricated_manifest(), tmp_path, "S",
                                      "e" * 64, SPEC_H)
    assert sharpe == 2.0 and source == newer.as_posix()


def test_locate_is_sharpe_requires_engine_match(tmp_path):
    _write_is_result(tmp_path, "20260713_000001", 1.0, engine_sha="f" * 64)
    with pytest.raises(ValueError, match="different engine hash"):
        locate_is_sharpe(_fabricated_manifest(), tmp_path, "S", "e" * 64,
                         SPEC_H)


def test_locate_is_sharpe_ignores_nonmatching_data_hash(tmp_path):
    path = _write_is_result(tmp_path, "20260713_000001", 1.0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["data_hash"] = "a" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no IS backtest result.json"):
        locate_is_sharpe(_fabricated_manifest(), tmp_path, "S", "e" * 64,
                         SPEC_H)


def test_locate_is_sharpe_requires_spec_hash_match(tmp_path):
    """The whole-cache
    data_hash is spec-independent, so a different iteration sharing it must
    NOT anchor R31 — spec_hash must bind the match."""
    _write_is_result(tmp_path, "20260713_000001", 99.0, spec_hash="a" * 64)
    with pytest.raises(ValueError, match="no IS backtest result.json"):
        locate_is_sharpe(_fabricated_manifest(), tmp_path, "S", "e" * 64,
                         SPEC_H)


def test_locate_is_sharpe_fails_closed_on_corrupt_newest(tmp_path):
    """A corrupt NEWEST
    result.json must refuse, not silently fall through to an older,
    data_hash-matching but stale run."""
    _write_is_result(tmp_path, "20260713_000001", 1.0)  # valid older match
    corrupt = tmp_path / "S" / "backtest" / "20260713_000002" / "result.json"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_text("{ truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        locate_is_sharpe(_fabricated_manifest(), tmp_path, "S", "e" * 64,
                         SPEC_H)


# -- data-validation unit tests --------------------------------------------------

def _clean_frame(days: list[str]) -> pd.DataFrame:
    rows = []
    for day in days:
        for minute in range(3):
            rows.append({"caldt": pd.Timestamp(f"{day} 09:3{minute}:00"),
                         "day": pd.Timestamp(day), "open": 100.0,
                         "high": 101.0, "low": 99.0, "close": 100.5,
                         "volume": 1_000})
    return pd.DataFrame(rows)


def test_validate_oos_data_clean(ctx):
    oos_slice = ctx.frame[ctx.frame["day"] >= IS_END]
    assert validate_oos_data(oos_slice) == []
    assert validate_oos_data(_clean_frame(["2026-01-05", "2026-01-06"])) == []


@pytest.mark.parametrize("col", ["open", "high", "low", "close"])
def test_validate_oos_data_nonpositive_price(col):
    frame = _clean_frame(["2026-01-05"])
    frame.loc[0, col] = 0.0
    errors = validate_oos_data(frame)
    assert errors == [f"OOS_DATA_INVALID: 1 non-positive values in {col}"]


def test_validate_oos_data_zero_volume():
    frame = _clean_frame(["2026-01-05"])
    frame.loc[1, "volume"] = 0
    assert validate_oos_data(frame) == [
        "OOS_DATA_INVALID: 1 zero-volume RTH bars"]


def test_validate_oos_data_future_timestamp():
    frame = _clean_frame(["2026-01-05"])
    frame.loc[2, "caldt"] = pd.Timestamp.now() + pd.Timedelta(days=2)
    assert validate_oos_data(frame) == [
        "OOS_DATA_INVALID: 1 future timestamps"]


def test_validate_oos_data_calendar_gap_boundary():
    # 7-day gap is the original boundary: clean at 7, error above
    assert validate_oos_data(
        _clean_frame(["2026-01-05", "2026-01-12"])) == []
    errors = validate_oos_data(_clean_frame(["2026-01-05", "2026-01-15"]))
    assert errors == ["OOS_DATA_INVALID: gap of 10 calendar days detected"]


def test_validate_oos_data_accumulates_all_errors():
    frame = _clean_frame(["2026-01-05", "2026-01-20"])
    frame.loc[0, "close"] = -1.0
    frame.loc[1, "volume"] = 0
    errors = validate_oos_data(frame)
    assert len(errors) == 3
    assert any("non-positive" in e for e in errors)
    assert any("zero-volume" in e for e in errors)
    assert any("gap of 15" in e for e in errors)
