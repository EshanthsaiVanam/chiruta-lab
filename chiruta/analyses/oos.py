"""oos capability: ONE-SHOT out-of-sample validation (burn-at-gate lock).

Ported from an earlier standalone implementation. Runs the strategy on the
OOS window (dates.is_end -> dates.end) through the FROZEN engine and emits
rubric verdicts (docs/CHECK_IDS.md) R29 (OOS trade count >= 30) and R31 (OOS Sharpe >= 0.5x the
locked IS Sharpe), both source='auto'. Per the sensitivity precedent,
verdict failures keep status='pass' — verdicts carry the rubric outcome.

ONE-SHOT DISCIPLINE — order of operations in run():

1. Fail closed unless the Context carries gate material (manifest_path +
   broad lock_hash from make_context).
2. Load the manifest; if the strategy is NOT LOCKED, route the refusal
   through guards.assert_oos_allowed so it lands in the manifest attempts
   log (gate refusals never burn).
3. PRECHECKS — refuse WITHOUT burning, before the gate:
   a. locate the locked IS backtest result (provenance chain below);
   b. slice the OOS window; refuse if empty;
   c. original data-validation on the OOS slice (non-positive prices,
      zero-volume RTH bars, future timestamps, calendar gaps) — data
      quality only, zero performance information.
4. guards.assert_oos_allowed — THE BURN POINT. A passed gate consumes the
   one-shot for this spec version even if everything after crashes.
5. Frozen-engine run on the OOS slice; verdicts; artifacts; result.json.
6. guards.record_oos_run + save — every runs[] entry has a result on disk.

Another look at the OOS set requires: bump spec version -> re-lock -> fresh
real IS backtest (the provenance chain enforces it) -> one new shot.

IS-Sharpe provenance chain (never recomputed): manifest.stages.backtest
must exist; its config_hash must equal the lock's config_hash (the locked
IS backtest ran the SAME spec+engine+signal); the IS result.json is found
under results_root/{strategy}/backtest/ by matching the stage's data_hash
AND ctx.spec_hash (a whole-cache data_hash is spec-independent, so
spec_hash is required to bind the right iteration), newest folder first,
and must carry the CURRENT engine_sha
(an engine re-pin invalidates it). A corrupt candidate fails closed
(refuses) rather than falling through to a stale older run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from chiruta.engine import guards
from chiruta.engine.engine import results_csv_frame, run_backtest
from chiruta.engine.metrics import cagr, max_drawdown, price2return, sharpe_ratio
from chiruta.engine.plots import equity_curve

from . import Context, register
from ._conditions import (build_condition_result, condition_out_dir,
                          count_phrase, now_iso)
from ._warmup import window_day_count, window_with_warm_up

#: R29 (docs/CHECK_IDS.md): minimum OOS trade count for the window to mean anything.
R29_MIN_TRADES = 30
#: R31 (docs/CHECK_IDS.md): OOS Sharpe must retain this fraction of the IS Sharpe.
R31_FRACTION = 0.5


def validate_oos_data(frame: pd.DataFrame) -> list[str]:
    """Original validate_data, ported exactly: accumulate ALL error
    strings, never abort early. Data quality only — reveals no performance
    information (safe pre-gate)."""
    errors = []
    for col in ["open", "high", "low", "close"]:
        bad = int((frame[col] <= 0).sum())
        if bad > 0:
            errors.append(f"OOS_DATA_INVALID: {bad} non-positive values in {col}")
    zero_vol = int((frame["volume"] == 0).sum())
    if zero_vol > 0:
        errors.append(f"OOS_DATA_INVALID: {zero_vol} zero-volume RTH bars")
    future = int((frame["caldt"] > pd.Timestamp.now()).sum())
    if future > 0:
        errors.append(f"OOS_DATA_INVALID: {future} future timestamps")
    unique_days = sorted(frame["day"].dt.date.unique())
    if len(unique_days) > 1:
        gaps = pd.Series(unique_days).diff().dt.days
        if gaps.max() > 7:
            errors.append(
                f"OOS_DATA_INVALID: gap of {int(gaps.max())} calendar days detected")
    return errors


def locate_is_sharpe(manifest: dict, results_root: Path | str, strategy: str,
                     engine_sha: str, spec_hash: str) -> tuple[float, str]:
    """The IS-Sharpe provenance chain. Returns (is_sharpe,
    source_path). Raises ValueError BEFORE the gate — refusals never burn.

    Match keys on result.json: capability/status; data_hash (the manifest
    stage stores the broad lock hash while result.json stores spec_hash, so
    the manifest->result join can only be data_hash); spec_hash; and
    engine_sha. The caller's ctx.data_hash must NOT be used — the cache has
    legitimately grown since the IS run, so we compare against the manifest
    stage's data_hash.

    A data_hash can cover more than one spec's reads (a whole-cache hash is
    spec-independent): several backtest iterations on one cache share it.
    spec_hash is therefore required to bind the match to the right iteration
    — without it, R31 can anchor to the wrong run. spec_hash blocks
    ACCIDENTAL cross-iteration mismatch; it does not stop a deliberate
    results/ forger (spec_hash is derivable from the committed spec — an
    accepted residual).

    Fails CLOSED on a corrupt candidate: scanning newest-first, an unreadable
    result.json may be the true (newest) IS run, so it refuses rather than
    silently anchoring to an older, stale match.
    """
    stage = manifest["stages"].get("backtest")
    if stage is None:
        raise ValueError(
            "oos refused (no shot burned): no completed backtest stage in the "
            "manifest — run the backtest capability (real data) before oos")
    if stage.get("config_hash") is None or (
            stage["config_hash"] != manifest["oos"]["config_hash"]):
        raise ValueError(
            "oos refused (no shot burned): the recorded IS backtest does not "
            "match the lock (stage config_hash != locked config_hash) — "
            "re-run backtest after locking / config changes")
    if stage.get("data_hash") is None:
        raise ValueError(
            "oos refused (no shot burned): the backtest stage has no "
            "data_hash — cannot provenance-match an IS result")
    candidates = sorted(
        Path(results_root, strategy, "backtest").glob("*/result.json"))
    for path in reversed(candidates):  # newest folder name first
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            # Fail CLOSED: a corrupt candidate newer than any match may be
            # the true IS run — never silently fall through to an older,
            # stale result (mirrors the engine_sha branch's raise below).
            raise ValueError(
                "oos refused (no shot burned): the IS backtest result "
                f"{path.as_posix()} is unreadable ({err}) — a corrupt result "
                "must not silently anchor R31 to an older run; re-run "
                "backtest or remove the corrupt file") from err
        if (result.get("capability") == "backtest"
                and result.get("status") == "pass"
                and result.get("data_hash") == stage["data_hash"]
                and result.get("spec_hash") == spec_hash):
            if result.get("engine_sha") != engine_sha:
                raise ValueError(
                    "oos refused (no shot burned): the locked IS backtest was "
                    "run under a different engine hash — re-run backtest "
                    "under the current engine before oos")
            return float(result["metrics"]["sharpe"]), path.as_posix()
    raise ValueError(
        "oos refused (no shot burned): no IS backtest result.json matches the "
        "manifest's backtest stage (data_hash + spec_hash) under "
        f"{Path(results_root, strategy, 'backtest').as_posix()} — the locked "
        "IS run's results are missing")


def degradation(oos_sharpe: float, is_sharpe: float) -> float:
    """Exact: 0.0 when IS Sharpe is 0."""
    return oos_sharpe / is_sharpe if is_sharpe != 0 else 0.0


def r29_verdict(n_trades: int) -> dict:
    """R29 (pure): OOS trade count >= 30, else the OOS window is
    too thin to conclude anything."""
    verdict = "pass" if n_trades >= R29_MIN_TRADES else "fail"
    detail = f"OOS trade count {n_trades} vs minimum {R29_MIN_TRADES}"
    if verdict == "fail":
        detail += " — insufficient trades; the OOS window proves nothing"
    return {"item": "R29", "verdict": verdict, "source": "auto",
            "detail": detail}


def r31_verdict(oos_sharpe: float, is_sharpe: float,
                oos_n_trades: int) -> dict:
    """R31 (pure): OOS Sharpe >= 0.5x IS Sharpe (original
    semantics preserved exactly: IS==0 -> threshold 0; IS<0 -> trivially
    passes, noted in the detail).

    The sentence states the OOS count and not the IS count, and
    the carve-out is deliberate rather than an oversight: the OOS Sharpe is
    R31's new evidence, while the IS Sharpe is an ANCHORED value restated
    here purely as the comparison baseline. Its own count is stated at its
    origin — the Performance Summary's Trades row — and the anchoring itself
    is re-verified elsewhere (the anchored IS metric must equal the
    backtest result's, never be recomputed). Widening this to carry the IS
    count would mean threading it through locate_is_sharpe's provenance
    chain, which is the wrong place to change for a display rule.
    """
    threshold = R31_FRACTION * is_sharpe
    verdict = "pass" if oos_sharpe >= threshold else "fail"
    detail = (f"OOS Sharpe {oos_sharpe:.3f} ({count_phrase(oos_n_trades)}) vs "
              f"0.5*IS = {threshold:.3f} (IS Sharpe {is_sharpe:.3f}, "
              f"degradation {degradation(oos_sharpe, is_sharpe):.3f})")
    if is_sharpe <= 0:
        detail += (" — NOTE: IS Sharpe <= 0 makes this check trivially "
                   "satisfiable (original semantics); the strategy had no "
                   "in-sample edge to preserve")
    if verdict == "fail":
        detail += " — overfit risk HIGH; edge did not survive out of sample"
    return {"item": "R31", "verdict": verdict, "source": "auto",
            "detail": detail}


def _require_gate_context(ctx: Context) -> tuple[Path, str]:
    """Fail closed: the one-shot gate cannot run without lock material."""
    if ctx.manifest_path is None or ctx.lock_hash is None:
        raise ValueError(
            "oos requires a gate-wired Context (manifest_path + lock_hash); "
            "build it with make_context — a hand-built Context cannot run "
            "the one-shot OOS stage")
    return Path(ctx.manifest_path), ctx.lock_hash


def _artifacts(results: pd.DataFrame, out_dir: Path, ctx: Context) -> list[dict]:
    """results.csv (montecarlo consumes it later — original convention) +
    equity curve. result.json is appended by build_condition_result."""
    csv_path = out_dir / "results.csv"
    results_csv_frame(results).to_csv(csv_path, index=False)
    plot_path = equity_curve(results, ctx.strategy, ctx.spec["symbol"],
                             out_dir / "equity.png")
    return [{"type": "csv", "uri": csv_path.as_posix(),
             "label": "OOS daily results"},
            {"type": "plot", "uri": Path(plot_path).as_posix(),
             "label": "OOS equity curve"}]


def _metrics(results: pd.DataFrame, oos_frame: pd.DataFrame, is_sharpe: float,
             is_source: str, oos_sharpe: float, r29: dict, r31: dict,
             lock_version: int, warm_day: pd.Timestamp | None) -> dict:
    # Row 0 is the engine's AUM seed: the warm-up day when there is one
    # (_warmup.py), so these returns cover every OOS day.
    returns = price2return(results["AUM"].values)
    oos_start = oos_frame["day"].min()
    return {
        "is_sharpe": float(is_sharpe),
        "is_source": str(is_source),
        "oos_sharpe": float(oos_sharpe),
        "degradation": float(degradation(oos_sharpe, is_sharpe)),
        "oos_n_trades": int((results["side"] != 0).sum()),
        "oos_n_days": window_day_count(results, oos_start),
        "oos_warm_up_day": None if warm_day is None else warm_day.date().isoformat(),
        "oos_first_day_evaluated": warm_day is not None,
        "oos_final_aum": float(results["AUM"].iloc[-1]),
        "oos_cagr": float(cagr(returns)),
        "oos_max_drawdown": float(max_drawdown(returns)),
        "oos_start": oos_start.date().isoformat(),
        "oos_end": oos_frame["day"].max().date().isoformat(),
        "r29_pass": r29["verdict"] == "pass",
        "r31_pass": r31["verdict"] == "pass",
        "lock_version": int(lock_version),
    }


@register("oos", category="validation", stage="oos",
          description="One-shot out-of-sample validation through the frozen "
                      "engine; burn-at-gate OOS lock; emits "
                      "R29/R31 rubric verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    manifest_path, lock_hash = _require_gate_context(ctx)
    manifest = guards.load_manifest(manifest_path, ctx.strategy)

    if not manifest["oos"]["locked"]:
        # Route through the gate so the refusal lands in the manifest
        # attempts log. Gate refusals never burn; this always raises.
        guards.assert_oos_allowed(manifest_path, ctx.spec,
                                  lock_hash=lock_hash)
        raise guards.OOSLockError(  # pragma: no cover - defense in depth
            "unreachable: the gate must refuse an unlocked manifest")

    # -- prechecks: refusals below never burn the shot ----------------------
    is_sharpe, is_source = locate_is_sharpe(
        manifest, ctx.results_root, ctx.strategy, ctx.engine_sha,
        ctx.spec_hash)

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    oos_frame = ctx.frame[ctx.frame["day"] >= is_end]  # complement of IS
    if oos_frame.empty:
        raise ValueError(
            f"oos refused (no shot burned): no OOS data for {ctx.strategy} — "
            f"frame has no days on/after is_end {is_end.date()}")
    errors = validate_oos_data(oos_frame)
    if errors:
        raise ValueError(
            "oos refused (no shot burned): OOS data validation failed:\n"
            + "\n".join(errors))

    # -- THE BURN POINT: a passed gate consumes the one-shot ---------------
    manifest = guards.assert_oos_allowed(manifest_path, ctx.spec,
                                         lock_hash=lock_hash)

    # One warm-up day (the last IS day) so the first OOS day is evaluated:
    # the engine never trades row 0 (_warmup.py). Row 0 carries no trade.
    window, warm_day = window_with_warm_up(ctx.frame, is_end)
    results, _diag = run_backtest(window, ctx.config, ctx.params,
                                  ctx.generate)
    oos_sharpe = float(sharpe_ratio(price2return(results["AUM"].values)))
    oos_n_trades = int((results["side"] != 0).sum())
    r29 = r29_verdict(oos_n_trades)
    r31 = r31_verdict(oos_sharpe, is_sharpe, oos_n_trades)

    out_dir = condition_out_dir(ctx, "oos")
    artifacts = _artifacts(results, out_dir, ctx)
    metrics = _metrics(results, oos_frame, is_sharpe, is_source, oos_sharpe,
                       r29, r31, manifest["oos"]["version"], warm_day)
    result = build_condition_result(ctx, "oos", out_dir, metrics, artifacts,
                                    started_at, status="pass",
                                    category="validation", verdicts=[r29, r31])

    # Record AFTER result.json exists: every runs[] entry has a result on
    # disk. A crash before this line already burned at the gate.
    guards.save_manifest(manifest_path,
                         guards.record_oos_run(manifest, ctx.spec,
                                               lock_hash=lock_hash))
    return result
