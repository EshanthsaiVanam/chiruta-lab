"""setup_contiguity capability: the pre-lock gate for sparse minute grids.

The mechanical pre-lock contiguity check. It answers one question a
provider cannot: do the rows the engine will slice as the setup window
actually span `setup_bars` consecutive minutes from the
session open, on every served day?

Two verdicts, both automatic (IDs defined in docs/CHECK_IDS.md):

* **PL11a** — the contiguity predicate against the tolerance PRE-REGISTERED in
  the data source's pre-registration document, read from that document at run
  time and echoed with its sha256. Never re-derived from the data.
* **PL08** — the no-cache-mutation rule: this run's data_hash
  against the manifest's backtest stage. `na` when no backtest stage exists
  yet (this capability may legitimately run first); `fail` when they differ,
  which means the grid just verified is not the data that was backtested.

`status` is "pass" only if neither verdict failed. The data_hash covers the
WHOLE cache (a deliberate approximation), so any unrelated cache activity between
the two runs trips PL08 — the same sensitivity the OOS gate carries, failing
in the safe direction (re-run the IS backtest; never loosen the check).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chiruta.engine import guards

from . import Context, register
from ._contiguity import FAILING_DAY_FIELDS, setup_window_contiguity
from ._prereg import document_sha256, tolerance_for_source

#: Verdict item for the STRICT reading of the recorded attestation (is the
#: pre-registration hash still current?) — not the contiguity predicate
#: (PL11a), and not cache_completeness's PL11b/c.
ATTESTATION_ITEM = "PL11d"


#: What a mismatch does NOT establish, and who alone can answer it. Carried at
#: the point of failure rather than left in a checklist, because the reflexive
#: remedy — refresh the recorded hash until it matches — silences the finding.
_AMENDMENT_GUIDANCE = (
    "Only the amendment log at the bottom of that document answers whether a "
    "pre-registered VALUE moved, and only the researcher writes it; a mismatch "
    "says only that the gate has not been re-attested against the document as "
    "it stands. Re-run setup_contiguity so the result records the current "
    "document — never edit a recorded hash to make this pass.")


def _attestation_verdict(source: str, recorded: str
                         ) -> tuple[str, str, str, str | None, bool | None]:
    """(verdict, case, detail, sha_now, matches) for PL11d.

    Fails closed in every direction. Each refusal opens `case: <name>.` so the
    reader is told which of them fired instead of inferring it from prose.
    """
    if not source and not recorded:
        return ("na", "no_prereg",
                "case: no_prereg. Unverifiable by construction: this result "
                "records no pre-registration — its data source has none, so "
                "the gate ran against a 0.0% tolerance and there is nothing "
                "to re-attest. Not verified-and-clean.", None, None)
    if not source:
        return ("fail", "source_absent",
                f"case: source_absent. This result carries a prereg_sha256 "
                f"({recorded[:16]}...) but names no prereg_source, so there "
                "is no document to re-hash. No producer writes this shape; it "
                "is refused rather than guessed at. " + _AMENDMENT_GUIDANCE,
                None, None)
    if not recorded:
        return ("fail", "hash_absent",
                f"case: hash_absent. This result records reading {source} but "
                "carries no prereg_sha256, so the gate it ran cannot be "
                "re-attested against the document it claims to have read. "
                + _AMENDMENT_GUIDANCE, None, None)
    try:
        now = document_sha256(source)
    except OSError as err:
        return ("fail", "document_unreadable",
                f"case: document_unreadable. The pre-registration document "
                f"this result records reading is not readable at {source} "
                f"({err}), so the recorded prereg_sha256 {recorded[:16]}... "
                "attests nothing that can be re-checked. Note that "
                "prereg_source is recorded as an absolute path, so an "
                "attestation is re-verifiable only where it was produced. "
                + _AMENDMENT_GUIDANCE, None, None)
    if now == recorded:
        return ("pass", "current",
                f"case: current. {source} still hashes to the prereg_sha256 "
                f"this result recorded ({recorded[:16]}...), so the gate is "
                "attested against the document as it stands.", now, True)
    return ("fail", "mismatch",
            "case: mismatch. The recorded pre-registration attestation does "
            "not match the document as it stands.\n"
            f"  source:   {source}\n"
            f"  recorded: {recorded}\n"
            f"  now:      {now}\n"
            "  Two possibilities, and this checker cannot tell them apart: "
            "the document moved for a disclosure, a correction or a wording "
            "change touching no value, or a pre-registered value moved. "
            + _AMENDMENT_GUIDANCE, now, False)


def verify_recorded_attestation(result: dict) -> dict:
    """Is a RECORDED setup_contiguity attestation still current?

    The mechanical form of the attestation's strict reading: hash the document
    today, read `prereg_sha256` out of the result, require equality. Without
    this, the hash written by `run` below (`"prereg_sha256"` in its metrics)
    would have no reader anywhere in the source tree — an artifact that looks
    rigorous and attests nothing.

    It verifies a result ALREADY ON DISK, deliberately. A fresh run re-reads
    the document, so its own hash is current by construction; a run that
    compared its PREDECESSOR would re-record the current hash as part of
    failing, and the next run would pass with nothing fixed — a gate that
    erases its own finding. This answers the question PL11d (docs/CHECK_IDS.md)
    actually asks at lock time: is the LATEST recorded attestation current?

    Returns a verdict-shaped record on EVERY path, clean included, carrying
    `<x>_recorded` beside `<x>_now` (the cache_completeness PL11c convention) —
    "checked, matched" must be distinguishable from "never checked".
    """
    metrics = result.get("metrics") or {}
    source = metrics.get("prereg_source") or ""
    recorded = metrics.get("prereg_sha256") or ""
    verdict, case, detail, now, matches = _attestation_verdict(source, recorded)
    return {
        "item": ATTESTATION_ITEM, "verdict": verdict, "source": "auto",
        "case": case, "detail": detail,
        "metrics": {
            "prereg_source": source or None,
            "prereg_sha256_recorded": recorded or None,
            "prereg_sha256_now": now,
            "prereg_sha256_matches": matches,
        },
    }


class PreLockAttestationError(ValueError):
    """A lock is refused because a recorded attestation cannot be trusted.

    A ValueError so the CLI prints it and exits 1 without a traceback, the same path `ParentLineageError` already takes.
    """


#: The one thing the verifier's own detail cannot know: what the LOCK did.
#: Deliberately does not repeat `_AMENDMENT_GUIDANCE`, which every fail-case
#: detail already ends with — a remedy printed twice reads as two remedies.
_NO_LOCK = "No lock was taken and no OOS state changed."


def _refusal(strategy: str, artifact: str, row: dict, extra: str = "") -> str:
    """Legible at the point of refusal: strategy, artifact, case, remedy."""
    return (f"lock refused for {strategy}: the recorded pre-lock attestation "
            f"is not current (setup-window contiguity attestation).\n"
            f"  strategy: {strategy}\n"
            f"  artifact: {artifact}\n"
            f"  {ATTESTATION_ITEM} {row['verdict']} — {row['detail']}\n"
            + (f"  {extra}\n" if extra else "")
            + f"  {_NO_LOCK}")


def locate_recorded_attestation(manifest: dict, results_root: Path | str,
                                strategy: str, spec_hash: str
                                ) -> tuple[dict, str] | None:
    """The `setup_contiguity` result whose attestation governs this lock.

    `None` means OUT OF DOMAIN — the manifest records no `setup_contiguity`
    stage, so the attestation has nothing to check here and the gate refuses
    nothing. That branch is what keeps an
    already-locked strategy with no such stage outside this gate entirely.

    Otherwise it follows the IS-Sharpe lookup in `chiruta/analyses/oos.py` —
    newest-first scan, joined on the stage's `data_hash` AND the spec's
    `spec_hash` (both keys always: the `data_hash` covers the whole cache
    and is not iteration-specific, so `spec_hash` binds the match to the right
    iteration), failing closed on an unreadable candidate newer than any match.

    ONE DELIBERATE DIVERGENCE from that recipe: candidates are **not** filtered
    on `status`. `locate_is_sharpe` requires `status == "pass"`; filtering
    here would skip the `na` shape into
    silence, and the na split below turns on that case being reachable.
    """
    stage = (manifest.get("stages") or {}).get("setup_contiguity")
    if stage is None:
        return None
    base = Path(results_root) / strategy / "setup_contiguity"
    for path in reversed(sorted(base.glob("*/result.json"))):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            raise PreLockAttestationError(
                f"lock refused for {strategy}: the setup_contiguity result "
                f"{path.as_posix()} is unreadable ({err}). It may be the "
                "newest recorded attestation, so it is refused rather than "
                "silently skipped for an older one. Re-run setup_contiguity. "
                + _NO_LOCK) from err
        if (result.get("capability") == "setup_contiguity"
                and result.get("data_hash") == stage.get("data_hash")
                and result.get("spec_hash") == spec_hash):
            return result, path.as_posix()
    raise PreLockAttestationError(
        f"lock refused for {strategy}: the manifest records a "
        "setup_contiguity stage, but no result under "
        f"{base.as_posix()} joins to it on the stage's data_hash "
        f"({str(stage.get('data_hash'))[:16]}...) and this spec's spec_hash "
        f"({spec_hash[:16]}...). The stage asserts the capability RAN; without "
        "its artifact that assertion cannot be checked. Re-run "
        "setup_contiguity so a joinable result exists. " + _NO_LOCK)


def gate_recorded_attestation(strategy_dir: Path | str, spec: dict,
                              lock_hash: str, results_root: Path | str
                              ) -> dict | None:
    """Refuse the lock unless the recorded attestation is still current.

    The caller for `verify_recorded_attestation`. Returns the record it wrote, or `None` when out of domain.

    RECORD-FIRST, and the ordering is the design. This runs
    before `guards.lock_oos_file`, so a refusal writes nothing at all, and an
    allowed outcome is persisted BEFORE the lock rather than after. One write
    would need an engine change; the window is closed by ordering instead, and
    it fails toward a record with no lock — inert and self-correcting — rather
    than a lock whose manifest reads never-checked. `lock_oos_file` re-loads
    the manifest from disk, so the record survives it.

    The record is the attestation read at the last lock ATTEMPT, carrying the
    `config_hash` it was read against. It is NOT a certificate that a lock was
    granted, and it sits outside `strategy_lock_hash` and `spec_hash` — its
    integrity rests on git history, not on any digest.
    """
    strategy = spec.get("name", "")
    manifest_path = Path(strategy_dir) / "manifest.json"
    manifest = guards.load_manifest(manifest_path, strategy)
    located = locate_recorded_attestation(manifest, results_root, strategy,
                                          guards.spec_hash(spec))
    if located is None:
        return None
    result, artifact = located
    row = verify_recorded_attestation(result)

    if row["verdict"] == "fail":
        raise PreLockAttestationError(_refusal(strategy, artifact, row))
    if row["verdict"] == "na" and not (result.get("metrics")
                                       or {}).get("data_source"):
        # The na SPLIT. An identified source with no
        # pre-registration is nothing-to-verify and is allowed below; a result
        # that recorded NO data source is the defect shape — it gated against a
        # 0.0% tolerance it never read, so it cannot say what it read.
        raise PreLockAttestationError(_refusal(
            strategy, artifact, row,
            "This result records NO data source, so no pre-registration could "
            "be looked up and the gate ran against a 0.0% tolerance it never "
            "read. That is a defect in the run, not a source without a "
            "pre-registration. Re-run setup_contiguity with a provider the "
            "run can identify; never edit a recorded hash."))

    record = {
        "item": ATTESTATION_ITEM, "verdict": row["verdict"],
        "case": row["case"], "detail": row["detail"],
        "at": _now_iso(), "config_hash": lock_hash, "artifact": artifact,
        "metrics": row["metrics"],
    }
    manifest.setdefault("prelock", {})[ATTESTATION_ITEM] = record
    guards.save_manifest(manifest_path, manifest)
    return record


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _backtest_stage_hash(ctx: Context) -> str | None:
    """The data_hash the manifest recorded for the backtest stage, if any."""
    if ctx.manifest_path is None:
        return None
    path = Path(ctx.manifest_path)
    if not path.exists():
        return None
    stage = guards.load_manifest(path, ctx.strategy)["stages"].get("backtest")
    return stage.get("data_hash") if stage else None


def _parity_verdict(ctx: Context) -> tuple[str, bool | None, str]:
    """(verdict, matches, detail) for PL08 — checked, never eyeballed."""
    recorded = _backtest_stage_hash(ctx)
    if recorded is None:
        return ("na", None,
                "No backtest stage recorded yet, so data_hash parity is "
                "unverifiable at this moment. Parity stays unverified "
                "until this capability is re-run after the IS backtest.")
    if recorded == ctx.data_hash:
        return ("pass", True,
                "data_hash matches the manifest's backtest stage: the grid "
                "verified here is the data that was backtested.")
    return ("fail", False,
            f"data_hash {ctx.data_hash[:16]}... does not match the backtest "
            f"stage's {recorded[:16]}.... The cache moved between the two "
            "runs, so this contiguity measurement does not describe the data "
            "that was backtested. Re-run the IS backtest before locking.")


def _tolerance_basis(tolerance: float, prereg_source: str | None,
                     data_source: str) -> str:
    """Where the gating number came from — never left implicit.

    A 0.0% gate and a pre-registered one are different claims, and a run that
    could not identify its data source is a third. Saying which is what makes
    a failure readable: e.g. 0.4% against 0.0% is not a degraded grid, it is a
    tolerance that was never read.
    """
    if prereg_source:
        return f"the pre-registered tolerance of {tolerance}% ({prereg_source})"
    if data_source:
        return (f"a {tolerance}% tolerance — no pre-registration exists for "
                f"source {data_source!r}, so its grid must be complete")
    return (f"a {tolerance}% tolerance — this run recorded NO data source, so "
            "no pre-registration could be looked up")


def _contiguity_detail(stats: dict, setup_bars: int, basis: str,
                       passed: bool) -> str:
    if passed:
        return (f"{stats['n_fail']} of {stats['n_days']} days do not span "
                f"{setup_bars} consecutive minutes from the session open "
                f"({stats['fail_pct']}%), within {basis}.")
    return (f"{stats['n_fail']} of {stats['n_days']} days do not span "
            f"{setup_bars} consecutive minutes from 09:30 — on those days the "
            "opening range is not the range the spec describes, so entry, stop "
            f"and size are all computed from a window of the wrong shape. "
            f"{stats['fail_pct']}% is above {basis}. Not lockable.")


@register("setup_contiguity", category="validation", stage="data",
          description="Setup-window contiguity gate (PL11a): "
                      "every served day's first setup_bars rows must span "
                      "setup_bars consecutive minutes from the session open, "
                      "within the pre-registered tolerance for the source.")
def run(ctx: Context) -> dict:
    started_at = _now_iso()
    setup_bars = ctx.config.setup_bars
    source = str(ctx.data_coverage.get("data_source") or "")
    tolerance, prereg_source, prereg_sha = tolerance_for_source(source)

    stats = setup_window_contiguity(ctx.frame, setup_bars)
    contiguity_pass = stats["fail_pct"] <= tolerance
    parity, matches, parity_detail = _parity_verdict(ctx)

    outdir = Path(ctx.results_root) / ctx.strategy / "setup_contiguity" / ctx.timestamp
    outdir.mkdir(parents=True, exist_ok=True)
    # Written even on a pass, so "checked, none failed" is distinguishable
    # from "never checked".
    csv_path = outdir / "failing_days.csv"
    pd.DataFrame(stats["failing_days"],
                 columns=list(FAILING_DAY_FIELDS)).to_csv(csv_path, index=False)

    metrics = {
        "setup_bars": int(setup_bars),
        "setup_contiguity_n_days": stats["n_days"],
        "setup_contiguity_n_fail": stats["n_fail"],
        "setup_contiguity_fail_pct": stats["fail_pct"],
        "setup_contiguity_tolerance": float(tolerance),
        "prereg_source": prereg_source,
        "prereg_sha256": prereg_sha,
        "data_hash_matches_backtest": matches,
        # Data coverage last: provenance wins a key collision (backtest.py).
        **dict(ctx.data_coverage),
    }
    result_path = outdir / "result.json"
    result = {
        "contract": "run_result.v1",
        "schema_version": 1,
        "capability": "setup_contiguity",
        "category": "validation",
        "strategy": ctx.strategy,
        "status": "pass" if contiguity_pass and parity != "fail" else "fail",
        "metrics": metrics,
        "verdicts": [
            {"item": "PL11a", "verdict": "pass" if contiguity_pass else "fail",
             "source": "auto",
             "detail": _contiguity_detail(
                 stats, setup_bars,
                 _tolerance_basis(tolerance, prereg_source, source),
                 contiguity_pass)},
            {"item": "PL08", "verdict": parity, "source": "auto",
             "detail": parity_detail},
        ],
        "artifacts": [
            {"type": "csv", "uri": csv_path.as_posix(),
             "label": "days whose setup window is not contiguous"},
            {"type": "json", "uri": result_path.as_posix(), "label": "RunResult"},
        ],
        "engine_sha": ctx.engine_sha,
        "spec_hash": ctx.spec_hash,
        "data_hash": ctx.data_hash,
        "timestamps": {"started_at": started_at, "finished_at": _now_iso()},
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
