"""lab.py -- the research workflow's one entry point.

Drives the frozen engine and the capabilities (chiruta.analyses.make_context
+ run_capability), with fences around every run:

  * an idea must live under <root>/research/projects/<idea>/ ;
  * each variant's signal_ref must point inside that variant's own folder ;
  * outputs go to the idea's runs/ and holdout/ folders only ;
  * the `oos` capability is refused (it belongs to locked strategies; research
    uses `lab.py holdout`, which counts every look) ;
  * the bar cache is READ-ONLY unless --allow-fetch is given ;
  * protected files (by default data/cache/; add more with CHIRUTA_PROTECT,
    ";"-separated globs relative to the root) are hashed before and after each
    run, and a change is reported loudly as a FENCE BREACH. That is DETECTION,
    not a sandbox: a research signal.py runs with full privileges.

Layout of one idea (research/projects/<idea>/):
  INDEX.md                       auto-generated -- never edit by hand
  brief.md plan.md drift_log.md findings.md holdout_log.md
  variants/<variant>/            strategy.yaml + signal.py + NOTES.md
  runs/<NN>_<label>/             run.md + run.json + <variant>/<capability>/<ts>/
  holdout/<NN>_<variant>/        summary.json + results.csv (+ the study-period backtest)
  scratch/                       custom (drift) code and its outputs

Usage (from your workspace root; CHIRUTA_ROOT overrides it):
  python lab.py new <idea> [--from orb_demo | <folder>] [--variant base]
  python lab.py variant <idea> <new_variant> [--from <variant>] --note "<what changes>"
  python lab.py run <idea> <capability> [...] [--variant v] [--label "<words>"]
  python lab.py holdout <idea> [--variant v] [--again "<reason>"]
  python lab.py script <idea> scratch/<file>.py [--label "<words>"] [data flags]
  python lab.py index | caps | data
  python lab.py demo [--workspace DIR] | example-csv [--out FILE]

Installed from PyPI, `chiruta <command>` is the same as `python lab.py <command>`.

Data flags for run / holdout / script:
  --provider alpaca              Alpaca market data (keys in .env)
  --provider csv --csv FILE      your own minute bars (chiruta/data/csv_source.py)
       [--csv-tz UTC] [--max-missing-spread PCT] [--bid-quoted]
  --provider synthetic [--seed N]   seeded random-walk bars (offline tests)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from chiruta.guards import reads
from chiruta.lab import _index

PACKAGE_DIR = Path(__file__).resolve().parents[1]          # .../chiruta
BUILTIN_TEMPLATES = PACKAGE_DIR / "examples"
REPO_ROOT = Path(os.environ.get("CHIRUTA_ROOT") or os.getcwd()).resolve()
RESEARCH = REPO_ROOT / "research"
PROJECTS = RESEARCH / "projects"
TEMPLATE = PACKAGE_DIR / "templates" / "project"

REFUSED_CAPS = {
    "oos": "the one-shot OOS gate belongs to locked strategies. "
           "Research uses `lab.py holdout` instead, which counts every look.",
}
GUARDED_GLOBS = ("data/cache/**/*",) + tuple(
    g for g in os.environ.get("CHIRUTA_PROTECT", "").split(";") if g.strip())
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_HEADLINE = ("sharpe", "n_trades", "total_return", "max_drawdown", "cagr")


class FenceError(RuntimeError):
    """A research run tried to step outside the sandbox."""


# -- fences --------------------------------------------------------------------

def _snapshot() -> dict[str, str]:
    out = {}
    for pattern in GUARDED_GLOBS:
        for p in sorted(REPO_ROOT.glob(pattern)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(REPO_ROOT).as_posix()] = hashlib.sha256(
                    p.read_bytes()).hexdigest()
    return out


def _assert_unchanged(before: dict[str, str]) -> None:
    after = _snapshot()
    changed = sorted(k for k in before.keys() | after.keys()
                     if before.get(k) != after.get(k))
    if changed:
        raise FenceError("FENCE BREACH -- protected files changed during a "
                         f"research run: {changed}. Stop and find out why before going on.")


def _safe(name: str, what: str) -> str:
    if not _SAFE_NAME.match(name) or name in (".", ".."):
        raise FenceError(f"{what} {name!r} must be a plain name ([A-Za-z0-9_.-])")
    return name


def _project_dir(idea: str) -> Path:
    d = PROJECTS / _safe(idea, "idea")
    if not d.is_dir():
        raise FenceError(f"no idea called {idea!r} -- run `lab.py new {idea}` first")
    return d


def _variant_dir(project: Path, variant: str | None) -> Path:
    vroot = project / "variants"
    ready = sorted(p.parent.name for p in vroot.glob("*/strategy.yaml"))
    if variant is None:
        if len(ready) != 1:
            raise FenceError(f"say which variant with --variant (have: {ready or 'none'})")
        variant = ready[0]
    vdir = vroot / _safe(variant, "variant")
    if not (vdir / "strategy.yaml").exists():
        raise FenceError(f"{vdir.relative_to(REPO_ROOT)} has no strategy.yaml yet")
    return vdir


def _check_signal_ref(vdir: Path) -> dict:
    raw = yaml.safe_load((vdir / "strategy.yaml").read_text("utf-8"))
    _safe(str(raw["spec"].get("name", "")), "spec.name")
    ref = (REPO_ROOT / raw["spec"]["signal_ref"]).resolve()
    if not ref.is_relative_to(vdir.resolve()):
        raise FenceError(f"signal_ref {raw['spec']['signal_ref']!r} points outside "
                         f"{vdir.relative_to(REPO_ROOT)} -- each variant owns its signal")
    return raw


# -- data wiring ---------------------------------------------------------------

def _cache(args):
    from chiruta.engine.data import BarCache
    local = (getattr(args, "provider", None) or os.environ.get("CHIRUTA_PROVIDER", "alpaca")) in ("csv", "synthetic")
    if getattr(args, "idea_cache", False) or local:
        # The idea's OWN cache (research/projects/<idea>/cache/), always used for
        # local sources (csv, synthetic) and on request (--idea-cache); built for the
        # exact window its specs request. Writable: nothing protected reads it.
        return BarCache(_project_dir(args.idea) / "cache")

    class ReadOnlyBarCache(BarCache):
        def save(self, path, df, start, end):  # noqa: D102
            if not args.allow_fetch:
                raise FenceError(
                    f"this run needs data not in the cache ({Path(path).name}, "
                    f"{start} -> {end}). Fetching rewrites data/cache. Re-run "
                    "with --allow-fetch if you mean to download it.")
            super().save(path, df, start, end)

    return ReadOnlyBarCache(REPO_ROOT / "data" / "cache")


def _provider(args):
    cache = _cache(args)
    kind = getattr(args, "provider", None) or os.environ.get("CHIRUTA_PROVIDER", "alpaca")
    if kind == "csv":
        from chiruta.data.csv_source import CSVBarProvider
        if not args.csv:
            raise ValueError("--provider csv needs --csv <file>")
        symbol = args.csv_symbol or _spec_symbol(args)
        return CSVBarProvider(args.csv, symbol=symbol, source_tz=args.csv_tz,
                              max_missing_spread_pct=args.max_missing_spread,
                              bid_quoted=args.bid_quoted), cache
    if kind == "synthetic":
        from chiruta.engine.data import SyntheticProvider
        return SyntheticProvider(seed=args.seed), cache
    if kind != "alpaca":
        raise ValueError(f"unknown provider {kind!r} (alpaca | csv | synthetic)")
    from dotenv import load_dotenv

    from chiruta.engine.data import AlpacaProvider
    load_dotenv(REPO_ROOT / ".env")
    key, secret = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise ValueError("Alpaca keys missing: set ALPACA_API_KEY_ID and "
                         "ALPACA_API_SECRET_KEY in .env (see .env.example), or use "
                         "--provider csv / --provider synthetic")
    return AlpacaProvider(key, secret), cache


def _spec_symbol(args) -> str:
    try:
        vdir = _variant_dir(_project_dir(args.idea), getattr(args, "variant", None))
        return str(yaml.safe_load((vdir / "strategy.yaml").read_text("utf-8"))["spec"]["symbol"])
    except Exception as exc:  # pragma: no cover - message only
        raise ValueError("pass --csv-symbol (could not read the variant's symbol)") from exc


# -- copying a strategy into a variant -----------------------------------------

def _set_yaml_field(text: str, field: str, value: str) -> str:
    text, n = re.subn(rf"(?m)^(\s*{field}:\s*).*$",
                      lambda m: m.group(1) + value, text, count=1)
    if n != 1:
        raise ValueError(f"could not find `{field}:` to rewrite -- edit it by hand")
    return text


def _install_variant(src: Path, dest: Path, variant: str, note: str) -> None:
    missing = [f for f in ("strategy.yaml", "signal.py") if not (src / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{src} has no {missing}")
    dest.mkdir(parents=True)
    try:
        for f in src.iterdir():
            if f.is_file() and f.suffix in (".yaml", ".py") and f.name != "manifest.json":
                shutil.copy2(f, dest / f.name)
        new_ref = (dest / "signal.py").relative_to(REPO_ROOT).as_posix()
        text = (dest / "strategy.yaml").read_text("utf-8")
        text = _set_yaml_field(text, "signal_ref", new_ref)
        text = _set_yaml_field(text, "name", variant)
        spec = yaml.safe_load(text)["spec"]
        if spec["signal_ref"] != new_ref or spec["name"] != variant:
            raise ValueError("signal_ref/name rewrite did not land -- edit by hand")
        (dest / "strategy.yaml").write_text(text, "utf-8")
        (dest / "NOTES.md").write_text(
            f"# Variant `{variant}`\n\n- from: `{_rel(src, REPO_ROOT)}`\n"
            f"- created: {_today()}\n- what changes: {note}\n", "utf-8")
    except Exception:
        shutil.rmtree(dest)
        raise


# -- running -------------------------------------------------------------------

def _next_number(folder: Path) -> int:
    nums = [int(m.group(1)) for p in folder.glob("*")
            if (m := re.match(r"^(\d+)_", p.name))]
    return max(nums, default=0) + 1


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


def _headline(metrics: dict) -> dict:
    keys = [k for k in _HEADLINE if k in metrics] or [
        k for k, v in metrics.items()
        if not k.startswith("data_") and isinstance(v, (int, float))][:5]
    return {k: metrics[k] for k in keys}


def _rel(path: str | Path, base: Path) -> str:
    try:
        return Path(path).resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def cmd_run(args) -> int:
    from chiruta.analyses import get, make_context, run_capability
    project = _project_dir(args.idea)
    vdir = _variant_dir(project, args.variant)
    for cap in args.caps:
        if cap in REFUSED_CAPS:
            raise FenceError(f"`{cap}` refused: {REFUSED_CAPS[cap]}")
        get(cap)  # fail fast on a typo, before data prep
    _check_signal_ref(vdir)
    label = _slug(args.label or "-".join(args.caps))
    run_dir = project / "runs" / f"{_next_number(project / 'runs'):02d}_{label}"
    run_dir.mkdir(parents=True)
    record = {"run": run_dir.name, "label": args.label or label,
              "variant": vdir.name, "capabilities": args.caps,
              "started": _now(), "results": []}
    before, log_head = _snapshot(), _trial_log_head(project)
    reads.activate(project, PROJECTS, REPO_ROOT, exc_type=FenceError)
    try:
        provider, cache = _provider(args)
        for cap_name in args.caps:
            cap = get(cap_name)
            aux = None
            if cap.requires:
                from chiruta.data.vix import VixProvider
                aux = VixProvider()
            ctx = make_context(vdir, provider, cache=cache, results_root=run_dir,
                               root=REPO_ROOT, aux_symbols=cap.requires,
                               aux_provider=aux)
            result = run_capability(cap_name, ctx)
            _print_result(cap_name, ctx, result)
            record["results"].append({
                "capability": cap_name, "status": result["status"],
                "headline": _headline(result.get("metrics", {})),
                "verdicts": [{"item": v.get("item"), "verdict": v.get("verdict"),
                              "detail": v.get("detail", "")}
                             for v in result.get("verdicts", [])],
                "artifacts": [_rel(a["uri"], run_dir)
                              for a in result.get("artifacts", [])]})
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record.update(_read_report())
        _pin_trial_log(record, project, log_head)
        record["finished"] = _now()
        _index.write_run(run_dir, record)
        _index.refresh(project)
        _assert_unchanged(before)
    print(f"\nsaved: {run_dir.relative_to(REPO_ROOT)}  (run.md has the summary)")
    return 0


def _read_report() -> dict:
    """Stop the read audit; the files the run read (and any refused) for run.json."""
    rep = reads.deactivate()
    out = {"reads": rep["reads"]}
    if rep["refused"]:
        out["refused_reads"] = rep["refused"]
    return out


def _trial_log_head(project: Path) -> dict:
    """The head of the idea's own trial log (<idea>/trial_log/), if it has one: the
    pin any trial count from this run must be quoted with (stats/trial_log.py)."""
    from chiruta.stats import trial_log
    _log, chain, _lock = trial_log.default_paths(project)
    return trial_log.head(chain) if chain.exists() else {}


def _pin_trial_log(record: dict, project: Path, start: dict) -> None:
    """Record the trial-log head at the start of a run, and again if the run appended."""
    if start:
        record["trial_log_head"] = start
    end = _trial_log_head(project)
    if end and end != start:
        record["trial_log_head_end"] = end


def _print_result(cap_name: str, ctx, result: dict) -> None:
    print(f"\n== {cap_name} on {ctx.strategy}: {result['status']}  "
          "(RESEARCH -- unverified)")
    for key, value in result.get("metrics", {}).items():
        print(f"  {key:<28} {value}")
    for v in result.get("verdicts", []):
        print(f"  verdict {v.get('item', '?')}: {v.get('verdict')}"
              f"  {v.get('detail', '')}")


def cmd_holdout(args) -> int:
    """The OOS computation over [is_end, end) -- no lock, no burn,
    but every look is counted in holdout_log.md and a second one needs a reason.
    Looks are counted per IDEA, not per variant: peeking with variant A and
    then switching to variant B is tuning on the holdout.

    Mirrors chiruta/analyses/oos.py: the frame is prepared over the WHOLE window (so
    indicators warm up on study-period bars), the frozen engine then runs a
    fresh account on the rows >= is_end, and R29 (minimum trades) / R31
    (degradation vs the study period) are oos.py's verdicts.
    """
    import pandas as pd
    from chiruta.analyses import make_context, run_capability
    from chiruta.analyses._warmup import window_day_count, window_with_warm_up
    from chiruta.analyses.oos import r29_verdict, r31_verdict, validate_oos_data
    from chiruta.engine.engine import results_csv_frame, run_backtest
    from chiruta.engine.metrics import cagr, max_drawdown, price2return, sharpe_ratio

    project = _project_dir(args.idea)
    vdir = _variant_dir(project, args.variant)
    log = project / "holdout_log.md"
    peeks = log.read_text("utf-8").count("\n- PEEK") if log.exists() else 0
    if peeks and not args.again:
        raise FenceError(f"this idea's holdout was already looked at {peeks}x. "
                         "Another look needs --again \"<reason>\" and makes the "
                         "holdout less trustworthy -- say so in findings.md")
    dates = _check_signal_ref(vdir)["spec"]["dates"]
    out = project / "holdout" / f"{_next_number(project / 'holdout'):02d}_{vdir.name}"
    provider, cache = _provider(args)
    before = _snapshot()
    try:
        out.mkdir(parents=True)
        ctx = make_context(vdir, provider, cache=cache, results_root=out,
                           root=REPO_ROOT)
        is_sharpe = float(run_capability("backtest", ctx)["metrics"]["sharpe"])
        oos_frame = ctx.frame[ctx.frame["day"] >= pd.Timestamp(dates["is_end"])]
        if oos_frame.empty:
            raise ValueError(f"no data on/after is_end {dates['is_end']}")
        errors = validate_oos_data(oos_frame)
        if errors:
            raise ValueError("holdout data validation failed:\n" + "\n".join(errors))
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n- PEEK #{peeks + 1} at {_now()} -- variant `{vdir.name}` "
                     f"over [{dates['is_end']}, {dates['end']}). "
                     f"Reason: {args.again or 'first look'}\n")
        # One warm-up day (the last study-period day): the engine never trades
        # row 0, so without it the first holdout day is never evaluated.
        window, warm_day = window_with_warm_up(ctx.frame, pd.Timestamp(dates["is_end"]))
        results, _diag = run_backtest(window, ctx.config, ctx.params,
                                      ctx.generate)
    finally:
        _assert_unchanged(before)
    rets = price2return(results["AUM"].values)
    n_trades = int((results["side"] != 0).sum())
    hold_sharpe = float(sharpe_ratio(rets))
    summary = {"look": peeks + 1, "variant": vdir.name, "when": _now(),
               "window": [dates["is_end"], dates["end"]],
               "is_sharpe": round(is_sharpe, 4),
               "holdout_sharpe": round(hold_sharpe, 4),
               "holdout_n_trades": n_trades,
               "holdout_n_days": window_day_count(results, pd.Timestamp(dates["is_end"])),
               "holdout_warm_up_day": None if warm_day is None else warm_day.date().isoformat(),
               "holdout_first_day_evaluated": warm_day is not None,
               "holdout_cagr": round(float(cagr(rets)), 4),
               "holdout_max_drawdown": round(float(max_drawdown(rets)), 4),
               "R29_min_trades": r29_verdict(n_trades)["verdict"],
               "R31_degradation": r31_verdict(hold_sharpe, is_sharpe, n_trades)["verdict"]}
    results_csv_frame(results).to_csv(out / "results.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"  result: {json.dumps(summary)}\n")
    _index.refresh(project)
    print(f"\n== HOLDOUT [{dates['is_end']}, {dates['end']}) -- RESEARCH, unverified")
    for key, value in summary.items():
        print(f"  {key:<24} {value}")
    print(f"  saved: {out.relative_to(REPO_ROOT)}")
    return 0


# -- scratch scripts -----------------------------------------------------------

#: Set by cmd_script while a scratch script runs; read by the script through
#: script_out() / script_context() / script_headline().
CURRENT: dict = {}


def script_out() -> Path:
    """The run folder the running scratch script must write into."""
    return CURRENT["out"]


def script_context(variant: str):
    """A make_context Context for one of this idea's variants, served through
    the same read-only cache and provider flags the script was launched with.
    Writes nothing (make_context only reads)."""
    from chiruta.analyses import make_context
    import dataclasses

    import pandas as pd
    vdir = _variant_dir(CURRENT["project"], variant)
    raw = _check_signal_ref(vdir)
    provider, cache = _provider(CURRENT["args"])
    ctx = make_context(vdir, provider, cache=cache,
                       results_root=CURRENT["out"] / "_ctx", root=REPO_ROOT)
    # The holdout stays sealed in scripts: rows on or after dates.is_end are
    # dropped here and counted in run.json. Only `lab holdout` reads them.
    is_end = (raw["spec"].get("dates") or {}).get("is_end")
    if is_end is None:
        return ctx
    keep = pd.to_datetime(ctx.frame["day"]) < pd.Timestamp(is_end)
    CURRENT.setdefault("sealed", {})[vdir.name] = {"is_end": str(is_end),
                                                    "rows_dropped": int((~keep).sum())}
    return dataclasses.replace(ctx, frame=ctx.frame[keep])


def script_headline(**values) -> None:
    """Numbers the script wants on run.md / INDEX.md (with their n)."""
    CURRENT["headline"].update(values)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def _fingerprints(project: Path) -> dict[str, str]:
    files = sorted(list((project / "scratch").rglob("*.py"))
                   + list((project / "variants").rglob("*.py"))
                   + list((project / "variants").rglob("*.yaml")))
    return {f.relative_to(project).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files if "__pycache__" not in f.parts}


def cmd_script(args) -> int:
    """Run a scratch script under the fences; file it as runs/NN_<label>/."""
    import runpy
    project = _project_dir(args.idea)
    script = (project / args.path).resolve()
    if not script.is_relative_to((project / "scratch").resolve()) or not script.is_file():
        raise FenceError(f"{args.path} must be an existing file under this idea's scratch/")
    label = _slug(args.label or script.stem)
    run_dir = project / "runs" / f"{_next_number(project / 'runs'):02d}_{label}"
    run_dir.mkdir(parents=True)
    record = {"run": run_dir.name, "label": args.label or label, "variant": "(script)",
              "capabilities": [f"script:{script.name}"], "started": _now(),
              "code_sha256": _fingerprints(project), "results": []}
    CURRENT.clear()
    CURRENT.update(out=run_dir, project=project, args=args, headline={})
    # `import lab` inside the script must reach THIS module (which runs as
    # __main__), not a fresh copy whose CURRENT is empty.
    sys.modules["lab"] = sys.modules[__name__]  # `import lab` in a scratch script
    status, before = "error", _snapshot()
    log = (run_dir / "output.txt").open("w", encoding="utf-8")
    old_out, old_argv = sys.stdout, sys.argv
    sys.stdout, sys.argv = _Tee(old_out, log), [str(script)]
    sys.path.insert(0, str(script.parent))
    log_head = _trial_log_head(project)
    reads.activate(project, PROJECTS, REPO_ROOT, exc_type=FenceError)
    try:
        runpy.run_path(str(script), run_name="__main__")
        status = "pass"
    except SystemExit as exc:
        status = "pass" if exc.code in (0, None) else "fail"
        if status == "fail":
            record["error"] = f"SystemExit({exc.code})"
            raise
    except AssertionError as exc:
        status, record["error"] = "fail", f"AssertionError: {exc}"
        raise
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record.update(_read_report())
        _pin_trial_log(record, project, log_head)
        if CURRENT.get("sealed"):
            record["holdout_sealed"] = CURRENT["sealed"]
        sys.stdout, sys.argv = old_out, old_argv
        sys.path.remove(str(script.parent))
        log.close()
        record["finished"] = _now()
        record["results"].append({
            "capability": f"script:{script.name}", "status": status,
            "headline": dict(CURRENT.get("headline", {})), "verdicts": [],
            "artifacts": sorted(p.relative_to(run_dir).as_posix()
                                for p in run_dir.rglob("*")
                                if p.is_file() and p.name not in ("run.json", "run.md"))})
        _index.write_run(run_dir, record)
        _index.refresh(project)
        _assert_unchanged(before)
    print(f"\nsaved: {run_dir.relative_to(REPO_ROOT)}  (run.md has the summary)")
    return 0


# -- other commands ------------------------------------------------------------

def _resolve_source(source: str) -> Path:
    """A folder path (relative to the workspace root, or absolute), or the
    name of a built-in template under chiruta/examples (e.g. `orb_demo`)."""
    cand = (REPO_ROOT / source).resolve()
    if cand.is_dir():
        return cand
    builtin = BUILTIN_TEMPLATES / source
    if _SAFE_NAME.match(source) and (builtin / "strategy.yaml").is_file():
        return builtin.resolve()
    if source.replace("\\", "/").rstrip("/") == "examples/orb_demo":
        return (BUILTIN_TEMPLATES / "orb_demo").resolve()
    return cand


def cmd_new(args) -> int:
    project = PROJECTS / _safe(args.idea, "idea")
    if project.exists():
        raise FileExistsError(f"{project} already exists -- pick another name")
    variant = _safe(args.variant, "variant")
    src = _resolve_source(args.source) if args.source else None
    if src is not None and not (src / "strategy.yaml").is_file():
        raise FileNotFoundError(f"{args.source} has no strategy.yaml")
    shutil.copytree(TEMPLATE, project)
    try:
        if src is not None:
            _install_variant(src, project / "variants" / variant, variant,
                             f"starting point, copied unchanged from `{args.source}`")
        else:
            (project / "variants" / variant).mkdir(parents=True)
            (project / "variants" / variant / "NOTES.md").write_text(
                f"# Variant `{variant}`\n\n- from: new (drift -- no template)\n"
                f"- created: {_today()}\n- signal_ref must be: "
                f"`research/projects/{args.idea}/variants/{variant}/signal.py`\n", "utf-8")
    except Exception:
        shutil.rmtree(project)
        raise
    _index.refresh(project)
    print(f"created {project.relative_to(REPO_ROOT)} with variant `{variant}`")
    return 0


def cmd_variant(args) -> int:
    project = _project_dir(args.idea)
    src = _variant_dir(project, args.source)
    new = _safe(args.new_variant, "variant")
    dest = project / "variants" / new
    if dest.exists():
        raise FileExistsError(f"variant {new!r} already exists")
    _install_variant(src, dest, new, args.note)
    _index.refresh(project)
    print(f"created variant `{new}` from `{src.name}` -- now edit "
          f"{dest.relative_to(REPO_ROOT)} to make the change: {args.note}")
    return 0


def cmd_index(_args) -> int:
    PROJECTS.mkdir(parents=True, exist_ok=True)
    for project in sorted(p for p in PROJECTS.iterdir() if p.is_dir()):
        _index.refresh(project)
    print(f"rebuilt {RESEARCH.relative_to(REPO_ROOT) / 'INDEX.md'} and every idea's INDEX.md")
    return 0


def cmd_demo(args) -> int:
    from chiruta.examples.orb_demo.run_demo import main as demo_main
    return demo_main(["--workspace", args.workspace] if args.workspace else [])


def cmd_example_csv(args) -> int:
    from chiruta.examples.make_example_csv import main as csv_main
    return csv_main(["--symbol", args.symbol, "--start", args.start, "--end", args.end,
                     "--seed", str(args.seed), "--out", args.out])


def cmd_caps(_args) -> int:
    from chiruta.analyses import discover
    for cap in sorted(discover().values(), key=lambda c: (c.stage, c.name)):
        flag = "  (REFUSED here)" if cap.name in REFUSED_CAPS else ""
        print(f"{cap.stage:<12} {cap.name:<18} {cap.description[:90]}{flag}")
    return 0


def cmd_data(_args) -> int:
    metas = sorted((REPO_ROOT / "data" / "cache").glob("*/*.meta.json"))
    for meta in metas:
        span = json.loads(meta.read_text("utf-8"))
        print(f"cache   {meta.parent.name:<9} {meta.name.removesuffix('.meta.json'):<18}"
              f" {span.get('start')} -> {span.get('end')}")
    csvs = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "data").rglob("*.csv"))
    print(f"csv     {len(csvs)} file(s) under data/: {', '.join(csvs) or 'none'}")
    if not metas and not csvs:
        print("no data yet: see README 'Bring your own data'")
    return 0


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _data_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--variant")
    p.add_argument("--provider", choices=("alpaca", "csv", "synthetic"))
    p.add_argument("--csv", help="minute-bar CSV for --provider csv")
    p.add_argument("--csv-symbol", help="symbol the CSV serves (default: the spec's)")
    p.add_argument("--csv-tz", default="UTC", help="timezone of naive CSV timestamps")
    p.add_argument("--max-missing-spread", type=float, default=0.0)
    p.add_argument("--bid-quoted", action="store_true",
                   help="the CSV's OHLC are bid prices (CFD); requires engine.spread_model")
    p.add_argument("--seed", type=int, default=0, help="seed for --provider synthetic")
    p.add_argument("--allow-fetch", action="store_true", help="permit writing data/cache")
    p.add_argument("--idea-cache", action="store_true",
                   help="read/build the idea's own cache instead of data/cache")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new")
    p.add_argument("idea")
    p.add_argument("--from", dest="source")
    p.add_argument("--variant", default="base")
    p = sub.add_parser("variant")
    p.add_argument("idea")
    p.add_argument("new_variant")
    p.add_argument("--from", dest="source")
    p.add_argument("--note", required=True)
    p = sub.add_parser("run")
    p.add_argument("idea")
    p.add_argument("caps", nargs="+")
    p.add_argument("--label")
    _data_flags(p)
    p = sub.add_parser("holdout")
    p.add_argument("idea")
    p.add_argument("--again", default="")
    _data_flags(p)
    p = sub.add_parser("script")
    p.add_argument("idea")
    p.add_argument("path", help="path under the idea, e.g. scratch/01_x.py")
    p.add_argument("--label")
    _data_flags(p)
    for name in ("index", "caps", "data"):
        sub.add_parser(name)
    p = sub.add_parser("demo", help="run the end-to-end demo on synthetic data")
    p.add_argument("--workspace", help="folder to run it in (default ./chiruta_demo_workspace)")
    p = sub.add_parser("example-csv", help="write an example CSV in the adapter format")
    p.add_argument("--symbol", default="DEMO")
    p.add_argument("--start", default="2021-11-01")
    p.add_argument("--end", default="2023-07-04")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/DEMO_1min.csv")
    args = ap.parse_args(argv)
    return {"new": cmd_new, "variant": cmd_variant, "run": cmd_run,
            "holdout": cmd_holdout, "script": cmd_script, "index": cmd_index,
            "caps": cmd_caps, "data": cmd_data, "demo": cmd_demo,
            "example-csv": cmd_example_csv}[args.cmd](args)


def console() -> int:
    """Entry point of the `chiruta` command (and `python -m chiruta.lab`)."""
    try:
        return main()
    except FenceError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
