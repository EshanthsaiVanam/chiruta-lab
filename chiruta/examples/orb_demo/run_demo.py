"""End-to-end demo of the research workflow on synthetic data.

    chiruta demo [--workspace DIR]                    (installed package)
    python examples/orb_demo/run_demo.py [--workspace DIR] (from a clone)

Steps (each one prints what it checked):
  1. data          seeded synthetic minute bars written as a CSV (no edge)
  2. prereg        the rules and the pass/kill criteria written BEFORE results
  3. freeze        SHA-256 manifest + FROZEN.txt over the pre-registration
  4. reproduce     two independent backtest runs must agree to the cent
  5. cheat         a planted lookahead signal must FAIL the lookahead audit
  6. placebo       a coin-flip signal on the same data must show no edge
  7. holdout       exactly one look at the held-back period; a second look
                   without a written reason is refused
  8. report        findings.md with every number next to its trade count

The strategy is a plain opening-range breakout -- a deliberately ordinary,
previously rejected idea. The data has no edge planted. The expected verdict
is "dead", and nothing here is a performance claim.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent          # the built-in orb_demo template
PKG_PARENT = HERE.parents[2]                     # folder that contains the `chiruta` package
PLANTED = HERE.parents[1] / "guards" / "planted_signals"

from chiruta.guards.export import freeze_export, verify_export  # noqa: E402
from chiruta.guards.planted import synthetic_minute_bars  # noqa: E402
from chiruta.stats.inference import hac_t  # noqa: E402

IDEA = "orb_demo"
SEED = 20240101            # arbitrary, fixed for reproducibility
DATA_START, DATA_END = "2021-11-01", "2023-07-04"
DATES = {"start": "2022-01-03", "is_end": "2023-01-03", "end": "2023-07-03"}


def lab(ws: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    path = os.pathsep.join(p for p in (str(PKG_PARENT), os.environ.get("PYTHONPATH", "")) if p)
    env = {**os.environ, "CHIRUTA_ROOT": str(ws), "PYTHONPATH": path}
    cmd = [sys.executable, "-m", "chiruta.lab", *args]
    r = subprocess.run(cmd, cwd=ws, env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"lab {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r


def data_flags(csv: Path) -> list[str]:
    return ["--provider", "csv", "--csv", str(csv), "--idea-cache"]


def step(n: int, title: str) -> None:
    print(f"\n[{n}] {title}")


def run_dir(ws: Path, label: str) -> Path:
    return next((ws / "research" / "projects" / IDEA / "runs").glob(f"*_{label}"))


def result_of(run: Path, capability: str) -> dict:
    return json.loads(next(run.rglob(f"{capability}/*/result.json")).read_text("utf-8"))


def trades_R(run: Path) -> np.ndarray:
    df = pd.read_csv(next(run.rglob("backtest/*/results.csv")), float_precision="round_trip")
    return df.loc[df["in_trade"] == 1, "pnl_R"].to_numpy()


def make_variant(ws: Path, name: str, signal_src: Path, note: str, **execution) -> None:
    lab(ws, "variant", IDEA, name, "--from", "base", "--note", note)
    vdir = ws / "research" / "projects" / IDEA / "variants" / name
    shutil.copyfile(signal_src, vdir / "signal.py")
    doc = yaml.safe_load((vdir / "strategy.yaml").read_text("utf-8"))
    doc["spec"]["execution"].update(execution)
    if name == "placebo":
        doc["spec"]["params"]["placebo_seed"] = 1
    (vdir / "strategy.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")


PREREG = """# Pre-registration: orb_demo (written before any result)

## Rules exactly as coded
| # | Rule | Confirmed |
|---|---|---|
| R1 | Opening range = the first 5 one-minute bars from 09:30 ET | yes |
| R2 | Side = sign(close of bar 5 - open of bar 1); no trade when equal | yes |
| R3 | Entry at the open of bar 6 (next_bar_open) | yes |
| R4 | Stop at the opening-range low (long) / high (short), gap-aware fills | yes |
| R5 | No target; exit at the session close | yes |
| R6 | Risk 1% of equity per trade, leverage cap 4x, commission 0.0005/share | yes |

## Dates
Study period {start} -> {is_end}; holdout {is_end} -> {end}; one holdout look.

## Kill and keep criteria
- KEEP only if the study-period mean R per trade has a HAC t >= 3.0 (Harvey,
  Liu & Zhu 2016 multiple-testing hurdle) AND the holdout mean R is > 0 with
  at least 30 trades.
- KILL otherwise.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default="chiruta_demo_workspace",
                    help="folder to run the demo in (created; default ./chiruta_demo_workspace)")
    ws = Path(ap.parse_args(argv).workspace).resolve()
    if (ws / "research" / "projects" / IDEA).exists():
        raise SystemExit(f"{ws} already has a demo run; pass a fresh --workspace")
    (ws / "data").mkdir(parents=True, exist_ok=True)

    step(1, "data: seeded synthetic minute bars, no planted edge")
    csv = ws / "data" / "DEMO_1min.csv"
    bars = synthetic_minute_bars(DATA_START, DATA_END, seed=SEED)
    utc = bars["caldt"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    bars.assign(timestamp=utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")) \
        [["timestamp", "open", "high", "low", "close", "volume"]].to_csv(csv, index=False)
    print(f"    {len(bars):,} bars, {bars['caldt'].dt.normalize().nunique()} sessions -> {csv.name}")

    step(2, "prereg: rules and criteria written before any result")
    lab(ws, "new", IDEA, "--from", str(HERE))
    project = ws / "research" / "projects" / IDEA
    base = project / "variants" / "base"
    doc = yaml.safe_load((base / "strategy.yaml").read_text("utf-8"))
    doc["spec"]["dates"] = dict(DATES)
    (base / "strategy.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
    prereg = project / "prereg"
    prereg.mkdir()
    (prereg / "PREREG.md").write_text(PREREG.format(**DATES), "utf-8")
    for f in ("strategy.yaml", "signal.py"):
        shutil.copyfile(base / f, prereg / f)

    step(3, "freeze: SHA-256 manifest over the pre-registration")
    freeze_export(prereg, note="pre-registration, frozen before the first run")
    assert verify_export(prereg) == [], "fresh freeze must verify"
    print(f"    {prereg.relative_to(ws)}/MANIFEST.sha256 written; FROZEN.txt present")

    step(4, "reproduce: two backtests of the frozen spec must agree exactly")
    flags = data_flags(csv)
    lab(ws, "run", IDEA, "backtest", "--variant", "base", "--label", "repro-a", *flags)
    lab(ws, "run", IDEA, "backtest", "--variant", "base", "--label", "repro-b", *flags)
    a, b = (result_of(run_dir(ws, x), "backtest")["metrics"] for x in ("repro-a", "repro-b"))
    same = all(a[k] == b[k] for k in ("final_aum", "n_trades", "sharpe"))
    assert same, (a, b)
    assert verify_export(prereg) == [], "the run must not touch the frozen pre-registration"
    print(f"    PASS: final AUM {a['final_aum']:.2f} both times, n = {a['n_trades']} trades")

    step(5, "cheat: a planted lookahead signal must fail the audit")
    make_variant(ws, "cheat", PLANTED / "peek_last_setup_close.py",
                 "PLANTED CHEAT: reads the close of the bar it can fill on",
                 entry_type="stop_trigger", stop_fill="exact")
    lab(ws, "run", IDEA, "lookahead", "--variant", "cheat", "--label", "cheat-audit", *flags)
    lab(ws, "run", IDEA, "lookahead", "--variant", "base", "--label", "base-audit", *flags)
    cheat = result_of(run_dir(ws, "cheat-audit"), "lookahead")["verdicts"][0]["verdict"]
    honest = result_of(run_dir(ws, "base-audit"), "lookahead")["verdicts"][0]["verdict"]
    assert cheat == "fail" and honest == "pass", (cheat, honest)
    print(f"    PASS: cheat -> {cheat}, real signal -> {honest}")

    step(6, "placebo: a coin-flip side on the same zero-edge data")
    make_variant(ws, "placebo", PLANTED / "random_side.py",
                 "PLACEBO: coin-flip side, same stops and costs")
    lab(ws, "run", IDEA, "backtest", "--variant", "placebo", "--label", "placebo", *flags)
    p_mean, p_t, _ = hac_t(trades_R(run_dir(ws, "placebo")))
    assert abs(p_t) < 3.0, p_t
    print(f"    PASS: placebo mean {p_mean:+.3f} R, HAC t {p_t:+.2f} (n = {len(trades_R(run_dir(ws, 'placebo')))})")

    step(7, "holdout: one look; a second look without a reason is refused")
    study = trades_R(run_dir(ws, "repro-a"))
    s_mean, s_t, _ = hac_t(study)
    lab(ws, "holdout", IDEA, "--variant", "base", *flags)
    summary = json.loads(next((project / "holdout").glob("01_*/summary.json")).read_text("utf-8"))
    second = lab(ws, "holdout", IDEA, "--variant", "base", *flags, check=False)
    assert second.returncode != 0 and "--again" in (second.stderr + second.stdout)
    print(f"    look #1 done; look #2 refused as it should be")

    step(8, "report")
    keep = s_t >= 3.0 and summary["holdout_n_trades"] >= 30 and summary["holdout_sharpe"] > 0
    verdict = "candidate (still needs the full bias battery)" if keep else "dead"
    findings = f"""# Findings: orb_demo (synthetic data, RESEARCH-GRADE, not a performance claim)

## Bottom line
Verdict: **{verdict}**. On zero-edge synthetic data the opening-range breakout
shows no edge, which is the right answer.

A holdout Sharpe from a few months and ~100 trades is mostly luck, in
either direction; the verdict comes from the pre-registered rule, not from
whichever number looks best. (A holdout much BETTER than the study period is
a red flag in its own right: see docs/BIAS_CHECKLIST.md section 4.)

## Numbers (each with its trade count)
| What | Value | n |
|---|---|---|
| Study-period mean R per trade (HAC t) | {s_mean:+.3f} ({s_t:+.2f}) | {len(study)} trades |
| Holdout Sharpe (daily) | {summary['holdout_sharpe']} | {summary['holdout_n_trades']} trades |
| Placebo mean R per trade (HAC t) | {p_mean:+.3f} ({p_t:+.2f}) | {len(trades_R(run_dir(ws, 'placebo')))} trades |

## Checks
| Check | Result |
|---|---|
| Pre-registration frozen before the first run (SHA-256) | pass |
| Reproduction: two runs agree exactly | pass |
| Planted lookahead cheat caught | pass ({cheat}) |
| Real signal passes the lookahead audit | pass ({honest}) |
| Placebo shows nothing | pass |
| Holdout looked at once; second look refused | pass |
| Variants tried | 3 (base, cheat, placebo); only `base` is a candidate |
"""
    (project / "findings.md").write_text(findings, "utf-8")
    lab(ws, "index")
    print(findings)
    print(f"Workspace: {ws}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
