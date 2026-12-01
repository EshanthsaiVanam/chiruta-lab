"""portfolio capability: combine multiple strategies into one book.

Ported from an earlier standalone implementation ("the original" below).
Combines N strategies'
combined IS+OOS return series into a single portfolio equity curve with
combined metrics (Sharpe / CAGR / MDD), capital-utilization metrics, and
pairwise correlation between strategies. Answers: "how does the book of these
strategies perform together, and how correlated (diversified) are they?"

ALLOCATION = EQUAL WEIGHT: the portfolio daily return is the arithmetic mean of
the members' per-day pnl_R (each strategy = 1/N of the book), applied to a
single shared account at a single shared risk fraction. No capital split, no
rebalancing (the original's model).

STRUCTURAL NOTE: this is the FIRST multi-strategy capability and does not fit
the single-strategy Context/run_capability shape. It is invoked via a CLI
`portfolio A B [C...]` command, which locates each strategy's results.csv
(find_results_csv, spec_hash-checked) and calls build(). It deliberately
reuses run_result.v1 with no contract change: strategy = a composite label, spec_hash/data_hash = digests
over the members, and per-member provenance in metrics + a members.csv.

Consumes the pnl_R column (per-day R-multiples), like propfirm. Combined
metrics reuse the FROZEN engine estimators (sharpe_ratio/cagr/max_drawdown). Correlation is
an addition beyond the original (Pearson on the 0-filled union-aligned series).

FUNDED DAILY-LOSS CHECK. The book is walked against the funded
stage's Maximum Daily Loss rule as the firms publish it -- the limit is
`balance at the daily anchor - pct x initial capital`, recomputed every day --
at each distinct percentage the CALLER supplies (`daily_loss_limits` in
`build()`, fractions of initial capital). None are assumed: an empty tuple
skips the check, so no number appears under a firm's name unless you put it
there.

AND THE APPROXIMATION IS WEAKER HERE THAN IT IS IN propfirm. It is already
true of any single strategy that the firms measure this limit on EQUITY
including floating P/L while this repository records closed daily P&L, so an
intraday excursion that pierced the limit and recovered by the close is
invisible. On a COMBINED series it is worse: the combined daily number is a
MEAN of members whose intraday paths were never observed even separately, so
two members can each have breached intraday on the same day while the combined
close looks calm. Every breach count here is a lower bound on a lower bound.

No verdict is emitted from it, for exactly that reason. The numbers are served
with the caveat attached, in `funded_daily_loss.md` and in metrics.

FUTURE HOOK, NOT AN IMPORT: conditioning these breach counts on a realised-
volatility regime would sharpen them, and a regime module
(`chiruta/analyses/_regime.py`) exists separately. Nothing here imports it -- this capability must be buildable and
testable on its own -- and the hook is this sentence, not a stub.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from chiruta.engine import guards  # noqa: E402
from chiruta.engine.metrics import cagr, max_drawdown, sharpe_ratio  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import now_iso  # noqa: E402

REQUIRED_COLS = {"Date", "AUM", "pnl_R", "in_trade", "shares", "margin_pct"}


def slug(name: str) -> str:
    return name.lower().replace("-", "_")


def portfolio_label(names: list[str]) -> str:
    """Composite RunResult 'strategy' label — regex-safe
    (^[A-Za-z0-9][A-Za-z0-9_-]*$)."""
    return "PORTFOLIO_" + "_".join(names)


def portfolio_spec_hash(member_spec_hashes: list[str]) -> str:
    """Deterministic, order-independent digest over the members' spec_hashes
    (single 64-hex, satisfies the run_result.v1 spec_hash pattern)."""
    joined = ":".join(sorted(member_spec_hashes))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load_member_series(is_csv: Path | str, oos_csv: Path | str) -> pd.DataFrame:
    """Load a strategy's IS + OOS results.csv, concat, sort by Date, dedup on
    Date (original load_strategy_results). Returns Date/pnl_R/in_trade/
    margin_pct."""
    frames = []
    for label, path in (("IS", is_csv), ("OOS", oos_csv)):
        df = pd.read_csv(path, parse_dates=["Date"])
        missing = REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(
                f"portfolio: {label} CSV {path} missing columns "
                f"{sorted(missing)}")
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined = (combined.sort_values("Date").drop_duplicates(subset="Date")
                .reset_index(drop=True))
    return combined[["Date", "pnl_R", "in_trade", "margin_pct"]]


def align_and_combine(members: dict, risk: float, aum_0: float) -> pd.DataFrame:
    """Equal-weight portfolio (original build_portfolio, VERBATIM math): union
    of all dates, 0-fill idle days, portfolio pnl_R = row mean of members'
    pnl_R, AUM reconstructed from aum_0 via risk, daily_utilization = mean
    margin_pct."""
    all_dates = sorted(set().union(*[set(df["Date"]) for df in members.values()]))
    portfolio = pd.DataFrame({"Date": all_dates})
    for name, df in members.items():
        idx = df.set_index("Date").reindex(all_dates).fillna(
            {"pnl_R": 0, "in_trade": 0, "margin_pct": 0.0})
        portfolio[f"pnl_R_{name}"] = idx["pnl_R"].values
        portfolio[f"in_trade_{name}"] = idx["in_trade"].values
        portfolio[f"margin_pct_{name}"] = idx["margin_pct"].values

    pnl_cols = [f"pnl_R_{n}" for n in members]
    portfolio["pnl_R"] = portfolio[pnl_cols].mean(axis=1)

    aum = np.empty(len(portfolio))
    aum[0] = aum_0
    for i in range(1, len(portfolio)):
        aum[i] = aum[i - 1] * (1 + portfolio["pnl_R"].iloc[i] * risk)
    portfolio["AUM"] = aum

    exp_cols = [f"margin_pct_{n}" for n in members]
    portfolio["daily_utilization"] = portfolio[exp_cols].mean(axis=1)
    return portfolio


def correlation_matrix(portfolio_df: pd.DataFrame,
                       names: list[str]) -> pd.DataFrame:
    """Pairwise Pearson correlation of the members' aligned (0-filled union)
    per-day pnl_R series. Addition beyond the original — the aligned series is
    what actually combines, so idle days count as 0 R."""
    cols = {f"pnl_R_{n}": n for n in names}
    return portfolio_df[list(cols)].rename(columns=cols).corr()


def combined_metrics(portfolio_df: pd.DataFrame, risk: float) -> dict:
    """Combined portfolio metrics on the actual return series (mean pnl_R x
    risk). Sharpe/CAGR/MDD reuse the frozen engine estimators."""
    actual = portfolio_df["pnl_R"].values * risk
    return {"sharpe": float(sharpe_ratio(actual)),
            "cagr": float(cagr(actual)),
            "max_drawdown": float(max_drawdown(actual)),
            "total_return": float(np.prod(1 + actual) - 1),
            "final_aum": float(portfolio_df["AUM"].iloc[-1])}


def utilization_metrics(portfolio_df: pd.DataFrame, names: list[str]) -> dict:
    """Per-strategy + portfolio capital-utilization (original
    compute_utilization_metrics, VERBATIM)."""
    per_strategy = {}
    for name in names:
        exp = portfolio_df[f"margin_pct_{name}"].values
        it = portfolio_df[f"in_trade_{name}"].values
        per_strategy[name] = {"avg_margin": float(np.mean(exp)),
                              "max_margin": float(np.max(exp)),
                              "trade_day_pct": float(np.mean(it) * 100)}
    du = portfolio_df["daily_utilization"].values
    n_active = portfolio_df[[f"in_trade_{n}" for n in names]].sum(axis=1).values
    trade_days = n_active >= 1
    return {"per_strategy": per_strategy,
            "avg_utilization_all_days": float(np.mean(du)),
            "avg_utilization_trade_days":
                float(np.mean(du[trade_days])) if trade_days.any() else 0.0,
            "max_utilization": float(np.max(du)),
            "pct_days_idle": float(np.mean(n_active == 0) * 100),
            "pct_days_overlap": float(np.mean(n_active > 1) * 100)}


def daily_loss_breach_days(daily_returns, pct: float) -> dict:
    """Walk daily returns against a Maximum Daily Loss limit of `pct` of
    INITIAL capital, measured from each day's opening balance.

    Breach is `equity < start_of_day - pct` (initial capital is 1.0 here).
    Returns `first_breach` (the day an account would have been closed) and
    `breach_days` (how often the rule binds across the whole history, which
    requires trading past a breach; a frequency, not a survival statement).
    """
    rets = np.asarray(daily_returns, dtype=float)
    account = 1.0
    breaches: list[int] = []
    for i, r in enumerate(rets):
        start_of_day = account
        account = account * (1 + r)
        if account < start_of_day - pct:
            breaches.append(i)
    return {"breach_days": breaches,
            "first_breach": breaches[0] if breaches else None,
            "n_days": int(len(rets))}


def funded_daily_loss_limits(limits=()) -> list[dict]:
    """The daily-loss limits to walk the book against, as given by the caller
    (fractions of initial capital). None are assumed: an empty tuple skips
    the check."""
    return [{"pct": float(pct), "rulesets": [f"{float(pct) * 100:g}% of initial capital"]}
            for pct in sorted(set(limits))]


def funded_daily_loss_check(portfolio_df: pd.DataFrame,
                            risk: float, limits=()) -> list[dict]:
    """Walk the combined book against each published funded daily limit.

    The series walked is the portfolio's own daily return -- the equal-weight
    mean of the members' pnl_R, scaled by the shared risk fraction -- which is
    the same series `combined_metrics` measures. One book, one number, no
    second definition.
    """
    daily = portfolio_df["pnl_R"].values * risk
    dates = pd.to_datetime(portfolio_df["Date"])
    out = []
    for limit in funded_daily_loss_limits(limits):
        walk = daily_loss_breach_days(daily, limit["pct"])
        first = walk["first_breach"]
        out.append({
            "pct": limit["pct"],
            "rulesets": limit["rulesets"],
            "n_days": walk["n_days"],
            "n_breach_days": len(walk["breach_days"]),
            "breach_rate": (len(walk["breach_days"]) / walk["n_days"]
                            if walk["n_days"] else 0.0),
            "first_breach_index": first,
            "first_breach_date": (str(dates.iloc[first].date())
                                  if first is not None else None),
        })
    return out


def _pct_key(pct: float) -> str:
    """`0.03` -> `3pct`. The metric key names the LIMIT, not the firm: several
    firms declare the same limit and a per-firm key would repeat one number
    under many names."""
    return f"{pct * 100:g}pct"


def funded_daily_loss_metrics(checks: list[dict]) -> dict:
    metrics = {"funded_daily_loss_is_approximated": True,
               "funded_daily_loss_n_limits": len(checks)}
    for check in checks:
        k = _pct_key(check["pct"])
        metrics[f"funded_daily_loss_{k}_breach_days"] = check["n_breach_days"]
        metrics[f"funded_daily_loss_{k}_breach_rate"] = float(
            check["breach_rate"])
        metrics[f"funded_daily_loss_{k}_first_breach_date"] = check[
            "first_breach_date"]
    return metrics


def _funded_daily_loss_note(checks: list[dict], out_dir: Path, label: str,
                            risk: float) -> dict:
    """The served caveat. Numbers and the reason they are soft, in one file.

    It is a served artifact and not a log line because the finding it carries
    -- "this count is a lower bound on a lower bound" -- is exactly the sort a
    reader will otherwise take at face value.
    """
    lines = [f"# {label} - funded daily-loss check on the combined book\n",
             f"Risk fraction: {risk * 100:.2f}% of account equity per R.\n",
             "| Limit | Declared by | Breach days | Rate | First breach |",
             "|---|---|---|---|---|"]
    for check in checks:
        lines.append(
            f"| {check['pct'] * 100:g}% | {', '.join(check['rulesets'])} "
            f"| {check['n_breach_days']:,} of {check['n_days']:,} "
            f"| {check['breach_rate'] * 100:.2f}% "
            f"| {check['first_breach_date'] or 'none'} |")
    lines += [
        "",
        "**Two different numbers.** *First breach* is the day a real funded "
        "account would have been CLOSED -- nothing after it would have "
        "happened. *Breach days* counts how often the rule binds across the "
        "whole recorded history, which requires trading past a breach the firm "
        "would not have allowed. It is a frequency, not a survival statement.",
        "",
        "## The rule, as the firms write it",
        "",
        "The Maximum Daily Loss Limit is `(balance at the daily anchor) - "
        "(percentage x initial capital)`, recalculated every day. It is a "
        "fixed AMOUNT off a daily anchor, not a percentage of the running "
        "balance, and it never accumulates across days "
        "(the firms' published \"Maximum Daily Loss\" rule). The limits "
        "walked here are the ones the caller supplied "
        "(`daily_loss_limits`); none are assumed.",
        "",
        "## Why this is APPROXIMATED, and weaker here than anywhere else",
        "",
        "Firms typically measure a daily loss on EQUITY including floating "
        "P/L; this check sees closed daily returns only, so an intraday "
        "excursion that pierced the limit and recovered by the close is "
        "invisible and every count is a LOWER BOUND.",
        "",
        "On a COMBINED series it is worse still. The combined daily number is "
        "the equal-weight mean of members whose intraday paths were never "
        "observed even separately, so two members can each have breached "
        "intraday on the same day while the combined close looks calm. Every "
        "count above is a lower bound on a lower bound.",
        "",
        "**No verdict is emitted from any of this.** A firm's published limit "
        "is a legitimate pre-registered threshold, but only for a rule checked "
        "against the quantity the rule is written on. This one is not, and a "
        "pass/fail here would claim a check that did not happen.",
        "",
        "## What would close the gap",
        "",
        "Intraday equity retention in the engine -- not a better estimator. No "
        "amount of statistics recovers a path that was never recorded. "
        "Conditioning these counts on a realised-volatility regime would "
        "sharpen them and is a documented future hook, not a dependency of "
        "this capability.",
        ""]
    path = Path(out_dir) / "funded_daily_loss.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "funded daily-loss check (approximated)"}


def _plot_equity(portfolio_df: pd.DataFrame, names: list[str], risk: float,
                 out_dir: Path, label: str) -> str:
    fig, ax = plt.subplots(figsize=(12, 7))
    for name in names:
        member_aum = _member_equity(portfolio_df, name, risk)
        weekly = member_aum.set_index("Date")["AUM"].resample("W").last().dropna()
        ax.plot(weekly.index, weekly.values, color="gray", linewidth=0.8,
                alpha=0.6, label=name)
    port = portfolio_df.set_index("Date")["AUM"].resample("W").last().dropna()
    ax.plot(port.index, port.values, color="red", linewidth=2, label="Portfolio")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.grid(True, linestyle=":")
    ax.set_title(f"Portfolio — {label}", fontsize=12)
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = out_dir / "equity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _member_equity(portfolio_df: pd.DataFrame, name: str,
                   risk: float) -> pd.DataFrame:
    """Reconstruct a member's standalone equity curve for the overlay from its
    aligned pnl_R column at the shared risk (cosmetic — the original plotted
    each member's own AUM column, dropped here in favor of pnl_R)."""
    return pd.DataFrame({"Date": portfolio_df["Date"],
                         "AUM": np.cumprod(
                             1 + portfolio_df[f"pnl_R_{name}"].values * risk)})


def _plot_correlation(corr_df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(1.6 * len(corr_df) + 2,
                                    1.6 * len(corr_df) + 2))
    im = ax.imshow(corr_df.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_df)))
    ax.set_yticks(range(len(corr_df)))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr_df.index, fontsize=8)
    for i in range(len(corr_df)):
        for j in range(len(corr_df)):
            ax.text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center",
                    va="center", fontsize=8,
                    color="white" if abs(corr_df.values[i, j]) > 0.5 else "black")
    ax.set_title("Pairwise return correlation", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = out_dir / "correlation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _avg_correlation(corr_df: pd.DataFrame) -> float:
    """Mean of the strict upper-triangle (the distinct pairwise correlations)."""
    n = len(corr_df)
    vals = [corr_df.values[i, j] for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals)) if vals else 1.0


def _metrics(members: list[dict], names: list[str], combined: dict, util: dict,
             corr_df: pd.DataFrame, risk: float, aum_0: float,
             n_days: int) -> dict:
    m = {"n_strategies": len(names), "n_days": int(n_days),
         "risk": float(risk), "aum_0": float(aum_0),
         "portfolio_sharpe": combined["sharpe"],
         "portfolio_cagr": combined["cagr"],
         "portfolio_max_drawdown": combined["max_drawdown"],
         "portfolio_total_return": combined["total_return"],
         "portfolio_final_aum": combined["final_aum"],
         "avg_utilization_all_days": util["avg_utilization_all_days"],
         "avg_utilization_trade_days": util["avg_utilization_trade_days"],
         "max_utilization": util["max_utilization"],
         "pct_days_idle": util["pct_days_idle"],
         "pct_days_overlap": util["pct_days_overlap"],
         "avg_correlation": _avg_correlation(corr_df)}
    for name in names:
        s = slug(name)
        ps = util["per_strategy"][name]
        m[f"{s}_avg_margin"] = ps["avg_margin"]
        m[f"{s}_max_margin"] = ps["max_margin"]
        m[f"{s}_trade_day_pct"] = ps["trade_day_pct"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            m[f"corr_{slug(a)}__{slug(b)}"] = float(
                corr_df.loc[a, b])
    for member in members:
        s = slug(member["name"])
        m[f"member_{s}_spec_hash"] = member["spec_hash"]
        m[f"member_{s}_data_hash"] = member["data_hash"]
    return m


def _write_artifacts(portfolio_df, corr_df, members, names, risk, out_dir,
                     label) -> list[dict]:
    results_csv = out_dir / "results.csv"
    portfolio_df[["Date", "AUM", "pnl_R", "daily_utilization"]].to_csv(
        results_csv, index=False)
    corr_csv = out_dir / "correlation.csv"
    corr_df.to_csv(corr_csv)
    members_csv = out_dir / "members.csv"
    with members_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "spec_hash", "data_hash", "is_source",
                         "oos_source"])
        for mm in members:
            writer.writerow([mm["name"], mm["spec_hash"], mm["data_hash"],
                             mm["is_csv"], mm["oos_csv"]])
    equity = _plot_equity(portfolio_df, names, risk, out_dir, label)
    corr_png = _plot_correlation(corr_df, out_dir)
    return [{"type": "csv", "uri": results_csv.as_posix(),
             "label": "portfolio daily results"},
            {"type": "plot", "uri": Path(equity).as_posix(),
             "label": "portfolio + member equity"},
            {"type": "plot", "uri": Path(corr_png).as_posix(),
             "label": "correlation heatmap"},
            {"type": "table", "uri": corr_csv.as_posix(),
             "label": "correlation matrix"},
            {"type": "table", "uri": members_csv.as_posix(),
             "label": "portfolio members + provenance"}]


def build(members: list[dict], results_root: Path | str, timestamp: str,
          risk: float, aum_0: float, daily_loss_limits=()) -> dict:
    """Assemble a portfolio RunResult (run_result.v1, inline). members is an
    ordered list of {name, spec_hash, data_hash, is_csv, oos_csv}."""
    started_at = now_iso()
    names = [m["name"] for m in members]
    series = {m["name"]: load_member_series(m["is_csv"], m["oos_csv"])
              for m in members}
    portfolio_df = align_and_combine(series, risk, aum_0)
    corr_df = correlation_matrix(portfolio_df, names)
    combined = combined_metrics(portfolio_df, risk)
    util = utilization_metrics(portfolio_df, names)

    label = portfolio_label(names)
    out_dir = Path(results_root) / label / "portfolio" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = _write_artifacts(portfolio_df, corr_df, members, names, risk,
                                 out_dir, label)
    daily_loss = funded_daily_loss_check(portfolio_df, risk, daily_loss_limits)
    artifacts.append(_funded_daily_loss_note(daily_loss, out_dir, label, risk))
    metrics = _metrics(members, names, combined, util, corr_df, risk, aum_0,
                       len(portfolio_df))
    metrics.update(funded_daily_loss_metrics(daily_loss))

    input_csvs = ([Path(m["is_csv"]) for m in members]
                  + [Path(m["oos_csv"]) for m in members])
    result = {
        "contract": "run_result.v1", "schema_version": 1,
        "capability": "portfolio", "category": "validation",
        "strategy": label, "status": "pass", "metrics": metrics,
        "verdicts": [], "artifacts": artifacts,
        "engine_sha": guards.compute_engine_hash(),
        "spec_hash": portfolio_spec_hash([m["spec_hash"] for m in members]),
        "data_hash": guards.data_hash(input_csvs, results_root),
        "timestamps": {"started_at": started_at, "finished_at": now_iso()},
    }
    result_path = out_dir / "result.json"
    result["artifacts"].append({"type": "json", "uri": result_path.as_posix(),
                                "label": "RunResult"})
    result_path.write_text(json.dumps(result, indent=2) + "\n",
                           encoding="utf-8")
    return result


@register("portfolio", category="validation", stage="portfolio",
          description="Combine multiple strategies into one equal-weight book: "
                      "combined Sharpe/CAGR/MDD, capital utilization, and "
                      "pairwise correlation. Multi-strategy: call build() "
                      "directly.")
def run(ctx: Context) -> dict:
    raise ValueError(
        "portfolio is multi-strategy and cannot run through run_capability "
        "(single-strategy Context); call "
        "chiruta.analyses.portfolio.build(...) directly")
