"""spread_proxies capability: two published OHLC bid-ask spread estimators,
Corwin & Schultz (2012) and Abdi & Ranaldo (2017), computed from session
OHLC and RECONCILED against the vendor `spread` column. Declines by name on
any source with no `spread` column.

THE VENDOR COLUMN IS PRIMARY; THESE ARE RECONCILIATION ONLY, NEVER A
SUBSTITUTE. `spread_tod` already reports the vendor column
directly. This capability answers a different question: how well do two
estimators built purely from OHLC — the only inputs available on a source
with no `spread` column at all — track the recorded `spread` column on a
source where both exist? A high correlation and a mean ratio near 1
would say the proxies are usable where the vendor column is absent; this
capability MEASURES that, it does not claim it in advance, and neither
proxy is ever written back in place of the vendor column anywhere in this
repository.

CORWIN & SCHULTZ (2012), per consecutive session PAIR (t, t+1) — this is a
per-pair statistic, not an expectation, so it is a natural per-session
series with no adaptation needed:

    beta_t  = ln(H_t/L_t)^2 + ln(H_{t+1}/L_{t+1})^2
    gamma_t = ln( max(H_t,H_{t+1}) / min(L_t,L_{t+1}) )^2
    CONST   = 3 - 2*sqrt(2)
    alpha_t = (sqrt(2*beta_t) - sqrt(beta_t)) / CONST - sqrt(gamma_t / CONST)
    S_t     = 2*(exp(alpha_t) - 1) / (1 + exp(alpha_t))

NEGATIVE S_t IS FLOORED AT ZERO AND THE FLOOR COUNT IS SERVED. This is not a hypothetical edge case: a large price jump
between two otherwise-narrow-range sessions drives the raw estimate
negative (an engineered fixture in the test suite reproduces it), matching
the well-known behaviour of this estimator around large overnight moves.
The formula above was verified for transcription accuracy against a
third-party Python reference implementation (read only, not copied — no
external code enters this repository):
https://raw.githubusercontent.com/ioannisrpt/Corwin_Schultz_2012/master/corwin_schultz_2012_estimator.py
(fetched 2026-09-01). The formula itself, and its citation, is
Corwin, S.A. & Schultz, P. (2012), "A Simple Way to Estimate Bid-Ask
Spreads from Daily High and Low Prices", Journal of Finance 67(2), 719-760,
DOI 10.1111/j.1540-6261.2012.01729.x, fetched 2026-09-01 via
https://ideas.repec.org/a/bla/jfinan/v67y2012i2p719-760.html (title,
authors, journal, volume, issue, pages, year confirmed).

ABDI & RANALDO (2017):

    eta_t = (ln H_t + ln L_t) / 2                    [log midrange]
    c_t   = ln Close_t
    S^2   = 4 * E[ (c_t - eta_t) * (c_t - eta_{t+1}) ]

ADAPTATION, STATED. The paper's own estimator is a single expectation over
a window (they use one-month windows on daily stock data); it is not
naturally a per-session series. To reconcile it against the vendor spread
session by session, this module reports a `AR_ROLLING_WINDOW`-session
ROLLING mean of the per-pair product before the final sqrt — the same
rolling-window idiom `chiruta/analyses/volume.py`'s `rvol` uses (a 20-session mean),
chosen for consistency with that established convention rather than derived
from the paper. This is this repository's adaptation, not the paper's own
prescription, and is stated here and in the served note rather than left
implicit. Cites Abdi, F. & Ranaldo, A. (2017), "A Simple Estimation of
Bid-Ask Spreads from Daily Close, High, and Low Prices", Review of
Financial Studies 30(12), 4437-4480, DOI 10.1093/rfs/hhx084, fetched
2026-09-01 via
https://academic.oup.com/rfs/article-lookup/doi/10.1093/rfs/hhx084 (title,
journal, volume, issue confirmed).

BID-QUOTED OHLC, TRADE-PRICE ESTIMATORS. Both Corwin-Schultz and
Abdi-Ranaldo were DESIGNED to infer a bid-ask spread from TRADE-price
ranges (their source data -- CRSP daily high/low/close -- is trade-quoted).
This capability only runs on a source with a `spread` column to reconcile
against, and on a bid-quoted source (a CSV loaded with --bid-quoted) OHLC
are themselves BID prices, not trade prices. There
the reconciliation reported here is between a BID-SIDE range estimate and
the recorded per-bar spread, not a trade-price estimator measured
against ground truth -- a mechanism-relevant limitation, not just a
data-provenance footnote. See `chiruta.analyses._volume_caveats.OHLC_BID_CAVEAT`.
THE CLAIM IS NARROWED BY THIS, NOT THE COMPUTATION: nothing above changes
either formula.

THE COMPARISON UNIT. Both proxies are PROPORTIONAL (log-price) spreads.
The `spread` column is in units of SPREAD_POINT price points (0.1 by
default; `chiruta.engine.execution.SPREAD_POINT`), not proportional to
price. Before any correlation or ratio is computed, the vendor's per-session
mean spread is converted to the SAME proportional unit:
`vendor_frac_t = (session_mean_spread_t * POINT) / close_t`. Reported:
the Pearson correlation and the mean ratio (proxy / vendor_frac) for each
estimator, over sessions where both are defined.

CAVEATS. See `chiruta.analyses._volume_caveats.SPREAD_CAVEAT` and `SESSION_CAVEAT`.

IS-only (`stage="conditions"`). NO VERDICT: this is a measurement, not a
pre-registered threshold.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import build_condition_result, condition_out_dir, now_iso  # noqa: E402
from chiruta.engine.execution import SPREAD_POINT as POINT  # noqa: E402
from ._realized import session_ohlc  # noqa: E402
from ._volume_caveats import (SESSION_CAVEAT, SPREAD_CAVEAT,  # noqa: E402
                              has_spread_column)
from .realized_vol import in_sample_frame  # noqa: E402
from .spread_tod import session_mean_spread  # noqa: E402

#: 3 - 2*sqrt(2), the Corwin-Schultz normalising constant.
CS_CONST = 3.0 - 2.0 * math.sqrt(2.0)
#: Sessions the Abdi-Ranaldo rolling adaptation averages over (this
#: repository's convention, not the paper's own window — see module
#: docstring). Matches chiruta/analyses/volume.py's rvol window.
AR_ROLLING_WINDOW = 20


def corwin_schultz(ohlc: pd.DataFrame) -> pd.Series:
    """Per-consecutive-session-pair Corwin & Schultz (2012) spread, indexed
    by the PAIR'S FIRST session. Negative raw estimates are floored at 0
    (see module docstring). The last session has no successor to pair with
    and is NaN, not zero -- a pair that cannot be formed is not a spread of
    zero.
    """
    h, l = ohlc["high"].astype(float), ohlc["low"].astype(float)
    h2, l2 = h.shift(-1), l.shift(-1)
    beta = np.log(h / l) ** 2 + np.log(h2 / l2) ** 2
    gamma = np.log(np.maximum(h, h2) / np.minimum(l, l2)) ** 2
    alpha = ((np.sqrt(2.0 * beta) - np.sqrt(beta)) / CS_CONST
            - np.sqrt(gamma / CS_CONST))
    raw = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return raw.clip(lower=0.0).rename("cs_spread")


def abdi_ranaldo(ohlc: pd.DataFrame,
                 window: int = AR_ROLLING_WINDOW) -> pd.Series:
    """`window`-session ROLLING Abdi & Ranaldo (2017) spread — an
    ADAPTATION to a per-session series, stated in the module docstring, not
    the paper's own single-window scalar. Floored at 0 before the sqrt (a
    negative mean product has no square root)."""
    close = ohlc["close"].astype(float)
    eta = (np.log(ohlc["high"].astype(float))
          + np.log(ohlc["low"].astype(float))) / 2.0
    c = np.log(close)
    product = (c - eta) * (c - eta.shift(-1))
    s2 = 4.0 * product.rolling(window, min_periods=window).mean()
    return np.sqrt(s2.clip(lower=0.0)).rename("ar_spread")


def _corr_and_ratio_from(pair: pd.DataFrame, col: str) -> tuple[float, float]:
    """`(Pearson correlation, mean proxy/vendor ratio)` over the rows where
    both are defined and the vendor fraction is positive.

    THE TWO HAVE DIFFERENT MINIMUM SAMPLE SIZES, and requiring the larger one
    for both would discard a defined answer. A Pearson correlation needs at
    least two points; a MEAN needs one. A 21-session sample can produce
    exactly one defined 20-session Abdi-Ranaldo estimate, and the ratio
    should not be thrown away as NaN alongside the correlation that
    genuinely has nothing to report.
    """
    sub = pair.dropna()
    sub = sub[sub["vendor_frac"] > 0]
    if sub.empty:
        return float("nan"), float("nan")
    ratio = float((sub[col] / sub["vendor_frac"]).mean())
    corr = (float(sub[col].corr(sub["vendor_frac"])) if len(sub) >= 2
            else float("nan"))
    return corr, ratio


def _decline(ctx: Context, out_dir: Path, started_at: str) -> dict:
    source = ctx.data_coverage.get("data_source", "<unknown>")
    reason = (
        f"no `spread` column on this run's source (data_source={source!r}); "
        "the reconciliation target -- the spread column -- is "
        "served ONLY by a CSV source that carries one (see "
        "chiruta/data/csv_source.py) -- declining rather than "
        "reconciling against nothing")
    return build_condition_result(
        ctx, "spread_proxies", out_dir, metrics={}, artifacts=[],
        started_at=started_at, status="declined",
        decline={"reason": reason, "requested_capability": "spread_proxies"})


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "spread_proxies.md"
    path.write_text(
        f"# {ctx.strategy} — spread proxies reconciled against the vendor "
        "column (in-sample)\n\n"
        "**The vendor `spread` column is PRIMARY. These proxies are "
        "RECONCILIATION ONLY, never a substitute.**\n\n"
        f"Corwin-Schultz: {m['spread_proxies_cs_n_pairs']:,} pairs, "
        f"{m['spread_proxies_cs_n_floored']:,} "
        f"({m['spread_proxies_cs_floored_pct']:.2f}%) floored from a "
        "negative raw estimate to zero. Correlation with the vendor "
        f"(proportional) spread: {m['spread_proxies_cs_corr_vendor']:.4f}. "
        f"Mean ratio (CS / vendor): {m['spread_proxies_cs_mean_ratio_vendor']:.4f}.\n\n"
        f"Abdi-Ranaldo ({AR_ROLLING_WINDOW}-session rolling adaptation — see "
        "the module docstring): correlation with the vendor spread "
        f"{m['spread_proxies_ar_corr_vendor']:.4f}, mean ratio "
        f"{m['spread_proxies_ar_mean_ratio_vendor']:.4f}.\n\n"
        "## Bid-quoted OHLC, trade-price estimators\n\n"
        "Corwin-Schultz and Abdi-Ranaldo were designed to infer a bid-ask "
        "spread from TRADE-price ranges. On a bid-quoted source, OHLC are "
        "themselves BID prices, not trade prices -- so there this reconciliation "
        "is between a BID-SIDE range estimate and the recorded per-bar "
        "spread, not a trade-price estimator measured against "
        "ground truth.\n\n"
        f"## Caveats\n\n- {SPREAD_CAVEAT}.\n- {SESSION_CAVEAT}.\n\n"
        "## Method sources\n\nCorwin, S.A. & Schultz, P. (2012), \"A Simple "
        "Way to Estimate Bid-Ask Spreads from Daily High and Low Prices\", "
        "*Journal of Finance* 67(2), 719-760.\n\nAbdi, F. & Ranaldo, A. "
        "(2017), \"A Simple Estimation of Bid-Ask Spreads from Daily Close, "
        "High, and Low Prices\", *Review of Financial Studies* 30(12), "
        "4437-4480.\n\n## No verdict\n\n`verdicts` is `[]`. This is a "
        "measurement, not a pre-registered threshold.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "spread_proxies note"}


def _reconciliation_chart(table: pd.DataFrame, path: Path,
                          strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(table.index, table["vendor_frac"], color="#000000",
           linewidth=0.8, label="vendor (proportional)")
    ax.plot(table.index, table["cs_spread"], color="#c0392b", linewidth=0.7,
           alpha=0.8, label="Corwin-Schultz")
    ax.plot(table.index, table["ar_spread"], color="#2471a3", linewidth=0.7,
           alpha=0.8, label=f"Abdi-Ranaldo ({AR_ROLLING_WINDOW}-session)")
    ax.set_title(f"Spread proxies vs the vendor column — {strategy} (IS)")
    ax.set_ylabel("proportional spread")
    ax.set_xlabel("session")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


@register("spread_proxies", category="condition", stage="conditions",
          description="two published OHLC bid-ask spread estimators -- "
                      "Corwin & Schultz 2012 (Journal of Finance 67(2), "
                      "719-760) and Abdi & Ranaldo 2017 (Review of "
                      "Financial Studies 30(12), 4437-4480) -- computed "
                      "from session OHLC and RECONCILED against the "
                      "vendor spread column: the vendor column is PRIMARY, "
                      "these proxies are RECONCILIATION ONLY and are never "
                      "a substitute. Serves the Pearson correlation and "
                      "the mean ratio of each proxy against the vendor's "
                      "(proportional) spread. Negative Corwin-Schultz "
                      "estimates are FLOORED AT ZERO and the floor count "
                      "is served. Abdi-Ranaldo is reported as a 20-session "
                      "ROLLING adaptation (this repository's convention, "
                      "not the paper's own single-window estimate). Both "
                      "estimators were designed to infer a spread from "
                      "TRADE-price ranges; on a bid-quoted source OHLC are "
                      "themselves BID prices, not trade prices, so there the "
                      "reconciliation is between a bid-side range estimate "
                      "and the recorded per-bar spread. Session "
                      "boundaries are chiruta/engine/data.py "
                      "(09:30-15:59 ET), applied to 1Min bars only; CFD "
                      "quoting is near-24h. The spread column "
                      "exists ONLY on a CSV source that carries one -- a run on "
                      "any other source DECLINES by name (status=declined) "
                      "rather than reconciling against nothing. Emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    out_dir = condition_out_dir(ctx, "spread_proxies")
    frame = in_sample_frame(ctx)

    if not has_spread_column(frame):
        return _decline(ctx, out_dir, started_at)

    ohlc = session_ohlc(frame)
    cs = corwin_schultz(ohlc)
    ar = abdi_ranaldo(ohlc, AR_ROLLING_WINDOW)
    vendor_spread = session_mean_spread(frame)
    vendor_frac = ((vendor_spread * POINT) / ohlc["close"]).rename("vendor_frac")

    table = pd.concat([ohlc[["high", "low", "close"]], cs, ar, vendor_frac,
                       vendor_spread], axis=1)

    def _corr_and_ratio(col: str) -> tuple[float, float]:
        return _corr_and_ratio_from(table[[col, "vendor_frac"]], col)

    cs_corr, cs_ratio = _corr_and_ratio("cs_spread")
    ar_corr, ar_ratio = _corr_and_ratio("ar_spread")

    n_pairs = int(cs.notna().sum())
    # A floor bites where the raw (pre-clip) value would have been
    # negative -- recomputed from the same alpha algebra rather than
    # re-deriving from `cs` (which is already clipped) so this count is not
    # a description of the function it is checking.
    h, l = ohlc["high"].astype(float), ohlc["low"].astype(float)
    h2, l2 = h.shift(-1), l.shift(-1)
    beta = np.log(h / l) ** 2 + np.log(h2 / l2) ** 2
    gamma = np.log(np.maximum(h, h2) / np.minimum(l, l2)) ** 2
    alpha = ((np.sqrt(2.0 * beta) - np.sqrt(beta)) / CS_CONST
            - np.sqrt(gamma / CS_CONST))
    raw = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    n_floored = int((raw.dropna() < 0.0).sum())

    metrics = {
        "spread_proxies_cs_n_pairs": n_pairs,
        "spread_proxies_cs_n_floored": n_floored,
        "spread_proxies_cs_floored_pct": round(
            100.0 * n_floored / n_pairs, 4) if n_pairs else 0.0,
        "spread_proxies_ar_n": int(ar.notna().sum()),
        "spread_proxies_ar_window": AR_ROLLING_WINDOW,
        "spread_proxies_cs_corr_vendor": cs_corr,
        "spread_proxies_ar_corr_vendor": ar_corr,
        "spread_proxies_cs_mean_ratio_vendor": cs_ratio,
        "spread_proxies_ar_mean_ratio_vendor": ar_ratio,
    }

    table_csv = out_dir / "spread_proxies.csv"
    (table.assign(day=table.index).reset_index(drop=True)
     [["day", "cs_spread", "ar_spread", "vendor_frac", "session_mean_spread"]]
     .to_csv(table_csv, index=False, float_format="%.17g"))

    artifacts = [
        {"type": "csv", "uri": table_csv.as_posix(),
         "label": "per-session proxy/vendor reconciliation table"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _reconciliation_chart(
             table, out_dir / "01_reconciliation.png", ctx.strategy),
         "label": "spread proxies vs vendor"},
    ]
    return build_condition_result(ctx, "spread_proxies", out_dir, metrics,
                                  artifacts, started_at)
