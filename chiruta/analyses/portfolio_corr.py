"""portfolio_corr capability: correlation-aware weights for a book of
strategies via EQUAL RISK CONTRIBUTION (ERC) -- REPORTED ONLY, applied by
nothing.

Maillard, S., Roncalli, T. and Teiletche, J. (2010), "The Properties of
Equally Weighted Risk Contribution Portfolios", The Journal of Portfolio
Management, 36(4), pp. 60-70 (DOI 10.3905/jpm.2010.36.4.060) define the
equal risk contribution portfolio: the weights at which every asset
contributes the SAME share of total portfolio variance,
w_i * (Sigma w)_i == (w' Sigma w) / N for every i, where Sigma is the
assets' return covariance matrix. It sits between minimum-variance (which
can concentrate weight in one low-vol, possibly thin, asset) and equal
weight (which ignores risk and correlation entirely).

WHAT THIS CAPABILITY DOES THAT `chiruta/analyses/portfolio.py` DOES NOT.
`portfolio.py` combines strategies with a FIXED equal-weight allocation
(1/N of the book, applied to a single shared account -- its own docstring:
"ALLOCATION = EQUAL WEIGHT ... No capital split, no rebalancing") and reports
that combined book's own Sharpe/CAGR/MDD/correlation. It answers "how does
this book, combined equally, actually perform". `portfolio_corr.py` asks a
DIFFERENT question -- "if this book's weights instead equalised each
member's contribution to total risk, what would those weights be" -- and
answers it with NUMBERS ONLY: it never combines a book, never produces an
equity curve, never touches `portfolio.py`'s output (byte-identical,
untouched), and NOTHING consumes the weights it reports. `portfolio.py`
allocates; `portfolio_corr.py` REPORTS what a different allocation rule
would say, for a human to read.

THIS IS A RISK-BUDGETING HEURISTIC, NOT AN OPTIMAL OR RETURN-MAXIMISING
ALLOCATION. ERC uses only the covariance matrix -- it has no notion of
expected return, Sharpe, or edge, and does not claim to maximise anything.
A high-Sharpe, high-volatility member gets exactly the same (lower) weight
a zero-Sharpe member of the same volatility would get. Do not read a large
ERC weight as "this strategy is better"; it says only "this strategy's
returns are quieter and less entangled with the rest of the book, by the
covariance estimate below".

ESTIMATED COVARIANCES ARE NOISY, ESPECIALLY FROM A SHORT OVERLAP. Sigma is
a SAMPLE covariance computed over `common_sample` -- the N-way intersection
of every member's own combined IS+OOS trading days (the overlap/sample-
length question `chiruta/analyses/book_corr.py` already handles for its
pairwise correlations; this module reuses that INNER-JOIN reasoning rather than
`portfolio.py`'s 0-filled union, generalised from pairs to the whole book,
because a union would silently hide a thin overlap behind a full-length n
-- exactly the case this capability must be able to name). The number of
rows in that intersection is served ALONGSIDE the weights
(`portfolio_corr_n_overlap_days`) every time: a covariance estimated from a
handful of overlapping days is a materially weaker claim than one from
years of shared history, and a reader must see which one they are looking
at.

WEIGHTS ARE REPORTED; NOTHING APPLIES THEM. `build()` never sizes a
position, never gates a strategy, and is never called by anything that
does. `verdicts` is always `[]` -- there is no pre-registered "good ERC
weight" threshold, and a risk-budgeting heuristic
is not a pass/fail check in any case. The metrics payload additionally
carries `portfolio_corr_weights_applied: false` as an explicit, machine-
readable statement of that fact, not only prose.

THE SOLVER IS NATIVE. No optimisation library is imported. `erc_weights`
runs cyclical coordinate descent on the convex form of the problem (no
closed form exists in general): ERC weights minimise
`0.5 * w' Sigma w - (1/N) * sum_i ln(w_i)` over `w > 0`, and holding the
other coordinates fixed leaves a quadratic in `w_i` with a single positive
root, which each sweep solves directly. Weights are normalised to sum to 1
afterwards (the risk-contribution condition is scale-invariant, so this
does not move the fixed point). A multiplicative `sqrt(target / rc_i)`
rescale would be simpler, but it cannot take a step when any current risk
contribution is non-positive and therefore refuses positive-definite
matrices with negative off-diagonals -- see `erc_weights`' own docstring
for the case that exposes it. This is
verified below to converge to the closed-form two-asset answer AND to
satisfy the defining equal-risk-contribution condition directly on
arbitrary covariance matrices (`tests/analyses/test_portfolio_corr.py`).
Convergence is declared when the largest relative deviation of any risk
contribution from its equal target falls below `ERC_TOL`; `erc_weights`
returns whether that happened and how many sweeps it took, and the RunResult
metrics carry both (`portfolio_corr_converged`, `portfolio_corr_iterations`)
-- an unconverged result is still returned (never silently dropped) with
`converged=False` naming that plainly.

STRUCTURAL NOTE, THE SAME ONE `portfolio.py` AND `book_corr.py` GIVE FOR
THEMSELVES: this is a MULTI-strategy capability and does not fit the
single-strategy Context/run_capability shape. `run(ctx)` is registered (so
`portfolio_corr` is discoverable and counted like every other capability)
and refuses with guidance toward `build()`.

NO CLI WIRING, AS FOR `book_corr.py`. `build()` is the complete public
interface, fully tested on its own, callable from a notebook, a script, or
a future CLI command.

DECLINES ON TWO NAMED CONDITIONS. Fewer than 2 members: risk CONTRIBUTION
is meaningless for a single asset (it trivially receives 100% of the risk).
Fewer than 2 overlapping days across the WHOLE book: a covariance needs at
least 2 joint observations to be defined at all. Both are `status=
"declined"` with a `decline` object naming what was missing -- neither is a
verdict.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine import guards

from . import Context, register
from ._conditions import now_iso
from .portfolio import load_member_series, slug

#: Convergence tolerance: the largest relative deviation of any asset's risk
#: contribution from its equal target (w' Sigma w) / N, below which
#: erc_weights declares convergence.
ERC_TOL = 1e-10
ERC_MAX_ITER = 1000


def common_sample(series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The N-way generalisation of `book_corr.pair_correlation`'s own inner
    join: the single set of days EVERY member's combined IS+OOS series
    actually covers, each member's `pnl_R` renamed to its own name.

    A covariance matrix needs ONE joint sample, not book_corr's pairwise-
    varying window -- every entry must be estimated over the same days, or
    the resulting matrix is not a covariance of anything that actually
    co-occurred. Returns columns `Date` + one per member name.
    """
    names = list(series)
    merged = series[names[0]][["Date", "pnl_R"]].rename(
        columns={"pnl_R": names[0]})
    for name in names[1:]:
        merged = merged.merge(
            series[name][["Date", "pnl_R"]].rename(columns={"pnl_R": name}),
            on="Date", how="inner")
    return merged.sort_values("Date").reset_index(drop=True)


def covariance_matrix(sample: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Sample covariance (pandas default ddof=1) of `names`' columns in
    `sample` (a `common_sample` output or shaped like it)."""
    return sample[names].cov()


def erc_weights(cov: np.ndarray, tol: float = ERC_TOL,
               max_iter: int = ERC_MAX_ITER) -> tuple[np.ndarray, bool, int]:
    """Solve for the equal-risk-contribution weights of covariance matrix
    `cov` (N x N, symmetric, positive semi-definite -- any sample
    covariance qualifies by construction).

    Native cyclical coordinate descent on the convex form of the problem.
    Long-only ERC weights are the minimiser of

        f(w) = 0.5 * w' cov w  -  (1/N) * sum_i ln(w_i),      w > 0

    (normalised afterwards; the risk-contribution condition is
    scale-invariant, so normalising does not move the fixed point). Setting
    df/dw_i = 0 with the other coordinates held fixed gives a quadratic in
    w_i with exactly one positive root:

        sigma_ii * w_i^2 + c_i * w_i - 1/N = 0,
        c_i = sum_{j != i} sigma_ij * w_j
        =>  w_i = (-c_i + sqrt(c_i^2 + 4*sigma_ii/N)) / (2*sigma_ii)

    Because the root is taken with a PLUS sign and `sigma_ii > 0`, every
    coordinate stays strictly positive whatever sign `c_i` has — which is
    the whole point below.

    WHY NOT THE MULTIPLICATIVE SWEEP. A scheme that rescales `w_i` by
    `sqrt(target / rc_i)` has to refuse whenever any current risk
    contribution is non-positive, and would call that case "a
    degenerate/indefinite matrix". It is not: a
    POSITIVE-DEFINITE covariance with a negative off-diagonal makes some
    intermediate `rc_i` negative at the equal-weight START while still
    having a perfectly good long-only ERC solution. On `[[1, -1.5], [-1.5, 4]]`
    (eigenvalues 0.379 and 4.621) such a sweep returns the untouched
    equal-weight `[0.5, 0.5]` with contributions `[-0.125, 0.625]` after ONE
    iteration, which `build()` would then publish under the ERC weight
    fields with `status="pass"`. Its true ERC solution is `[2/3, 1/3]`,
    contributing `1/9` each. A negative intermediate risk contribution is a
    fact about the starting point, not about the matrix.

    Returns `(weights, converged, n_iterations)`. `converged` is True iff
    the largest relative deviation of any rc_i from the equal target fell
    below `tol`. A matrix with a non-positive diagonal entry has no such
    solution and returns `converged=False` without iterating — that one IS
    degenerate: a zero-variance asset has no risk to equalise.
    """
    n = cov.shape[0]
    diag = np.diag(cov).astype(float)
    if np.any(diag <= 0):
        return np.full(n, 1.0 / n), False, 0
    w = np.full(n, 1.0 / n)
    # CHECK THE STARTING ITERATE BEFORE MUTATING IT.
    # Equal weights can already satisfy equal risk contribution -- a
    # positive-definite covariance close to a singular boundary makes this
    # common, not rare: [[1,-0.999],[-0.999,1]] has [0.5,0.5] exactly equal
    # already. Going straight into the first coordinate sweep would move
    # [0.5,0.5] to approximately [0.49999532,0.50000468] and never converge
    # back to the exact answer within max_iter sweeps.
    converged, _rc = _erc_converged(w, cov, tol)
    if converged:
        return w, True, 0
    for it in range(1, max_iter + 1):
        for i in range(n):
            c_i = float(cov[i] @ w) - float(cov[i, i]) * w[i]
            s_i = float(cov[i, i])
            w[i] = (-c_i + np.sqrt(c_i * c_i + 4.0 * s_i / n)) / (2.0 * s_i)
        norm = w / w.sum()
        port_var = float(norm @ cov @ norm)
        if port_var <= 0:
            return norm, False, it
        converged, _rc = _erc_converged(norm, cov, tol)
        if converged:
            return norm, True, it
    return w / w.sum(), False, max_iter


def _erc_converged(w: np.ndarray, cov: np.ndarray,
                   tol: float) -> tuple[bool, np.ndarray | None]:
    """Whether normalized weights `w` already satisfy equal risk
    contribution, and the risk-contribution vector if the portfolio
    variance is positive (None otherwise -- a zero-variance iterate has no
    ratio to test against `tol`).

    ONE PRODUCER for the convergence test, called
    both on the untouched starting iterate and after every sweep, so the
    two checks cannot silently diverge into two different definitions of
    "converged".
    """
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        return False, None
    rc = w * (cov @ w)
    target = port_var / len(w)
    return float(np.max(np.abs(rc - target))) / target < tol, rc


def _decline(reason: str) -> dict:
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "portfolio_corr",
        "reason": reason,
    }


def _too_few_members_decline(n_members: int) -> dict:
    return _decline(
        f"portfolio_corr was given {n_members} member(s); equal risk "
        "contribution needs at least 2 strategies to speak of one asset's "
        "contribution relative to another's. Run portfolio_corr again with "
        "at least two members.")


def _no_overlap_decline(n_overlap: int) -> dict:
    return _decline(
        f"the {n_overlap} day(s) common to every member's combined IS+OOS "
        "series is not enough to estimate a covariance -- at least 2 joint "
        "observations are required. Run portfolio_corr again with members "
        "whose trading windows overlap.")


def _note(out_dir: Path, names: list[str], sample_n: int, cov_df: pd.DataFrame,
         corr_df: pd.DataFrame, weights: dict, rc_pct: dict, port_vol: float,
         converged: bool, n_iter: int) -> dict:
    path = Path(out_dir) / "portfolio_corr.md"
    rows = "\n".join(
        f"| `{name}` | {weights[name]:.4f} | {rc_pct[name]:.2f}% | "
        f"{cov_df.loc[name, name] ** 0.5:.6f} |"
        for name in names)
    path.write_text(
        "# Equal risk contribution (ERC) weights\n\n"
        "**Reported only. Nothing in this codebase applies these weights "
        "to size a position, rebalance a book, or gate a strategy.** They "
        "are a risk-budgeting heuristic (Maillard, Roncalli & Teiletche "
        "2010) computed from an ESTIMATED covariance matrix, not an "
        "optimal or return-maximising allocation -- ERC has no notion of "
        "expected return or Sharpe, only of how much of the book's total "
        "variance each member currently accounts for.\n\n"
        f"Sample: {sample_n} day(s) common to every member's combined "
        "IS+OOS series (the N-way overlap, not `portfolio.py`'s 0-filled "
        "union -- see the module docstring). A covariance estimated from a "
        "short overlap is a materially different, noisier claim than one "
        "from a long one; this sample length is the whole basis for every "
        "number below.\n\n"
        f"Solver: native cyclical coordinate descent, "
        f"{'CONVERGED' if converged else 'DID NOT CONVERGE'} after "
        f"{n_iter} sweep(s) (tolerance {ERC_TOL:g}).\n\n"
        f"Portfolio volatility at these weights (same covariance, same "
        f"sample): {port_vol:.6f}.\n\n"
        "| member | ERC weight | risk contribution | volatility |\n"
        "|---|---|---|---|\n" + rows + "\n\n"
        "## Correlation matrix (same sample as the covariance)\n\n"
        f"{corr_df.round(4).to_markdown()}\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
           "label": "portfolio_corr note"}


def build(members: list[dict], results_root: Path | str,
         timestamp: str) -> dict:
    """Assemble a portfolio_corr RunResult (run_result.v1, inline -- the
    same pattern `analyses.portfolio.build` and `analyses.book_corr.build`
    use). `members` entries: `{name, spec_hash, data_hash, is_csv,
    oos_csv}`, the identical shape those two capabilities already use.
    """
    started_at = now_iso()
    names = [m["name"] for m in members]
    label = "PORTFOLIO_CORR_" + "_".join(names) if names else "PORTFOLIO_CORR"
    out_dir = Path(results_root) / label / "portfolio_corr" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    input_csvs = ([Path(m["is_csv"]) for m in members]
                  + [Path(m["oos_csv"]) for m in members])
    spec_hash = _joint_spec_hash(members)

    if len(members) < 2:
        result = {
            "contract": "run_result.v1", "schema_version": 1,
            "capability": "portfolio_corr", "category": "validation",
            "strategy": label, "status": "declined", "metrics": {},
            "verdicts": [], "artifacts": [],
            "engine_sha": guards.compute_engine_hash(),
            "spec_hash": spec_hash,
            "data_hash": guards.data_hash(input_csvs, results_root),
            "timestamps": {"started_at": started_at, "finished_at": now_iso()},
            "decline": _too_few_members_decline(len(members)),
        }
        return _finish(result, out_dir)

    series = {m["name"]: load_member_series(m["is_csv"], m["oos_csv"])
              for m in members}
    sample = common_sample(series)

    if len(sample) < 2:
        result = {
            "contract": "run_result.v1", "schema_version": 1,
            "capability": "portfolio_corr", "category": "validation",
            "strategy": label, "status": "declined", "metrics": {},
            "verdicts": [], "artifacts": [],
            "engine_sha": guards.compute_engine_hash(),
            "spec_hash": spec_hash,
            "data_hash": guards.data_hash(input_csvs, results_root),
            "timestamps": {"started_at": started_at, "finished_at": now_iso()},
            "decline": _no_overlap_decline(len(sample)),
        }
        return _finish(result, out_dir)

    cov_df = covariance_matrix(sample, names)
    corr_df = sample[names].corr()
    cov = cov_df.values
    w, converged, n_iter = erc_weights(cov)
    port_var = float(w @ cov @ w)
    rc = w * (cov @ w)
    rc_pct = rc / port_var * 100 if port_var > 0 else np.zeros_like(rc)

    weights = {name: float(w[i]) for i, name in enumerate(names)}
    rc_pct_map = {name: float(rc_pct[i]) for i, name in enumerate(names)}

    metrics = {
        "portfolio_corr_n_members": len(members),
        "portfolio_corr_n_overlap_days": len(sample),
        "portfolio_corr_converged": bool(converged),
        "portfolio_corr_iterations": int(n_iter),
        "portfolio_corr_portfolio_vol": float(port_var ** 0.5),
        "portfolio_corr_weights_applied": False,
    }
    for name in names:
        s = slug(name)
        metrics[f"portfolio_corr_weight_{s}"] = weights[name]
        metrics[f"portfolio_corr_risk_contribution_pct_{s}"] = rc_pct_map[name]
        metrics[f"portfolio_corr_vol_{s}"] = float(cov_df.loc[name, name] ** 0.5)

    cov_csv = out_dir / "covariance.csv"
    cov_df.to_csv(cov_csv)
    corr_csv = out_dir / "correlation.csv"
    corr_df.to_csv(corr_csv)
    weights_csv = out_dir / "weights.csv"
    pd.DataFrame({"name": names,
                 "erc_weight": [weights[n] for n in names],
                 "risk_contribution_pct": [rc_pct_map[n] for n in names],
                 "volatility": [float(cov_df.loc[n, n] ** 0.5) for n in names],
                 }).to_csv(weights_csv, index=False)

    artifacts = [
        {"type": "csv", "uri": weights_csv.as_posix(),
         "label": "ERC weights (reported only, not applied)"},
        {"type": "csv", "uri": cov_csv.as_posix(),
         "label": "return covariance matrix (N-way overlap sample)"},
        {"type": "csv", "uri": corr_csv.as_posix(),
         "label": "return correlation matrix (same sample)"},
        _note(out_dir, names, len(sample), cov_df, corr_df, weights,
             rc_pct_map, port_var ** 0.5, converged, n_iter),
    ]

    result = {
        "contract": "run_result.v1", "schema_version": 1,
        "capability": "portfolio_corr", "category": "validation",
        "strategy": label, "status": "pass", "metrics": metrics,
        "verdicts": [], "artifacts": artifacts,
        "engine_sha": guards.compute_engine_hash(),
        "spec_hash": spec_hash,
        "data_hash": guards.data_hash(input_csvs, results_root),
        "timestamps": {"started_at": started_at, "finished_at": now_iso()},
    }
    return _finish(result, out_dir)


def _joint_spec_hash(members: list[dict]) -> str:
    """Deterministic, order-independent digest over the members' own
    spec_hashes (the same construction `analyses.portfolio.portfolio_spec_hash`
    uses) -- a single 64-hex value satisfying run_result.v1's spec_hash
    pattern for a result that has more than one member's spec behind it."""
    joined = ":".join(sorted(m["spec_hash"] for m in members))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _finish(result: dict, out_dir: Path) -> dict:
    result_path = out_dir / "result.json"
    result["artifacts"].append({"type": "json", "uri": result_path.as_posix(),
                                "label": "RunResult"})
    result_path.write_text(json.dumps(result, indent=2) + "\n",
                           encoding="utf-8")
    return result


@register("portfolio_corr", category="validation", stage="portfolio",
          description="Equal risk contribution (ERC, Maillard, Roncalli & "
                      "Teiletche 2010) weights across a book of "
                      "strategies, solved natively from the members' "
                      "return covariance over their N-way overlapping "
                      "trading days. REPORTED ONLY -- a risk-budgeting "
                      "heuristic, not an optimal allocation, and nothing "
                      "applies these weights. Multi-strategy: call "
                      "analyses.portfolio_corr.build() directly. Declines "
                      "with fewer than 2 members or fewer than 2 "
                      "overlapping days. Emits no verdicts.")
def run(ctx: Context) -> dict:
    raise ValueError(
        "portfolio_corr is multi-strategy and cannot run through "
        "run_capability (single-strategy Context); call "
        "analyses.portfolio_corr.build(members, results_root, timestamp) "
        "directly")
