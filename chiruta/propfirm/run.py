"""Summary statistics for one simulated cell (one plan, risk, unit, bound and cost setting).

Turns the per-path arrays returned by `sim.simulate` into pass rates, fees, payouts and expected value per attempt.
Pure: no file access."""
from __future__ import annotations

import numpy as np

from . import rules as R
from . import sim as S


def _q(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def cell_stats(plan: R.Plan, res: dict, fee_path: str, split: float | None = None,
               label: str | None = None) -> dict:
    """Summary statistics of one simulated cell under one fee path (see `rules.fee_paths`).

    split overrides the plan's profit split when given. EV per attempt = trader's share of gross payouts + refund
    - fees; ev_se is its Monte Carlo standard error. `label` (e.g. "descriptive: risk chosen on these paths") is
    passed through unchanged as the "label" key, so a reported EV can carry how it was obtained."""
    out = res["outcome"]
    n = len(out)
    passed = out == 0
    paid = res["n_payouts"] > 0
    fees, refund = R.attempt_fees(plan, fee_path, res["eval_sessions"], passed, paid)
    sp = plan.funded.split if split is None else split
    received = res["gross_paid"] * sp
    ev = received + refund - fees
    p_pass = float(passed.mean())
    fe = res["funded_end"]
    tr = max(int(res["traded_sessions"].sum()), 1)
    months = (res["eval_sessions"] + res["funded_sessions"]) / R.SESSIONS_MONTH
    pp = passed.sum()

    def given_pass(x: np.ndarray) -> float:
        return float(x[passed].mean()) if pp else float("nan")

    out = {
        "n_paths": n, "p_pass": p_pass,
        "p_fail_max_loss": float((out == 1).mean()), "p_fail_daily_loss": float((out == 2).mean()),
        "p_still_running": float((out == 3).mean()), "p_expired": float((out == 4).mean()),
        "pass_sessions_median": _q(res["eval_sessions"][passed], 50), "pass_sessions_p90": _q(res["eval_sessions"][passed], 90),
        "purchases_per_pass": (1.0 / p_pass) if p_pass > 0 else float("inf"),
        "fees_per_attempt": float(fees.mean()), "refund_per_attempt": float(refund.mean()),
        "cost_per_funded_account": float(fees.mean() / p_pass) if p_pass > 0 else float("inf"),
        "p_payout_given_pass": given_pass(paid.astype(float)),
        "payouts_n_given_pass": given_pass(res["n_payouts"].astype(float)),
        "received_given_pass": given_pass(received),
        "p_lost_given_pass": given_pass((fe == 2).astype(float)),
        "p_completed_given_pass": given_pass((fe == 3).astype(float)),
        "p_survived_given_pass": given_pass((fe == 1).astype(float)),
        "p_censored_given_pass": given_pass((fe == 4).astype(float)),
        "first_payout_sessions_median": _q(res["first_payout_session"][paid], 50),
        "ev_per_attempt": float(ev.mean()), "ev_se": float(ev.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "ev_per_fee_dollar": float(ev.mean() / fees.mean()),
        "ev_per_month": float(ev.mean() / months.mean()),
        "eval_sessions_mean": float(res["eval_sessions"].mean()), "funded_sessions_mean": float(res["funded_sessions"].mean()),
        "share_zero_size": float(res["zero_size"].sum() / tr), "share_cap_bound": float(res["cap_bound"].sum() / tr),
        "share_lev_bound": float(res["lev_bound"].sum() / tr), "share_dll_hit": float(res["dll_hits"].sum() / tr),
        "max_payouts_seen": int(res["n_payouts"].max()) if n else 0,
    }
    if label is not None:
        out["label"] = label
    return out


def outcome_codes_ok(res: dict) -> bool:
    """Every path ends in exactly one evaluation outcome; funded fields are empty unless passed."""
    p = res["outcome"] == 0
    return bool(np.isin(res["outcome"], np.arange(len(S.OUTCOMES))).all()
                and (res["funded_end"][~p] == 0).all() and (res["n_payouts"][~p] == 0).all()
                and (res["funded_end"][p] > 0).all())
