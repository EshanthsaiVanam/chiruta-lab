"""A refundable evaluation fee is returned on paths that reach a payout and kept
on the rest (no fee charged on refunded paths). Pure arithmetic on a
synthetic simulator result, so the expected EV can be written down exactly."""
import dataclasses

import numpy as np
import pytest

from chiruta.propfirm import rules as R
from chiruta.propfirm import run as PR

#: Arbitrary test values for the fields the public pages did not state.
FTMO_OVERRIDES = {"funded.dd": 10_000.0, "funded.dd_mode": R.DD_STATIC, "funded.dll": 5_000.0,
                  "funded.dll_mode": R.DLL_FAIL, "funded.period": R.SESSIONS_14D,
                  "fees.price_once": 500.0}
FEE, GROSS = 500.0, 2_000.0


def _plan(refund: bool) -> R.Plan:
    spec = next(s for s in R.plan_specs() if s["name"] == "FTMO 2-Step Standard 100K")
    plan = R.build_plan(spec, FTMO_OVERRIDES)
    assert plan.fees["refund_on_first_payout"] is True       # the sourced value for this plan
    return dataclasses.replace(plan, fees={**plan.fees, "refund_on_first_payout": refund})


def _res(passed_and_paid: list[bool]) -> dict:
    """A simulator result: each path either passes and receives one payout of
    GROSS, or fails the evaluation on max loss with nothing paid."""
    ok = np.asarray(passed_and_paid, bool)
    n = len(ok)
    return {"outcome": np.where(ok, 0, 1), "n_payouts": ok.astype(int),
            "gross_paid": np.where(ok, GROSS, 0.0), "funded_end": np.where(ok, 1, 0),
            "eval_sessions": np.full(n, 20), "funded_sessions": np.where(ok, 30, 0),
            "traded_sessions": np.full(n, 40), "first_payout_session": np.where(ok, 25, -1),
            "zero_size": np.zeros(n, int), "cap_bound": np.zeros(n, int),
            "lev_bound": np.zeros(n, int), "dll_hits": np.zeros(n, int)}


def test_refundable_fee_is_returned_on_every_paid_path():
    plan = _plan(refund=True)
    st = PR.cell_stats(plan, _res([True] * 4), "once")
    received = GROSS * plan.funded.split
    assert st["fees_per_attempt"] == pytest.approx(FEE)
    assert st["refund_per_attempt"] == pytest.approx(FEE)
    assert st["ev_per_attempt"] == pytest.approx(received, abs=1e-9)


def test_non_refundable_fee_is_kept():
    plan = _plan(refund=False)
    st = PR.cell_stats(plan, _res([True] * 4), "once")
    assert st["refund_per_attempt"] == 0.0
    assert st["ev_per_attempt"] == pytest.approx(GROSS * plan.funded.split - FEE, abs=1e-9)


def test_failed_paths_keep_paying_the_fee_even_when_refundable():
    plan = _plan(refund=True)
    st = PR.cell_stats(plan, _res([True, True, False, False]), "once")
    received = GROSS * plan.funded.split
    assert st["refund_per_attempt"] == pytest.approx(FEE / 2)
    assert st["ev_per_attempt"] == pytest.approx((2 * received - 2 * FEE) / 4, abs=1e-9)
