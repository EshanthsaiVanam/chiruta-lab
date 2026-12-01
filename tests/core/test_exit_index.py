"""The reference exit functions report WHICH bar the exit filled on.

The extension path needs the exit bar (A1: a short's crossing leg is its exit,
so its spread is read there; A2/A3/A6 need it for re-entry, partials and
equity marks). The index is a third return value; the P&L and exit kind are
unchanged, and that is re-checked at zero tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest

from chiruta.engine.engine import _exit_exact, _exit_gap_aware

POST = np.array([
    [100.0, 100.5, 99.8, 100.2],
    [100.2, 100.6, 99.9, 100.4],
    [100.4, 100.5, 99.0, 99.2],     # long stop 99.5 is hit here (row 2)
    [99.2, 99.6, 98.8, 99.0],
])


def test_exact_long_stop_reports_the_stop_bar():
    result = _exit_exact(POST, 1, 100.0, 0.005, 99.5, None)
    assert result[1:] == ("stopped", 2)
    assert result[0] == pytest.approx(-0.5, abs=1e-12)


def test_gap_aware_long_stop_reports_the_stop_bar():
    result = _exit_gap_aware(POST, 1, 100.0, 0.005, 99.5, None)
    assert result[1:] == ("stopped", 2)
    assert result[0] == pytest.approx(-0.5, abs=1e-12)


def test_eod_reports_the_last_bar():
    flat = POST.copy()
    flat[:, 2] = 99.9                      # no stop anywhere
    assert _exit_exact(flat, 1, 100.0, 0.005, 99.5, None)[1:] == ("eod", 3)
    assert _exit_gap_aware(flat, 1, 100.0, 0.005, 99.5, None)[1:] == ("eod", 3)


def test_short_target_reports_the_target_bar():
    # short from 100.0, stop 0.01 -> target at 2R = 98.0; only row 3 (low
    # 97.5) is below it
    deep = POST.copy()
    deep[:, 1] = 100.3                     # never reaches the 101.0 stop
    deep[3, 2] = 97.5
    result = _exit_gap_aware(deep, -1, 100.0, 0.01, 101.0, 2.0)
    assert result[1:] == ("target", 3)
    assert result[0] == pytest.approx(2.0, abs=1e-9)
