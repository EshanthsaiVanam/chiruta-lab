"""The served hurdle heading, which must not contradict the value under it.

`test_hurdle` pins the reader, the statistic and the caveat prose. What is
pinned HERE is the one place the served paragraph could still carry a literal:
its own heading. `load_hurdle` takes a path so a test can prove the value is
READ rather than spelled — a heading that spells it anyway undoes that proof
for every reader of the artifact.
"""
from __future__ import annotations

import numpy as np

from chiruta.analyses import _hurdle


def _custom_policy(tmp_path, value: float):
    doc = tmp_path / "hurdle.md"
    doc.write_text("### 1. Harvey-Liu-Zhu multiple-testing t-statistic "
                   f"hurdle = {value}\n", encoding="utf-8")
    return doc


def test_the_heading_renders_the_operational_hurdle_not_a_literal(tmp_path):
    """A policy document stating 7.5 must not be served under a "t > 3" heading."""
    doc = _custom_policy(tmp_path, 7.5)
    rng = np.random.default_rng(7)
    m = _hurdle.hurdle_report(rng.normal(0.001, 0.01, 500), path=doc)
    assert m["hlz_hurdle"] == 7.5

    note = _hurdle.hurdle_note(m)
    heading = note.splitlines()[0]
    assert "7.5" in heading
    assert "t > 3" not in heading
    # the value printed under the heading is the same number
    assert "Hurdle                   : 7.50" in note


def test_the_default_document_still_serves_the_familiar_heading():
    """The repository's own policy document states 3.0; the heading says so."""
    rng = np.random.default_rng(11)
    m = _hurdle.hurdle_report(rng.normal(0.001, 0.01, 500))
    heading = _hurdle.hurdle_note(m).splitlines()[0]
    assert heading.startswith("## The Harvey-Liu-Zhu t > 3 hurdle")
