"""What `realized_vol` SAYS, as opposed to what it computes.

The statistics are pinned in `test_realized`; the contract and the end-to-end
run are pinned in `test_vol_capabilities`. What is pinned HERE is the language:
that discovery advertises a METHOD and not a result measured on some other
frame, and that every result-dependent sentence in the served note is generated
from the metrics of the run in hand — including branches a given dataset
may never take.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from chiruta.analyses import discover
from chiruta.analyses import realized_vol as RVCAP

#: Enough of a signature table for `_note` to render its own tail.
SIGNATURE = pd.DataFrame({
    "minutes": [1, 5, 390],
    "n_returns_per_day": [390, 78, 1],
    "mean_rv": [1.35e-4, 1.0e-4, 0.9e-4],
    "median_rv": [1.2e-4, 0.9e-4, 0.4e-4],
    "ann_vol_pct": [18.4, 15.9, 15.0],
    "rv_over_5min": [1.35, 1.0, 0.9],
})

BASE_METRICS = {
    "rv_sampling_minutes": 5,
    "rv_n_days": 1_000,
    "rv_n_days_partial": 3,
    "rv_mean_ann_vol_pct": 15.9,
    "rv_median_ann_vol_pct": 14.2,
    "rv_downside_share_pct": 51.0,
    "rv_overnight_share_pct": 30.0,
    "rv_volvol_mean": 0.5,
    "rv_1min_over_5min": 1.35,
    "rv_implied_noise_variance": 4.0e-9,
    "rv_1min_autocorr": -0.0500,
}


def _served(tmp_path, metrics: dict) -> str:
    ctx = SimpleNamespace(strategy="SYN")
    art = RVCAP._note(tmp_path, ctx, metrics, SIGNATURE)
    return (tmp_path / "realized_vol.md").read_text(encoding="utf-8")


# -- registration metadata ----------------------------------------------------

def test_the_registered_description_carries_no_measured_result():
    """Discovery happens BEFORE any Context exists.

    A description that states an autocorrelation, a ratio or a signature shape
    is describing whatever frame the author last ran, and it will still say so
    when the capability is pointed at an instrument that measures the opposite.
    """
    text = discover()["realized_vol"].description
    assert "0.0137" not in text
    lowered = text.lower()
    assert "is flat" not in lowered
    assert "signature" in lowered          # the METHOD is still advertised


# -- the served note ----------------------------------------------------------

def test_the_note_reports_a_decaying_signature_when_the_run_measured_one(
        tmp_path):
    """THE TEXTBOOK BRANCH.

    One-minute realized variance 35% ABOVE the five-minute grid, with a
    negative one-minute return autocorrelation: the textbook microstructure
    picture. The note must say so rather than serving the flat-signature
    paragraph.
    """
    text = _served(tmp_path, dict(BASE_METRICS))
    assert "does not decay" not in text
    assert "1.3500" in text
    assert "negative" in text.lower()
    assert "nearly identical answer" not in text


def test_the_note_reports_a_flat_signature_when_the_run_measured_one(tmp_path):
    flat = dict(BASE_METRICS, rv_1min_over_5min=0.9821,
                rv_1min_autocorr=0.0137,
                rv_implied_noise_variance=-1.0e-11)
    text = _served(tmp_path, flat)
    assert "does not decay" in text
    assert "0.9821" in text


def test_an_autocorrelation_indistinguishable_from_zero_is_not_called_positive(
        tmp_path):
    """The third branch: neither sign is evidence, and the note says that."""
    flat = dict(BASE_METRICS, rv_1min_over_5min=0.9990,
                rv_1min_autocorr=0.0002,
                rv_implied_noise_variance=-1.0e-11)
    text = _served(tmp_path, flat)
    assert "indistinguishable from zero" in text.lower()


def test_the_served_evidence_does_not_read_the_sign_as_identifying_noise(
        tmp_path):
    """The SERVED side must agree with the documentation: an observed
    autocovariance's sign cannot identify the noise, so neither the note nor
    the module docstring may call the sign "the direct evidence".

    Scoped to the ASSERTING phrase, not to the word "evidence": the note may
    still say what the sign IS evidence of - an absence of visible inflation
    under the stated model.
    """
    import pathlib
    from chiruta.analyses import realized_vol as RVOL
    src = (pathlib.Path(RVOL.__file__)).read_text(encoding="utf-8")
    served = " ".join(src.split()).lower()
    assert "the direct evidence is the **sign** of that autocovariance"         not in served, (
            "the served note still calls the sign the direct evidence")
    # Scoped to the ASSERTING sentence.
    assert "autocovariance. the direct evidence that noise is negligible"         not in served, (
            "the module docstring still calls the sign the direct evidence")
    assert "cannot identify" in served or "cannot separate" in served, (
        "the served text has to say an observed autocovariance does not "
        "identify the noise component")
