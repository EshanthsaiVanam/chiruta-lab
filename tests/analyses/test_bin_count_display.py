"""BIAS_CHECKLIST N6: the two count-displaying renderers that live ABOVE the frozen engine.

N6 ("Extreme buckets show counts next to means") is satisfied by
construction, and its rationale names two mechanisms. The first is a freeze:
every tail bucket (Q1/Q5, D1/D10) is drawn by `chiruta.engine.plots.bar_chart`, which
writes `n=<count>` beside each bar and cannot change without a deliberate
engine-change cycle. The second is this file.
`chiruta/analyses/long_short.py::_two_bar_chart` and
`chiruta/analyses/streaks.py::streak_histogram` are hand-rolled renderers in a writable
layer, frozen by nothing — so the rationale's claim about them is only as good
as what is asserted here.

METHOD: spy on the save point. `monkeypatch` replaces `pyplot.savefig` and the
spy snapshots the live figure BEFORE `plt.close(fig)` runs. No PNG is written
and none is read: a pixel comparison would answer "did the image change",
which is not the question. The question is whether the count reaches the
canvas, and the canvas is an Axes.

The two renderers display counts DIFFERENTLY, and each test asserts the
property that is actually there rather than a wording imposed on it:
  - `_two_bar_chart` writes a per-bar `n=<count>` text label under the value.
  - `streak_histogram` makes the per-bin count the BAR HEIGHT, under a y-axis
    labelled "Count". There is no per-bin text and none is required.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from chiruta.analyses.long_short import _two_bar_chart  # noqa: E402
from chiruta.analyses.streaks import streak_histogram  # noqa: E402


@pytest.fixture
def saved(monkeypatch):
    """Snapshots of every figure that reached the save point.

    Extraction is EAGER: `plt.close(fig)` follows `savefig` in both renderers,
    so anything read lazily afterwards would be read from a closed figure.
    """
    snaps = []

    def spy(*_args, **_kwargs):
        ax = plt.gcf().axes[0]
        snaps.append({
            "ylabel": ax.get_ylabel(),
            "heights": [float(bar.get_height()) for bar in ax.containers[0]],
            "texts": [t.get_text() for t in ax.texts],
        })

    monkeypatch.setattr(plt, "savefig", spy)
    return snaps


# -- long_short._two_bar_chart --------------------------------------------


def _chart_df():
    """The frame long_short.run builds, two populated sides."""
    df = pd.DataFrame([
        {"direction": "Long", "n": 1110, "mean_pnl_R": 0.0123},
        {"direction": "Short", "n": 1087, "mean_pnl_R": -0.4050},
    ])
    df["n_label"] = "n=" + df["n"].astype(str)
    return df


def _draw_two_bar(tmp_path):
    df = _chart_df()
    labels = [str(round(v, 4)) for v in df["mean_pnl_R"]]
    _two_bar_chart(df, "mean_pnl_R", labels, hline=0.0, ylim=None,
                   title="Mean pnl_R -- Long vs Short (T)",
                   ylabel="Mean pnl_R", path=tmp_path / "03.png")
    return df, labels


def test_two_bar_chart_labels_every_bar_with_its_own_count(saved, tmp_path):
    df, _labels = _draw_two_bar(tmp_path)
    assert len(saved) == 1, "the save point was never reached"
    texts = saved[0]["texts"]
    for n in df["n"]:
        assert f"n={n}" in texts, (
            f"no bar carries n={n}; a reader cannot tell how many trades "
            f"this bar's mean rests on")
    # one count per bar — not one count for the pair, and not a stats box
    # standing in for per-bar disclosure.
    assert sum(1 for t in texts if t.startswith("n=")) == len(df)


def test_two_bar_chart_shows_the_mean_alongside_the_count(saved, tmp_path):
    """N6 says counts ALONGSIDE means. A chart showing only n= would satisfy
    a count assertion and defeat the item."""
    _df, labels = _draw_two_bar(tmp_path)
    texts = saved[0]["texts"]
    for label in labels:
        assert label in texts, f"the mean {label!r} is not rendered"


# -- streaks.streak_histogram ---------------------------------------------


def _streak_lengths():
    #        len 1 x3, len 2 x2, len 3 x1, len 4 x0, len 5 x1
    return [1, 1, 1, 2, 2, 3, 5]


def test_streak_histogram_bar_heights_are_the_per_bin_counts(saved, tmp_path):
    """The count IS the bar height here — that is the display, and it is what
    gets asserted. Expected counts are derived from the input lengths, not by
    re-running the renderer's own binning."""
    lengths = _streak_lengths()
    streak_histogram(pd.DataFrame({"length": lengths}), "Win Streaks",
                     tmp_path / "01.png", "#27ae60")
    assert len(saved) == 1, "the save point was never reached"
    expected = [float(sum(1 for x in lengths if x == k))
                for k in range(1, max(lengths) + 1)]
    assert saved[0]["heights"] == expected


def test_streak_histogram_y_axis_says_what_the_height_is(saved, tmp_path):
    """A height that means a count and an axis that does not say so is a
    display the reader has to guess at."""
    streak_histogram(pd.DataFrame({"length": _streak_lengths()}),
                     "Win Streaks", tmp_path / "01.png", "#27ae60")
    assert saved[0]["ylabel"] == "Count"
