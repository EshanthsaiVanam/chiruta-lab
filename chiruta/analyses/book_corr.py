"""book_corr capability: daily-return correlation of a CANDIDATE strategy
against the EXISTING book (equal-weight combined) and against EACH book
member, every pair carrying its OWN sample length.

STRUCTURAL NOTE, THE SAME ONE `chiruta/analyses/portfolio.py` GIVES: this is a
MULTI-strategy capability and does not fit the single-strategy Context/
run_capability shape. `run(ctx)` is registered (so `book_corr` is
discoverable and counted like every other capability) and refuses with
guidance toward `build()`, exactly as `portfolio.py`'s own `run` refuses.

NO CLI WIRING. `build()` is the full public interface, callable directly (a
notebook, a script, or a future CLI command) and completely tested on its
own.

WHY EACH PAIR CARRIES ITS OWN SAMPLE LENGTH, AND WHY THAT MEANS A DIFFERENT
JOIN THAN `portfolio.py` USES. `portfolio.correlation_matrix`
computes every pairwise correlation on ONE shared, 0-filled UNION of every
book member's dates — the correct basis for THAT capability's question,
"how does the combined book behave", where an idle day is a real 0-return
day for the combined account. This capability's question is different: "how
correlated are this candidate's ACTUAL trading days with this other
strategy's ACTUAL trading days", and it reports the sample length
BESIDE each number — which is only informative if it can differ pair to
pair. `pair_correlation` below therefore uses an INNER JOIN of the two
series' own combined IS+OOS date ranges: the days both series actually
cover, nothing 0-filled in. Two strategies backtested over different
windows correctly report a smaller n than two that overlap completely, and
a reader sees that n before trusting the correlation next to it.

THE "BOOK" ITSELF IS STILL A 0-FILLED EQUAL-WEIGHT UNION, THE SAME
DEFINITION `portfolio.py` PUBLISHES. `analyses.portfolio.align_and_combine`
is reused UNCHANGED (called with `risk=1.0, aum_0=1.0` — both are inert for
the `pnl_R` column this capability reads; `align_and_combine` computes
`pnl_R` as the row mean of members' `pnl_R` columns BEFORE reconstructing
AUM from `risk`/`aum_0`, so neither argument's value can move the number
this capability uses) rather than a second combination rule: "the book" is
one concept, and the existing `portfolio.py` — not `book_corr.py` — is its
one definition. The candidate-vs-book pair is then just another
`pair_correlation` call, on the candidate's own series against that
combined book series.

NO VERDICT, EVER. `verdicts` is `[]`: correlation is reported, not graded,
and no diversification threshold is pre-registered in any case.

DECLINES WHEN THE BOOK IS EMPTY. A correlation against nothing is not a
number; `status="declined"` names that plainly rather than emitting an
empty or null "book" row a reader could mistake for a measured zero.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine import guards
from chiruta.engine.plots import bar_chart

from . import Context, register
from ._conditions import now_iso
from .portfolio import align_and_combine, load_member_series, slug


def pair_correlation(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Pearson correlation of two members' `pnl_R` series on the INNER JOIN
    of their `Date` columns (module docstring). `a`/`b` are
    `analyses.portfolio.load_member_series` output (or shaped like it:
    `Date`/`pnl_R`). Returns `{"correlation": float | None, "n": int}` —
    `None`/`0` when fewer than 2 overlapping days exist (a correlation
    needs at least 2 points; below that it is undefined, not zero).
    """
    joined = a[["Date", "pnl_R"]].merge(b[["Date", "pnl_R"]], on="Date",
                                        suffixes=("_a", "_b"))
    n = len(joined)
    if n < 2:
        # The REAL overlap, not 0. One shared day is not "these series never
        # overlapped"; reporting 0 would make the note say exactly that.
        # The correlation is undefined either way.
        return {"correlation": None, "n": n}
    corr = joined["pnl_R_a"].corr(joined["pnl_R_b"])
    return {"correlation": None if pd.isna(corr) else float(corr), "n": n}


def correlation_bar_frame(vs_book: dict, vs_members: dict,
                          book_names: list[str]
                          ) -> tuple[pd.DataFrame, list[str]]:
    """`(bar frame, names whose correlation is undefined and were omitted)`.

    `correlation or 0.0` plotted an UNDEFINED correlation as a measured 0.0,
    beside its real sample count — so a member with 100 constant days drew as
    "uncorrelated over 100 days" when in fact no correlation exists for it.
    `0.0` is a finding; "undefined" is the absence of
    one, and a chart cannot show the difference. So the bar is omitted and
    the name returned, for the caller to serve as a caveat.
    """
    rows = [("BOOK", vs_book)] + [(n, vs_members[n]) for n in book_names]
    kept = [(name, d) for name, d in rows if d["correlation"] is not None]
    omitted = [name for name, d in rows if d["correlation"] is None]
    frame = pd.DataFrame({
        "bucket": [name for name, _ in kept],
        "mean_y": [float(d["correlation"]) for _, d in kept],
        "count": [d["n"] for _, d in kept],
    })
    return frame, omitted


def book_correlation_matrix(series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Full pairwise (inner-join) correlation matrix over any named set of
    `Date`/`pnl_R` series — a general utility beyond the minimum this
    capability reports (candidate vs. book, vs. each member), used
    here to render the one chart artifact. Diagonal is exactly 1.0."""
    names = list(series)
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            mat.loc[a, b] = (1.0 if a == b
                            else pair_correlation(series[a], series[b])[
                                "correlation"])
    return mat


def _decline(candidate_name: str) -> dict:
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "book_corr",
        "reason": (
            f"book_corr was given no existing book to compare {candidate_name!r} "
            "against — book_members is empty. A correlation against nothing "
            "is not a number; run book_corr again with at least one "
            "existing strategy's {name, spec_hash, data_hash, is_csv, "
            "oos_csv} in book_members."),
    }


def _note(out_dir: Path, candidate_name: str, vs_book: dict,
         vs_members: dict[str, dict]) -> dict:
    path = Path(out_dir) / "book_corr.md"
    rows = "\n".join(
        f"| `{name}` | {('%.4f' % d['correlation']) if d['correlation'] is not None else 'n/a'} "
        f"| {d['n']:,} |"
        for name, d in vs_members.items())
    path.write_text(
        f"# {candidate_name} — book correlation\n\n"
        "## vs. the existing book (equal-weight combined)\n\n"
        f"Correlation : {('%.4f' % vs_book['correlation']) if vs_book['correlation'] is not None else 'n/a'}\n"
        f"Sample (n)  : {vs_book['n']:,} overlapping days\n\n"
        "## vs. each book member\n\n"
        "Each row's sample length is the INNER JOIN of that pair's own "
        "combined IS+OOS date ranges — the days BOTH series actually "
        "cover — not the whole book's 0-filled union `chiruta/analyses/"
        "portfolio.py` uses for its own combined-book correlation matrix. "
        "Two strategies backtested over different windows correctly show "
        "a smaller n than two that fully overlap.\n\n"
        "| member | correlation | n |\n|---|---|---|\n" + rows + "\n\n"
        "## Reported, never a gate\n\n"
        "`verdicts` is `[]`. No diversification threshold is "
        "pre-registered; nothing here refuses, "
        "warns, or blocks a strategy from joining a book.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "book_corr note"}


def build(candidate: dict, book_members: list[dict],
         results_root: Path | str, timestamp: str) -> dict:
    """Assemble a book_corr RunResult (run_result.v1, inline — the same
    pattern `analyses.portfolio.build` uses). `candidate`/`book_members`
    entries: `{name, spec_hash, data_hash, is_csv, oos_csv}`, the identical
    shape `portfolio.build`'s `members` list already uses.
    """
    started_at = now_iso()
    candidate_name = candidate["name"]
    label = f"BOOK_CORR_{candidate_name}"
    out_dir = Path(results_root) / label / "book_corr" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_series = load_member_series(candidate["is_csv"],
                                          candidate["oos_csv"])

    if not book_members:
        result = {
            "contract": "run_result.v1", "schema_version": 1,
            "capability": "book_corr", "category": "validation",
            "strategy": label, "status": "declined", "metrics": {},
            "verdicts": [], "artifacts": [],
            "engine_sha": guards.compute_engine_hash(),
            "spec_hash": candidate["spec_hash"],
            "data_hash": guards.data_hash([Path(candidate["is_csv"]),
                                           Path(candidate["oos_csv"])],
                                          results_root),
            "timestamps": {"started_at": started_at, "finished_at": now_iso()},
            "decline": _decline(candidate_name),
        }
        result_path = out_dir / "result.json"
        result["artifacts"].append({"type": "json",
                                    "uri": result_path.as_posix(),
                                    "label": "RunResult"})
        result_path.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
        return result

    book_series = {m["name"]: load_member_series(m["is_csv"], m["oos_csv"])
                   for m in book_members}
    book_names = list(book_series)

    book_combined = align_and_combine(book_series, risk=1.0, aum_0=1.0)
    vs_book = pair_correlation(candidate_series, book_combined[["Date",
                                                               "pnl_R"]])
    vs_members = {name: pair_correlation(candidate_series, series)
                  for name, series in book_series.items()}

    metrics = {
        "book_corr_n_book_members": len(book_members),
        "book_corr_vs_book_correlation": vs_book["correlation"],
        "book_corr_vs_book_n": vs_book["n"],
    }
    for name, d in vs_members.items():
        s = slug(name)
        metrics[f"book_corr_vs_{s}_correlation"] = d["correlation"]
        metrics[f"book_corr_vs_{s}_n"] = d["n"]

    matrix = book_correlation_matrix({candidate_name: candidate_series,
                                      **book_series})
    matrix_csv = out_dir / "correlation_matrix.csv"
    matrix.to_csv(matrix_csv)

    bar_df, omitted = correlation_bar_frame(vs_book, vs_members, book_names)
    metrics["book_corr_n_undefined_omitted_from_chart"] = len(omitted)
    if omitted:
        metrics["book_corr_undefined_caveat"] = (
            "no correlation is defined against " + ", ".join(omitted)
            + " (fewer than 2 overlapping days, or a constant return series), "
            "so those bars are OMITTED from the chart rather than drawn at "
            "0.0 — an undefined correlation is not a measured zero. Their "
            "sample lengths are reported in the metrics and the note.")
    plot_path = bar_chart(bar_df, "bucket", "mean_y", "count",
                          f"{candidate_name} vs. book and members",
                          "vs.", "Pearson correlation",
                          out_dir / "01_book_corr.png", low_n=2)

    artifacts = [
        {"type": "csv", "uri": matrix_csv.as_posix(),
         "label": "candidate/book pairwise correlation matrix"},
        {"type": "plot", "uri": Path(plot_path).as_posix(),
         "label": "candidate vs. book and members"},
        _note(out_dir, candidate_name, vs_book, vs_members),
    ]

    input_csvs = ([Path(candidate["is_csv"]), Path(candidate["oos_csv"])]
                  + [Path(m["is_csv"]) for m in book_members]
                  + [Path(m["oos_csv"]) for m in book_members])
    result = {
        "contract": "run_result.v1", "schema_version": 1,
        "capability": "book_corr", "category": "validation",
        "strategy": label, "status": "pass", "metrics": metrics,
        "verdicts": [], "artifacts": artifacts,
        "engine_sha": guards.compute_engine_hash(),
        "spec_hash": candidate["spec_hash"],
        "data_hash": guards.data_hash(input_csvs, results_root),
        "timestamps": {"started_at": started_at, "finished_at": now_iso()},
    }
    result_path = out_dir / "result.json"
    result["artifacts"].append({"type": "json", "uri": result_path.as_posix(),
                                "label": "RunResult"})
    result_path.write_text(json.dumps(result, indent=2) + "\n",
                           encoding="utf-8")
    return result


@register("book_corr", category="validation", stage="portfolio",
          description="Daily-return (Pearson) correlation of a candidate "
                      "strategy against the existing book (equal-weight "
                      "combined, analyses.portfolio's own definition) and "
                      "against each book member, each pair carrying its "
                      "own overlapping-days sample length. Multi-strategy: "
                      "call analyses.book_corr.build() directly. Declines "
                      "with an empty book. Emits no verdicts.")
def run(ctx: Context) -> dict:
    raise ValueError(
        "book_corr is multi-strategy and cannot run through run_capability "
        "(single-strategy Context); call analyses.book_corr.build(candidate, "
        "book_members, results_root, timestamp) directly")
