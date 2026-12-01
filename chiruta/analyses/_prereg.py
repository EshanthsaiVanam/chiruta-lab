"""Reader for pre-registered values (chiruta/params/preregistration/*.md).

Design rule: the tolerance a check gates against is read
FROM THE PRE-REGISTRATION DOCUMENT, never re-derived from the data and never
duplicated into a machine-readable sibling. The document's prose headings are
the single source of truth, so the code cannot gate on a number the document
does not state — which is the entire point of pre-registering it.

    ### setup-window contiguity tolerance = <value>%

Every read returns the file's sha256 alongside the value, so a RunResult
records WHICH version of the pre-registration it was gated against. An
amendment then shows up in provenance instead of being invisible.

Failure is loud in both directions: a missing heading and an ambiguous one
both refuse. A silently-defaulted pre-registered value is precisely the
contamination the document exists to prevent.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

PARAMS = Path(__file__).resolve().parents[1] / "params"
PREREG_DIR = PARAMS / "preregistration"

#: The heading label for the setup-window contiguity tolerance.
PREREG_LABEL = "setup-window contiguity tolerance"

#: data source name -> (document, heading label). A source that is absent has
#: NO pre-registered tolerance and gets 0.0 (see tolerance_for_source).
#: Empty by default: add an entry here (and the document under
#: chiruta/params/preregistration/) to pre-register a tolerance for a source.
_SOURCE_DOCS: dict[str, tuple[str, str]] = {}

_NUMBER = re.compile(r"=\s*`?\s*([0-9]+(?:\.[0-9]+)?)")


class PreregError(ValueError):
    """A pre-registered value could not be read unambiguously."""


def _digest(raw: bytes) -> str:
    """THE definition of a pre-registration digest. One call site per read."""
    return hashlib.sha256(raw).hexdigest()


def document_sha256(path: Path | str) -> str:
    """The sha256 a RunResult records as `prereg_sha256` — WHOLE FILE BYTES.

    Deliberately the whole document, not the heading the value is read from.
    `load_tolerance` selects ONE heading line (below) and hashes ALL of it, and
    that asymmetry is the recorded meaning: an attestation says which VERSION
    OF THE DOCUMENT the gate ran against, not which version of one number.

    Narrowing it to the heading would change what every hash already on disk
    means and make old and new records incomparable, so both sides of every
    comparison go through this one function. A document that moves for a
    disclosure therefore breaks the match — which is the documented, intended
    behaviour: a mismatch is not by itself evidence that a pre-registered
    value moved.
    """
    return _digest(Path(path).read_bytes())


def load_tolerance(label: str, path: Path | str) -> tuple[float, str]:
    """Read `label`'s numeric value from a pre-registration document.

    Returns (value, sha256 of the file). Raises PreregError unless exactly one
    heading matches and it carries a number.
    """
    path = Path(path)
    if not path.exists():
        raise PreregError(f"pre-registration document not found: {path}")
    raw = path.read_bytes()
    headings = [line for line in raw.decode("utf-8").splitlines()
                if line.lstrip().startswith("#") and label.lower() in line.lower()]
    if not headings:
        raise PreregError(
            f"no pre-registered heading for {label!r} in {path.as_posix()}. "
            "The value must be stated in the document — this check will not "
            "invent a default for a pre-registered number.")
    if len(headings) > 1:
        raise PreregError(
            f"{len(headings)} headings match {label!r} in {path.as_posix()}: "
            f"{headings}. Ambiguous pre-registration is not usable; make the "
            "label unique.")
    match = _NUMBER.search(headings[0])
    if match is None:
        raise PreregError(
            f"heading {headings[0]!r} carries no numeric value after '='.")
    return float(match.group(1)), _digest(raw)


def tolerance_for_source(data_source: str,
                         prereg_dir: Path | str = PREREG_DIR
                         ) -> tuple[float, str | None, str | None]:
    """Pre-registered tolerance for a data source name (e.g. 'csv:MYSYM').

    Returns (tolerance_pct, document path or None, sha256 or None). A source
    with no pre-registered tolerance gets **0.0** and reads no document: a
    complete-grid source must be perfect, and an unknown source fails closed
    rather than inheriting another source's tolerance.
    """
    name = (data_source or "").split(":")[0].strip().lower()
    entry = _SOURCE_DOCS.get(name)
    if entry is None:
        return 0.0, None, None
    filename, label = entry
    path = Path(prereg_dir) / filename
    value, sha = load_tolerance(label, path)
    return value, path.as_posix(), sha
