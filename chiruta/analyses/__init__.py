"""Analysis capability registry with auto-discovery.

One module per capability; each registers a run(ctx) -> RunResult-dict via
@register(name, category, stage, description). run_capability() wraps every
run: guards.verify_or_die() first, then the capability, then a usage-log
line {capability, status, duration} appended to results_root/usage_log.jsonl
— success or failure.

Layering: analyses imports the engine AND contracts. This package is the
sole loader of one document type — exploration_spec.v1 — and a loader that
cannot validate its own document has to delegate the check to a caller,
which leaves a comment promising validation at a layer that does not
perform it. chiruta/contracts/ imports nothing internal, so the dependency
adds no cycle and no upward edge. RunResult dicts, by contrast, are built to
the run_result.v1 contract shape and are NOT validated here — that happens
at the caller/test layer.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from chiruta.contracts.loader import validate as validate_contract
from chiruta.engine import guards
from chiruta.engine.data import BarCache, DataProvider, get_bars, prepare_data
from chiruta.engine.engine import EngineConfig, load_strategy

from ._contiguity import coverage_scalars
from ._coverage import enforce_declared_tolerances, resolve_coverage
from ._lineage import ParentLineageError, verify_parent
from ._spread_guard import refuse_if_cfd_without_spread_model


@dataclass(frozen=True)
class Capability:
    name: str
    category: str
    stage: str
    description: str
    fn: Callable
    requires: tuple[str, ...] = ()  # aux symbols the capability requires


@dataclass(frozen=True)
class Context:
    """Everything a capability may consume. Immutable."""
    strategy: str
    spec: dict
    config: EngineConfig
    params: dict
    generate: Callable
    frame: pd.DataFrame          # prepared intraday frame (data.prepare_data)
    results_root: Path
    timestamp: str               # run folder stamp, e.g. 20260712_093000
    engine_sha: str
    spec_hash: str
    data_hash: str
    # Aux 1D bar frames keyed by symbol (e.g. "VIX"), fetched by make_context
    # BEFORE data_hash so cached aux parquets are provenance-covered.
    # Read-only by convention, like frame.
    aux: dict[str, pd.DataFrame] = field(default_factory=dict)
    # What the data actually looked like, as flat scalars, when the provider
    # can say (duck-typed: `provider.coverage`; providers without it
    # contribute {}). Merged into every RunResult's `metrics` so a declared
    # data tolerance AND the measured fraction it was checked against are
    # visible to a report reader, not just to whoever built the provider.
    data_coverage: dict = field(default_factory=dict)
    # Root of the parquet cache this run read (None when no cache was used),
    # so a capability can locate the cached file its coverage describes —
    # cache_completeness verifies that file's row count against an
    # independent count of the source. Not part of any contract.
    cache_root: Path | None = None
    # OOS gate wiring: populated by make_context for every run.
    # lock_hash is the BROAD guards.strategy_lock_hash (spec + engine section
    # + signal bytes), byte-identical to the CLI lock command's hash. The oos
    # capability FAILS CLOSED when either field is None (hand-built Context).
    manifest_path: Path | None = None
    lock_hash: str | None = None
    # THE strategy.yaml this run was served: the exact file the engine's
    # load_strategy opened, carried rather than reconstructed from
    # manifest_path (deriving one path from another captures a fact as a side
    # effect). Present because `spec` above is the PARSED document, and a
    # claim about how a number is WRITTEN cannot be answered from it: after
    # yaml.safe_load, `014` and `12` are the same object. None for a
    # hand-built Context; every reader must fail closed on that.
    spec_path: Path | None = None


# The 11 columns data.prepare_data puts on a frame built from bare
# BAR_COLUMNS bars. This is the BASELINE REGRESSION ANCHOR (what a hook-less
# Alpaca/Synthetic frame must still look like), NOT the collision authority:
# the forbidden set is derived from the frame in hand at merge time, because a
# provider may add per-bar columns of its own (the CSV provider's `spread`,
# chiruta/data/csv_source.py).
_FRAME_COLUMNS = ("caldt", "open", "high", "low", "close", "volume", "day",
                  "dOpen", "ATR", "prev_close", "prev_day_ret")
# Hook input is LAGGED-ONLY daily columns. It takes THREE sets, not one,
# because the input is not a plain projection of the frame:
#   _HOOK_INPUT_COLS   read off the frame and passed through verbatim
#   _HOOK_SOURCE_COLS  read off the frame ONLY to derive, then DROPPED
#   _HOOK_DERIVED_COLS built here; never present on the frame
# dOpen is the same-day open and stays withheld — it is read to build
# prev_open and dropped before the hook is called, so no hook can see a
# same-day open and every causal-rolling output stays prior-day-safe by
# construction. _HOOK_INPUT_COLS also documents, by its literal value, that
# full-day volume is structurally withheld from signals.
_HOOK_INPUT_COLS = ("ATR", "prev_close", "prev_day_ret")
_HOOK_SOURCE_COLS = ("dOpen",)
_HOOK_DERIVED_COLS = ("prev_open",)


def _validated_features(fn: Callable, daily: pd.DataFrame, params: dict,
                        reserved: frozenset[str]) -> pd.DataFrame:
    """Call a daily_features hook and validate its output shape.

    `reserved` is every column already present on the frame the output will be
    merged onto — baseline AND provider-supplied. It is passed in rather than
    read from a constant: a constant only describes one provider's shape, and
    the merge does not care which provider a column came from.
    """
    feats = fn(daily.copy(), params)
    if not isinstance(feats, pd.DataFrame) or "day" not in feats.columns:
        raise ValueError(
            "daily_features must return a DataFrame with a 'day' column")
    if feats["day"].duplicated().any():
        raise ValueError(
            "daily_features returned duplicate day rows (a merge would fan "
            "out that day's intraday bars and corrupt P&L)")
    if not set(feats["day"]).issubset(set(daily["day"])):
        raise ValueError(
            "daily_features returned day values outside its input days")
    new_cols = [c for c in feats.columns if c != "day"]
    if not new_cols:
        raise ValueError("daily_features returned no feature columns")
    collisions = set(new_cols) & reserved
    if collisions:
        # Say WHERE each column came from: a hook author on a CFD source needs
        # to know the name is the data source's, not prepare_data's — and a
        # derived hook input is neither, so it gets its own label rather than
        # being misreported as the provider's.
        detail = ", ".join(
            f"{c!r} (derived hook input)" if c in _HOOK_DERIVED_COLS
            else f"{c!r} (baseline)" if c in _FRAME_COLUMNS
            else f"{c!r} (provider-supplied)" for c in sorted(collisions))
        raise ValueError(
            f"daily_features column(s) collide with reserved names: {detail}. "
            "A name already on the frame is renamed on BOTH sides by the merge "
            "(col_x/col_y), so the frame column disappears under a name "
            "nothing reads. A name that is a derived hook input instead lands "
            "a frame column meaning something different from the input it "
            "shares that name with. Rename the feature.")
    feats = feats.sort_values("day").reset_index(drop=True)
    for col in new_cols:
        try:
            feats[col] = feats[col].astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"daily_features column {col!r} must be float-coercible "
                "(the lookahead audit garbles only numeric columns)") from exc
    return feats


def _hook_input(daily_src: pd.DataFrame) -> pd.DataFrame:
    """Build the hook's per-day input: pass-through columns + derived ones.

    prev_open is the PRIOR session's daily open, shifted one row on the
    day-sorted table. `dOpen` is dropped on the way out, so the hook cannot
    see a same-day open.

    Applied to the full daily table AND re-applied to every prefix in
    `_apply_daily_features`'s invariance loop rather than slicing an
    already-derived table. The values are identical either way on the overlap,
    so no legitimate hook is affected — but deriving per prefix puts the
    DERIVATION inside the prefix-invariance envelope too, so a future
    non-causal edit here (shift(-1)) raises LookaheadError mechanically
    instead of resting only on the perturbation tests.
    """
    out = daily_src.copy()
    # Callers sort by day before calling; the shift is meaningless otherwise.
    out["prev_open"] = out["dOpen"].shift(1)
    return out.drop(columns=list(_HOOK_SOURCE_COLS))


def _assert_no_hook_derived_columns(frame: pd.DataFrame, symbol: str) -> None:
    """Refuse a prepared frame carrying a provider column named like a DERIVED
    hook input (prev_open).

    `_assert_no_shadowed_columns` CANNOT see this case, and must not be read as
    covering it: nothing merges prev_open onto the frame — it is built for the
    hook input and dropped again — so no _x/_y rename is ever produced and the
    suffix predicate has nothing to match. The hazard is quieter than a rename:
    the provider's per-bar value reaches generate() through the engine's day
    slice while the hook's prev_open means the prior session's daily open, one
    name over two different quantities, and nothing else notices.

    Fires unconditionally, hook or no hook — matching `_assert_no_shadowed_
    columns`, which also runs before any hook — and because a hook-less
    strategy can GAIN a hook later: a conditional guard would refuse at the
    moment the hook was added rather than at the moment the column appeared.
    Same accepted residual as its sibling: a provider column legitimately named
    prev_open is refused, and the remedy is a rename.
    """
    clashes = sorted(set(frame.columns) & set(_HOOK_DERIVED_COLS))
    if not clashes:
        return
    raise ValueError(
        f"prepared frame for {symbol!r} carries provider column(s) {clashes} "
        "whose name(s) the daily_features hook input already uses for a "
        "derived value: prev_open is the PRIOR session's daily "
        "open, built from dOpen. No merge renames these, so nothing "
        "downstream would flag the two meanings sharing one name. Rename the "
        "provider's column.")


def _assert_no_shadowed_columns(frame: pd.DataFrame, symbol: str) -> None:
    """Refuse a prepared frame whose columns were renamed by a merge.

    The symmetric hazard to the hook collision, one level up: a provider that
    emits a per-bar column named like one of prepare_data's daily features
    (ATR, prev_close, dOpen, prev_day_ret) gets it suffixed by prepare_data's
    OWN daily merge into col_x/col_y — same silent shadowing, but inside the
    hash-frozen engine, so the refusal lives here.

    The predicate is derived from the frame, never an enumerated list of
    daily features: an enumerated list goes stale the moment prepare_data
    gains a column. Residual, accepted deliberately: a provider column
    genuinely named `foo_x` is refused too. Nothing in the package uses such
    a name and the remedy is a rename, so this fails closed on a naming
    collision rather than open on a data corruption.
    """
    shadowed = sorted(c for c in frame.columns if c.endswith(("_x", "_y")))
    if not shadowed:
        return
    raise ValueError(
        f"prepared frame for {symbol!r} carries merge-renamed column(s): "
        f"{shadowed}. prepare_data's daily merge suffixes "
        "both sides when the provider emits a per-bar column whose name a "
        "daily feature also uses, so the daily feature silently disappears "
        "under a name nothing reads. Rename the provider's column.")


def _apply_daily_features(frame: pd.DataFrame, entry_fn: Callable,
                          params: dict) -> pd.DataFrame:
    """Merge optional signal-module daily features onto the frame.

    A signal module may define daily_features(daily, params) -> DataFrame
    ('day' + new float columns, one row per day). The hook is discovered on
    the loaded module namespace via entry_fn.__globals__ (no second module
    exec, no schema change) and its code lives in signal.py — inside
    guards.strategy_lock_hash material.

    `entry_fn` is whatever callable was loaded out of that signal.py: a
    strategy's generate() or an exploration's events(). The
    parameter is named for its role rather than for one caller's symbol
    because only its __globals__ is read — the hook is a property of the
    MODULE, and both document types load one the same way. Explorations get
    the hook for the same reason strategies do, and one reason more: the
    prefix-invariance loop below is the only causality mechanism on that
    path, since an exploration's events() is handed the whole frame and no
    lookahead_audit runs over it.

    The input is 'day' + {ATR, prev_close, prev_day_ret} read off the frame,
    plus the derived {prev_open}; dOpen is read only to build prev_open and
    dropped before the call. NOTE the grid asymmetry, disclosed rather than
    gated: prev_close is shifted on the DAILY grid inside the engine's
    prepare_data, before the merge, while prev_open is
    shifted here on the frame's grid — intraday-present days only. The two
    disagree about which day is "prior" on any day that has a daily bar and no
    intraday bars.

    Causality is enforced mechanically, not by convention: the hook is
    re-run on truncated prefixes of its input and must reproduce the full
    run's values on the overlap (causal rolling ops are prefix-invariant;
    anything reading later rows — shift(-1), full-sample normalizers — is
    not). A memoizing hook defeats this exactly as it defeats
    guards.lookahead_audit; purity is the same contract requirement.
    """
    fn = getattr(entry_fn, "__globals__", {}).get("daily_features")
    if fn is None:
        return frame
    # Every column actually on the frame, not the 11-column baseline: a
    # provider may have added per-bar columns of its own, and they shadow just
    # as silently. UNION the derived hook-input names: prev_open has two
    # producers — this function and any hook that emits that name — so the
    # forbidden set is both.
    reserved = frozenset(frame.columns) | frozenset(_HOOK_DERIVED_COLS)
    daily_src = (frame.groupby("day", as_index=False)
                 [[*_HOOK_INPUT_COLS, *_HOOK_SOURCE_COLS]]
                 .first().sort_values("day").reset_index(drop=True))
    daily = _hook_input(daily_src)
    feats = _validated_features(fn, daily, params, reserved)
    new_cols = [c for c in feats.columns if c != "day"]
    n = len(daily)
    for k in sorted({n - 1, n - 5, n // 2}):
        if k < 1 or k >= n:
            continue
        # Re-derived per prefix, not sliced: see _hook_input's docstring.
        sub = _validated_features(fn, _hook_input(daily_src.iloc[:k]), params,
                                  reserved)
        prefix_days = set(daily["day"].iloc[:k])
        base = feats[feats["day"].isin(prefix_days)].reset_index(drop=True)
        if not sub[["day", *new_cols]].equals(base[["day", *new_cols]]):
            raise guards.LookaheadError(
                "daily_features is not causal: its output for the first "
                f"{k} days changes when later days are present")
    # suffixes=(None, None) makes pandas RAISE on any overlap instead of
    # renaming. The check above exists for the readable message; this exists so
    # a future gap in it fails loud rather than silently renaming a column.
    return frame.merge(feats, on="day", how="left", suffixes=(None, None))


_REGISTRY: dict[str, Capability] = {}
_discovered = False


def register(name: str, category: str, stage: str, description: str,
             requires: tuple[str, ...] = ()):
    """Decorator: register a capability's run(ctx) function."""
    def decorator(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"capability {name!r} registered twice")
        _REGISTRY[name] = Capability(name=name, category=category,
                                     stage=stage, description=description,
                                     fn=fn, requires=requires)
        return fn
    return decorator


def discover() -> dict[str, Capability]:
    """Import every module in this package once; return the registry."""
    global _discovered
    if not _discovered:
        for mod in pkgutil.iter_modules(__path__):
            if not mod.name.startswith("_"):
                importlib.import_module(f"{__name__}.{mod.name}")
        _discovered = True
    return dict(_REGISTRY)


def get(name: str) -> Capability:
    registry = discover()
    if name not in registry:
        known = ", ".join(sorted(registry)) or "<none>"
        raise KeyError(f"unknown capability {name!r}; known: {known}")
    return registry[name]


def run_capability(name: str, ctx: Context) -> dict:
    """Run one capability: verify engine hash first, usage-log line after
    (written whether the run passed, failed, or raised)."""
    cap = get(name)
    guards.verify_or_die()
    start = time.perf_counter()
    status = "error"
    try:
        result = cap.fn(ctx)
        status = result.get("status", "error")
        return result
    finally:
        line = {"capability": name, "status": status,
                "duration": round(time.perf_counter() - start, 3)}
        log_path = Path(ctx.results_root) / "usage_log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")


@dataclass(frozen=True)
class _PreparedData:
    """What _prepare produces: the frame and the provenance that describes it."""
    frame: pd.DataFrame
    aux: dict
    coverage: dict
    data_hash: str


def _prepare(*, symbol: str, start: str, end: str, atr_period: int,
             daily_adjustment: str, entry_fn: Callable, params: dict,
             provider: DataProvider, cache: BarCache | None,
             aux_symbols: tuple[str, ...], aux_provider: DataProvider | None,
             data_hash_value: str | None) -> _PreparedData:
    """THE producer of a prepared frame — for strategies and explorations both.

    Extracted from make_context rather than copied, so the two
    document types cannot drift into two frames. Everything here is
    document-type-agnostic: it takes the six values that decide what the frame
    IS (symbol, the two window ends, the two data knobs, and the loaded module's
    entry callable for hook discovery) and nothing that describes an execution
    model. Keyword-only, because six positional strings is how a symbol ends up
    where a date belongs.

    What is deliberately NOT here: coverage_scalars. It is parameterized by
    setup_bars, which only a strategy has — see make_context.
    """
    if cache is not None:
        # Scope the read ledger to THIS preparation: one cache object can
        # serve two contexts in a process, and the second run's data_hash
        # must not inherit the first's reads.
        cache.reset_reads()
    frame = prepare_data(symbol, start, end, provider, cache=cache,
                         atr_period=atr_period,
                         daily_adjustment=daily_adjustment)
    _assert_no_shadowed_columns(frame, symbol)
    _assert_no_hook_derived_columns(frame, symbol)
    frame = _apply_daily_features(frame, entry_fn, params)
    aux: dict[str, pd.DataFrame] = {}
    for sym in aux_symbols:
        bars = get_bars(aux_provider or provider, sym, "1D", start, end,
                        adjustment="raw", cache=cache)
        if bars.empty:
            raise ValueError(
                f"no aux 1D data for {sym!r} in [{start}, {end})")
        aux[sym] = bars
    # Duck-typed, exactly like the daily_features discovery: no
    # DataProvider protocol change, so Alpaca/Synthetic/Vix simply contribute
    # nothing. Read AFTER prepare_data, which is what triggers the fetches.
    #
    # A cache hit returns from get_bars WITHOUT calling the provider, so
    # reading `provider.coverage` alone would yield {} on every warm run — the
    # source name, the declared tolerance and the CSV identity would all
    # vanish, and the contiguity gate would then price an unnamed source at
    # the fail-closed 0.0% tolerance. resolve_coverage restores it from the
    # sidecar and refuses if it cannot.
    coverage = resolve_coverage(provider, frame, cache, symbol)
    # The provider's window refusals are inside fetch_bars, which a warm run
    # never reaches; re-apply them here so the guarantee survives a cache hit.
    enforce_declared_tolerances(provider, frame, coverage, start, end)
    if data_hash_value is None:
        # The data hash covers the RUN'S READ SET. Globbing every parquet in
        # the cache would move a strategy's data_hash whenever unrelated
        # instruments' files moved, while excluding the coverage sidecar —
        # which keys the contiguity gate's tolerance. The list comes from the
        # ledger the data layer records as it resolves files: the engine's
        # get_bars for parquets, _coverage.resolve_coverage for the sidecar.
        # `.meta.json` is out by decision: it records the range REQUESTED,
        # not the data served.
        # Reading the ledger AFTER resolve_coverage is what puts the sidecar
        # in scope; nothing below this line reads a cache file.
        files = list(cache.reads) if cache else []
        base = cache.root if cache else Path(".")
        data_hash_value = guards.data_hash(files, base)
    return _PreparedData(frame=frame, aux=aux, coverage=coverage,
                         data_hash=data_hash_value)


def synthetic_results_root(results_root: Path | str) -> Path:
    """The SIBLING root a synthetic run writes to.

    `results/` -> `results_synthetic/`, at the same level.

    A SIBLING and never a subdirectory. Everything that iterates a results root
    reads its children as SUBJECT names — `report.discover_stages` globs
    `Path(results_root, strategy)/*/*/result.json` and
    `_conditions.find_results_csv` globs
    `Path(results_root, strategy, capability)/*/result.json` — so a
    `results/_synthetic/` subdirectory would be read as a strategy named
    `_synthetic`. That is a new defect fixing an old one.

    DERIVED from the root it is given, not hard-coded, for two reasons that are
    both load-bearing: a non-default `--results-root X` yields `X_synthetic`
    beside `X` rather than silently escaping to the repo root, and a tmp-dir
    test's synthetic tree stays inside the tmp tree it was given.

    This is PREVENTION, not detection: a synthetic run written where a
    production selector does not look cannot be chosen at all, by any selector,
    whatever its hashes say. The orphan guard remains a separate, second line.
    """
    root = Path(results_root)
    return root.parent / (root.name + "_synthetic")


def make_context(strategy_dir: Path | str, provider: DataProvider,
                 cache: BarCache | None = None,
                 results_root: Path | str = Path("results"),
                 root: Path | str = ".",
                 data_hash_value: str | None = None,
                 timestamp: str | None = None,
                 aux_symbols: tuple[str, ...] = (),
                 aux_provider: DataProvider | None = None,
                 synthetic: bool = False) -> Context:
    """Load a strategy and prepare its data into a runnable Context.

    aux_symbols are fetched as 1D raw bars (via aux_provider, defaulting to
    the main provider) into Context.aux — BEFORE data_hash is computed, so a
    cached aux parquet is covered by the hash sweep below.

    `synthetic=True` redirects every artifact this context produces to
    `synthetic_results_root(results_root)`, keeping synthetic and real
    results in separate namespaces. It is a DECLARED flag and not derived
    from the provider on purpose: a caller may treat an injected provider
    with `synthetic=False` as a real run that RECORDS A MANIFEST STAGE, so
    sniffing `SyntheticProvider` would move such a run's artifacts out of
    `results/` while its stage stayed recorded — a recorded stage no selector
    can find. Callers declare; this function does not guess.
    """
    spec, config, params, generate = load_strategy(strategy_dir, root)
    # Lineage: if this spec declares a parent, the parent's signal.py
    # must still hash as recorded. Fires HERE — after load_strategy, before the
    # lock hash below — so a variant can never be hashed, run or recorded
    # against a parent that has drifted. No-op for specs with no parent.
    verify_parent(spec, root)
    # OOS gate material: load_strategy already validated that
    # strategy.yaml has spec + engine sections but does not return the raw
    # engine block, so re-read it. The hash recipe matches the CLI lock
    # command's _lock_material exactly — lock and gate must agree.
    spec_path = Path(strategy_dir) / "strategy.yaml"
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    # Spread model: a CFD source with no DECLARED engine.spread_model would
    # run the engine's silent bid_only default, i.e. free trading. Read from
    # the RAW engine section — the parsed config cannot tell an explicit
    # bid_only from the default. Fires before any bar is fetched. No-op for
    # every non-CFD source. See chiruta/analyses/_spread_guard.py.
    refuse_if_cfd_without_spread_model(spec["name"], raw["engine"], provider)
    lock_hash = guards.strategy_lock_hash(spec, raw["engine"],
                                          Path(root) / spec["signal_ref"])
    prepared = _prepare(
        symbol=spec["symbol"], start=spec["dates"]["start"],
        end=spec["dates"]["end"], atr_period=config.atr_period,
        daily_adjustment=config.daily_adjustment, entry_fn=generate,
        params=params, provider=provider, cache=cache,
        aux_symbols=aux_symbols, aux_provider=aux_provider,
        data_hash_value=data_hash_value)
    coverage = dict(prepared.coverage)
    # The one grid figure a provider cannot compute: the contiguity predicate
    # is parameterized by setup_bars, which is first visible here. Measured
    # on every run and carried into every RunResult's metrics; gated only by
    # the setup_contiguity capability.
    #
    # DELIBERATELY OUTSIDE _prepare, so it is added on the strategy path only.
    # An exploration has no setup_bars, so for it these scalars are not 0 and
    # not null — they answer a question nobody asked, and the honest form is
    # absence (a fail-closed default chosen for "X is absent" must not be
    # reachable by "we never asked").
    coverage.update(coverage_scalars(prepared.frame, config.setup_bars))
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = (synthetic_results_root(results_root) if synthetic
                else Path(results_root))
    return Context(
        strategy=spec["name"], spec=spec, config=config, params=params,
        generate=generate, frame=prepared.frame,
        results_root=run_root,
        timestamp=ts, engine_sha=guards.compute_engine_hash(),
        spec_hash=guards.spec_hash(spec), data_hash=prepared.data_hash,
        aux=prepared.aux, data_coverage=coverage,
        cache_root=(cache.root if cache is not None else None),
        manifest_path=Path(strategy_dir) / "manifest.json",
        lock_hash=lock_hash, spec_path=spec_path)


# ---------------------------------------------------------------------------
# Explorations: a signal-only subject with no execution model.
# ---------------------------------------------------------------------------

# The value run_result.v1.subject_kind takes for an exploration. One name, so
# no capability can coin a synonym — a contract-shaped value re-typed by hand
# at its producer is how two spellings diverge.
#
# It is spelled here and BOUND TO THE CONTRACT BY A TEST, not read from the
# schema at import time: deriving the string would still require naming which
# enum member is meant, so the derivation would be circular. The binding is
# tests/contracts/test_schemas.py::
# test_subject_kind_constant_is_a_value_the_contract_declares — cited so the
# claim in this comment is checkable from one grep rather than believed.
SUBJECT_KIND_EXPLORATION = "exploration"


@dataclass(frozen=True)
class ExplorationContext:
    """Everything an exploration capability may consume. Immutable.

    A sibling of Context, NOT a widened Context. The four fields it does not
    carry — config, generate, lock_hash, manifest_path — are the
    strategy-definitional ones: an EngineConfig describes an execution model
    that does not exist here, and a lock hash and a manifest path describe a
    one-shot OOS gate an exploration never enters. Making them Optional on
    Context instead would have put a None-able field on the path of every
    committed result in the repo.

    `events` is the loaded exploration rule, events(frame, params). It sees
    the WHOLE frame: there is no per-day slice and no lookahead_audit on this
    path. The daily_features prefix-invariance check is the only causality
    mechanism that applies.
    """
    exploration: str
    spec: dict
    params: dict
    events: Callable
    frame: pd.DataFrame
    results_root: Path
    timestamp: str
    engine_sha: str
    spec_hash: str
    data_hash: str
    data_coverage: dict = field(default_factory=dict)
    cache_root: Path | None = None


class ExplorationLoadError(ValueError):
    """exploration.yaml is unreadable, or its signal_ref has no events()."""


def _load_events(signal_ref: str, root: Path) -> Callable:
    """Load events(frame, params) out of an exploration's signal.py.

    Deliberately NOT chiruta.engine.engine._load_signal: that requires
    generate(), the engine's per-day signature. Reusing the name for a
    whole-frame event rule would put one name over two shapes. The path is
    resolved against the repo root exactly as the engine's loader does, so a
    relative signal_ref means the same file here as it does there.
    """
    path = Path(root) / signal_ref
    if not path.exists():
        raise ExplorationLoadError(f"signal_ref not found: {path}")
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    fn = getattr(module, "events", None)
    if not callable(fn):
        raise ExplorationLoadError(
            f"{signal_ref} does not define events(frame, params). An "
            "exploration's rule is whole-frame and emits one row per event; "
            "generate() is the engine's per-day signature and is not accepted "
            "here.")
    return fn


def make_exploration_context(
        exploration_dir: Path | str, provider: DataProvider,
        cache: BarCache | None = None,
        results_root: Path | str = Path("results"),
        root: Path | str = ".",
        data_hash_value: str | None = None,
        timestamp: str | None = None,
        aux_symbols: tuple[str, ...] = (),
        aux_provider: DataProvider | None = None,
        synthetic: bool = False) -> ExplorationContext:
    """Load an exploration and prepare its data into an ExplorationContext.

    The sibling of make_context, and the reason it is a sibling rather than a
    branch: make_context is on the path of every committed result,
    so a conditional inside it is a new way for a strategy run to take an
    unintended branch. The two share exactly one thing — _prepare — so there
    is one producer of a prepared frame and not two.

    chiruta.engine.engine.load_strategy is never called. Its "must have
    top-level 'spec' and 'engine' sections" refusal is the first thing an
    exploration would meet and it lives in the hash-frozen engine, so the way
    past it is not to reach it.

    The document IS validated against its contract before anything is hashed —
    unlike strategy.yaml, which the engine loads without contract validation.
    Ordering is the point: validating after hashing would let a typo'd key
    reach spec_hash, and spec_hash is the join key every later result is
    found by.

    `synthetic=True` redirects as it does on make_context, and for the same
    reason rather than for symmetry: an exploration's results land under
    `results/{exploration}/` (see chiruta/analyses/_conditions.py), which the
    selectors reach by the identical `Path(results_root, name)` glob — the
    subject being an exploration rather than a strategy changes nothing about
    reachability.
    """
    yaml_path = Path(exploration_dir) / "exploration.yaml"
    if not yaml_path.exists():
        raise ExplorationLoadError(f"missing {yaml_path}")
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ExplorationLoadError(
            f"{yaml_path} must be a mapping (a flat exploration_spec.v1 "
            "document — there is no 'spec'/'engine' split, because there is "
            "no engine)")
    # BEFORE anything is hashed. Raises ContractValidationError listing every
    # violation; additionalProperties:false and required actually refuse here,
    # so a typo'd key is caught rather than silently hashed into spec_hash.
    validate_contract(doc, "exploration_spec.v1")
    events = _load_events(doc["signal_ref"], Path(root))
    prepared = _prepare(
        symbol=doc["symbol"], start=doc["dates"]["start"],
        end=doc["dates"]["end"], atr_period=doc["data"]["atr_period"],
        daily_adjustment=doc["data"]["daily_adjustment"], entry_fn=events,
        params=doc.get("params", {}), provider=provider, cache=cache,
        aux_symbols=aux_symbols, aux_provider=aux_provider,
        data_hash_value=data_hash_value)
    # NOTE what is absent: no coverage_scalars call. See make_context above.
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = (synthetic_results_root(results_root) if synthetic
                else Path(results_root))
    return ExplorationContext(
        exploration=doc["name"], spec=doc, params=doc.get("params", {}),
        events=events, frame=prepared.frame,
        results_root=run_root, timestamp=ts,
        engine_sha=guards.compute_engine_hash(),
        spec_hash=guards.spec_hash(doc), data_hash=prepared.data_hash,
        data_coverage=prepared.coverage,
        cache_root=(cache.root if cache is not None else None))
