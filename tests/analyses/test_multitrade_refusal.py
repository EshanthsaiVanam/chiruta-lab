"""The seven capabilities that count `in_trade` REFUSE a spec declaring
multi-trade days.

`in_trade` is a 0/1 per-day flag, so every one of those counts is a count of
TRADING DAYS. For a spec declaring `one_trade_per_day: false` the "trade
count" label on it is false, and a refusal is required rather than a wrong
number.

THE A2 CONTEXT IS BUILT THROUGH THE REAL PRODUCER. `make_context` ->
`engine.load_strategy` -> `build_config` -> `execution.build_extensions`
fills `EngineConfig.ext`, so the predicate under test is exercised against the
object the engine itself builds, never a stub of it.
"""
import copy
from pathlib import Path

import pytest
import yaml

from chiruta.analyses import make_context, run_capability
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The cap this file's A2 spec declares. Quoted back by every refusal message,
#: so the test can prove the number came from the spec and not from a literal.
CAP = 3


def _context(tmp_path_factory, name: str, engine_extra: dict):
    tmp = tmp_path_factory.mktemp(name)
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    doc = copy.deepcopy(STRATEGY_DOC)
    doc["engine"] = {**doc["engine"], **engine_extra}
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


@pytest.fixture(scope="module")
def a2_ctx(tmp_path_factory):
    """A spec that DOES declare multi-trade days."""
    return _context(tmp_path_factory, "a2",
                    {"one_trade_per_day": False, "max_trades_per_day": CAP})


@pytest.fixture(scope="module")
def default_ctx(tmp_path_factory):
    """The standard one-trade-per-day spec — the default path, unmoved."""
    return _context(tmp_path_factory, "default", {})


def test_declares_multi_trade_reads_the_engine_extension(a2_ctx, default_ctx):
    """The predicate reads EngineConfig.ext, which engine/execution built from
    the engine section — not a re-parse of strategy.yaml."""
    from chiruta.analyses._multitrade import declares_multi_trade

    assert a2_ctx.config.ext is not None
    assert a2_ctx.config.ext.max_trades_per_day == CAP
    assert declares_multi_trade(a2_ctx.config) is True

    assert default_ctx.config.ext is None
    assert declares_multi_trade(default_ctx.config) is False


def test_a_default_spec_is_never_refused(default_ctx):
    """DEFAULT BEHAVIOUR DOES NOT MOVE. The guard is a no-op for any spec that
    does not declare the two A2 keys, which today is every spec in the repo."""
    from chiruta.analyses._multitrade import refuse_if_multi_trade

    assert refuse_if_multi_trade(default_ctx.config, "backtest",
                                 "it counts something") is None
    result = run_capability("backtest", default_ctx)
    assert result["status"] == "pass"
    assert result["metrics"]["n_trades"] >= 0


def _assert_refusal(excinfo, site: str):
    """Every refusal names who refused, quotes the cap READ FROM THE SPEC, and
    says plainly why — and does not claim the capability is unsupported."""
    message = str(excinfo.value)
    assert message.startswith(f"{site} refuses this spec")
    assert f"`max_trades_per_day: {CAP}`" in message
    assert "TRADING DAYS, not trades" in message
    assert f"not a claim that {site} is unsupported in general" in message
    assert "n_trades_day" in message


def test_backtest_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/backtest.py reports n_trades as results["in_trade"].sum()."""
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        run_capability("backtest", a2_ctx)
    _assert_refusal(excinfo, "backtest")
    # Refused BEFORE any artifact: the run folder was never created.
    assert not (Path(a2_ctx.results_root) / a2_ctx.strategy / "backtest").exists()


def test_param_sweep_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/param_sweep.py gives every sweep row an n_trades of
    results["in_trade"].sum()."""
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        run_capability("param_sweep", a2_ctx)
    _assert_refusal(excinfo, "param_sweep")
    # Refused BEFORE condition_out_dir and before the no-params decline: a
    # decline envelope would be a served answer, and this is a refusal.
    assert not (Path(a2_ctx.results_root) / a2_ctx.strategy
                / "param_sweep").exists()


def test_sensitivity_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/sensitivity.py gives every sweep row an n_trades of
    results["in_trade"].sum(), including the cost_1x_n_trades that the
    report renders as "Trades (base run)"."""
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        run_capability("sensitivity", a2_ctx)
    _assert_refusal(excinfo, "sensitivity")


def test_sharpe_ci_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/sharpe_ci.py reports n_trades as in_trade.sum() over the
    recorded backtest results.csv, and prints it beside "Trades in that
    window". The refusal precedes find_results_csv, so no recorded run is
    needed to reach it."""
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        run_capability("sharpe_ci", a2_ctx)
    _assert_refusal(excinfo, "sharpe_ci")


def test_combined_n_trades_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/_conditions.py sums in_trade over the IS and OOS
    results.csv files to produce the combined trade count the trade-count disclosure rule quotes.

    The guard sits in the HELPER, the single site every count passes through,
    so its callers (montecarlo, propfirm) inherit the refusal at the point
    they ask for the count rather than each re-deciding. The paths below do
    not exist: the refusal must precede the read.
    """
    from chiruta.analyses._conditions import combined_n_trades
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        combined_n_trades("no_such_is.csv", "no_such_oos.csv",
                          config=a2_ctx.config)
    _assert_refusal(excinfo, "analyses._conditions.combined_n_trades")


def test_combined_n_trades_still_counts_for_a_default_spec(default_ctx,
                                                           tmp_path):
    """DEFAULT UNMOVED: the added parameter changes no arithmetic."""
    import pandas as pd

    from chiruta.analyses._conditions import combined_n_trades

    is_csv, oos_csv = tmp_path / "is.csv", tmp_path / "oos.csv"
    pd.DataFrame({"in_trade": [1, 0, 1]}).to_csv(is_csv, index=False)
    pd.DataFrame({"in_trade": [1, 1]}).to_csv(oos_csv, index=False)
    assert combined_n_trades(is_csv, oos_csv,
                             config=default_ctx.config) == 4


def test_cpcv_refuses_a_multi_trade_spec(a2_ctx):
    """chiruta/analyses/cpcv.py selects the sizing population with
    results["in_trade"] == 1 -- one row per trading day, carrying only the
    day's FIRST trade's shares and the day's MAXIMUM margin_pct. The refusal precedes cpcv's own entry_type refusal, which is
    a different objection about a different spec."""
    from chiruta.analyses._multitrade import MultiTradeUnsupportedError

    with pytest.raises(MultiTradeUnsupportedError) as excinfo:
        run_capability("cpcv", a2_ctx)
    _assert_refusal(excinfo, "cpcv")
