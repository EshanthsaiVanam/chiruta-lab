"""The backtest RunResult records which spread model ran, and ONLY when the
spec declares one. A spec that
declares nothing gets byte-for-byte the metrics it got before, plus (since
v0.1.2) the `cost_scope_note` sentence every backtest carries."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import yaml

from chiruta.analyses import make_context, run_capability
from chiruta.analyses.backtest import COST_SCOPE, cost_scope_note
from chiruta.engine.data import SyntheticProvider
from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]


def _backtest(tmp_path, engine_extra):
    doc = copy.deepcopy(STRATEGY_DOC)
    doc["engine"].update(engine_extra)
    strategy_dir = tmp_path / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                encoding="utf-8")
    ctx = make_context(strategy_dir, SyntheticProvider(seed=42),
                       results_root=tmp_path / "results", root=REPO_ROOT,
                       timestamp="20260921_000000")
    return run_capability("backtest", ctx)["metrics"]


def test_a_declared_spread_model_is_recorded(tmp_path):
    metrics = _backtest(tmp_path, {"spread_model": "bid_only"})
    assert metrics["engine_spread_model"] == "bid_only"


def test_an_undeclared_spread_model_adds_no_key(tmp_path):
    metrics = _backtest(tmp_path, {})
    assert "engine_spread_model" not in metrics


def test_every_backtest_says_what_its_pnl_contains(tmp_path):
    """v0.1.2: the engine charges no slippage or impact, and under
    bid_only no spread either; the result says so in one sentence."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    declared = _backtest(tmp_path / "a", {"spread_model": "bid_only"})
    undeclared = _backtest(tmp_path / "b", {})
    for m in (declared, undeclared):
        assert m["cost_scope_note"] == COST_SCOPE["bid_only"]
        assert "excludes the bid-ask spread, slippage and market impact" in m["cost_scope_note"]


def test_bid_ask_note_drops_the_spread_but_keeps_slippage_and_impact():
    note = cost_scope_note(SimpleNamespace(ext=SimpleNamespace(spread_model="bid_ask")))
    assert note == COST_SCOPE["bid_ask"]
    assert "includes the declared commission and the fill bar's bid-ask spread" in note
    assert "excludes slippage and market impact" in note
    assert cost_scope_note(SimpleNamespace(ext=None)) == COST_SCOPE["bid_only"]
