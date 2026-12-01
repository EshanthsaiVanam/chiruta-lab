"""The backtest RunResult records which spread model ran, and ONLY when the
spec declares one. A spec that
declares nothing gets byte-for-byte the metrics it got before."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from chiruta.analyses import make_context, run_capability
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
