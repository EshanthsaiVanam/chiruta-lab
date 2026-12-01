"""Tests for the vix condition capability + CBOE transport (all offline)."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.data.vix import VixProvider, parse_vix_csv
from chiruta.analyses.vix import THRESHOLD_KEYS, vix_conditions
from chiruta.contracts.loader import validate
from chiruta.engine.data import BAR_COLUMNS, SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# Same widened window as the trend tests (~49 IS business days).
VIX_DOC = copy.deepcopy(STRATEGY_DOC)
VIX_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                            "end": "2026-01-13"}


class StubVixProvider:
    """Deterministic 1D 'VIX' bars in BAR_COLUMNS shape. Closes cycle
    through all five fixed-threshold buckets with sign-varying deltas;
    +i*0.01 keeps every value unique so decile qcut edges never collapse."""

    name = "stubvix"
    BASE = [12.0, 14.0, 17.0, 19.0, 22.0, 24.0, 27.0, 29.0, 33.0, 36.0]

    def fetch_bars(self, symbol, timeframe, start_date, end_date,
                   adjustment="raw"):
        assert symbol == "VIX" and timeframe == "1D"
        days = pd.bdate_range(pd.Timestamp(start_date),
                              pd.Timestamp(end_date) - pd.Timedelta(days=1))
        close = [self.BASE[i % 10] + i * 0.01 for i in range(len(days))]
        return pd.DataFrame({"caldt": days, "open": close, "high": close,
                             "low": close, "close": close,
                             "volume": [0] * len(days)})


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vix")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(VIX_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000",
                        aux_symbols=("VIX",), aux_provider=StubVixProvider())


def test_vix_capability(ctx):
    registry = discover()
    assert registry["vix"].category == "condition"
    assert registry["vix"].stage == "conditions"
    assert registry["vix"].requires == ("VIX",)

    result = run_capability("vix", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "vix"
    assert result["metrics"]["n_trades"] >= 25, "synthetic run should trade"

    outdir = Path(ctx.results_root) / "ORB_SYN" / "vix" / "20260713_000000"
    for fname in ("01_vix_quintiles.png", "02_vix_deciles.png",
                  "03_vix_thresholds.png", "04_vix_delta_quintiles.png",
                  "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    bins_by_prefix = (("vix_", [f"q{i}" for i in range(1, 6)]
                       + [f"d{i}" for i in range(1, 11)]
                       + list(THRESHOLD_KEYS.values())),
                      ("vix_delta_", [f"q{i}" for i in range(1, 6)]))
    for prefix, bins in bins_by_prefix:
        for b in bins:
            assert f"{prefix}{b}_mean_pnl_r" in result["metrics"], (prefix, b)
            assert f"{prefix}{b}_count" in result["metrics"], (prefix, b)

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_vix_conditions_match_hand_computation(ctx):
    conds = vix_conditions(ctx.aux["VIX"])
    close = ctx.aux["VIX"]["close"]
    assert len(conds) == len(close) > 25
    assert pd.isna(conds["VIX_prev"].iloc[0])
    assert pd.isna(conds["vix_delta_prev"].iloc[0])
    assert conds["VIX_prev"].iloc[1] == pytest.approx(close.iloc[0])
    assert pd.isna(conds["vix_delta_prev"].iloc[1])
    for i in range(2, len(close)):
        # VIX_prev uses the close of day t-1 only
        assert conds["VIX_prev"].iloc[i] == pytest.approx(
            close.iloc[i - 1], rel=1e-12)
        # vix_delta_prev uses closes of days t-1 and t-2 only
        assert conds["vix_delta_prev"].iloc[i] == pytest.approx(
            close.iloc[i - 1] - close.iloc[i - 2], rel=1e-12)


def test_vix_conditions_ignore_same_day_vix(ctx):
    """Conditions must use prior-day VIX, never same-day."""
    base = vix_conditions(ctx.aux["VIX"])
    close = ctx.aux["VIX"]["close"]

    # Garbling the LAST day's VIX changes nothing: its own row uses only
    # t-1/t-2, and earlier rows cannot see the future.
    tampered = ctx.aux["VIX"].copy()
    tampered.loc[tampered.index[-1], "close"] *= 10.0
    pd.testing.assert_frame_equal(vix_conditions(tampered), base)

    # Garbling a mid-series day k leaves row k itself unchanged...
    k = 10
    tampered_k = ctx.aux["VIX"].copy()
    tampered_k.loc[tampered_k.index[k], "close"] *= 10.0
    row = vix_conditions(tampered_k).iloc[k]
    assert row["VIX_prev"] == pytest.approx(base["VIX_prev"].iloc[k])
    assert row["vix_delta_prev"] == pytest.approx(
        base["vix_delta_prev"].iloc[k])
    # ...and the untampered value is explicitly yesterday's VIX, not today's.
    assert base["VIX_prev"].iloc[k] == pytest.approx(close.iloc[k - 1])
    assert base["VIX_prev"].iloc[k] != pytest.approx(close.iloc[k])


CANNED_CSV = ("DATE,OPEN,HIGH,LOW,CLOSE\n"
              "01/03/2020,15.01,16.20,13.54,14.02\n"
              "01/02/2020,13.46,14.02,13.13,13.78\n"
              "01/06/2020,15.45,16.39,15.10,13.85\n"
              "01/07/2020,14.15,14.55,13.50,13.79\n"
              "01/08/2020,14.40,15.24,13.60,13.45\n")


def test_parse_vix_csv():
    bars = parse_vix_csv(CANNED_CSV)
    assert list(bars.columns) == list(BAR_COLUMNS)
    assert str(bars["caldt"].dtype) == "datetime64[ns]"
    # out-of-order input rows come back sorted ascending
    assert bars["caldt"].is_monotonic_increasing
    assert bars["caldt"].iloc[0] == pd.Timestamp("2020-01-02")
    assert bars["close"].tolist() == [13.78, 14.02, 13.85, 13.79, 13.45]
    assert (bars["volume"] == 0).all()

    with pytest.raises(ValueError, match="missing columns"):
        parse_vix_csv("DATE,OPEN,HIGH,LOW\n01/02/2020,1,2,0.5\n")


def test_vix_provider_slices_range(monkeypatch):
    class _Resp:
        text = CANNED_CSV

        def raise_for_status(self):
            pass

    import chiruta.data.vix as vix_data
    monkeypatch.setattr(vix_data.requests, "get",
                        lambda url, timeout: _Resp())

    bars = VixProvider().fetch_bars("VIX", "1D", "2020-01-03", "2020-01-08")
    # [start, end): 03 and 06/07 in, 02 and 08 out
    assert bars["caldt"].tolist() == [pd.Timestamp("2020-01-03"),
                                      pd.Timestamp("2020-01-06"),
                                      pd.Timestamp("2020-01-07")]

    with pytest.raises(ValueError, match="only 'VIX'"):
        VixProvider().fetch_bars("SPY", "1D", "2020-01-01", "2020-01-08")
    with pytest.raises(ValueError, match="only 1D"):
        VixProvider().fetch_bars("VIX", "1Min", "2020-01-01", "2020-01-08")


def test_vix_missing_aux(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vix_noaux")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    ctx2 = make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")
    with pytest.raises(ValueError, match=r"aux\['VIX'\]"):
        get("vix").fn(ctx2)
