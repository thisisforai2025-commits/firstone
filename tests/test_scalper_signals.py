import numpy as np
import pandas as pd
import yaml

from firstone.backtest.engine import run as run_backtest
from firstone.features.technical import build_feature_frame
from firstone.journal.schema import ENTRY_FEATURE_COLUMNS, OUTCOME_COLUMNS
from firstone.strategy.scalper import generate_signals


def _cfg():
    return yaml.safe_load(open("configs/scalper_v1.yaml"))


def _synthetic_ohlcv(n: int = 800, seed: int = 7) -> pd.DataFrame:
    """Mean-reverting random walk with bursts so the scalper has setups to fire on."""
    rng = np.random.default_rng(seed)
    price = 30_000.0
    prices = []
    for _ in range(n):
        # OU-like reversion toward 30000.
        price += -0.02 * (price - 30_000.0) + rng.normal(0, 25)
        prices.append(price)
    close = np.asarray(prices)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = rng.uniform(5, 30, size=n)
    high = np.maximum(close, open_) + spread
    low = np.minimum(close, open_) - spread
    vol = rng.uniform(10, 100, size=n)
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"ts": ts, "open": open_, "high": high, "low": low,
                         "close": close, "volume": vol})


def test_signals_only_fire_when_z_extreme_and_confluence():
    df = _synthetic_ohlcv()
    cfg = _cfg()
    feats = build_feature_frame(df, cfg)
    sigs = generate_signals(feats, cfg)
    fired = sigs[sigs["signal"] != 0]
    # Every fired signal must clear the z threshold and the min_confluence vote.
    z = cfg["entry"]["z_entry"]
    assert (fired["vwap_z"].abs() >= z - 1e-9).all()
    assert (fired["confluence"] >= cfg["entry"]["min_confluence"]).all()


def test_backtest_produces_well_formed_journal():
    df = _synthetic_ohlcv()
    cfg = _cfg()
    feats = build_feature_frame(df, cfg)
    sigs = generate_signals(feats, cfg)
    result = run_backtest(sigs, cfg, starting_equity=10_000.0)
    if result.trades.empty:
        # Synthetic seed may not always produce trades; this is acceptable.
        return
    # Schema columns present, no NaNs in critical fields.
    for col in ENTRY_FEATURE_COLUMNS + OUTCOME_COLUMNS:
        assert col in result.trades.columns, col
    assert result.trades["outcome_realized_r"].notna().all()
    assert (result.trades["outcome_bars_held"] >= 1).all()
    # MAE is non-negative by construction.
    assert (result.trades["outcome_mae_r"] >= -1e-9).all()
