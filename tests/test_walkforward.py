import pandas as pd

from firstone.backtest.walkforward import holdout_split, split


def _synthetic(days: int, bar_minutes: int = 5) -> pd.DataFrame:
    n = days * 24 * 60 // bar_minutes
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{bar_minutes}min", tz="UTC")
    return pd.DataFrame({"ts": ts, "open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 1.0, "volume": 1.0})


def test_split_produces_disjoint_folds_with_embargo():
    df = _synthetic(days=150)
    folds = split(df, train_days=90, test_days=14, embargo_bars=10, bar_minutes=5)
    assert len(folds) >= 1
    for fold in folds:
        assert fold.train["ts"].max() < fold.test["ts"].min()
        gap = fold.test["ts"].min() - fold.train["ts"].max()
        # Embargo (10 bars * 5min) plus one bar of spacing.
        assert gap >= pd.Timedelta(minutes=10 * 5)


def test_split_returns_empty_when_insufficient_history():
    df = _synthetic(days=30)
    folds = split(df, train_days=90, test_days=14, embargo_bars=10, bar_minutes=5)
    assert folds == []


def test_holdout_split_partitions_correctly():
    df = _synthetic(days=120)
    train, hold = holdout_split(df, holdout_days=60)
    assert not train.empty and not hold.empty
    assert train["ts"].max() < hold["ts"].min()
    assert (hold["ts"].max() - hold["ts"].min()) <= pd.Timedelta(days=60)
