"""Rolling walk-forward with purge + embargo.

Train window and test window are disjoint, with a gap (embargo) of at least
the time-stop horizon so overlapping trade windows don't leak. v1 returns
fold splits only; v2 (learner) will plug an optimizer into each fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    train: pd.DataFrame
    test: pd.DataFrame
    train_range: tuple[pd.Timestamp, pd.Timestamp]
    test_range: tuple[pd.Timestamp, pd.Timestamp]


def split(
    df: pd.DataFrame,
    train_days: int = 90,
    test_days: int = 14,
    embargo_bars: int = 12,
    bar_minutes: int = 5,
) -> list[Fold]:
    """Yield rolling folds. ``df`` must contain ts as a UTC tz-aware column."""
    if df.empty:
        return []
    ts = pd.to_datetime(df["ts"], utc=True)
    start = ts.iloc[0]
    end = ts.iloc[-1]

    folds: list[Fold] = []
    train_td = pd.Timedelta(days=train_days)
    test_td = pd.Timedelta(days=test_days)
    embargo_td = pd.Timedelta(minutes=embargo_bars * bar_minutes)

    cursor = start
    while cursor + train_td + embargo_td + test_td <= end:
        train_start = cursor
        train_end = cursor + train_td
        test_start = train_end + embargo_td
        test_end = test_start + test_td

        train_mask = (ts >= train_start) & (ts < train_end)
        test_mask = (ts >= test_start) & (ts < test_end)
        folds.append(Fold(
            train=df.loc[train_mask].reset_index(drop=True),
            test=df.loc[test_mask].reset_index(drop=True),
            train_range=(train_start, train_end),
            test_range=(test_start, test_end),
        ))
        cursor = cursor + test_td   # step by test_days
    return folds


def holdout_split(df: pd.DataFrame, holdout_days: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the last ``holdout_days`` for one-shot out-of-sample evaluation."""
    if df.empty:
        return df, df
    ts = pd.to_datetime(df["ts"], utc=True)
    cutoff = ts.iloc[-1] - pd.Timedelta(days=holdout_days)
    train = df.loc[ts < cutoff].reset_index(drop=True)
    holdout = df.loc[ts >= cutoff].reset_index(drop=True)
    return train, holdout
