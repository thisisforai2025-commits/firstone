"""Pure-pandas technical features. No look-ahead — every value at row i
uses only rows ≤ i."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(s: pd.Series, period: int = 14) -> pd.Series:
    delta = s.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    rs_up = up.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs_dn = down.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = rs_up / rs_dn.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def rolling_vwap(df: pd.DataFrame, window: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = (tp * df["volume"]).rolling(window, min_periods=window).sum()
    vv = df["volume"].rolling(window, min_periods=window).sum()
    return pv / vv.replace(0.0, np.nan)


def vwap_zscore(df: pd.DataFrame, window: int) -> pd.Series:
    vw = rolling_vwap(df, window)
    diff = df["close"] - vw
    std = diff.rolling(window, min_periods=window).std(ddof=0)
    return diff / std.replace(0.0, np.nan)


def keltner(df: pd.DataFrame, ema_period: int, mult: float, atr_period: int = 14) -> pd.DataFrame:
    mid = ema(df["close"], ema_period)
    rng = atr(df, atr_period) * mult
    return pd.DataFrame({"kc_mid": mid, "kc_upper": mid + rng, "kc_lower": mid - rng})


def bollinger(s: pd.Series, period: int, mult: float) -> pd.DataFrame:
    mid = s.rolling(period, min_periods=period).mean()
    std = s.rolling(period, min_periods=period).std(ddof=0)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": mid + mult * std, "bb_lower": mid - mult * std})


def ema_slope(s: pd.Series, period: int, lookback: int = 5) -> pd.Series:
    e = ema(s, period)
    return (e - e.shift(lookback)) / (e.shift(lookback).abs() + 1e-12) / lookback


def add_session(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["ts"], utc=True)
    out["hour_utc"] = ts.dt.hour.astype("int16")
    out["dow"] = ts.dt.dayofweek.astype("int16")
    return out


def build_feature_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach all features used by the scalper. Drops warmup rows."""
    f = cfg["features"]
    out = df.copy()
    out["atr"] = atr(out, f["atr_period"])
    out["vwap_z"] = vwap_zscore(out, f["z_lookback"])
    kc = keltner(out, f["keltner_ema"], f["keltner_mult"], f["atr_period"])
    out = pd.concat([out, kc], axis=1)
    bb = bollinger(out["close"], f["bb_period"], f["bb_mult"])
    out = pd.concat([out, bb], axis=1)
    out["rsi_fast"] = rsi(out["close"], f["rsi_fast"])
    out["rsi_slow"] = rsi(out["close"], f["rsi_slow"])
    # Distance to Keltner mid in ATR units.
    out["kc_dist_atr"] = (out["close"] - out["kc_mid"]) / out["atr"].replace(0.0, np.nan)
    # HTF trend slope: EMA-on-close slope serves as a proxy on the same frame.
    out["htf_slope"] = ema_slope(out["close"], f["htf_ema_period"])
    out = add_session(out)
    return out.dropna().reset_index(drop=True)
