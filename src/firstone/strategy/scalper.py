"""VWAP-z mean-reversion scalper with confluence scoring + HTF/session gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LONG, SHORT, FLAT = 1, -1, 0


@dataclass
class Signal:
    direction: int          # 1 long, -1 short, 0 flat
    confluence: int         # number of tie-breakers passed (0..3)
    reason: str


def _confluence_long(row: pd.Series, cfg: dict) -> int:
    e = cfg["entry"]
    votes = 0
    # CVD/oscillator confirmation: RSI(2) extreme low.
    if row["rsi_fast"] <= e["rsi_fast_long_max"]:
        votes += 1
    # Price below lower Bollinger.
    if row["close"] <= row["bb_lower"]:
        votes += 1
    # Sufficiently below Keltner mid in ATR units (chop filter).
    if row["kc_dist_atr"] <= -1.0:
        votes += 1
    return votes


def _confluence_short(row: pd.Series, cfg: dict) -> int:
    e = cfg["entry"]
    votes = 0
    if row["rsi_fast"] >= e["rsi_fast_short_min"]:
        votes += 1
    if row["close"] >= row["bb_upper"]:
        votes += 1
    if row["kc_dist_atr"] >= 1.0:
        votes += 1
    return votes


def _gates_pass(row: pd.Series, side: int, cfg: dict) -> bool:
    g = cfg["gates"]
    if g.get("use_htf_trend", True):
        # Skip fades against a strong trend (slope magnitude too large).
        if abs(float(row["htf_slope"])) > g["htf_slope_max_abs"]:
            return False
    if g.get("use_session_table", True):
        blocked = set(g.get("blocked_hours_utc") or [])
        if int(row["hour_utc"]) in blocked:
            return False
    return True


def generate_signals(features: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return ``features`` with added columns: signal, confluence, reason.

    A row is a long candidate when vwap_z <= -z_entry and a candle rejection
    (close > open) is present; symmetric for shorts. Only emits when
    confluence >= min_confluence and all hard gates pass.
    """
    e = cfg["entry"]
    z_entry = float(e["z_entry"])
    min_conf = int(e["min_confluence"])

    z = features["vwap_z"].to_numpy()
    open_ = features["open"].to_numpy()
    close_ = features["close"].to_numpy()

    is_long_cond = (z <= -z_entry) & (close_ > open_)
    is_short_cond = (z >= z_entry) & (close_ < open_)

    direction = np.zeros(len(features), dtype="int8")
    confluence = np.zeros(len(features), dtype="int8")
    reasons = np.empty(len(features), dtype=object)
    reasons[:] = ""

    rows = features.to_dict("records")
    for i, row in enumerate(rows):
        if is_long_cond[i]:
            c = _confluence_long(pd.Series(row), cfg)
            if c >= min_conf and _gates_pass(pd.Series(row), LONG, cfg):
                direction[i] = LONG
                confluence[i] = c
                reasons[i] = "vwap_z_long"
        elif is_short_cond[i]:
            c = _confluence_short(pd.Series(row), cfg)
            if c >= min_conf and _gates_pass(pd.Series(row), SHORT, cfg):
                direction[i] = SHORT
                confluence[i] = c
                reasons[i] = "vwap_z_short"

    out = features.copy()
    out["signal"] = direction
    out["confluence"] = confluence
    out["reason"] = reasons
    return out
