"""Position sizing, stop placement, and kill switches.

Sizing is vol-targeted: risk a fixed fraction of equity per trade, with stop
distance set in ATR units. Leverage is capped.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopLevels:
    sl: float
    tp: float
    qty: float           # contract qty (units of base asset)
    notional: float
    risk_dollars: float


def compute_stops(
    side: int,
    entry: float,
    atr: float,
    cfg: dict,
    equity: float,
) -> StopLevels:
    r = cfg["risk"]
    sl_dist = float(r["sl_atr_mult"]) * float(atr)
    tp_dist = float(r["tp_atr_mult"]) * float(atr)
    if side > 0:
        sl = entry - sl_dist
        tp = entry + tp_dist
    else:
        sl = entry + sl_dist
        tp = entry - tp_dist

    risk_dollars = float(r["risk_per_trade"]) * equity
    qty = risk_dollars / sl_dist if sl_dist > 0 else 0.0
    notional = qty * entry
    max_notional = float(r["max_leverage"]) * equity
    if notional > max_notional:
        qty *= max_notional / notional
        notional = max_notional
    return StopLevels(sl=sl, tp=tp, qty=qty, notional=notional, risk_dollars=risk_dollars)


@dataclass
class KillSwitchState:
    daily_realized_r: float = 0.0
    consecutive_losses: int = 0
    cooldown_until_ts: int = 0           # unix ms
    last_trade_day: str = ""

    def on_trade_close(self, realized_r: float, close_ts_ms: int, cfg: dict) -> None:
        day = _utc_day(close_ts_ms)
        if day != self.last_trade_day:
            self.daily_realized_r = 0.0
            self.consecutive_losses = 0
            self.last_trade_day = day
        self.daily_realized_r += realized_r
        if realized_r < 0:
            self.consecutive_losses += 1
            r = cfg["risk"]
            if self.consecutive_losses >= int(r["consec_loss_cooldown"]):
                self.cooldown_until_ts = close_ts_ms + int(r["cooldown_minutes"]) * 60_000
                self.consecutive_losses = 0
        else:
            self.consecutive_losses = 0

    def can_trade(self, now_ts_ms: int, cfg: dict) -> bool:
        day = _utc_day(now_ts_ms)
        if day != self.last_trade_day:
            return True   # new day, reset evaluated at next close
        if now_ts_ms < self.cooldown_until_ts:
            return False
        if self.daily_realized_r <= -float(cfg["risk"]["daily_loss_limit_r"]):
            return False
        return True


def _utc_day(ts_ms: int) -> str:
    import datetime as _dt
    return _dt.datetime.utcfromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")
