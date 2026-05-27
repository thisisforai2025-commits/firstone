"""Event-driven backtester.

Single-position-at-a-time. On a signal bar, enter at next bar's open (no
look-ahead). Exit on hard SL, hard TP, time-stop, or kill-switch. Per-bar fills
are simulated optimistically against H/L of the next bars while accounting for
slippage and fees from ``costs.py``. MAE/MFE recorded in R units.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from firstone.backtest.costs import CostModel, from_config
from firstone.journal.schema import EntryFeatures, JournalEntry, Outcome
from firstone.risk.manager import KillSwitchState, compute_stops


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.Series
    final_equity: float


def run(signals: pd.DataFrame, cfg: dict, starting_equity: float = 10_000.0) -> BacktestResult:
    costs = from_config(cfg)
    time_stop_bars = int(cfg["risk"]["time_stop_bars"])
    symbol = cfg.get("symbol", "BTC_USDT-PERP")

    ks = KillSwitchState()
    equity = starting_equity
    trades: list[dict] = []
    equity_points: list[tuple[pd.Timestamp, float]] = []

    n = len(signals)
    open_ = signals["open"].to_numpy()
    high = signals["high"].to_numpy()
    low = signals["low"].to_numpy()
    close = signals["close"].to_numpy()
    ts = signals["ts"].tolist()
    side_arr = signals["signal"].to_numpy()
    atr_arr = signals["atr"].to_numpy()

    in_position = False
    pos_side = 0
    entry_price = 0.0
    entry_idx = 0
    sl_px = 0.0
    tp_px = 0.0
    qty = 0.0
    entry_features: EntryFeatures | None = None
    risk_dollars_at_entry = 0.0
    run_mae = 0.0
    run_mfe = 0.0

    i = 0
    while i < n:
        ts_ms = int(ts[i].timestamp() * 1000)
        if not in_position:
            sig = int(side_arr[i])
            if sig != 0 and ks.can_trade(ts_ms, cfg) and i + 1 < n:
                # Enter at next bar's open, slippage-adjusted.
                next_open = float(open_[i + 1])
                raw_entry = costs.apply_entry(next_open, sig)
                stops = compute_stops(sig, raw_entry, float(atr_arr[i]), cfg, equity)
                if stops.qty > 0 and stops.sl != raw_entry:
                    pos_side = sig
                    entry_price = raw_entry
                    qty = stops.qty
                    sl_px = stops.sl
                    tp_px = stops.tp
                    entry_idx = i + 1
                    risk_dollars_at_entry = stops.risk_dollars
                    run_mae = 0.0
                    run_mfe = 0.0
                    # Charge entry fee.
                    equity -= costs.fee_dollars(qty * entry_price)
                    in_position = True
                    row = signals.iloc[i]
                    entry_features = EntryFeatures(
                        ts_ms=int(ts[i + 1].timestamp() * 1000),
                        symbol=symbol, side=pos_side, entry_price=entry_price,
                        atr=float(atr_arr[i]),
                        vwap_z=float(row["vwap_z"]),
                        rsi_fast=float(row["rsi_fast"]),
                        rsi_slow=float(row["rsi_slow"]),
                        kc_dist_atr=float(row["kc_dist_atr"]),
                        htf_slope=float(row["htf_slope"]),
                        hour_utc=int(row["hour_utc"]),
                        dow=int(row["dow"]),
                        confluence=int(row["confluence"]),
                        reason=str(row["reason"]),
                    )
                    i += 2
                    continue
            i += 1
            continue

        # In a position — scan forward bar by bar until exit.
        bar_high = float(high[i])
        bar_low = float(low[i])
        bars_held = i - entry_idx + 1

        # Track MAE/MFE in R units. R = |entry - sl|.
        r_unit = abs(entry_price - sl_px)
        if pos_side > 0:
            mae_price = bar_low
            mfe_price = bar_high
        else:
            mae_price = bar_high
            mfe_price = bar_low
        adverse = (entry_price - mae_price) if pos_side > 0 else (mae_price - entry_price)
        favor = (mfe_price - entry_price) if pos_side > 0 else (entry_price - mfe_price)
        run_mae = max(run_mae, max(0.0, adverse))
        run_mfe = max(run_mfe, max(0.0, favor))

        exit_reason: str | None = None
        exit_px = 0.0

        # Stops: assume pessimistic order (SL before TP within a bar).
        if pos_side > 0:
            if bar_low <= sl_px:
                exit_reason, exit_px = "sl", sl_px
            elif bar_high >= tp_px:
                exit_reason, exit_px = "tp", tp_px
        else:
            if bar_high >= sl_px:
                exit_reason, exit_px = "sl", sl_px
            elif bar_low <= tp_px:
                exit_reason, exit_px = "tp", tp_px

        if exit_reason is None and bars_held >= time_stop_bars:
            exit_reason, exit_px = "time", float(close[i])

        if exit_reason is not None:
            adj_exit = costs.apply_exit(exit_px, pos_side)
            pnl = (adj_exit - entry_price) * qty * pos_side
            equity -= costs.fee_dollars(qty * adj_exit)  # exit fee
            equity += pnl
            realized_r = pnl / risk_dollars_at_entry if risk_dollars_at_entry > 0 else 0.0
            mae_r = run_mae / r_unit if r_unit > 0 else 0.0
            mfe_r = run_mfe / r_unit if r_unit > 0 else 0.0
            ks.on_trade_close(realized_r, int(ts[i].timestamp() * 1000), cfg)
            outcome = Outcome(
                exit_ts_ms=int(ts[i].timestamp() * 1000),
                exit_price=adj_exit, realized_r=realized_r, pnl_dollars=pnl,
                mae_r=mae_r, mfe_r=mfe_r, bars_held=bars_held, exit_reason=exit_reason,
            )
            assert entry_features is not None
            trades.append(JournalEntry(entry=entry_features, outcome=outcome).flat_dict())
            equity_points.append((ts[i], equity))
            in_position = False
            pos_side = 0
            entry_features = None
        i += 1

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    if equity_points:
        ec = pd.Series({t: v for t, v in equity_points}).sort_index()
    else:
        ec = pd.Series(dtype="float64")
    return BacktestResult(trades=trades_df, equity_curve=ec, final_equity=equity)
