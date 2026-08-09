"""Performance metrics. All operate on the trade DataFrame produced by engine.run."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(trades: pd.DataFrame, equity_curve: pd.Series,
              starting_equity: float = 10_000.0) -> dict:
    if trades.empty:
        return {"n_trades": 0}

    r = trades["outcome_realized_r"].to_numpy()
    pnl = trades["outcome_pnl_dollars"].to_numpy()
    mae = trades["outcome_mae_r"].to_numpy()
    mfe = trades["outcome_mfe_r"].to_numpy()
    wins = r > 0

    n = len(r)
    win_rate = float(wins.mean())
    avg_win_r = float(r[wins].mean()) if wins.any() else 0.0
    avg_loss_r = float(r[~wins].mean()) if (~wins).any() else 0.0
    expectancy_r = float(r.mean())

    # Sharpe on per-trade R, annualized by avg trades/day * 365 (rough).
    if equity_curve.size >= 2:
        days = (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / 86_400.0
        trades_per_day = n / max(days, 1.0)
    else:
        trades_per_day = 0.0
    if r.std(ddof=1) > 0 and trades_per_day > 0:
        sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(trades_per_day * 365))
    else:
        sharpe = 0.0

    final_equity = float(equity_curve.iloc[-1]) if equity_curve.size else starting_equity
    total_return = final_equity / starting_equity - 1.0

    # Max drawdown on equity curve.
    if equity_curve.size:
        peak = equity_curve.cummax()
        dd = (equity_curve - peak) / peak
        max_dd = float(dd.min())
    else:
        max_dd = 0.0

    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    return {
        "n_trades": int(n),
        "win_rate": win_rate,
        "expectancy_r": expectancy_r,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "profit_factor": profit_factor,
        "sharpe_annualized": sharpe,
        "max_drawdown": max_dd,
        "total_return": total_return,
        "final_equity": final_equity,
        "mae_r_p50": float(np.percentile(mae, 50)),
        "mae_r_p95": float(np.percentile(mae, 95)),
        "mfe_r_p50": float(np.percentile(mfe, 50)),
        "trades_per_day": trades_per_day,
    }
