# firstone

Consolidated home of the finalised trading strategies.

## Finalised strategies

| Strategy | Where | What it is |
|---|---|---|
| BTC perp scalper (v1) | `src/firstone/` | Confluence-scored mean-reversion scalper for BTC perpetual futures, with risk manager, cost-aware backtest engine, and walk-forward validation. Documented below. |
| Max win rate strategy | `strategy.py` | Standalone multi-indicator confluence engine (`MaxWinRateStrategy`): MA/EMA crossovers, RSI, trend and volatility filters, support/resistance-based stops and targets. |
| Indian market strategy | `indian_market_strategy.py` | NSE/BSE-specific variant (`IndianMarketStrategy`) extending the win-rate engine with exchange, sector, and circuit-limit awareness. |

Finalised trade records live in `trades.json`.

---

# BTC perp scalper

BTC perpetual-futures scalper with a walk-forward, self-improving learning loop.

## Honest target profile

A sustained **90% win rate with positive expectancy** on liquid BTC perps is not realistic. Published forensics put sustainable scalper win-rates at 55–65% with R≥1, or 75%+ only with R<0.5 (usually negative after fees). This project targets a realistic stretch of **75–85% WR at small positive expectancy**, with a self-improvement loop that pushes toward the upper end by *vetoing* low-quality setups, not by widening stops.

## Promotion gates

- **v1 → v2 (out-of-sample 60d):** Sharpe > 1.0, expectancy > 0 after fees, WR ≥ 65%, max DD < 10%, ≥150 trades.
- **Paper → real capital (never automated):** ≥200 paper trades, Sharpe > 1.5, WR ≥ 70%, max DD < 8%. Human review required.

## Quickstart

```bash
pip install -e .[dev]
firstone fetch --symbol BTC_USDT-PERP --interval 5m --days 365
firstone backtest --config configs/scalper_v1.yaml
firstone report
pytest -q
```

## Layout

- `src/firstone/data/` — Crypto.com client + Parquet OHLCV cache
- `src/firstone/features/` — VWAP-z, ATR, EMA, Keltner, RSI, session
- `src/firstone/strategy/scalper.py` — confluence-scored mean-reversion entries
- `src/firstone/risk/manager.py` — vol-targeted sizing, stops, kill switches
- `src/firstone/backtest/` — engine, walk-forward (with purge+embargo), realistic fees
- `src/firstone/journal/` — strict entry-vs-outcome schema (prevents label leakage)
- `src/firstone/learner/` — *(v2)* Optuna optimizer, journal miner, drift monitor
- `src/firstone/live/` — *(v3)* paper trading via Crypto.com MCP

## Guardrails

- Backtester models fees + slippage from day one (taker ~5–10 bps roundtrip on Crypto.com perps).
- Walk-forward uses purge + embargo equal to time-stop horizon.
- Optimizer objective is expectancy with a WR ≥ 75% **constraint** and a fold-stability penalty — never raw WR.
- Veto classifier trains only on entry-time features (schema-enforced).
- No leverage above 3x in any config. Paper trading only — no real-capital execution wired.
