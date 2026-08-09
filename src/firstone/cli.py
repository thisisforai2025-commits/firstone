"""firstone CLI: fetch, backtest, report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
import yaml
from rich.console import Console
from rich.table import Table

from firstone.backtest import engine, metrics, walkforward
from firstone.data import cache, cryptocom
from firstone.features.technical import build_feature_frame
from firstone.strategy.scalper import generate_signals

app = typer.Typer(help="BTC perp scalper with walk-forward learning loop.")
console = Console()


def _load_cfg(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


@app.command()
def fetch(
    symbol: str = typer.Option("BTC_USDT-PERP", help="Crypto.com instrument name"),
    interval: str = typer.Option("5m"),
    days: int = typer.Option(365),
) -> None:
    """Backfill OHLCV from Crypto.com and write to Parquet cache."""
    client = cryptocom.CryptoComClient()
    console.log(f"backfilling {symbol} {interval} for {days}d ...")
    df = client.backfill(symbol, interval, days=days)
    if df.empty:
        console.print("[red]no data returned[/red]")
        raise typer.Exit(1)
    path = cache.save(df, symbol, interval)
    console.print(f"[green]wrote {len(df)} rows -> {path}[/green]")


@app.command()
def backtest(
    config: Path = typer.Option(Path("configs/scalper_v1.yaml")),
    holdout_days: int = typer.Option(0, help="Reserve last N days for out-of-sample only"),
    walkforward_fold: bool = typer.Option(False, "--walkforward",
                                          help="Per-fold report (no optimization in v1)"),
    trades_out: Path = typer.Option(Path("artifacts/trades.parquet")),
) -> None:
    """Run the scalper backtest on the cached OHLCV and print a metrics table."""
    cfg = _load_cfg(config)
    df = cache.load(cfg["symbol"], cfg["timeframe"])
    if df.empty:
        console.print("[red]no cached data, run `firstone fetch` first[/red]")
        raise typer.Exit(1)

    if holdout_days > 0:
        in_sample, holdout = walkforward.holdout_split(df, holdout_days=holdout_days)
        console.print(f"in-sample bars: {len(in_sample)}  holdout bars: {len(holdout)}")
        _run_and_print(in_sample, cfg, label="in-sample")
        _run_and_print(holdout, cfg, label="HOLDOUT (touched once)", trades_out=trades_out)
        return

    if walkforward_fold:
        bar_minutes = _bar_minutes(cfg["timeframe"])
        folds = walkforward.split(df, train_days=90, test_days=14,
                                  embargo_bars=int(cfg["risk"]["time_stop_bars"]),
                                  bar_minutes=bar_minutes)
        console.print(f"walk-forward folds: {len(folds)}")
        for k, fold in enumerate(folds):
            _run_and_print(fold.test, cfg, label=f"fold {k}")
        return

    _run_and_print(df, cfg, label="full", trades_out=trades_out)


@app.command()
def report(trades: Path = typer.Option(Path("artifacts/trades.parquet"))) -> None:
    """Re-print metrics from a saved trades parquet."""
    if not trades.exists():
        console.print("[red]no trades file[/red]")
        raise typer.Exit(1)
    df = pd.read_parquet(trades)
    if df.empty:
        console.print("no trades to summarize")
        return
    ec = df.set_index(pd.to_datetime(df["outcome_exit_ts_ms"], unit="ms", utc=True))
    ec = ec["outcome_pnl_dollars"].cumsum() + 10_000.0
    _print_metrics(metrics.summarize(df, ec))


def _run_and_print(df: pd.DataFrame, cfg: dict, *, label: str,
                   trades_out: Path | None = None) -> None:
    feats = build_feature_frame(df, cfg)
    sigs = generate_signals(feats, cfg)
    result = engine.run(sigs, cfg)
    console.rule(label)
    if result.trades.empty:
        console.print("[yellow]no trades produced[/yellow]")
        return
    summary = metrics.summarize(result.trades, result.equity_curve)
    _print_metrics(summary)
    if trades_out is not None:
        trades_out.parent.mkdir(parents=True, exist_ok=True)
        result.trades.to_parquet(trades_out, index=False)
        console.print(f"[dim]trades -> {trades_out}[/dim]")


def _print_metrics(summary: dict) -> None:
    table = Table(show_header=True, header_style="bold")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for k, v in summary.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:,.4f}")
        else:
            table.add_row(k, str(v))
    console.print(table)


def _bar_minutes(interval: str) -> int:
    mapping = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
    if interval not in mapping:
        raise ValueError(f"unsupported interval: {interval}")
    return mapping[interval]


if __name__ == "__main__":
    app()
