"""Backtest: what happens after N consecutive red weekly candles on NIFTY 50.

A weekly candle is built by resampling daily OHLC to week-ending-Friday bars
(Open = first open of the week, High/Low = week extremes, Close = last close).
A candle is "red" when Close < Open.

The study measures forward index returns from the close of the signal week
over several horizons, against the unconditional base rate over the same
sample, plus a random-entry bootstrap to gauge whether the edge is real or an
artifact of the small number of events.
"""

import argparse
import numpy as np
import pandas as pd
from scipy import stats

HORIZONS = [1, 2, 4, 8, 13, 26, 52]
RNG = np.random.default_rng(20260902)


def weekly(daily):
    w = daily.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna()
    w["red"] = w.Close < w.Open
    return w


def streaks(flags):
    """Length of the run of True ending at each row (0 where the row is False)."""
    out = np.zeros(len(flags), dtype=int)
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        out[i] = run
    return pd.Series(out, index=flags.index)


def forward(w, h):
    """Forward %% return over h weeks, plus best/worst excursion along the way."""
    close = w.Close.to_numpy()
    high, low = w.High.to_numpy(), w.Low.to_numpy()
    n = len(w)
    ret = np.full(n, np.nan)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for i in range(n - h):
        base = close[i]
        ret[i] = close[i + h] / base - 1
        mfe[i] = high[i + 1 : i + h + 1].max() / base - 1
        mae[i] = low[i + 1 : i + h + 1].min() / base - 1
    return (
        pd.Series(ret * 100, index=w.index),
        pd.Series(mfe * 100, index=w.index),
        pd.Series(mae * 100, index=w.index),
    )


def describe(x):
    x = x.dropna()
    if len(x) == 0:
        return {}
    return {
        "n": len(x),
        "mean": x.mean(),
        "median": x.median(),
        "stdev": x.std(ddof=1),
        "hit_rate": (x > 0).mean() * 100,
        "worst": x.min(),
        "best": x.max(),
    }


def bootstrap_p(sample_mean, pool, k, iters=20000):
    """P(random k-entry mean >= observed) under random entry dates."""
    pool = pool.dropna().to_numpy()
    if len(pool) == 0 or k == 0:
        return np.nan
    draws = RNG.choice(pool, size=(iters, k), replace=True).mean(axis=1)
    return float((draws >= sample_mean).mean())


def run(w, threshold, label, out_prefix):
    run_len = streaks(w.red)
    all_trig = run_len >= threshold          # every week at/after the run hits N
    first_trig = run_len == threshold        # only the week the run first reaches N

    print(f"\n{'=' * 78}\n{label}\n{'=' * 78}")
    print(f"weekly bars: {len(w)}   {w.index.min().date()} .. {w.index.max().date()}")
    print(f"red weeks: {w.red.sum()} ({w.red.mean() * 100:.1f}%)")
    print(f"signal weeks (streak >= {threshold}): {int(all_trig.sum())}"
          f"   distinct runs (streak == {threshold}): {int(first_trig.sum())}")

    rows, ev_rows = [], []
    for h in HORIZONS:
        ret, mfe, mae = forward(w, h)
        sig = describe(ret[first_trig])
        base = describe(ret)
        if not sig:
            continue
        s = ret[first_trig].dropna()
        b = ret.dropna()
        t, p = stats.ttest_ind(s, b, equal_var=False)
        rows.append({
            "horizon_wk": h,
            "events": sig["n"],
            "sig_mean": sig["mean"],
            "sig_median": sig["median"],
            "sig_hit%": sig["hit_rate"],
            "sig_worst": sig["worst"],
            "sig_best": sig["best"],
            "base_mean": base["mean"],
            "base_median": base["median"],
            "base_hit%": base["hit_rate"],
            "edge_mean": sig["mean"] - base["mean"],
            "welch_p": p,
            "boot_p": bootstrap_p(sig["mean"], ret, sig["n"]),
            "sig_mean_MFE": describe(mfe[first_trig])["mean"],
            "sig_mean_MAE": describe(mae[first_trig])["mean"],
            "base_mean_MAE": describe(mae)["mean"],
        })

    summary = pd.DataFrame(rows).set_index("horizon_wk")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print("\nforward returns from the close of the signal week (%):")
        print(summary.round(2).to_string())

    # per-event detail at every horizon
    ev = pd.DataFrame(index=w.index[first_trig])
    ev["streak_len"] = run_len[first_trig].values
    ev["close"] = w.Close[first_trig].values
    drop = pd.Series(index=w.index, dtype=float)
    for i in range(threshold - 1, len(w)):
        drop.iloc[i] = w.Close.iloc[i] / w.Open.iloc[i - threshold + 1] - 1
    ev["streak_drop%"] = drop[first_trig].values * 100
    for h in HORIZONS:
        ret, _, mae = forward(w, h)
        ev[f"fwd_{h}w%"] = ret[first_trig].values
        if h in (4, 13, 52):
            ev[f"mae_{h}w%"] = mae[first_trig].values
    print(f"\nevents ({len(ev)}):")
    print(ev.round(2).to_string())

    summary.round(4).to_csv(f"results/{out_prefix}_summary.csv")
    ev.round(2).to_csv(f"results/{out_prefix}_events.csv", index_label="week_ending")

    # continuation: does the streak keep going?
    nxt = w.red.shift(-1)[first_trig].dropna()
    print(f"\nnext week also red: {nxt.mean() * 100:.0f}% ({int(nxt.sum())}/{len(nxt)})"
          f"   [unconditional: {w.red.mean() * 100:.0f}%]")
    return summary, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nifty50_daily.csv")
    ap.add_argument("--threshold", type=int, default=5)
    args = ap.parse_args()

    daily = pd.read_csv(args.data, parse_dates=["Date"]).set_index("Date").sort_index()
    w = weekly(daily)

    run(w, args.threshold, f"NIFTY 50 - {args.threshold} consecutive red weekly candles",
        f"red{args.threshold}")

    # context: how the base rate of streaks decays, and the bullish mirror
    print(f"\n{'=' * 78}\nstreak frequency (weeks where a red run of exactly length L ends)\n{'=' * 78}")
    rl = streaks(w.red)
    ends = rl[(rl > 0) & (rl.shift(-1).fillna(0) == 0)]
    print(ends.value_counts().sort_index().to_string())

    print(f"\n{'=' * 78}\nmirror: {args.threshold} consecutive GREEN weeks\n{'=' * 78}")
    g = w.copy()
    g["red"] = ~w.red
    gl = streaks(g.red)
    ft = gl == args.threshold
    rows = []
    for h in HORIZONS:
        ret, _, _ = forward(g, h)
        s, b = describe(ret[ft]), describe(ret)
        if s:
            rows.append({"horizon_wk": h, "events": s["n"], "sig_mean": s["mean"],
                         "sig_hit%": s["hit_rate"], "base_mean": b["mean"],
                         "base_hit%": b["hit_rate"]})
    print(pd.DataFrame(rows).set_index("horizon_wk").round(2).to_string())


if __name__ == "__main__":
    main()
