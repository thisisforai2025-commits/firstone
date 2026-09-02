"""Robustness of the 5-red-week result: does it survive changes to the
candle definition, the streak length, the week-ending convention, and the
sample period?"""

import numpy as np
import pandas as pd
from backtest import weekly, streaks, forward, describe, bootstrap_p

HORIZONS = [1, 2, 4, 13]


def variant(w, threshold, name, rows):
    ft = streaks(w.red) == threshold
    rec = {"variant": name, "events": int(ft.sum())}
    for h in HORIZONS:
        ret, _, _ = forward(w, h)
        s, b = describe(ret[ft]), describe(ret)
        if s:
            rec[f"{h}w_mean"] = round(s["mean"], 2)
            rec[f"{h}w_hit%"] = round(s["hit_rate"], 0)
            rec[f"{h}w_edge"] = round(s["mean"] - b["mean"], 2)
            rec[f"{h}w_bootp"] = round(bootstrap_p(s["mean"], ret, s["n"]), 3)
    rows.append(rec)


def main():
    daily = pd.read_csv("data/nifty50_daily.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    rows = []

    base = weekly(daily)
    variant(base, 5, "baseline (C<O, W-FRI, full)", rows)

    # alternative candle definition: down vs previous week's close
    alt = base.copy()
    alt["red"] = alt.Close < alt.Close.shift(1)
    variant(alt, 5, "red = C < prev C", rows)

    # streak length sensitivity
    for n in (3, 4, 6):
        variant(base, n, f"streak length {n}", rows)

    # week-ending convention (guards against a Friday-specific artifact)
    for anchor in ("W-THU", "W-WED"):
        w = daily.resample(anchor).agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        w["red"] = w.Close < w.Open
        variant(w, 5, f"week ends {anchor[-3:]}", rows)

    # sub-periods
    variant(base[base.index < "2011-01-01"], 5, "1995-2010", rows)
    variant(base[base.index >= "2011-01-01"], 5, "2011-2026", rows)

    out = pd.DataFrame(rows).set_index("variant")
    with pd.option_context("display.width", 220, "display.max_columns", 60):
        print(out.to_string())
    out.to_csv("results/robustness.csv")


if __name__ == "__main__":
    main()
