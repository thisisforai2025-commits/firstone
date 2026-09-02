"""Build a single daily OHLC series for the NIFTY 50 index.

Two public sources are spliced because neither covers the full history:

  * Sdaas/nifty-analysis      NSE-sourced daily OHLC, 1995-11-03 .. 2019-05-03
  * kalilurrahman/NIFTY_50_STOCK_DATA   Yahoo (^NSEI) daily OHLC, 2007-09-17 .. 2026-04-13

They overlap for 2840 sessions and agree to better than 0.001% on open and
close, so the splice point is arbitrary; we take the older source up to the
day before the newer one starts.

Usage: python3 scripts/build_dataset.py --nse <csv> --yahoo <csv> --out data/nifty50_daily.csv
"""

import argparse
import pandas as pd

COLS = ["Open", "High", "Low", "Close"]


def load_nse(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")
    df = df.sort_values("Date").set_index("Date")[COLS]
    return df.dropna(how="any")


def load_yahoo(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")[COLS]
    return df.dropna(how="any")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nse", required=True)
    ap.add_argument("--yahoo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    nse, yahoo = load_nse(args.nse), load_yahoo(args.yahoo)
    splice = yahoo.index.min()
    merged = pd.concat([nse.loc[nse.index < splice], yahoo])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    # A handful of early NSE sessions carry a flat OHLC stub; drop anything
    # where the bar is not internally consistent.
    bad = (merged.High < merged.Low) | (merged.Close > merged.High) | (merged.Close < merged.Low)
    if bad.any():
        print(f"dropping {int(bad.sum())} inconsistent bars")
        merged = merged[~bad]

    merged.round(2).to_csv(args.out, index_label="Date")
    print(f"{len(merged)} sessions  {merged.index.min().date()} .. {merged.index.max().date()}")
    print(f"splice at {splice.date()}  ->  {args.out}")


if __name__ == "__main__":
    main()
