# NIFTY 50 — what happens after 5 consecutive red weekly candles

A backtest of the forward behaviour of the NIFTY 50 index after five
consecutive down weeks, measured over 30.4 years of daily data.

## Result in one line

Five red weeks is a mild, short-lived **mean-reversion** signal: the next one
to two weeks are better than average (+2.1% over two weeks vs +0.5%
unconditionally, positive 74% of the time), and the edge is fully gone by
week four. It is **not** a reliable bottom signal — the sample is 23 events,
the effect does not survive every reasonable change to the setup, and the
worst event still fell 44% over the following year.

## Method

- **Data**: NIFTY 50 daily OHLC, 1995-11-03 → 2026-04-13 (7,525 sessions),
  spliced from two public sources — NSE-sourced data to 2007-09-16 and Yahoo
  `^NSEI` thereafter. They overlap on 2,840 sessions and agree to better than
  0.001% on open and close, so the splice point is immaterial.
- **Weekly candles**: daily bars resampled to week-ending-Friday
  (Open = first open, High/Low = week extremes, Close = last close). 1,590
  weekly bars, 45.3% of them red.
- **Red candle**: `Close < Open`.
- **Signal**: the close of the week at which the red run first reaches five.
  Overlapping triggers are excluded (a 7-week run counts once, not three
  times) — 34 weeks sit inside a run of 5+, but they represent 23 distinct runs.
- **Measurement**: index return from the signal close over 1/2/4/8/13/26/52
  weeks, against the unconditional return over the same horizon and sample,
  plus worst intra-horizon excursion (MAE) and a random-entry bootstrap
  (20,000 draws) as the significance check.

Prices are index levels — no dividends, costs, or slippage. The signal uses
only the completed week's close, so there is no lookahead.

## How often it happens

Rare: 23 occurrences in 30.4 years, roughly one every 16 months, or 1.4% of
all weeks. The run-length distribution decays cleanly:

| red run length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 |
|---|---|---|---|---|---|---|---|---|
| occurrences | 200 | 87 | 43 | 23 | 16 | 5 | 1 | 1 |

By the time five red weeks are on the board the index has already given up
**12.6% on average** (median 11.3%; worst 39.2%, the October 2008 crash week).

## Forward returns from the signal close

| horizon | events | mean % | median % | positive | base mean % | base positive | edge % | bootstrap p |
|---|---|---|---|---|---|---|---|---|
| 1 week | 23 | +1.13 | +0.84 | 65% | +0.24 | 56% | +0.88 | 0.08 |
| 2 weeks | 23 | +2.13 | +2.88 | 74% | +0.50 | 57% | +1.63 | 0.04 |
| 4 weeks | 22 | +1.63 | +2.19 | 68% | +1.02 | 60% | +0.61 | 0.33 |
| 8 weeks | 22 | +2.11 | +1.67 | 64% | +2.07 | 62% | +0.04 | 0.50 |
| 13 weeks | 22 | +3.65 | +3.20 | 64% | +3.45 | 63% | +0.20 | 0.47 |
| 26 weeks | 22 | +7.73 | +10.49 | 73% | +7.03 | 67% | +0.70 | 0.42 |
| 52 weeks | 21 | +14.69 | +8.32 | 67% | +14.28 | 74% | +0.41 | 0.46 |

The entire effect lives in the first two weeks. From week four onward the
conditional return is indistinguishable from simply being invested, and at
52 weeks the signal is actually *less* often positive than the base rate
(67% vs 74%) — the mean only keeps up because of one 93% outlier
(October 2008).

**The streak rarely extends.** Only 30% of these runs produced a sixth red
week, against a 45% unconditional chance of any week being red.

**Downside does not vanish.** Average worst drawdown in the four weeks after
the signal is −5.6% (vs −4.3% unconditionally), and −16.1% in the worst case.
Buying the fifth red week is not buying a floor.

## Every event

See `results/red5_events.csv`. The four worst outcomes are all recognisable
regime breaks rather than dip-buying opportunities: 2000-03-17 (dot-com top,
−17.9% over 8 weeks), 2001-03-16 (−14.1% over 4 weeks), 2008-02-08 (−44.5%
over 52 weeks) and 2008-06-20 (−29.2% over 26 weeks). The best are
2008-10-24 (+93.4% over 52 weeks) and 2020-03-20 (+68.6%) — both caught
within days of a generational low.

## How much to trust this

Honestly: not much on its own.

- **n = 23.** Two-week bootstrap p of 0.04 is nominal only; seven horizons
  were tested, and after any correction for that nothing here is significant.
- **It is fragile.** `results/robustness.csv` re-runs the study under
  different assumptions. The one-week bounce holds up in most of them, but
  the two-week effect largely disappears if a red candle is defined as
  `Close < previous Close` (+0.94%) or if weeks are anchored to Thursday
  (−0.46%). A result that depends on the week-ending convention is a result
  about the calendar, not the market.
- **It is period-dependent.** The 2011–2026 sub-sample carries almost all of
  it (2 weeks: +2.30%, 86% positive); 1995–2010 shows +1.86% at two weeks and
  is negative at four. That split lines up with the shift from crisis-driven
  drawdowns to a persistent dip-buying regime, and there is no guarantee it
  continues.
- **The mirror is instructive.** Five consecutive *green* weeks (39 events)
  produce a small one-week continuation and then *underperform* the base rate
  at 4–13 weeks. Streaks in both directions say more about short-term
  exhaustion than about direction.

## Data currency

The dataset ends **2026-04-13**, so the last ~5 months are not covered. The
final event (week ending 2026-03-27) has only two weeks of forward data and
contributes to the 1- and 2-week rows only.

## Reproduce

```bash
pip install pandas numpy scipy
python3 scripts/build_dataset.py --nse <nse.csv> --yahoo <yahoo.csv> --out data/nifty50_daily.csv
python3 scripts/backtest.py --threshold 5
PYTHONPATH=scripts python3 scripts/robustness.py
```

`data/nifty50_daily.csv` is committed, so the two backtest scripts run as-is.

## Visual report

`report/five-red-weeks.html` is a standalone write-up of these results with
charts (streak survival, forward-return curves, per-event outcomes, and the
robustness sweep). Open it in a browser — it has no build step and no external
dependencies beyond web fonts.

## Layout

```
data/nifty50_daily.csv    spliced daily OHLC, 1995-2026
scripts/build_dataset.py  source splice + sanity checks
scripts/backtest.py       streak detection, forward returns, bootstrap
scripts/robustness.py     definition / anchor / period sensitivity
results/                  summary, per-event and robustness tables
report/five-red-weeks.html  standalone charted write-up
```

Not investment advice.
