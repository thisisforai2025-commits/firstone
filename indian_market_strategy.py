"""
Indian Market Strategy - Maximize Win Rate for NSE/BSE

Builds on the base MaxWinRateStrategy with India-specific features:
- NSE/BSE market hours and session timing (pre-open, regular, closing)
- Circuit limit detection (upper/lower circuit breakers)
- VWAP (Volume Weighted Average Price) for intraday
- Nifty 50 / Bank Nifty / Sensex index tracking
- Sector rotation across Indian sectors
- F&O (Futures & Options) expiry awareness
- India VIX integration for volatility regime
- Delivery vs intraday volume analysis
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, time
from enum import Enum
from typing import Optional

from strategy import (
    MaxWinRateStrategy,
    MarketData,
    Signal,
    TradeResult,
    Trend,
    moving_average,
    exponential_moving_average,
    relative_strength_index,
    detect_trend,
    calculate_volatility,
    support_resistance,
)


# ---------------------------------------------------------------------------
# Indian Market Constants
# ---------------------------------------------------------------------------

class Exchange(Enum):
    NSE = "NSE"
    BSE = "BSE"


class Segment(Enum):
    CASH = "cash"
    FUTURES = "futures"
    OPTIONS = "options"


class IndianSector(Enum):
    IT = "IT"
    BANKING = "Banking"
    PHARMA = "Pharma"
    AUTO = "Auto"
    FMCG = "FMCG"
    METALS = "Metals"
    ENERGY = "Energy"
    REALTY = "Realty"
    INFRA = "Infrastructure"
    FINANCE = "Financial Services"


# NSE market timings
PRE_OPEN_START = time(9, 0)
PRE_OPEN_END = time(9, 15)
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
CLOSING_SESSION_START = time(15, 30)
CLOSING_SESSION_END = time(15, 40)

# Circuit limit percentages for individual stocks
CIRCUIT_LIMITS = [2, 5, 10, 20]

# Index circuit breaker levels (% move from previous close)
INDEX_CIRCUIT_LEVELS = {
    "level_1": 10,   # 45 min halt before 1pm, 15 min halt 1-2:30pm, no halt after
    "level_2": 15,   # 1hr45m halt before 1pm, 45 min halt 1-2pm, market close after
    "level_3": 20,   # market close for the day
}

# F&O lot sizes for popular stocks (approximate)
FNO_LOT_SIZES = {
    "NIFTY": 25,
    "BANKNIFTY": 15,
    "FINNIFTY": 25,
    "RELIANCE": 250,
    "TCS": 150,
    "INFY": 300,
    "HDFCBANK": 550,
    "ICICIBANK": 700,
    "SBIN": 750,
    "TATAMOTORS": 575,
    "ITC": 1600,
    "BHARTIARTL": 950,
    "HINDUNILVR": 300,
    "WIPRO": 1500,
    "TATASTEEL": 550,
}

NIFTY50_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "HINDUNILVR",
    "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK",
    "BAJFINANCE", "ASIANPAINT", "MARUTI", "TITAN", "SUNPHARMA",
    "ULTRACEMCO", "WIPRO", "HCLTECH", "TATAMOTORS", "TATASTEEL",
    "NTPC", "POWERGRID", "ONGC", "NESTLEIND", "TECHM", "JSWSTEEL",
    "INDUSINDBK", "BAJAJFINSV", "DIVISLAB", "GRASIM", "ADANIENT",
    "ADANIPORTS", "CIPLA", "DRREDDY", "EICHERMOT", "HEROMOTOCO",
    "APOLLOHOSP", "COALINDIA", "BPCL", "TATACONSUM", "BRITANNIA",
    "BAJAJ-AUTO", "M&M", "SBILIFE", "HDFCLIFE", "UPL", "HINDALCO",
    "SHRIRAMFIN",
]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class IndianStockData(MarketData):
    symbol: str = ""
    exchange: Exchange = Exchange.NSE
    sector: IndianSector = IndianSector.IT
    delivery_pct: float = 0.0        # delivery volume as % of total
    india_vix: float = 15.0          # India VIX level
    nifty_prices: list[float] = field(default_factory=list)  # benchmark
    open_interest: float = 0.0       # F&O open interest
    prev_close: float = 0.0
    day_open: float = 0.0
    day_high: float = 0.0
    day_low: float = 0.0
    circuit_upper: Optional[float] = None
    circuit_lower: Optional[float] = None

    @property
    def is_fno_stock(self) -> bool:
        return self.symbol in FNO_LOT_SIZES

    @property
    def lot_size(self) -> int:
        return FNO_LOT_SIZES.get(self.symbol, 0)


@dataclass
class IndianTradeResult(TradeResult):
    segment: Segment = Segment.CASH
    exchange: Exchange = Exchange.NSE
    position_size_lots: int = 0
    position_size_shares: int = 0
    intraday_or_delivery: str = "delivery"
    brokerage_estimate: float = 0.0


# ---------------------------------------------------------------------------
# Indian Market Indicators
# ---------------------------------------------------------------------------

def vwap(prices: list[float], volumes: list[float]) -> float:
    """Volume Weighted Average Price — key intraday level for Indian markets."""
    if not prices or not volumes or len(prices) != len(volumes):
        return prices[-1] if prices else 0.0
    total_vol = sum(volumes)
    if total_vol == 0:
        return prices[-1]
    return sum(p * v for p, v in zip(prices, volumes)) / total_vol


def check_circuit_limit(
    current_price: float, prev_close: float, limit_pct: int = 20
) -> tuple[bool, bool]:
    """Check if stock is near upper or lower circuit limit."""
    upper = prev_close * (1 + limit_pct / 100)
    lower = prev_close * (1 - limit_pct / 100)
    at_upper = current_price >= upper * 0.99
    at_lower = current_price <= lower * 1.01
    return at_upper, at_lower


def delivery_volume_signal(delivery_pct: float) -> tuple[str, float]:
    """
    High delivery % = institutional interest = stronger conviction.
    Indian market quirk: delivery % above 50% is bullish confirmation.
    """
    if delivery_pct >= 70:
        return "Very high delivery (institutional accumulation)", 0.3
    elif delivery_pct >= 50:
        return "Good delivery (conviction buying)", 0.15
    elif delivery_pct <= 20:
        return "Very low delivery (speculative/intraday heavy)", -0.15
    return "Normal delivery volume", 0.0


def india_vix_regime(vix: float) -> tuple[str, str]:
    """
    India VIX interpretation:
    < 12: Low fear, complacency (potential reversal)
    12-18: Normal, favorable for trend strategies
    18-25: Elevated, use tighter stops
    > 25: High fear, potential capitulation or crash
    """
    if vix < 12:
        return "Low VIX — complacent market, watch for reversal", "low"
    elif vix <= 18:
        return "Normal VIX — favorable for trending strategies", "normal"
    elif vix <= 25:
        return "Elevated VIX — use tighter stops, reduce size", "elevated"
    else:
        return "High VIX — extreme fear, contrarian opportunity or crash", "high"


def is_expiry_week(current_date: Optional[datetime] = None) -> bool:
    """Check if current week contains Thursday (F&O expiry day in India)."""
    if current_date is None:
        current_date = datetime.now()
    weekday = current_date.weekday()  # 0=Mon, 3=Thu
    days_to_thursday = (3 - weekday) % 7
    return days_to_thursday <= 4  # within the same week


def market_session(current_time: Optional[time] = None) -> str:
    """Determine current NSE market session."""
    if current_time is None:
        current_time = datetime.now().time()
    if current_time < PRE_OPEN_START:
        return "pre_market"
    elif current_time < PRE_OPEN_END:
        return "pre_open_auction"
    elif current_time < time(9, 30):
        return "opening_volatility"  # first 15 min — avoid
    elif current_time < time(11, 30):
        return "morning_session"     # best for momentum
    elif current_time < time(13, 30):
        return "mid_day_lull"        # low volume, avoid
    elif current_time < time(14, 30):
        return "afternoon_pickup"    # volume returns
    elif current_time < MARKET_CLOSE:
        return "power_hour"          # last hour — strong moves
    elif current_time < CLOSING_SESSION_END:
        return "closing_auction"
    return "after_market"


def sector_relative_strength(
    sector_prices: dict[str, list[float]], window: int = 20
) -> list[tuple[str, float]]:
    """Rank sectors by relative strength over a window."""
    strengths = []
    for sector, prices in sector_prices.items():
        if len(prices) >= window:
            change = (prices[-1] - prices[-window]) / prices[-window]
            strengths.append((sector, round(change * 100, 2)))
    return sorted(strengths, key=lambda x: x[1], reverse=True)


def nifty_relative_strength(
    stock_prices: list[float], nifty_prices: list[float], window: int = 20
) -> float:
    """Compare stock performance vs Nifty 50 over a window."""
    if len(stock_prices) < window or len(nifty_prices) < window:
        return 0.0
    stock_return = (stock_prices[-1] - stock_prices[-window]) / stock_prices[-window]
    nifty_return = (nifty_prices[-1] - nifty_prices[-window]) / nifty_prices[-window]
    return round((stock_return - nifty_return) * 100, 2)


# ---------------------------------------------------------------------------
# Main Indian Market Strategy
# ---------------------------------------------------------------------------

class IndianMarketStrategy:
    """
    Maximize Win Rate Strategy tailored for Indian Markets (NSE/BSE).

    Adds India-specific layers on top of the base technical strategy:
    1. Market session timing (avoid opening volatility & mid-day lull)
    2. Circuit limit awareness
    3. VWAP for intraday decisions
    4. Delivery % analysis (institutional vs speculative)
    5. India VIX regime-based position sizing
    6. F&O expiry week adjustments
    7. Nifty-relative strength filter
    8. Sector rotation
    """

    def __init__(
        self,
        capital_inr: float = 500_000.0,
        min_confidence: float = 0.6,
        risk_per_trade: float = 0.015,  # 1.5% for Indian market
        max_positions: int = 5,
    ):
        self.capital = capital_inr
        self.min_confidence = min_confidence
        self.risk_per_trade = risk_per_trade
        self.max_positions = max_positions
        self.base_strategy = MaxWinRateStrategy(
            min_confidence=min_confidence,
            risk_per_trade=risk_per_trade,
            fast_ma=9,      # 9 EMA popular in Indian markets
            slow_ma=21,     # 21 EMA popular in Indian markets
            rsi_overbought=70,
            rsi_oversold=30,
        )
        self.open_positions: list[dict] = []
        self.trade_log: list[dict] = []

    def analyze(
        self,
        data: IndianStockData,
        current_time: Optional[time] = None,
        current_date: Optional[datetime] = None,
    ) -> IndianTradeResult:
        # Step 1: Get base technical analysis
        base_result = self.base_strategy.analyze(data)
        reasons = list(base_result.reasons)
        confidence_adj = 0.0

        # Step 2: Market session filter
        session = market_session(current_time)
        if session == "opening_volatility":
            reasons.append("AVOID: First 15 min opening volatility")
            confidence_adj -= 0.3
        elif session == "mid_day_lull":
            reasons.append("CAUTION: Mid-day low volume session")
            confidence_adj -= 0.15
        elif session == "power_hour":
            reasons.append("BOOST: Power hour — strong directional moves")
            confidence_adj += 0.1
        elif session in ("pre_market", "after_market"):
            reasons.append("BLOCK: Market is closed")
            return IndianTradeResult(
                signal=Signal.HOLD, confidence=0.0,
                reasons=["Market is closed"], segment=Segment.CASH,
                exchange=data.exchange,
            )

        # Step 3: Circuit limit check
        if data.prev_close > 0:
            at_upper, at_lower = check_circuit_limit(
                data.current_price, data.prev_close
            )
            if at_upper:
                reasons.append("AT UPPER CIRCUIT — no fresh buy, only sell existing")
                if base_result.signal in (Signal.BUY, Signal.STRONG_BUY):
                    confidence_adj -= 0.5
            if at_lower:
                reasons.append("AT LOWER CIRCUIT — no fresh sell, potential bounce play")
                if base_result.signal in (Signal.SELL, Signal.STRONG_SELL):
                    confidence_adj -= 0.5

        # Step 4: VWAP analysis (intraday)
        if data.volumes:
            vwap_level = vwap(data.prices, data.volumes)
            if data.current_price > vwap_level:
                reasons.append(f"Price above VWAP ({vwap_level:.2f}) — bullish intraday")
                if base_result.signal in (Signal.BUY, Signal.STRONG_BUY):
                    confidence_adj += 0.1
            else:
                reasons.append(f"Price below VWAP ({vwap_level:.2f}) — bearish intraday")
                if base_result.signal in (Signal.SELL, Signal.STRONG_SELL):
                    confidence_adj += 0.1

        # Step 5: Delivery volume analysis
        if data.delivery_pct > 0:
            del_msg, del_adj = delivery_volume_signal(data.delivery_pct)
            reasons.append(f"Delivery: {data.delivery_pct:.0f}% — {del_msg}")
            confidence_adj += del_adj

        # Step 6: India VIX regime
        vix_msg, vix_regime = india_vix_regime(data.india_vix)
        reasons.append(f"India VIX: {data.india_vix:.1f} — {vix_msg}")
        if vix_regime == "elevated":
            confidence_adj -= 0.1
        elif vix_regime == "high":
            confidence_adj -= 0.2
            reasons.append("Reducing position size due to high VIX")

        # Step 7: F&O expiry week
        if is_expiry_week(current_date):
            reasons.append("F&O EXPIRY WEEK — expect higher volatility near expiry")
            confidence_adj -= 0.05

        # Step 8: Relative strength vs Nifty
        if data.nifty_prices:
            rs = nifty_relative_strength(data.prices, data.nifty_prices)
            if rs > 2:
                reasons.append(f"Outperforming Nifty by {rs:.1f}% — sector leader")
                confidence_adj += 0.1
            elif rs < -2:
                reasons.append(f"Underperforming Nifty by {abs(rs):.1f}% — laggard")
                confidence_adj -= 0.1

        # Calculate final confidence
        final_confidence = max(0.0, min(1.0, base_result.confidence + confidence_adj))

        # Determine final signal
        if final_confidence < self.min_confidence:
            signal = Signal.HOLD
            reasons.append("Final confidence below threshold — no trade")
        else:
            signal = base_result.signal

        # Determine segment (cash vs F&O)
        segment = Segment.CASH
        if data.is_fno_stock and final_confidence >= 0.75:
            segment = Segment.FUTURES
            reasons.append(f"High confidence — consider F&O (lot size: {data.lot_size})")

        # Intraday vs delivery decision
        intraday_or_delivery = "delivery"
        if session in ("morning_session", "power_hour") and final_confidence >= 0.7:
            intraday_or_delivery = "intraday"
            reasons.append("Strong session + confidence — intraday viable")

        # Position sizing in INR
        pos_shares, pos_lots, brokerage = self._calculate_position(
            data, final_confidence, segment
        )

        return IndianTradeResult(
            signal=signal,
            confidence=round(final_confidence, 3),
            reasons=reasons,
            stop_loss=base_result.stop_loss,
            take_profit=base_result.take_profit,
            segment=segment,
            exchange=data.exchange,
            position_size_lots=pos_lots,
            position_size_shares=pos_shares,
            intraday_or_delivery=intraday_or_delivery,
            brokerage_estimate=round(brokerage, 2),
        )

    def _calculate_position(
        self, data: IndianStockData, confidence: float, segment: Segment
    ) -> tuple[int, int, float]:
        risk_amount = self.capital * self.risk_per_trade * confidence
        shares = int(risk_amount / data.current_price) if data.current_price > 0 else 0

        lots = 0
        if segment == Segment.FUTURES and data.lot_size > 0:
            lots = max(1, shares // data.lot_size)
            shares = lots * data.lot_size

        # Brokerage estimate (discount broker like Zerodha)
        turnover = shares * data.current_price
        if segment == Segment.CASH:
            brokerage = 0  # delivery is free on Zerodha
        else:
            brokerage = min(20, turnover * 0.0003)  # flat Rs 20 or 0.03%
        # STT + other charges approx 0.1%
        charges = turnover * 0.001
        total_cost = brokerage + charges

        return shares, lots, total_cost

    def scan_stocks(
        self,
        stocks: dict[str, IndianStockData],
        current_time: Optional[time] = None,
    ) -> list[tuple[str, IndianTradeResult]]:
        """Scan multiple stocks and return ranked opportunities."""
        results = []
        for symbol, data in stocks.items():
            result = self.analyze(data, current_time=current_time)
            if result.signal != Signal.HOLD:
                results.append((symbol, result))
        results.sort(key=lambda x: x[1].confidence, reverse=True)
        return results[: self.max_positions]

    def sector_rotation_picks(
        self, sector_prices: dict[str, list[float]], top_n: int = 3
    ) -> list[tuple[str, float]]:
        """Pick top N sectors by relative strength for rotation strategy."""
        rankings = sector_relative_strength(sector_prices)
        return rankings[:top_n]


# ---------------------------------------------------------------------------
# Simulation Helpers
# ---------------------------------------------------------------------------

def generate_indian_stock_data(
    symbol: str,
    sector: IndianSector,
    start_price: float = 1500.0,
    periods: int = 200,
    trend: float = 0.002,
    noise: float = 20.0,
    delivery_pct: float = 45.0,
    india_vix: float = 14.5,
) -> IndianStockData:
    """Generate simulated Indian stock data."""
    random.seed(hash(symbol) % 2**32)
    prices = [start_price]
    volumes = [random.randint(100000, 500000)]
    for _ in range(periods - 1):
        change = trend * prices[-1] + random.gauss(0, noise)
        prices.append(max(prices[-1] + change, 10.0))
        volumes.append(random.randint(100000, 500000))

    prices = [round(p, 2) for p in prices]
    nifty = [round(22000 + i * 5 + random.gauss(0, 50), 2) for i in range(periods)]

    return IndianStockData(
        symbol=symbol,
        exchange=Exchange.NSE,
        sector=sector,
        prices=prices,
        volumes=volumes,
        delivery_pct=delivery_pct,
        india_vix=india_vix,
        nifty_prices=nifty,
        prev_close=prices[-2] if len(prices) > 1 else prices[0],
        day_open=prices[-min(len(prices), 6)],
        day_high=max(prices[-6:]) if len(prices) >= 6 else max(prices),
        day_low=min(prices[-6:]) if len(prices) >= 6 else min(prices),
    )


def main():
    print("=" * 70)
    print("  INDIAN MARKET STRATEGY — MAXIMIZE WIN RATE (NSE/BSE)")
    print("=" * 70)

    strategy = IndianMarketStrategy(
        capital_inr=500_000,
        min_confidence=0.6,
        risk_per_trade=0.015,
        max_positions=5,
    )

    # --- Backtest popular Indian stocks ---
    print("\n--- Backtest on Indian Stocks ---\n")
    print(f"{'Stock':<15} {'Sector':<12} {'Win Rate':>9} {'Trades':>7} {'PnL (INR)':>12}")
    print("-" * 58)

    test_stocks = [
        ("RELIANCE", IndianSector.ENERGY, 2500, 0.002, 30),
        ("TCS", IndianSector.IT, 3800, 0.003, 25),
        ("HDFCBANK", IndianSector.BANKING, 1650, 0.001, 15),
        ("INFY", IndianSector.IT, 1500, 0.0025, 20),
        ("SBIN", IndianSector.BANKING, 620, 0.002, 10),
        ("ITC", IndianSector.FMCG, 440, 0.001, 5),
        ("TATAMOTORS", IndianSector.AUTO, 950, 0.003, 18),
        ("SUNPHARMA", IndianSector.PHARMA, 1200, 0.002, 12),
        ("TATASTEEL", IndianSector.METALS, 130, 0.001, 4),
        ("BHARTIARTL", IndianSector.IT, 1100, 0.0035, 15),
    ]

    for symbol, sector, price, trend, noise in test_stocks:
        data = generate_indian_stock_data(symbol, sector, price, 200, trend, noise)
        bt = strategy.base_strategy.backtest(data.prices)
        print(
            f"{symbol:<15} {sector.value:<12} {bt['win_rate_pct']:>9} "
            f"{bt['total_trades']:>7} {bt['total_pnl']:>12.2f}"
        )

    # --- Live analysis on a single stock ---
    print("\n--- Live Analysis: RELIANCE (NSE) ---\n")
    reliance = generate_indian_stock_data(
        "RELIANCE", IndianSector.ENERGY, 2500, 100, 0.002, 25,
        delivery_pct=58, india_vix=14.5,
    )
    morning_time = time(10, 30)
    result = strategy.analyze(reliance, current_time=morning_time)

    print(f"  Symbol:          {reliance.symbol}")
    print(f"  Exchange:        {reliance.exchange.value}")
    print(f"  Current Price:   INR {reliance.current_price:,.2f}")
    print(f"  Prev Close:      INR {reliance.prev_close:,.2f}")
    print(f"  Signal:          {result.signal.value}")
    print(f"  Confidence:      {result.confidence:.1%}")
    print(f"  Segment:         {result.segment.value}")
    print(f"  Trade Type:      {result.intraday_or_delivery}")
    print(f"  Shares:          {result.position_size_shares}")
    if result.position_size_lots:
        print(f"  Lots (F&O):      {result.position_size_lots}")
    print(f"  Est. Charges:    INR {result.brokerage_estimate:,.2f}")
    if result.stop_loss:
        print(f"  Stop Loss:       INR {result.stop_loss:,.2f}")
    if result.take_profit:
        print(f"  Take Profit:     INR {result.take_profit:,.2f}")
    print(f"\n  Analysis:")
    for r in result.reasons:
        print(f"    - {r}")

    # --- Sector rotation ---
    print("\n--- Sector Rotation Rankings ---\n")
    sector_prices = {}
    for sector in IndianSector:
        random.seed(hash(sector.value))
        base = 10000
        prices = [base]
        for _ in range(49):
            prices.append(prices[-1] * (1 + random.gauss(0.001, 0.015)))
        sector_prices[sector.value] = [round(p, 2) for p in prices]

    rankings = strategy.sector_rotation_picks(sector_prices, top_n=len(IndianSector))
    for rank, (sector, strength) in enumerate(rankings, 1):
        bar = "+" * max(0, int(strength * 2)) if strength > 0 else "-" * max(0, int(abs(strength) * 2))
        print(f"  {rank:>2}. {sector:<22} {strength:>+7.2f}%  {bar}")

    # --- Multi-stock scanner ---
    print("\n--- Stock Scanner (Morning Session) ---\n")
    scan_data = {}
    for symbol, sector, price, trend, noise in test_stocks[:6]:
        scan_data[symbol] = generate_indian_stock_data(
            symbol, sector, price, 100, trend, noise,
            delivery_pct=random.uniform(30, 70),
            india_vix=14.5,
        )

    picks = strategy.scan_stocks(scan_data, current_time=time(10, 30))
    if picks:
        for symbol, res in picks:
            direction = "BUY" if res.signal in (Signal.BUY, Signal.STRONG_BUY) else "SELL"
            print(f"  {direction:>4} {symbol:<12} | Confidence: {res.confidence:.0%} "
                  f"| {res.segment.value:>7} | {res.intraday_or_delivery}")
    else:
        print("  No actionable signals — all stocks at HOLD")

    # --- Key rules ---
    print("\n" + "=" * 70)
    print("  INDIAN MARKET WIN RATE MAXIMIZATION RULES")
    print("=" * 70)
    print("""
  1. TIMING:  Avoid first 15 min & mid-day lull (12-1:30 PM)
              Best entries in morning session (9:30-11:30) & power hour (2:30-3:30)

  2. VWAP:    Buy above VWAP, sell below — the institutional reference price

  3. DELIVERY: High delivery % (>50%) = institutional conviction
               Low delivery (<20%) = speculative, avoid for positional

  4. VIX:     India VIX < 18 = favorable for trend strategies
              VIX > 25 = reduce size or stay cash

  5. CIRCUITS: Never chase upper circuit stocks
               Lower circuit = wait for stabilization before catching knife

  6. EXPIRY:  Reduce F&O size during expiry week (Thu)
              Avoid selling options on expiry day

  7. SECTORS: Rotate into top 3 sectors by relative strength
              Avoid lagging sectors even if individual stock looks good

  8. NIFTY:   Only buy stocks outperforming Nifty 50
              Relative strength > 2% = sector leader worth owning

  9. POSITION: Max 5 positions, 1.5% risk per trade
               Use F&O only when confidence >= 75%

 10. CHARGES: Factor in STT, brokerage, GST — they eat into small gains
              Delivery trades free on discount brokers (Zerodha, Groww)
""")


if __name__ == "__main__":
    main()
