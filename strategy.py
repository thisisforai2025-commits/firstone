"""
Maximize Win Rate Strategy Framework

A data-driven strategy engine that uses multiple techniques to maximize
win rate across different scenarios (trading, gaming, competitions).
"""

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Signal(Enum):
    STRONG_BUY = "strong_buy"
    BUY = "buy"
    HOLD = "hold"
    SELL = "sell"
    STRONG_SELL = "strong_sell"


class Trend(Enum):
    UP = "up"
    DOWN = "down"
    SIDEWAYS = "sideways"


@dataclass
class MarketData:
    prices: list[float]
    volumes: list[float] = field(default_factory=list)
    timestamp: Optional[str] = None

    @property
    def current_price(self) -> float:
        return self.prices[-1]

    @property
    def price_change(self) -> float:
        if len(self.prices) < 2:
            return 0.0
        return (self.prices[-1] - self.prices[-2]) / self.prices[-2]


@dataclass
class TradeResult:
    signal: Signal
    confidence: float  # 0.0 to 1.0
    reasons: list[str]
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


def moving_average(prices: list[float], window: int) -> list[float]:
    if len(prices) < window:
        return []
    return [
        sum(prices[i : i + window]) / window
        for i in range(len(prices) - window + 1)
    ]


def exponential_moving_average(prices: list[float], window: int) -> list[float]:
    if not prices:
        return []
    ema = [prices[0]]
    multiplier = 2 / (window + 1)
    for price in prices[1:]:
        ema.append(price * multiplier + ema[-1] * (1 - multiplier))
    return ema


def relative_strength_index(prices: list[float], period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0  # neutral default
    deltas = [prices[i + 1] - prices[i] for i in range(len(prices) - 1)]
    recent = deltas[-period:]
    gains = [d for d in recent if d > 0]
    losses = [-d for d in recent if d < 0]
    avg_gain = sum(gains) / period if gains else 0
    avg_loss = sum(losses) / period if losses else 0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def detect_trend(prices: list[float], window: int = 20) -> Trend:
    if len(prices) < window:
        return Trend.SIDEWAYS
    ma = moving_average(prices, window)
    if len(ma) < 3:
        return Trend.SIDEWAYS
    slope = ma[-1] - ma[-3]
    threshold = prices[-1] * 0.001
    if slope > threshold:
        return Trend.UP
    elif slope < -threshold:
        return Trend.DOWN
    return Trend.SIDEWAYS


def calculate_volatility(prices: list[float], window: int = 20) -> float:
    if len(prices) < window:
        return 0.0
    recent = prices[-window:]
    mean = sum(recent) / len(recent)
    variance = sum((p - mean) ** 2 for p in recent) / len(recent)
    return variance ** 0.5


def support_resistance(prices: list[float], window: int = 50) -> tuple[float, float]:
    recent = prices[-window:] if len(prices) >= window else prices
    return min(recent), max(recent)


class MaxWinRateStrategy:
    """
    Core strategy that combines multiple indicators to maximize win rate.

    Key principles:
    1. Only trade with high confluence (multiple indicators agree)
    2. Strict risk management with adaptive stop-losses
    3. Position sizing based on confidence level
    4. Trend-following with mean-reversion at extremes
    """

    def __init__(
        self,
        min_confidence: float = 0.6,
        risk_per_trade: float = 0.02,
        fast_ma: int = 10,
        slow_ma: int = 30,
        rsi_overbought: float = 70.0,
        rsi_oversold: float = 30.0,
    ):
        self.min_confidence = min_confidence
        self.risk_per_trade = risk_per_trade
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.trade_history: list[dict] = []

    def analyze(self, data: MarketData) -> TradeResult:
        reasons = []
        bull_signals = 0
        bear_signals = 0
        total_signals = 0

        # 1. Moving Average Crossover
        fast = moving_average(data.prices, self.fast_ma)
        slow = moving_average(data.prices, self.slow_ma)
        if fast and slow:
            total_signals += 1
            if fast[-1] > slow[-1]:
                bull_signals += 1
                reasons.append(f"Fast MA ({self.fast_ma}) above Slow MA ({self.slow_ma})")
            else:
                bear_signals += 1
                reasons.append(f"Fast MA ({self.fast_ma}) below Slow MA ({self.slow_ma})")

        # 2. EMA trend confirmation
        ema_short = exponential_moving_average(data.prices, self.fast_ma)
        ema_long = exponential_moving_average(data.prices, self.slow_ma)
        if ema_short and ema_long:
            total_signals += 1
            if data.current_price > ema_short[-1] > ema_long[-1]:
                bull_signals += 1
                reasons.append("Price above EMA stack (bullish alignment)")
            elif data.current_price < ema_short[-1] < ema_long[-1]:
                bear_signals += 1
                reasons.append("Price below EMA stack (bearish alignment)")

        # 3. RSI
        rsi = relative_strength_index(data.prices)
        total_signals += 1
        if rsi < self.rsi_oversold:
            bull_signals += 1
            reasons.append(f"RSI oversold at {rsi:.1f}")
        elif rsi > self.rsi_overbought:
            bear_signals += 1
            reasons.append(f"RSI overbought at {rsi:.1f}")

        # 4. Trend detection
        trend = detect_trend(data.prices)
        total_signals += 1
        if trend == Trend.UP:
            bull_signals += 1
            reasons.append("Overall trend is UP")
        elif trend == Trend.DOWN:
            bear_signals += 1
            reasons.append("Overall trend is DOWN")

        # 5. Support/Resistance proximity
        support, resistance = support_resistance(data.prices)
        price_range = resistance - support if resistance != support else 1
        position_in_range = (data.current_price - support) / price_range
        total_signals += 1
        if position_in_range < 0.3:
            bull_signals += 1
            reasons.append(f"Price near support ({support:.2f})")
        elif position_in_range > 0.7:
            bear_signals += 1
            reasons.append(f"Price near resistance ({resistance:.2f})")

        # 6. Volatility filter — avoid choppy markets
        volatility = calculate_volatility(data.prices)
        vol_ratio = volatility / data.current_price if data.current_price else 0
        if vol_ratio > 0.05:
            reasons.append("High volatility — reducing confidence")
            bull_signals = max(0, bull_signals - 1)
            bear_signals = max(0, bear_signals - 1)

        # Calculate confidence and signal
        if total_signals == 0:
            return TradeResult(Signal.HOLD, 0.0, ["Insufficient data"])

        bull_conf = bull_signals / total_signals
        bear_conf = bear_signals / total_signals

        if bull_conf > bear_conf and bull_conf >= self.min_confidence:
            signal = Signal.STRONG_BUY if bull_conf >= 0.8 else Signal.BUY
            confidence = bull_conf
        elif bear_conf > bull_conf and bear_conf >= self.min_confidence:
            signal = Signal.STRONG_SELL if bear_conf >= 0.8 else Signal.SELL
            confidence = bear_conf
        else:
            signal = Signal.HOLD
            confidence = 1 - max(bull_conf, bear_conf)
            reasons.append("No clear confluence — staying out")

        # Calculate stop loss and take profit
        atr_approx = volatility * 1.5
        stop_loss = None
        take_profit = None
        if signal in (Signal.BUY, Signal.STRONG_BUY):
            stop_loss = data.current_price - atr_approx
            take_profit = data.current_price + (atr_approx * 2)  # 2:1 reward/risk
        elif signal in (Signal.SELL, Signal.STRONG_SELL):
            stop_loss = data.current_price + atr_approx
            take_profit = data.current_price - (atr_approx * 2)

        return TradeResult(
            signal=signal,
            confidence=round(confidence, 3),
            reasons=reasons,
            stop_loss=round(stop_loss, 2) if stop_loss else None,
            take_profit=round(take_profit, 2) if take_profit else None,
        )

    def position_size(self, capital: float, confidence: float, price: float) -> float:
        base_risk = capital * self.risk_per_trade
        adjusted = base_risk * confidence
        return adjusted / price if price > 0 else 0

    def backtest(self, prices: list[float], window: int = 50) -> dict:
        wins = 0
        losses = 0
        total_pnl = 0.0

        for i in range(window, len(prices) - 1):
            data = MarketData(prices=prices[:i + 1])
            result = self.analyze(data)

            if result.signal in (Signal.BUY, Signal.STRONG_BUY):
                pnl = prices[i + 1] - prices[i]
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                total_pnl += pnl
            elif result.signal in (Signal.SELL, Signal.STRONG_SELL):
                pnl = prices[i] - prices[i + 1]
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                total_pnl += pnl

        total_trades = wins + losses
        win_rate = wins / total_trades if total_trades > 0 else 0

        return {
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 4),
            "win_rate_pct": f"{win_rate * 100:.1f}%",
            "total_pnl": round(total_pnl, 2),
        }


def generate_sample_prices(
    start: float = 100.0, periods: int = 200, trend: float = 0.001, noise: float = 2.0
) -> list[float]:
    prices = [start]
    for _ in range(periods - 1):
        change = trend * prices[-1] + random.gauss(0, noise)
        prices.append(max(prices[-1] + change, 1.0))
    return [round(p, 2) for p in prices]


def main():
    print("=" * 60)
    print("  MAXIMIZE WIN RATE STRATEGY")
    print("=" * 60)

    random.seed(42)

    # Create strategy with optimized parameters
    strategy = MaxWinRateStrategy(
        min_confidence=0.6,
        risk_per_trade=0.02,
        fast_ma=10,
        slow_ma=30,
        rsi_overbought=70,
        rsi_oversold=30,
    )

    # Generate sample market data and backtest
    print("\n--- Backtest Results ---\n")

    scenarios = [
        ("Trending Up", 0.003, 1.5),
        ("Trending Down", -0.003, 1.5),
        ("Sideways/Choppy", 0.0, 3.0),
        ("Low Volatility Up", 0.002, 0.8),
        ("High Volatility", 0.001, 5.0),
    ]

    for name, trend, noise in scenarios:
        prices = generate_sample_prices(100.0, 200, trend, noise)
        result = strategy.backtest(prices)
        print(f"{name:20s} | Win Rate: {result['win_rate_pct']:>6s} | "
              f"Trades: {result['total_trades']:>3d} | PnL: {result['total_pnl']:>8.2f}")

    # Live analysis example
    print("\n--- Live Analysis Example ---\n")
    prices = generate_sample_prices(150.0, 100, 0.002, 1.5)
    data = MarketData(prices=prices, timestamp="2026-03-25")
    result = strategy.analyze(data)

    print(f"Current Price: ${data.current_price:.2f}")
    print(f"Signal:        {result.signal.value}")
    print(f"Confidence:    {result.confidence:.1%}")
    print(f"Stop Loss:     ${result.stop_loss}" if result.stop_loss else "Stop Loss:     N/A")
    print(f"Take Profit:   ${result.take_profit}" if result.take_profit else "Take Profit:   N/A")
    print(f"\nReasons:")
    for reason in result.reasons:
        print(f"  - {reason}")

    # Position sizing example
    capital = 10000
    size = strategy.position_size(capital, result.confidence, data.current_price)
    print(f"\nWith ${capital:,} capital: Buy {size:.4f} units")

    print("\n" + "=" * 60)
    print("  KEY PRINCIPLES FOR MAXIMUM WIN RATE")
    print("=" * 60)
    print("""
  1. HIGH CONFLUENCE: Only enter when 3+ indicators agree
  2. RISK MANAGEMENT: Never risk more than 2% per trade
  3. TREND ALIGNMENT: Trade with the trend, not against it
  4. PATIENCE: Skip low-confidence setups (HOLD > bad trade)
  5. ADAPTIVE STOPS: Volatility-based stop-losses protect capital
  6. 2:1 REWARD/RISK: Take-profit is always 2x the stop-loss
  7. BACKTEST FIRST: Validate strategy on historical data
  8. AVOID CHOP: High volatility with no trend = stay out
""")


if __name__ == "__main__":
    main()
