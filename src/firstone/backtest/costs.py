"""Fee and slippage model. Numbers default to Crypto.com perp taker territory."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    taker_fee_bps: float = 4.0    # one-way
    slippage_bps: float = 1.5     # one-way

    def one_way_cost_frac(self) -> float:
        return (self.taker_fee_bps + self.slippage_bps) / 10_000.0

    def roundtrip_cost_frac(self) -> float:
        return 2.0 * self.one_way_cost_frac()

    def apply_entry(self, price: float, side: int) -> float:
        """Worsen the entry price by slippage. Fee is charged separately on notional."""
        slip = price * self.slippage_bps / 10_000.0
        return price + slip if side > 0 else price - slip

    def apply_exit(self, price: float, side: int) -> float:
        slip = price * self.slippage_bps / 10_000.0
        return price - slip if side > 0 else price + slip

    def fee_dollars(self, notional: float) -> float:
        """One-way fee. Multiply by 2 for roundtrip if needed."""
        return notional * self.taker_fee_bps / 10_000.0


def from_config(cfg: dict) -> CostModel:
    c = cfg.get("costs", {})
    return CostModel(
        taker_fee_bps=float(c.get("taker_fee_bps", 4.0)),
        slippage_bps=float(c.get("slippage_bps", 1.5)),
    )
