"""Trade-journal schema. Splits ENTRY-TIME features from OUTCOME fields so a
veto classifier cannot accidentally train on post-entry information.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EntryFeatures(BaseModel):
    """Anything available at the moment the signal fires. NEVER add path metrics here."""
    ts_ms: int
    symbol: str
    side: int                       # 1 long, -1 short
    entry_price: float
    atr: float
    vwap_z: float
    rsi_fast: float
    rsi_slow: float
    kc_dist_atr: float
    htf_slope: float
    hour_utc: int
    dow: int
    confluence: int
    reason: str


class Outcome(BaseModel):
    """Anything observed after the trade closes. Forbidden inputs to the veto model."""
    exit_ts_ms: int
    exit_price: float
    realized_r: float
    pnl_dollars: float
    mae_r: float                    # most-adverse excursion in R units
    mfe_r: float                    # most-favorable excursion in R units
    bars_held: int
    exit_reason: str                # "tp" | "sl" | "time" | "killswitch"


class JournalEntry(BaseModel):
    entry: EntryFeatures
    outcome: Outcome

    def flat_dict(self) -> dict[str, Any]:
        return {**{f"entry_{k}": v for k, v in self.entry.model_dump().items()},
                **{f"outcome_{k}": v for k, v in self.outcome.model_dump().items()}}


ENTRY_FEATURE_COLUMNS = [f"entry_{k}" for k in EntryFeatures.model_fields]
OUTCOME_COLUMNS = [f"outcome_{k}" for k in Outcome.model_fields]
