"""Core data models for chart analysis, liquidity pools, signals, and orders."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Bias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class StructureType(str, Enum):
    BOS = "BOS"       # Break of Structure (trend continuation)
    CHOCH = "CHOCH"   # Change of Character (potential reversal)


class PoolType(str, Enum):
    ASIAN_HIGH = "ASIAN_HIGH"
    ASIAN_LOW = "ASIAN_LOW"
    PDH = "PDH"       # Previous Day High
    PDL = "PDL"       # Previous Day Low
    EQH = "EQH"       # Equal Highs (buy-side liquidity)
    EQL = "EQL"       # Equal Lows (sell-side liquidity)
    SWING_HIGH = "SWING_HIGH"
    SWING_LOW = "SWING_LOW"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(slots=True)
class SwingPoint:
    index: int
    time: datetime
    price: float
    kind: str  # "HIGH" or "LOW"
    swept: bool = False


@dataclass(slots=True)
class StructureEvent:
    index: int
    time: datetime
    kind: StructureType
    direction: Bias
    broken_level: float
    broken_swing_index: int
    break_close: float


@dataclass(slots=True)
class FairValueGap:
    id: str
    direction: Bias
    created_index: int
    created_time: datetime
    top: float
    bottom: float
    midpoint: float
    mitigated: bool = False
    mitigated_index: Optional[int] = None
    partially_filled: bool = False

    @property
    def size(self) -> float:
        return self.top - self.bottom


@dataclass(slots=True)
class OrderBlock:
    id: str
    direction: Bias
    candle_index: int
    candle_time: datetime
    high: float
    low: float
    open: float
    close: float
    displacement_index: int
    mitigated: bool = False
    invalidated: bool = False

    @property
    def midpoint(self) -> float:
        return (self.high + self.low) * 0.5


@dataclass(slots=True)
class DealingRange:
    high: float
    low: float
    equilibrium: float
    bias: Bias

    def zone_of(self, price: float) -> str:
        if price > self.equilibrium:
            return "PREMIUM"
        if price < self.equilibrium:
            return "DISCOUNT"
        return "EQUILIBRIUM"


@dataclass(slots=True)
class LiquidityPool:
    id: str
    pool_type: PoolType
    side: str  # "BSL" (buy-side, above price) or "SSL" (sell-side, below price)
    price: float
    created_time: datetime
    swept: bool = False
    swept_time: Optional[datetime] = None
    swept_index: Optional[int] = None


@dataclass(slots=True)
class LiquiditySweep:
    pool: LiquidityPool
    sweep_index: int
    sweep_time: datetime
    wick_extreme: float
    close_price: float
    direction_hint: Bias  # SSL sweep -> BULLISH hint; BSL sweep -> BEARISH hint


@dataclass(slots=True)
class ChartAnalysis:
    symbol: str
    timeframe: str
    as_of: datetime
    last_close: float
    atr: float
    bias: Bias
    swings: list[SwingPoint] = field(default_factory=list)
    structure_events: list[StructureEvent] = field(default_factory=list)
    fvgs: list[FairValueGap] = field(default_factory=list)
    order_blocks: list[OrderBlock] = field(default_factory=list)
    dealing_range: Optional[DealingRange] = None

    @property
    def active_fvgs(self) -> list[FairValueGap]:
        return [f for f in self.fvgs if not f.mitigated]

    @property
    def active_order_blocks(self) -> list[OrderBlock]:
        return [ob for ob in self.order_blocks if not ob.mitigated and not ob.invalidated]


@dataclass(slots=True)
class TradeSignal:
    symbol: str
    side: OrderSide
    time: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    killzone: str
    htf_bias: Bias
    sweep: Optional[LiquiditySweep]
    ltf_structure: Optional[StructureEvent]
    entry_zone_type: str  # "OB", "FVG", "OB+FVG", "ASIAN_BREAKOUT", "EMA_PULLBACK"
    reason: str
    win_probability: float = 0.65
    strategy_name: str = "SMC"


@dataclass(slots=True)
class SymbolSpec:
    name: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level: int
    spread_points: int = 20


@dataclass(slots=True)
class Position:
    ticket: int
    symbol: str
    side: OrderSide
    volume: float
    open_price: float
    open_time: datetime
    stop_loss: float
    take_profit: float
    initial_sl: float
    comment: str = ""
    magic: int = 0
    moved_to_be: bool = False
    profit: float = 0.0


@dataclass(slots=True)
class ClosedTrade:
    ticket: int
    symbol: str
    side: OrderSide
    volume: float
    open_time: datetime
    close_time: datetime
    open_price: float
    close_price: float
    stop_loss: float
    take_profit: float
    pnl: float
    rr_realized: float
    exit_reason: str  # "TP", "SL", "BE", "TRAIL_SL", "EOD", "MANUAL"
    killzone: str = ""
    reason: str = ""
    strategy: str = "SMC"
