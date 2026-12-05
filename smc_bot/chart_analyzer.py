"""Smart Money Concepts (SMC) chart analyzer: Swings, BOS/CHoCH, FVG, Order Blocks, and Premium/Discount."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from smc_bot.config import SMCConfig
from smc_bot.models import (
    Bias,
    ChartAnalysis,
    DealingRange,
    FairValueGap,
    OrderBlock,
    StructureEvent,
    StructureType,
    SwingPoint,
)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range (ATR) series."""
    if df.empty:
        return pd.Series(dtype=float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()


def detect_swings(df: pd.DataFrame, lookback: int) -> list[SwingPoint]:
    """Detect confirmed non-repainting swing highs and swing lows."""
    n = len(df)
    if n < 2 * lookback + 1:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    times = pd.to_datetime(df["time"]).tolist()
    swings: list[SwingPoint] = []

    for i in range(lookback, n - lookback):
        window_h = highs[i - lookback : i + lookback + 1]
        window_l = lows[i - lookback : i + lookback + 1]

        # Strict on right side or tie-breaking at pivot to avoid duplicate flat pivots
        if highs[i] == np.max(window_h) and np.all(highs[i] > highs[i + 1 : i + lookback + 1]):
            swings.append(SwingPoint(index=i, time=times[i], price=float(highs[i]), kind="HIGH"))
        if lows[i] == np.min(window_l) and np.all(lows[i] < lows[i + 1 : i + lookback + 1]):
            swings.append(SwingPoint(index=i, time=times[i], price=float(lows[i]), kind="LOW"))

    swings.sort(key=lambda s: s.index)
    return swings


def detect_structure(
    df: pd.DataFrame,
    swings: list[SwingPoint],
    lookback: int,
) -> tuple[list[StructureEvent], Bias]:
    """Identify BOS and CHoCH events using candle-close breaks of confirmed swings."""
    if df.empty or not swings:
        return [], Bias.NEUTRAL

    closes = df["close"].to_numpy(dtype=float)
    times = pd.to_datetime(df["time"]).tolist()

    # Index confirmed swings by the bar index at which they become known (swing.index + lookback)
    swings_by_confirm_bar: dict[int, list[SwingPoint]] = {}
    for s in swings:
        confirm_idx = s.index + lookback
        swings_by_confirm_bar.setdefault(confirm_idx, []).append(s)

    active_high: Optional[SwingPoint] = None
    active_low: Optional[SwingPoint] = None
    broken_high_indices: set[int] = set()
    broken_low_indices: set[int] = set()
    bias = Bias.NEUTRAL
    events: list[StructureEvent] = []

    for i in range(len(df)):
        for s in swings_by_confirm_bar.get(i, []):
            if s.kind == "HIGH":
                active_high = s
            else:
                active_low = s

        close_i = float(closes[i])

        if active_high is not None and active_high.index not in broken_high_indices:
            if close_i > active_high.price:
                kind = StructureType.CHOCH if bias == Bias.BEARISH else StructureType.BOS
                bias = Bias.BULLISH
                broken_high_indices.add(active_high.index)
                events.append(
                    StructureEvent(
                        index=i,
                        time=times[i],
                        kind=kind,
                        direction=Bias.BULLISH,
                        broken_level=active_high.price,
                        broken_swing_index=active_high.index,
                        break_close=close_i,
                    )
                )

        if active_low is not None and active_low.index not in broken_low_indices:
            if close_i < active_low.price:
                kind = StructureType.CHOCH if bias == Bias.BULLISH else StructureType.BOS
                bias = Bias.BEARISH
                broken_low_indices.add(active_low.index)
                events.append(
                    StructureEvent(
                        index=i,
                        time=times[i],
                        kind=kind,
                        direction=Bias.BEARISH,
                        broken_level=active_low.price,
                        broken_swing_index=active_low.index,
                        break_close=close_i,
                    )
                )

    return events, bias


def detect_fvgs(
    df: pd.DataFrame,
    min_gap_points: float,
    max_age_bars: int,
) -> list[FairValueGap]:
    """Detect 3-candle Fair Value Gaps (imbalances) and track mitigation."""
    n = len(df)
    if n < 3:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    times = pd.to_datetime(df["time"]).tolist()
    fvgs: list[FairValueGap] = []

    for i in range(2, n):
        # Bullish FVG: candle[i].low > candle[i-2].high
        bull_gap = float(lows[i] - highs[i - 2])
        if bull_gap >= min_gap_points:
            top = float(lows[i])
            bottom = float(highs[i - 2])
            fvgs.append(
                FairValueGap(
                    id=f"FVG_BULL_{i}",
                    direction=Bias.BULLISH,
                    created_index=i,
                    created_time=times[i],
                    top=top,
                    bottom=bottom,
                    midpoint=(top + bottom) * 0.5,
                )
            )

        # Bearish FVG: candle[i].high < candle[i-2].low
        bear_gap = float(lows[i - 2] - highs[i])
        if bear_gap >= min_gap_points:
            top = float(lows[i - 2])
            bottom = float(highs[i])
            fvgs.append(
                FairValueGap(
                    id=f"FVG_BEAR_{i}",
                    direction=Bias.BEARISH,
                    created_index=i,
                    created_time=times[i],
                    top=top,
                    bottom=bottom,
                    midpoint=(top + bottom) * 0.5,
                )
            )

    # Track mitigation strictly on bars *prior* to the final bar for current-bar usability,
    # while marking full fills on earlier bars as mitigated.
    last_idx = n - 1
    for fvg in fvgs:
        if last_idx - fvg.created_index > max_age_bars:
            fvg.mitigated = True
            continue
        for j in range(fvg.created_index + 1, last_idx):
            if fvg.direction == Bias.BULLISH:
                if lows[j] <= fvg.top:
                    fvg.partially_filled = True
                if lows[j] <= fvg.bottom or closes[j] < fvg.bottom:
                    fvg.mitigated = True
                    fvg.mitigated_index = j
                    break
            else:
                if highs[j] >= fvg.bottom:
                    fvg.partially_filled = True
                if highs[j] >= fvg.top or closes[j] > fvg.top:
                    fvg.mitigated = True
                    fvg.mitigated_index = j
                    break

    return fvgs


def detect_order_blocks(
    df: pd.DataFrame,
    atr: pd.Series,
    structure_events: list[StructureEvent],
    displacement_atr_mult: float,
    max_age_bars: int,
) -> list[OrderBlock]:
    """Detect institutional Order Blocks (last opposing candle before displacement/BOS)."""
    n = len(df)
    if n < 5:
        return []

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)
    times = pd.to_datetime(df["time"]).tolist()

    structure_bars = {ev.index: ev for ev in structure_events}
    obs: list[OrderBlock] = []
    seen_candle_indices: set[tuple[int, Bias]] = set()

    for i in range(2, n):
        body = closes[i] - opens[i]
        cur_atr = max(float(atr_arr[i]), 1e-6)
        ev = structure_bars.get(i)

        is_bull_disp = body >= cur_atr * displacement_atr_mult or (
            ev is not None and ev.direction == Bias.BULLISH and body > 0
        )
        is_bear_disp = (-body) >= cur_atr * displacement_atr_mult or (
            ev is not None and ev.direction == Bias.BEARISH and body < 0
        )

        if is_bull_disp:
            for k in range(i - 1, max(i - 6, -1), -1):
                if closes[k] < opens[k]:  # Last bearish candle
                    key = (k, Bias.BULLISH)
                    if key not in seen_candle_indices:
                        seen_candle_indices.add(key)
                        obs.append(
                            OrderBlock(
                                id=f"OB_BULL_{k}",
                                direction=Bias.BULLISH,
                                candle_index=k,
                                candle_time=times[k],
                                high=float(highs[k]),
                                low=float(lows[k]),
                                open=float(opens[k]),
                                close=float(closes[k]),
                                displacement_index=i,
                            )
                        )
                    break

        if is_bear_disp:
            for k in range(i - 1, max(i - 6, -1), -1):
                if closes[k] > opens[k]:  # Last bullish candle
                    key = (k, Bias.BEARISH)
                    if key not in seen_candle_indices:
                        seen_candle_indices.add(key)
                        obs.append(
                            OrderBlock(
                                id=f"OB_BEAR_{k}",
                                direction=Bias.BEARISH,
                                candle_index=k,
                                candle_time=times[k],
                                high=float(highs[k]),
                                low=float(lows[k]),
                                open=float(opens[k]),
                                close=float(closes[k]),
                                displacement_index=i,
                            )
                        )
                    break

    last_idx = n - 1
    for ob in obs:
        if last_idx - ob.candle_index > max_age_bars:
            ob.invalidated = True
            continue
        for j in range(ob.displacement_index + 1, last_idx):
            if ob.direction == Bias.BULLISH:
                if closes[j] < ob.low:
                    ob.invalidated = True
                    break
                if lows[j] <= ob.high and closes[j] > ob.low:
                    ob.mitigated = True
            else:
                if closes[j] > ob.high:
                    ob.invalidated = True
                    break
                if highs[j] >= ob.low and closes[j] < ob.high:
                    ob.mitigated = True

    return obs


def compute_dealing_range(swings: list[SwingPoint], bias: Bias) -> Optional[DealingRange]:
    """Compute current Premium/Discount dealing range from latest valid swing high and low."""
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]
    if not highs or not lows:
        return None
    latest_high = highs[-1].price
    latest_low = lows[-1].price
    if latest_high <= latest_low:
        # Walk back through recent swings to find the most recent valid high > low range
        found_pair: Optional[tuple[float, float]] = None
        for h in reversed(highs[-5:]):
            for l in reversed(lows[-5:]):
                if h.price > l.price:
                    found_pair = (h.price, l.price)
                    break
            if found_pair is not None:
                break
        if found_pair is None:
            return None
        latest_high, latest_low = found_pair
    return DealingRange(
        high=latest_high,
        low=latest_low,
        equilibrium=(latest_high + latest_low) * 0.5,
        bias=bias,
    )


def analyze_chart(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    smc_cfg: SMCConfig,
    is_htf: bool = False,
) -> ChartAnalysis:
    """Run full SMC chart understanding on an OHLC DataFrame."""
    if df.empty:
        raise ValueError(f"Cannot analyze empty DataFrame for {symbol} {timeframe}")

    work = df.sort_values("time").reset_index(drop=True)
    lookback = smc_cfg.swing_lookback_htf if is_htf else smc_cfg.swing_lookback_ltf
    atr_series = compute_atr(work, period=14)
    swings = detect_swings(work, lookback=lookback)
    structure_events, bias = detect_structure(work, swings=swings, lookback=lookback)
    fvgs = detect_fvgs(
        work,
        min_gap_points=smc_cfg.fvg_min_gap_points,
        max_age_bars=smc_cfg.max_fvg_age_bars,
    )
    obs = detect_order_blocks(
        work,
        atr=atr_series,
        structure_events=structure_events,
        displacement_atr_mult=smc_cfg.ob_displacement_atr_mult,
        max_age_bars=smc_cfg.max_ob_age_bars,
    )
    dealing_range = compute_dealing_range(swings, bias=bias)

    return ChartAnalysis(
        symbol=symbol,
        timeframe=timeframe,
        as_of=pd.to_datetime(work["time"].iloc[-1]).to_pydatetime(),
        last_close=float(work["close"].iloc[-1]),
        atr=float(atr_series.iloc[-1]),
        bias=bias,
        swings=swings,
        structure_events=structure_events,
        fvgs=fvgs,
        order_blocks=obs,
        dealing_range=dealing_range,
    )


def format_chart_summary(analysis: ChartAnalysis) -> str:
    """Create a concise human-readable report of how the bot understands the chart."""
    last_ev = analysis.structure_events[-1] if analysis.structure_events else None
    ev_str = (
        f"{last_ev.kind.value} ({last_ev.direction.value}) @ {last_ev.broken_level:.2f}"
        if last_ev
        else "None"
    )
    dr = analysis.dealing_range
    if dr is not None:
        zone = dr.zone_of(analysis.last_close)
        dr_str = f"[{dr.low:.2f} - {dr.high:.2f}] eq={dr.equilibrium:.2f} ({zone})"
    else:
        dr_str = "N/A"

    return (
        f"[{analysis.symbol} {analysis.timeframe}] Close={analysis.last_close:.2f} | "
        f"Bias={analysis.bias.value} | ATR={analysis.atr:.2f} | "
        f"Last Structure={ev_str} | Range={dr_str} | "
        f"Active FVGs={len(analysis.active_fvgs)} | Active OBs={len(analysis.active_order_blocks)}"
    )
