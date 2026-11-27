"""Unit tests for SMC chart analyzer and Timezone Liquidity engine."""

from __future__ import annotations

from datetime import datetime, timedelta
import pandas as pd

from smc_bot.chart_analyzer import analyze_chart
from smc_bot.config import SMCConfig, TimezoneLiquidityConfig, KillzoneWindow
from smc_bot.models import Bias, PoolType, StructureType
from smc_bot.timezone_liquidity import (
    detect_liquidity_sweeps,
    extract_session_liquidity_pools,
    get_active_killzone,
    to_market_time,
)


def _make_ohlc(rows: list[tuple[float, float, float, float]], start: datetime, step_min: int = 5) -> pd.DataFrame:
    data = []
    for i, (o, h, l, c) in enumerate(rows):
        data.append(
            {
                "time": start + timedelta(minutes=i * step_min),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "tick_volume": 100,
            }
        )
    return pd.DataFrame(data)


def test_killzone_detection_ny_timezone() -> None:
    cfg = TimezoneLiquidityConfig(
        market_timezone="America/New_York",
        broker_utc_offset_hours=0,
        asian_start="20:00",
        asian_end="00:00",
        killzones={
            "london": KillzoneWindow(True, "02:00", "05:00"),
            "ny_am": KillzoneWindow(True, "07:00", "10:00"),
        },
    )
    # In Nov 2026 (EST = UTC-5): 07:30 UTC -> 02:30 NY (London killzone)
    dt_london = datetime(2026, 11, 10, 7, 30)
    assert to_market_time(dt_london, cfg).hour == 2
    assert get_active_killzone(dt_london, cfg) == "london"

    # 13:00 UTC -> 08:00 NY (NY AM killzone)
    assert get_active_killzone(datetime(2026, 11, 10, 13, 0), cfg) == "ny_am"

    # 02:00 UTC -> 21:00 NY (Asian range)
    assert get_active_killzone(datetime(2026, 11, 10, 2, 0), cfg) == "asian"

    # 16:00 UTC -> 11:00 NY (Outside)
    assert get_active_killzone(datetime(2026, 11, 10, 16, 0), cfg) == "NONE"


def test_bos_choch_fvg_and_order_block_detection() -> None:
    # Build a deterministic pattern:
    # 1. Rise to a swing high @ 2610, dip to swing low @ 2602, break above 2610 (BOS BULLISH)
    # 2. Leave a bullish FVG & Order Block, then break below swing low (CHOCH BEARISH)
    rows = [
        (2600, 2603, 2599, 2602),
        (2602, 2606, 2601, 2605),
        (2605, 2610, 2604, 2608),  # Swing high at index 2 (2610)
        (2608, 2609, 2604, 2605),
        (2605, 2606, 2602, 2603),  # Swing low at index 4 (2602), bearish candle (OB candidate)
        (2603, 2608, 2602.5, 2607.5),
        (2607.5, 2614, 2607, 2613),  # Impulse breaks 2610 -> BOS BULLISH + FVG (low 2607 > high[4]=2606)
        (2613, 2615, 2611, 2612),
        (2612, 2613, 2609, 2610),
        (2610, 2611, 2606, 2607),
        (2607, 2608, 2600, 2601),   # Close below 2602 -> CHOCH BEARISH
        (2601, 2603, 2599, 2600),
    ]
    df = _make_ohlc(rows, start=datetime(2026, 11, 10, 12, 0), step_min=5)
    smc_cfg = SMCConfig(
        swing_lookback_htf=2,
        swing_lookback_ltf=2,
        fvg_min_gap_points=0.5,
        ob_displacement_atr_mult=1.0,
    )
    analysis = analyze_chart(df, "XAUUSD", "M5", smc_cfg, is_htf=False)

    assert any(s.kind == "HIGH" and s.price == 2610 for s in analysis.swings)
    assert any(s.kind == "LOW" and s.price == 2602 for s in analysis.swings)
    assert any(e.kind == StructureType.BOS and e.direction == Bias.BULLISH for e in analysis.structure_events)
    assert any(e.kind == StructureType.CHOCH and e.direction == Bias.BEARISH for e in analysis.structure_events)
    assert any(f.direction == Bias.BULLISH and f.bottom == 2606 and f.top == 2607 for f in analysis.fvgs)
    assert any(ob.direction == Bias.BULLISH for ob in analysis.order_blocks)


def test_asian_range_and_liquidity_sweep() -> None:
    cfg = TimezoneLiquidityConfig(market_timezone="America/New_York", broker_utc_offset_hours=0)
    # 01:00 UTC = 20:00 NY (Asian start); build 4 Asian bars then sweep Asian Low at 07:30 UTC (02:30 NY)
    rows = []
    start = datetime(2026, 11, 10, 1, 0)  # 20:00 NY
    # Asian bars (20:00 - 20:15 NY)
    for _ in range(4):
        rows.append((2650.0, 2652.0, 2648.0, 2651.0))
    # Fill until 07:30 UTC (78 bars of 5m = 6.5 hours)
    for _ in range(74):
        rows.append((2650.5, 2651.5, 2649.0, 2650.5))
    # Sweep candle below Asian Low (2648.0) and reclaim above 2648.0
    rows.append((2649.5, 2651.0, 2646.8, 2649.2))

    df = _make_ohlc(rows, start=start, step_min=5)
    pools = extract_session_liquidity_pools(df, cfg)
    asian_low = [p for p in pools if p.pool_type == PoolType.ASIAN_LOW]
    assert len(asian_low) == 1
    assert asian_low[0].price == 2648.0

    sweeps = detect_liquidity_sweeps(df, pools, lookback_bars=10)
    assert len(sweeps) == 1
    assert sweeps[0].direction_hint == Bias.BULLISH
    assert sweeps[0].wick_extreme == 2646.8
