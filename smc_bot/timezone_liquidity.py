"""Timezone-aware session killzones, Asian range, PDH/PDL, EQH/EQL, and liquidity sweep detection."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from smc_bot.config import TimezoneLiquidityConfig
from smc_bot.models import (
    Bias,
    LiquidityPool,
    LiquiditySweep,
    PoolType,
    SwingPoint,
)


def _parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":")
    return time(hour=int(hh), minute=int(mm))


def _in_time_window(t: time, start: time, end: time) -> bool:
    if start <= end:
        return start <= t < end
    # Midnight wrap-around (e.g., 20:00 -> 00:00 or 22:00 -> 02:00)
    return t >= start or t < end


def to_market_time(dt: datetime | pd.Timestamp, cfg: TimezoneLiquidityConfig) -> datetime:
    """Convert a naive (broker offset) or tz-aware timestamp to market timezone (e.g. America/New_York)."""
    if isinstance(dt, pd.Timestamp):
        py_dt = dt.to_pydatetime()
    else:
        py_dt = dt

    if py_dt.tzinfo is None:
        broker_tz = timezone(timedelta(hours=cfg.broker_utc_offset_hours))
        py_dt = py_dt.replace(tzinfo=broker_tz)
    return py_dt.astimezone(ZoneInfo(cfg.market_timezone))


def get_active_killzone(dt: datetime | pd.Timestamp, cfg: TimezoneLiquidityConfig) -> str:
    """Return active killzone name ('london', 'ny_am', 'ny_pm', 'asian') or 'NONE'."""
    ny_dt = to_market_time(dt, cfg)
    t = ny_dt.time()

    for name, kz in cfg.killzones.items():
        if not kz.enabled:
            continue
        if _in_time_window(t, _parse_hhmm(kz.start), _parse_hhmm(kz.end)):
            return name

    if _in_time_window(t, _parse_hhmm(cfg.asian_start), _parse_hhmm(cfg.asian_end)):
        return "asian"
    return "NONE"


def _ny_trading_day(ny_dt: datetime) -> datetime.date:
    """Group timestamps so 20:00-23:59 NY belongs to the upcoming NY trading day."""
    if ny_dt.hour >= 17:
        return (ny_dt + timedelta(days=1)).date()
    return ny_dt.date()


def extract_session_liquidity_pools(
    df: pd.DataFrame,
    cfg: TimezoneLiquidityConfig,
) -> list[LiquidityPool]:
    """Compute Asian Range High/Low and Previous Day High/Low (PDH/PDL) in market timezone."""
    if df.empty:
        return []

    work = df.sort_values("time").reset_index(drop=True)
    ny_times = [to_market_time(t, cfg) for t in work["time"]]
    trading_days = [_ny_trading_day(nt) for nt in ny_times]

    work = work.copy()
    work["ny_time"] = ny_times
    work["trading_day"] = trading_days

    current_day = trading_days[-1]
    latest_ny = ny_times[-1]
    pools: list[LiquidityPool] = []

    asian_start = _parse_hhmm(cfg.asian_start)
    asian_end = _parse_hhmm(cfg.asian_end)

    # 1. Asian Range for current trading day (only valid once Asian session has started;
    #    ideally swept during London/NY after Asian session ends)
    asian_mask = [
        (d == current_day) and _in_time_window(nt.time(), asian_start, asian_end)
        for d, nt in zip(work["trading_day"], work["ny_time"])
    ]
    asian_df = work.loc[asian_mask]
    if not asian_df.empty and (
        not _in_time_window(latest_ny.time(), asian_start, asian_end) or len(asian_df) >= 4
    ):
        a_high = float(asian_df["high"].max())
        a_low = float(asian_df["low"].min())
        a_time = pd.to_datetime(asian_df["time"].iloc[-1]).to_pydatetime()
        pools.append(
            LiquidityPool(
                id=f"ASIAN_HIGH_{current_day}",
                pool_type=PoolType.ASIAN_HIGH,
                side="BSL",
                price=a_high,
                created_time=a_time,
            )
        )
        pools.append(
            LiquidityPool(
                id=f"ASIAN_LOW_{current_day}",
                pool_type=PoolType.ASIAN_LOW,
                side="SSL",
                price=a_low,
                created_time=a_time,
            )
        )

    # 2. Previous Trading Day High / Low (PDH / PDL)
    unique_days = sorted(set(trading_days))
    if len(unique_days) >= 2:
        prev_day = unique_days[-2]
        prev_df = work.loc[work["trading_day"] == prev_day]
        if not prev_df.empty:
            pdh = float(prev_df["high"].max())
            pdl = float(prev_df["low"].min())
            p_time = pd.to_datetime(prev_df["time"].iloc[-1]).to_pydatetime()
            pools.append(
                LiquidityPool(
                    id=f"PDH_{prev_day}",
                    pool_type=PoolType.PDH,
                    side="BSL",
                    price=pdh,
                    created_time=p_time,
                )
            )
            pools.append(
                LiquidityPool(
                    id=f"PDL_{prev_day}",
                    pool_type=PoolType.PDL,
                    side="SSL",
                    price=pdl,
                    created_time=p_time,
                )
            )

    return pools


def extract_swing_and_equal_pools(
    swings: list[SwingPoint],
    tolerance_points: float,
    max_recent: int = 8,
) -> list[LiquidityPool]:
    """Identify Equal Highs (EQH), Equal Lows (EQL), and major Swing High/Low liquidity pools."""
    pools: list[LiquidityPool] = []
    recent_highs = [s for s in swings if s.kind == "HIGH"][-max_recent:]
    recent_lows = [s for s in swings if s.kind == "LOW"][-max_recent:]

    # Equal Highs
    for i in range(len(recent_highs)):
        for j in range(i + 1, len(recent_highs)):
            if abs(recent_highs[i].price - recent_highs[j].price) <= tolerance_points:
                avg_price = (recent_highs[i].price + recent_highs[j].price) * 0.5
                pools.append(
                    LiquidityPool(
                        id=f"EQH_{recent_highs[i].index}_{recent_highs[j].index}",
                        pool_type=PoolType.EQH,
                        side="BSL",
                        price=avg_price,
                        created_time=recent_highs[j].time,
                    )
                )

    # Equal Lows
    for i in range(len(recent_lows)):
        for j in range(i + 1, len(recent_lows)):
            if abs(recent_lows[i].price - recent_lows[j].price) <= tolerance_points:
                avg_price = (recent_lows[i].price + recent_lows[j].price) * 0.5
                pools.append(
                    LiquidityPool(
                        id=f"EQL_{recent_lows[i].index}_{recent_lows[j].index}",
                        pool_type=PoolType.EQL,
                        side="SSL",
                        price=avg_price,
                        created_time=recent_lows[j].time,
                    )
                )

    # Individual recent Swing Highs / Lows as structural liquidity
    for s in recent_highs[-3:]:
        pools.append(
            LiquidityPool(
                id=f"SWING_H_{s.index}",
                pool_type=PoolType.SWING_HIGH,
                side="BSL",
                price=s.price,
                created_time=s.time,
            )
        )
    for s in recent_lows[-3:]:
        pools.append(
            LiquidityPool(
                id=f"SWING_L_{s.index}",
                pool_type=PoolType.SWING_LOW,
                side="SSL",
                price=s.price,
                created_time=s.time,
            )
        )

    return pools


def _to_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def detect_liquidity_sweeps(
    df: pd.DataFrame,
    pools: list[LiquidityPool],
    lookback_bars: int,
) -> list[LiquiditySweep]:
    """Detect recent wick sweeps & rejections above BSL or below SSL pools."""
    if df.empty or not pools:
        return []

    work = df.sort_values("time").reset_index(drop=True)
    n = len(work)
    start_idx = max(0, n - lookback_bars)
    highs = work["high"].to_numpy(dtype=float)
    lows = work["low"].to_numpy(dtype=float)
    closes = work["close"].to_numpy(dtype=float)
    times = pd.to_datetime(work["time"]).tolist()

    sweeps: list[LiquiditySweep] = []

    for pool in pools:
        pool_t = _to_naive_utc(pool.created_time)
        for i in range(start_idx, n):
            bar_t = times[i].to_pydatetime() if hasattr(times[i], "to_pydatetime") else times[i]
            bar_t_cmp = _to_naive_utc(bar_t)
            if bar_t_cmp <= pool_t:
                continue

            if pool.side == "SSL":
                # Wick dips below sell-side liquidity and reclaims at or above it
                reclaimed = closes[i] >= pool.price or (
                    i + 1 < n and closes[i + 1] > pool.price
                )
                if lows[i] < pool.price and reclaimed:
                    pool.swept = True
                    pool.swept_index = i
                    pool.swept_time = bar_t
                    sweeps.append(
                        LiquiditySweep(
                            pool=pool,
                            sweep_index=i,
                            sweep_time=bar_t,
                            wick_extreme=float(lows[i]),
                            close_price=float(closes[i]),
                            direction_hint=Bias.BULLISH,
                        )
                    )
                    break
            else:
                # Wick spikes above buy-side liquidity and rejects back below it
                rejected = closes[i] <= pool.price or (
                    i + 1 < n and closes[i + 1] < pool.price
                )
                if highs[i] > pool.price and rejected:
                    pool.swept = True
                    pool.swept_index = i
                    pool.swept_time = bar_t
                    sweeps.append(
                        LiquiditySweep(
                            pool=pool,
                            sweep_index=i,
                            sweep_time=bar_t,
                            wick_extreme=float(highs[i]),
                            close_price=float(closes[i]),
                            direction_hint=Bias.BEARISH,
                        )
                    )
                    break

    sweeps.sort(key=lambda s: s.sweep_index)
    return sweeps
