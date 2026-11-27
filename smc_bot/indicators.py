"""Technical indicators (EMA, RSI) and tick-volume institutional footprint analysis."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from smc_bot.config import IndicatorsConfig
from smc_bot.models import Bias


@dataclass(slots=True)
class IndicatorContext:
    ema_fast: float
    ema_mid: float
    ema_slow: float
    ema_bias: Bias
    rsi: float
    rel_volume: float
    recent_max_rel_volume: float
    volume_spike: bool
    institutional_pressure: Bias


def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    """Compute Wilder RSI on a close price series."""
    if len(closes) < period + 2:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    last_loss = float(avg_loss.iloc[-1])
    last_gain = float(avg_gain.iloc[-1])
    if last_loss <= 1e-12:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def analyze_indicators(
    df: pd.DataFrame,
    cfg: IndicatorsConfig,
    htf_df: pd.DataFrame | None = None,
) -> IndicatorContext:
    """Compute EMA alignment, RSI, and tick-volume institutional spike/absorption footprint."""
    sorted_df = df.sort_values("time").reset_index(drop=True)
    closes = sorted_df["close"].astype(float)
    last_close = float(closes.iloc[-1])

    ema_fast = float(closes.ewm(span=cfg.ema_fast, adjust=False).mean().iloc[-1])
    ema_mid = float(closes.ewm(span=cfg.ema_mid, adjust=False).mean().iloc[-1])

    slow_series = (htf_df.sort_values("time")["close"].astype(float) if htf_df is not None and len(htf_df) >= cfg.ema_slow else closes)
    ema_slow = float(slow_series.ewm(span=cfg.ema_slow, adjust=False).mean().iloc[-1])

    if last_close > ema_fast > ema_mid:
        ema_bias = Bias.BULLISH
    elif last_close < ema_fast < ema_mid:
        ema_bias = Bias.BEARISH
    else:
        ema_bias = Bias.NEUTRAL

    rsi = compute_rsi(closes, period=cfg.rsi_period)

    vols = sorted_df["tick_volume"].astype(float) if "tick_volume" in sorted_df.columns else pd.Series([1.0] * len(sorted_df))
    vol_ma = vols.rolling(window=max(2, cfg.volume_ma_period), min_periods=1).mean()
    rel_vols = vols / vol_ma.replace(0.0, 1.0)
    rel_volume = round(float(rel_vols.iloc[-1]), 2)
    recent_window = sorted_df.iloc[-5:]
    recent_rel = rel_vols.iloc[-5:]
    recent_max_rel = round(float(recent_rel.max()), 2)
    volume_spike = recent_max_rel >= cfg.volume_spike_mult

    # Infer institutional buying vs selling pressure on the highest-volume recent bar
    pressure = Bias.NEUTRAL
    if volume_spike and len(recent_window) > 0:
        peak_pos = int(recent_rel.to_numpy().argmax())
        bar = recent_window.iloc[peak_pos]
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])
        rng = max(h - l, 1e-9)
        lower_wick_ratio = (min(o, c) - l) / rng
        upper_wick_ratio = (h - max(o, c)) / rng
        if c > o or lower_wick_ratio >= 0.40:
            pressure = Bias.BULLISH
        elif c < o or upper_wick_ratio >= 0.40:
            pressure = Bias.BEARISH

    return IndicatorContext(
        ema_fast=round(ema_fast, 2),
        ema_mid=round(ema_mid, 2),
        ema_slow=round(ema_slow, 2),
        ema_bias=ema_bias,
        rsi=rsi,
        rel_volume=rel_volume,
        recent_max_rel_volume=recent_max_rel,
        volume_spike=volume_spike,
        institutional_pressure=pressure,
    )
