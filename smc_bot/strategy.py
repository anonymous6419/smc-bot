"""Multi-strategy engine: SMC Liquidity, Session Breakout (ORB), EMA Trend Pullback, and StrategyRouter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import pandas as pd

from smc_bot.chart_analyzer import analyze_chart, format_chart_summary
from smc_bot.config import BotConfig
from smc_bot.indicators import IndicatorContext, analyze_indicators
from smc_bot.models import (
    Bias,
    ChartAnalysis,
    FairValueGap,
    LiquidityPool,
    LiquiditySweep,
    OrderBlock,
    OrderSide,
    PoolType,
    StructureEvent,
    TradeSignal,
)
from smc_bot.news_feed import NewsContext
from smc_bot.timezone_liquidity import (
    detect_liquidity_sweeps,
    extract_session_liquidity_pools,
    extract_swing_and_equal_pools,
    get_active_killzone,
)


@dataclass
class EvaluationSnapshot:
    h1_analysis: ChartAnalysis
    m15_analysis: ChartAnalysis
    m5_analysis: ChartAnalysis
    m1_analysis: Optional[ChartAnalysis]
    killzone: str
    pools: list[LiquidityPool]
    sweeps: list[LiquiditySweep]
    htf_bias: Bias
    signal: Optional[TradeSignal]
    decision_reason: str
    news_context: Optional[NewsContext] = None
    indicators: Optional[IndicatorContext] = None
    active_strategy_mode: str = "smc"
    candidate_signals: list[TradeSignal] = field(default_factory=list)


@dataclass
class _MarketContext:
    h1: ChartAnalysis
    m15: ChartAnalysis
    m5: ChartAnalysis
    m1: Optional[ChartAnalysis]
    m5_sorted: pd.DataFrame
    m1_df: Optional[pd.DataFrame]
    last_bar: pd.Series
    last_time: datetime
    killzone: str
    pools: list[LiquidityPool]
    sweeps: list[LiquiditySweep]
    htf_bias: Bias
    indicators: Optional[IndicatorContext]
    current_spread_points: Optional[float]
    news_context: Optional[NewsContext]


def _select_target_for_cfg(
    cfg: BotConfig,
    side: OrderSide,
    entry: float,
    sl_distance: float,
    pools: list[LiquidityPool],
    htf_swings: list,
) -> float:
    """Select opposing unswept liquidity pool within [min_rr, max_tp_rr], or fixed/fallback default_tp_rr."""
    if cfg.risk.tp_mode.lower() == "fixed_rr":
        if side == OrderSide.BUY:
            return entry + sl_distance * cfg.risk.default_tp_rr
        return entry - sl_distance * cfg.risk.default_tp_rr

    min_tp_dist = sl_distance * cfg.risk.min_rr
    max_reasonable_dist = sl_distance * cfg.risk.max_tp_rr
    candidates: list[float] = []

    target_side = "BSL" if side == OrderSide.BUY else "SSL"
    for pool in pools:
        if pool.swept or pool.side != target_side:
            continue
        dist = (pool.price - entry) if side == OrderSide.BUY else (entry - pool.price)
        if min_tp_dist <= dist <= max_reasonable_dist:
            candidates.append(pool.price)

    for sw in htf_swings:
        if side == OrderSide.BUY and sw.kind == "HIGH":
            dist = sw.price - entry
            if min_tp_dist <= dist <= max_reasonable_dist:
                candidates.append(sw.price)
        elif side == OrderSide.SELL and sw.kind == "LOW":
            dist = entry - sw.price
            if min_tp_dist <= dist <= max_reasonable_dist:
                candidates.append(sw.price)

    if candidates:
        return min(candidates) if side == OrderSide.BUY else max(candidates)

    if side == OrderSide.BUY:
        return entry + sl_distance * cfg.risk.default_tp_rr
    return entry - sl_distance * cfg.risk.default_tp_rr


def _finalize_signal_targets(
    cfg: BotConfig,
    side: OrderSide,
    entry_price: float,
    raw_sl_anchor: float,
    buffer: float,
    pools: list[LiquidityPool],
    htf_swings: list,
) -> tuple[Optional[tuple[float, float, float]], str]:
    """Clamp SL within [min_sl_points, max_sl_points], pick TP, and verify min_rr."""
    if side == OrderSide.BUY:
        sl = round(raw_sl_anchor - buffer, 2)
        sl_dist = entry_price - sl
        if sl_dist < cfg.risk.min_sl_points:
            sl = round(entry_price - cfg.risk.min_sl_points, 2)
            sl_dist = entry_price - sl
    else:
        sl = round(raw_sl_anchor + buffer, 2)
        sl_dist = sl - entry_price
        if sl_dist < cfg.risk.min_sl_points:
            sl = round(entry_price + cfg.risk.min_sl_points, 2)
            sl_dist = sl - entry_price

    if sl_dist <= 0:
        return None, "Invalid non-positive SL distance"
    if sl_dist > cfg.risk.max_sl_points:
        return None, f"Structural SL distance {sl_dist:.2f} exceeds max_sl_points {cfg.risk.max_sl_points:.2f}"

    tp = round(_select_target_for_cfg(cfg, side, entry_price, sl_dist, pools, htf_swings), 2)
    tp_dist = (tp - entry_price) if side == OrderSide.BUY else (entry_price - tp)
    rr = round(tp_dist / max(sl_dist, 1e-6), 2)
    if rr < cfg.risk.min_rr:
        return None, f"Calculated R:R {rr:.2f} below min_rr {cfg.risk.min_rr:.2f}"

    return (sl, tp, rr), ""


def _determine_htf_bias(
    h1: ChartAnalysis,
    m15: ChartAnalysis,
    m15_len: Optional[int] = None,
) -> Bias:
    """Resolve macro directional bias from H1 and M15 SMC structure."""
    if h1.bias != Bias.NEUTRAL and m15.bias == h1.bias:
        return h1.bias
    if h1.bias == Bias.NEUTRAL and m15.bias != Bias.NEUTRAL:
        return m15.bias
    if m15.bias == Bias.NEUTRAL and h1.bias != Bias.NEUTRAL:
        return h1.bias
    if m15.structure_events:
        last_m15 = m15.structure_events[-1]
        is_recent = True if m15_len is None else (m15_len - 1 - last_m15.index) <= 12
        if last_m15.kind.value == "CHOCH" and is_recent:
            return last_m15.direction
    return Bias.NEUTRAL


def _build_market_context(
    cfg: BotConfig,
    h1_df: pd.DataFrame,
    m15_df: pd.DataFrame,
    m5_df: pd.DataFrame,
    m1_df: Optional[pd.DataFrame] = None,
    current_spread_points: Optional[float] = None,
    news_context: Optional[NewsContext] = None,
    force_indicators: bool = False,
) -> _MarketContext:
    sym = cfg.symbol
    tfs = cfg.timeframes

    h1 = analyze_chart(h1_df, sym, tfs.htf_bias, cfg.smc, is_htf=True)
    m15 = analyze_chart(m15_df, sym, tfs.htf_structure, cfg.smc, is_htf=True)
    m5 = analyze_chart(m5_df, sym, tfs.ltf_entry, cfg.smc, is_htf=False)
    m1 = (
        analyze_chart(m1_df, sym, tfs.ltf_micro, cfg.smc, is_htf=False)
        if m1_df is not None and not m1_df.empty
        else None
    )

    m5_sorted = m5_df.sort_values("time").reset_index(drop=True)
    last_bar = m5_sorted.iloc[-1]
    last_time = pd.to_datetime(last_bar["time"]).to_pydatetime()

    killzone = get_active_killzone(last_time, cfg.timezone_liquidity)
    session_pools = extract_session_liquidity_pools(m15_df, cfg.timezone_liquidity)
    htf_pools = extract_swing_and_equal_pools(
        h1.swings + m15.swings,
        tolerance_points=cfg.smc.eq_level_tolerance_points,
    )
    all_pools = session_pools + htf_pools
    sweeps = detect_liquidity_sweeps(
        m5_sorted,
        all_pools,
        lookback_bars=cfg.timezone_liquidity.sweep_lookback_bars,
    )
    htf_bias = _determine_htf_bias(h1, m15, m15_len=len(m15_df))
    ind_ctx = (
        analyze_indicators(m5_sorted, cfg.indicators, htf_df=h1_df)
        if (cfg.indicators.enabled or force_indicators)
        else None
    )

    return _MarketContext(
        h1=h1,
        m15=m15,
        m5=m5,
        m1=m1,
        m5_sorted=m5_sorted,
        m1_df=m1_df,
        last_bar=last_bar,
        last_time=last_time,
        killzone=killzone,
        pools=all_pools,
        sweeps=sweeps,
        htf_bias=htf_bias,
        indicators=ind_ctx,
        current_spread_points=current_spread_points,
        news_context=news_context,
    )


def _check_global_guards(cfg: BotConfig, ctx: _MarketContext) -> Optional[str]:
    if ctx.news_context is not None and ctx.news_context.in_blackout:
        return ctx.news_context.blackout_reason or "High-impact news blackout active"
    if (
        ctx.current_spread_points is not None
        and ctx.current_spread_points > cfg.risk.max_spread_points
    ):
        return f"Spread too wide ({ctx.current_spread_points:.2f} > {cfg.risk.max_spread_points:.2f})"
    return None


def _make_snapshot(
    ctx: _MarketContext,
    signal: Optional[TradeSignal],
    reason: str,
    mode: str = "smc",
    candidates: Optional[list[TradeSignal]] = None,
) -> EvaluationSnapshot:
    return EvaluationSnapshot(
        h1_analysis=ctx.h1,
        m15_analysis=ctx.m15,
        m5_analysis=ctx.m5,
        m1_analysis=ctx.m1,
        killzone=ctx.killzone,
        pools=ctx.pools,
        sweeps=ctx.sweeps,
        htf_bias=ctx.htf_bias,
        signal=signal,
        decision_reason=reason,
        news_context=ctx.news_context,
        indicators=ctx.indicators,
        active_strategy_mode=mode,
        candidate_signals=list(candidates or ([] if signal is None else [signal])),
    )


class SMCLiquidityStrategy:
    """Combines HTF SMC bias, session killzone liquidity sweeps, and LTF OB/FVG entries."""

    name = "SMC"

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg

    def _determine_htf_bias(self, h1: ChartAnalysis, m15: ChartAnalysis) -> Bias:
        return _determine_htf_bias(h1, m15)

    def _find_entry_zone(
        self,
        direction: Bias,
        m5: ChartAnalysis,
        last_bar: pd.Series,
        min_ref_index: int,
    ) -> Optional[tuple[str, float, float]]:
        """Find an active aligned FVG, Order Block, or OB+FVG confluence tapped by the current bar."""
        low = float(last_bar["low"])
        high = float(last_bar["high"])
        close = float(last_bar["close"])
        open_p = float(last_bar["open"])

        if direction == Bias.BULLISH and close <= open_p:
            return None
        if direction == Bias.BEARISH and close >= open_p:
            return None

        aligned_obs: list[OrderBlock] = [
            ob
            for ob in m5.active_order_blocks
            if ob.direction == direction and ob.displacement_index >= min_ref_index
        ]
        aligned_fvgs: list[FairValueGap] = [
            f
            for f in m5.active_fvgs
            if f.direction == direction and f.created_index >= min_ref_index
        ]

        tapped_ob: Optional[OrderBlock] = None
        for ob in reversed(aligned_obs):
            if direction == Bias.BULLISH:
                if low <= ob.high and close >= ob.low:
                    tapped_ob = ob
                    break
            else:
                if high >= ob.low and close <= ob.high:
                    tapped_ob = ob
                    break

        tapped_fvg: Optional[FairValueGap] = None
        for fvg in reversed(aligned_fvgs):
            if direction == Bias.BULLISH:
                if low <= fvg.top and close >= fvg.bottom:
                    tapped_fvg = fvg
                    break
            else:
                if high >= fvg.bottom and close <= fvg.top:
                    tapped_fvg = fvg
                    break

        if tapped_ob and tapped_fvg:
            return (
                "OB+FVG",
                min(tapped_ob.low, tapped_fvg.bottom),
                max(tapped_ob.high, tapped_fvg.top),
            )
        if tapped_ob:
            return ("OB", tapped_ob.low, tapped_ob.high)
        if tapped_fvg:
            return ("FVG", tapped_fvg.bottom, tapped_fvg.top)
        return None

    def _select_target(
        self,
        side: OrderSide,
        entry: float,
        sl_distance: float,
        pools: list[LiquidityPool],
        htf_swings: list,
    ) -> float:
        return _select_target_for_cfg(self.cfg, side, entry, sl_distance, pools, htf_swings)

    def _evaluate_context(self, ctx: _MarketContext) -> tuple[Optional[TradeSignal], str]:
        guard_err = _check_global_guards(self.cfg, ctx)
        if guard_err:
            return None, guard_err

        if self.cfg.timezone_liquidity.require_killzone_for_entry and ctx.killzone in ("NONE", "asian"):
            return None, f"Outside trading killzone (current={ctx.killzone})"

        if ctx.htf_bias == Bias.NEUTRAL:
            return None, "HTF bias is NEUTRAL (H1/M15 not aligned)"

        ind_ctx = ctx.indicators
        if ind_ctx is not None:
            if (
                self.cfg.indicators.use_ema
                and self.cfg.indicators.require_ema_alignment
                and ind_ctx.ema_bias != Bias.NEUTRAL
                and ind_ctx.ema_bias != ctx.htf_bias
            ):
                return (
                    None,
                    f"EMA({self.cfg.indicators.ema_fast}/{self.cfg.indicators.ema_mid}) trend ({ind_ctx.ema_bias.value}) opposes HTF bias ({ctx.htf_bias.value})",
                )
            if self.cfg.indicators.use_rsi and self.cfg.indicators.avoid_rsi_extremes:
                if ctx.htf_bias == Bias.BULLISH and ind_ctx.rsi >= self.cfg.indicators.rsi_overbought:
                    return None, f"RSI overbought ({ind_ctx.rsi:.1f} >= {self.cfg.indicators.rsi_overbought:.1f}) for BUY"
                if ctx.htf_bias == Bias.BEARISH and ind_ctx.rsi <= self.cfg.indicators.rsi_oversold:
                    return None, f"RSI oversold ({ind_ctx.rsi:.1f} <= {self.cfg.indicators.rsi_oversold:.1f}) for SELL"
            if (
                self.cfg.indicators.use_volume
                and self.cfg.indicators.require_volume_confirmation
                and not (ind_ctx.volume_spike and ind_ctx.institutional_pressure == ctx.htf_bias)
            ):
                return (
                    None,
                    f"Waiting for institutional volume spike in {ctx.htf_bias.value} direction (RelVol={ind_ctx.recent_max_rel_volume:.2f}x)",
                )

        if (
            ctx.news_context is not None
            and self.cfg.news.require_news_alignment
            and ctx.news_context.sentiment_bias != Bias.NEUTRAL
            and ctx.news_context.sentiment_bias != ctx.htf_bias
        ):
            return (
                None,
                f"News sentiment ({ctx.news_context.sentiment_bias.value}, {ctx.news_context.sentiment_score:+.2f}) opposes HTF bias ({ctx.htf_bias.value})",
            )

        aligned_sweeps = [sw for sw in ctx.sweeps if sw.direction_hint == ctx.htf_bias]
        if not aligned_sweeps:
            return None, f"No recent liquidity sweep supporting {ctx.htf_bias.value} bias"
        latest_sweep = aligned_sweeps[-1]

        aligned_ltf_events: list[StructureEvent] = [
            ev
            for ev in ctx.m5.structure_events
            if ev.direction == ctx.htf_bias and ev.index >= max(0, latest_sweep.sweep_index - 2)
        ]
        if not aligned_ltf_events:
            return None, f"Waiting for M5 BOS/CHoCH in {ctx.htf_bias.value} direction after sweep"
        ltf_event = aligned_ltf_events[-1]

        entry_price = float(ctx.last_bar["close"])
        dr = ctx.m15.dealing_range or ctx.h1.dealing_range
        if self.cfg.smc.require_discount_premium and dr is not None:
            margin = 0.08 * (dr.high - dr.low)
            if ctx.htf_bias == Bias.BULLISH and entry_price > dr.equilibrium + margin:
                return None, f"Price {entry_price:.2f} is in M15 PREMIUM (> eq {dr.equilibrium:.2f}) for BUY"
            if ctx.htf_bias == Bias.BEARISH and entry_price < dr.equilibrium - margin:
                return None, f"Price {entry_price:.2f} is in M15 DISCOUNT (< eq {dr.equilibrium:.2f}) for SELL"

        min_ref = max(0, latest_sweep.sweep_index - 1)
        zone = self._find_entry_zone(ctx.htf_bias, ctx.m5, ctx.last_bar, min_ref_index=min_ref)
        if zone is None:
            return None, f"Waiting for M5 candle reaction inside active {ctx.htf_bias.value} OB/FVG"
        zone_type, zone_low, zone_high = zone

        if ctx.m1 is not None and ctx.m1_df is not None and ctx.m1.structure_events:
            last_m1 = ctx.m1.structure_events[-1]
            if last_m1.direction != ctx.htf_bias and (len(ctx.m1_df) - 1 - last_m1.index) <= 3:
                return None, "M1 micro-structure just broke against HTF bias"

        buffer = max(ctx.m5.atr * self.cfg.risk.sl_atr_buffer_mult, 0.25)
        side = OrderSide.BUY if ctx.htf_bias == Bias.BULLISH else OrderSide.SELL
        if side == OrderSide.BUY:
            recent_lows = [s.price for s in ctx.m5.swings if s.kind == "LOW" and s.index >= latest_sweep.sweep_index - 3]
            raw_anchor = min([zone_low, latest_sweep.wick_extreme, *recent_lows])
        else:
            recent_highs = [s.price for s in ctx.m5.swings if s.kind == "HIGH" and s.index >= latest_sweep.sweep_index - 3]
            raw_anchor = max([zone_high, latest_sweep.wick_extreme, *recent_highs])

        targets, err = _finalize_signal_targets(
            self.cfg,
            side,
            entry_price,
            raw_anchor,
            buffer,
            ctx.pools,
            ctx.h1.swings + ctx.m15.swings,
        )
        if targets is None:
            return None, err
        sl, tp, rr = targets

        m1_aligned = bool(
            ctx.m1 is not None
            and ctx.m1.structure_events
            and ctx.m1.structure_events[-1].direction == ctx.htf_bias
        )
        news_aligned = bool(
            ctx.news_context is not None
            and ctx.news_context.sentiment_bias == ctx.htf_bias
        )
        win_prob = 0.65
        win_prob += 0.12 if zone_type == "OB+FVG" else 0.04
        if rr >= 3.0:
            win_prob += 0.08
        elif rr >= 2.5:
            win_prob += 0.04
        if ctx.killzone in ("london", "ny_am"):
            win_prob += 0.05
        if m1_aligned:
            win_prob += 0.05
        if news_aligned:
            win_prob += 0.05
        if ind_ctx is not None:
            if self.cfg.indicators.use_ema and ind_ctx.ema_bias == ctx.htf_bias:
                win_prob += 0.05
            if self.cfg.indicators.use_volume and ind_ctx.volume_spike and ind_ctx.institutional_pressure == ctx.htf_bias:
                win_prob += 0.06
        win_prob = round(min(0.95, win_prob), 2)

        reason = (
            f"[SMC] KZ={ctx.killzone} | Bias={ctx.htf_bias.value} | Swept={latest_sweep.pool.pool_type.value}"
            f"@{latest_sweep.pool.price:.2f} | LTF={ltf_event.kind.value}@{ltf_event.broken_level:.2f} "
            f"| Zone={zone_type} | Prob={win_prob:.0%}"
        )
        return (
            TradeSignal(
                symbol=self.cfg.symbol,
                side=side,
                time=ctx.last_time,
                entry_price=round(entry_price, 2),
                stop_loss=sl,
                take_profit=tp,
                rr_ratio=rr,
                killzone=ctx.killzone,
                htf_bias=ctx.htf_bias,
                sweep=latest_sweep,
                ltf_structure=ltf_event,
                entry_zone_type=zone_type,
                reason=reason,
                win_probability=win_prob,
                strategy_name="SMC",
            ),
            reason,
        )

    def evaluate(
        self,
        h1_df: pd.DataFrame,
        m15_df: pd.DataFrame,
        m5_df: pd.DataFrame,
        m1_df: Optional[pd.DataFrame] = None,
        current_spread_points: Optional[float] = None,
        news_context: Optional[NewsContext] = None,
    ) -> EvaluationSnapshot:
        """Analyze MTF charts + timezone liquidity and produce an actionable TradeSignal if aligned."""
        ctx = _build_market_context(
            self.cfg,
            h1_df=h1_df,
            m15_df=m15_df,
            m5_df=m5_df,
            m1_df=m1_df,
            current_spread_points=current_spread_points,
            news_context=news_context,
        )
        sig, reason = self._evaluate_context(ctx)
        return _make_snapshot(ctx, sig, reason, mode="smc")

    @staticmethod
    def format_snapshot(snap: EvaluationSnapshot) -> str:
        return format_evaluation_snapshot(snap)


class SessionBreakoutStrategy:
    """Everyday Asian Range Breakout (ORB) strategy with ATR displacement, ADX & HTF alignment."""

    name = "BREAKOUT"

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg

    def _evaluate_context(self, ctx: _MarketContext) -> tuple[Optional[TradeSignal], str]:
        scfg = self.cfg.strategy.breakout
        if not scfg.enabled:
            return None, "Breakout strategy disabled"

        guard_err = _check_global_guards(self.cfg, ctx)
        if guard_err:
            return None, guard_err

        allowed_kz = {k.lower() for k in scfg.allowed_killzones}
        if allowed_kz and ctx.killzone.lower() not in allowed_kz:
            return None, f"Breakout waits for {sorted(allowed_kz)} killzone (current={ctx.killzone})"

        asian_high = next((p.price for p in ctx.pools if p.pool_type == PoolType.ASIAN_HIGH), None)
        asian_low = next((p.price for p in ctx.pools if p.pool_type == PoolType.ASIAN_LOW), None)
        if asian_high is None or asian_low is None or asian_high <= asian_low:
            return None, "Asian range not formed yet for breakout"

        atr = max(ctx.m5.atr, 0.25)
        asian_width = asian_high - asian_low
        if asian_width < atr * scfg.min_asian_range_atr_mult:
            return None, f"Asian range too tight ({asian_width:.2f} < {atr * scfg.min_asian_range_atr_mult:.2f})"
        if asian_width > scfg.max_asian_range_points:
            return None, f"Asian range too wide ({asian_width:.2f} > {scfg.max_asian_range_points:.2f})"

        ind_ctx = ctx.indicators
        if ind_ctx is not None and ind_ctx.adx > 0 and ind_ctx.adx < scfg.min_adx:
            return None, f"Breakout ADX too low ({ind_ctx.adx:.1f} < {scfg.min_adx:.1f})"

        if len(ctx.m5_sorted) < 2:
            return None, "Insufficient M5 bars for breakout confirmation"

        prev_close = float(ctx.m5_sorted["close"].iloc[-2])
        open_p = float(ctx.last_bar["open"])
        high_p = float(ctx.last_bar["high"])
        low_p = float(ctx.last_bar["low"])
        close_p = float(ctx.last_bar["close"])
        body = close_p - open_p

        # Fresh breakout close outside Asian Range (or strong continuation bar right above/below edge)
        broke_up = (
            close_p > asian_high
            and prev_close <= asian_high + atr * 0.5
            and body >= atr * scfg.min_body_atr_mult
        )
        broke_dn = (
            close_p < asian_low
            and prev_close >= asian_low - atr * 0.5
            and (-body) >= atr * scfg.min_body_atr_mult
        )
        if not broke_up and not broke_dn:
            return None, f"No clean Asian Range ({asian_low:.2f}-{asian_high:.2f}) breakout close"

        direction = Bias.BULLISH if broke_up else Bias.BEARISH
        side = OrderSide.BUY if broke_up else OrderSide.SELL
        extension = (close_p - asian_high) if broke_up else (asian_low - close_p)
        if extension > atr * scfg.max_extension_atr_mult:
            return None, f"Breakout over-extended ({extension:.2f} > {atr * scfg.max_extension_atr_mult:.2f})"

        htf_ema_bias = ind_ctx.htf_ema_bias if ind_ctx is not None else Bias.NEUTRAL
        effective_htf = ctx.htf_bias if ctx.htf_bias != Bias.NEUTRAL else htf_ema_bias
        if scfg.require_htf_alignment and effective_htf != Bias.NEUTRAL and effective_htf != direction:
            return None, f"HTF trend ({effective_htf.value}) opposes {direction.value} breakout"

        if (
            scfg.require_volume_spike
            and ind_ctx is not None
            and not (ind_ctx.volume_spike and ind_ctx.institutional_pressure == direction)
        ):
            return None, f"Breakout waiting for volume confirmation (RelVol={ind_ctx.recent_max_rel_volume:.2f}x)"

        if (
            ctx.news_context is not None
            and self.cfg.news.require_news_alignment
            and ctx.news_context.sentiment_bias != Bias.NEUTRAL
            and ctx.news_context.sentiment_bias != direction
        ):
            return None, f"News sentiment ({ctx.news_context.sentiment_bias.value}) opposes breakout"

        asian_mid = (asian_high + asian_low) * 0.5
        buffer = max(atr * self.cfg.risk.sl_atr_buffer_mult, 0.25)
        if side == OrderSide.BUY:
            raw_anchor = max(asian_mid, min(low_p, asian_high - atr * 0.3))
        else:
            raw_anchor = min(asian_mid, max(high_p, asian_low + atr * 0.3))

        targets, err = _finalize_signal_targets(
            self.cfg,
            side,
            close_p,
            raw_anchor,
            buffer,
            ctx.pools,
            ctx.h1.swings + ctx.m15.swings,
        )
        if targets is None:
            return None, err
        sl, tp, rr = targets

        win_prob = 0.62
        if effective_htf == direction:
            win_prob += 0.08
        if ind_ctx is not None:
            if ind_ctx.ema_bias == direction:
                win_prob += 0.05
            if ind_ctx.adx >= 25.0:
                win_prob += 0.05
            if ind_ctx.volume_spike and ind_ctx.institutional_pressure == direction:
                win_prob += 0.06
        if rr >= 2.5:
            win_prob += 0.04
        if ctx.news_context is not None and ctx.news_context.sentiment_bias == direction:
            win_prob += 0.04
        win_prob = round(min(0.93, win_prob), 2)

        edge_lbl = f"AsianH={asian_high:.2f}" if broke_up else f"AsianL={asian_low:.2f}"
        adx_val = ind_ctx.adx if ind_ctx is not None else 0.0
        reason = (
            f"[BREAKOUT] KZ={ctx.killzone} | {edge_lbl} | HTF={effective_htf.value} "
            f"| ADX={adx_val:.1f} | Prob={win_prob:.0%}"
        )
        return (
            TradeSignal(
                symbol=self.cfg.symbol,
                side=side,
                time=ctx.last_time,
                entry_price=round(close_p, 2),
                stop_loss=sl,
                take_profit=tp,
                rr_ratio=rr,
                killzone=ctx.killzone,
                htf_bias=effective_htf if effective_htf != Bias.NEUTRAL else direction,
                sweep=None,
                ltf_structure=ctx.m5.structure_events[-1] if ctx.m5.structure_events else None,
                entry_zone_type="ASIAN_BREAKOUT",
                reason=reason,
                win_probability=win_prob,
                strategy_name="BREAKOUT",
            ),
            reason,
        )

    def evaluate(
        self,
        h1_df: pd.DataFrame,
        m15_df: pd.DataFrame,
        m5_df: pd.DataFrame,
        m1_df: Optional[pd.DataFrame] = None,
        current_spread_points: Optional[float] = None,
        news_context: Optional[NewsContext] = None,
    ) -> EvaluationSnapshot:
        ctx = _build_market_context(
            self.cfg,
            h1_df=h1_df,
            m15_df=m15_df,
            m5_df=m5_df,
            m1_df=m1_df,
            current_spread_points=current_spread_points,
            news_context=news_context,
            force_indicators=True,
        )
        sig, reason = self._evaluate_context(ctx)
        return _make_snapshot(ctx, sig, reason, mode="breakout")


class TrendPullbackStrategy:
    """Everyday EMA(20/50) Trend Pullback + ADX + RSI Momentum Rejection strategy."""

    name = "TREND_PULLBACK"

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg

    def _evaluate_context(self, ctx: _MarketContext) -> tuple[Optional[TradeSignal], str]:
        tcfg = self.cfg.strategy.trend_pullback
        if not tcfg.enabled:
            return None, "TrendPullback strategy disabled"

        guard_err = _check_global_guards(self.cfg, ctx)
        if guard_err:
            return None, guard_err

        if tcfg.require_killzone and self.cfg.timezone_liquidity.require_killzone_for_entry and ctx.killzone in ("NONE", "asian"):
            return None, f"Outside trading killzone (current={ctx.killzone})"

        if tcfg.allowed_killzones and ctx.killzone not in [k.lower() for k in tcfg.allowed_killzones]:
            return None, f"TrendPullback waits for {tcfg.allowed_killzones} killzone (current={ctx.killzone})"

        ind_ctx = ctx.indicators
        if ind_ctx is None:
            return None, "Indicators unavailable for TrendPullback"

        if ind_ctx.adx < tcfg.min_adx:
            return None, f"Trend ADX too weak for pullback ({ind_ctx.adx:.1f} < {tcfg.min_adx:.1f})"

        if ind_ctx.ema_bias == Bias.NEUTRAL:
            return None, "M5 EMA(20/50) not stacked in a clear trend"

        direction = ind_ctx.ema_bias
        side = OrderSide.BUY if direction == Bias.BULLISH else OrderSide.SELL

        htf_dir = ctx.htf_bias if ctx.htf_bias != Bias.NEUTRAL else ind_ctx.htf_ema_bias
        if tcfg.require_htf_alignment:
            if htf_dir == Bias.NEUTRAL:
                return None, "HTF bias neutral for TrendPullback"
            if htf_dir != direction:
                return None, f"HTF trend ({htf_dir.value}) opposes M5 EMA trend ({direction.value})"

        if direction == Bias.BULLISH:
            if not (tcfg.rsi_buy_min <= ind_ctx.rsi <= tcfg.rsi_buy_max):
                return None, f"RSI {ind_ctx.rsi:.1f} outside BUY pullback band [{tcfg.rsi_buy_min:.0f}, {tcfg.rsi_buy_max:.0f}]"
        else:
            if not (tcfg.rsi_sell_min <= ind_ctx.rsi <= tcfg.rsi_sell_max):
                return None, f"RSI {ind_ctx.rsi:.1f} outside SELL pullback band [{tcfg.rsi_sell_min:.0f}, {tcfg.rsi_sell_max:.0f}]"

        if (
            ctx.news_context is not None
            and self.cfg.news.require_news_alignment
            and ctx.news_context.sentiment_bias != Bias.NEUTRAL
            and ctx.news_context.sentiment_bias != direction
        ):
            return None, f"News sentiment ({ctx.news_context.sentiment_bias.value}) opposes trend pullback"

        atr = max(ctx.m5.atr, 0.25)
        tol = atr * tcfg.pullback_atr_tolerance
        recent_bars = ctx.m5_sorted.iloc[-3:]
        recent_low = float(recent_bars["low"].min())
        recent_high = float(recent_bars["high"].max())

        open_p = float(ctx.last_bar["open"])
        high_p = float(ctx.last_bar["high"])
        low_p = float(ctx.last_bar["low"])
        close_p = float(ctx.last_bar["close"])
        bar_range = max(high_p - low_p, 1e-6)

        if direction == Bias.BULLISH:
            touched_ema_zone = recent_low <= (ind_ctx.ema_fast + tol) and close_p >= (ind_ctx.ema_mid - tol)
            close_strength = (close_p - low_p) / bar_range
            candle_ok = close_p > open_p and close_strength >= tcfg.min_close_strength
            if not touched_ema_zone:
                return None, f"Waiting for pullback to EMA20/50 ({ind_ctx.ema_fast:.2f}/{ind_ctx.ema_mid:.2f})"
            if not candle_ok:
                return None, "Waiting for strong bullish rejection candle off EMA zone"
            raw_anchor = recent_low
        else:
            touched_ema_zone = recent_high >= (ind_ctx.ema_fast - tol) and close_p <= (ind_ctx.ema_mid + tol)
            close_strength = (high_p - close_p) / bar_range
            candle_ok = close_p < open_p and close_strength >= tcfg.min_close_strength
            if not touched_ema_zone:
                return None, f"Waiting for pullback to EMA20/50 ({ind_ctx.ema_fast:.2f}/{ind_ctx.ema_mid:.2f})"
            if not candle_ok:
                return None, "Waiting for strong bearish rejection candle off EMA zone"
            raw_anchor = recent_high

        buffer = max(atr * self.cfg.risk.sl_atr_buffer_mult, 0.25)
        targets, err = _finalize_signal_targets(
            self.cfg,
            side,
            close_p,
            raw_anchor,
            buffer,
            ctx.pools,
            ctx.h1.swings + ctx.m15.swings,
        )
        if targets is None:
            return None, err
        sl, tp, rr = targets

        win_prob = 0.63
        if ind_ctx.htf_ema_bias == direction:
            win_prob += 0.06
        if ind_ctx.adx >= 26.0:
            win_prob += 0.06
        if ind_ctx.volume_spike and ind_ctx.institutional_pressure == direction:
            win_prob += 0.06
        if ctx.killzone in ("london", "ny_am"):
            win_prob += 0.04
        if rr >= 2.5:
            win_prob += 0.04
        if ctx.news_context is not None and ctx.news_context.sentiment_bias == direction:
            win_prob += 0.04
        win_prob = round(min(0.93, win_prob), 2)

        reason = (
            f"[TREND_PULLBACK] KZ={ctx.killzone} | Trend={direction.value} | "
            f"EMA20/50={ind_ctx.ema_fast:.2f}/{ind_ctx.ema_mid:.2f} | "
            f"ADX={ind_ctx.adx:.1f} | RSI={ind_ctx.rsi:.1f} | Prob={win_prob:.0%}"
        )
        return (
            TradeSignal(
                symbol=self.cfg.symbol,
                side=side,
                time=ctx.last_time,
                entry_price=round(close_p, 2),
                stop_loss=sl,
                take_profit=tp,
                rr_ratio=rr,
                killzone=ctx.killzone,
                htf_bias=htf_dir,
                sweep=None,
                ltf_structure=ctx.m5.structure_events[-1] if ctx.m5.structure_events else None,
                entry_zone_type="EMA_PULLBACK",
                reason=reason,
                win_probability=win_prob,
                strategy_name="TREND_PULLBACK",
            ),
            reason,
        )

    def evaluate(
        self,
        h1_df: pd.DataFrame,
        m15_df: pd.DataFrame,
        m5_df: pd.DataFrame,
        m1_df: Optional[pd.DataFrame] = None,
        current_spread_points: Optional[float] = None,
        news_context: Optional[NewsContext] = None,
    ) -> EvaluationSnapshot:
        ctx = _build_market_context(
            self.cfg,
            h1_df=h1_df,
            m15_df=m15_df,
            m5_df=m5_df,
            m1_df=m1_df,
            current_spread_points=current_spread_points,
            news_context=news_context,
            force_indicators=True,
        )
        sig, reason = self._evaluate_context(ctx)
        return _make_snapshot(ctx, sig, reason, mode="trend_pullback")


class StrategyRouter:
    """Configurable multi-strategy router supporting 'smc', 'breakout', 'trend_pullback', or 'all'."""

    VALID_MODES = ("smc", "breakout", "trend_pullback", "all")

    def __init__(self, cfg: BotConfig, strategy_mode: Optional[str] = None) -> None:
        self.cfg = cfg
        self.mode = (strategy_mode or cfg.strategy.mode or "all").strip().lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported strategy mode '{self.mode}'. Expected one of {self.VALID_MODES}")
        self._strategies = {
            "smc": SMCLiquidityStrategy(cfg),
            "breakout": SessionBreakoutStrategy(cfg),
            "trend_pullback": TrendPullbackStrategy(cfg),
        }

    def _ordered_keys(self, account_equity: Optional[float] = None) -> tuple[list[str], str]:
        if self.mode != "all":
            return [self.mode], self.mode

        small_mode = (self.cfg.strategy.small_account_mode or "").strip().lower()
        if (
            small_mode in self._strategies
            and account_equity is not None
            and account_equity < self.cfg.risk.small_account_threshold_usd
        ):
            return [small_mode], small_mode

        seen: set[str] = set()
        ordered: list[str] = []
        for k in self.cfg.strategy.priority + ["smc", "breakout", "trend_pullback"]:
            kl = k.lower()
            if kl in self._strategies and kl not in seen:
                seen.add(kl)
                ordered.append(kl)
        return ordered, self.mode

    def evaluate(
        self,
        h1_df: pd.DataFrame,
        m15_df: pd.DataFrame,
        m5_df: pd.DataFrame,
        m1_df: Optional[pd.DataFrame] = None,
        current_spread_points: Optional[float] = None,
        news_context: Optional[NewsContext] = None,
        account_equity: Optional[float] = None,
    ) -> EvaluationSnapshot:
        keys, active_mode = self._ordered_keys(account_equity=account_equity)
        need_indicators = any(k in ("breakout", "trend_pullback") for k in keys)
        ctx = _build_market_context(
            self.cfg,
            h1_df=h1_df,
            m15_df=m15_df,
            m5_df=m5_df,
            m1_df=m1_df,
            current_spread_points=current_spread_points,
            news_context=news_context,
            force_indicators=need_indicators,
        )

        guard_err = _check_global_guards(self.cfg, ctx)
        if guard_err:
            return _make_snapshot(ctx, None, guard_err, mode=active_mode, candidates=[])

        candidates: list[TradeSignal] = []
        reject_reasons: list[str] = []
        for rank, key in enumerate(keys):
            sig, reason = self._strategies[key]._evaluate_context(ctx)
            if sig is not None:
                candidates.append(sig)
            else:
                reject_reasons.append(f"{key.upper()}: {reason}")

        if not candidates:
            combined_reason = reject_reasons[0] if len(reject_reasons) == 1 else " | ".join(reject_reasons)
            return _make_snapshot(ctx, None, combined_reason, mode=active_mode, candidates=[])

        if self.cfg.strategy.selection_mode == "priority" or len(candidates) == 1:
            chosen = candidates[0]
        else:
            # best_score: highest win_probability, tie-breaking by configured priority order
            priority_rank = {k.upper(): idx for idx, k in enumerate(keys)}
            chosen = max(
                candidates,
                key=lambda s: (s.win_probability, -priority_rank.get(s.strategy_name.upper(), 99)),
            )

        return _make_snapshot(ctx, chosen, chosen.reason, mode=active_mode, candidates=candidates)

    @staticmethod
    def format_snapshot(snap: EvaluationSnapshot) -> str:
        return format_evaluation_snapshot(snap)


def format_evaluation_snapshot(snap: EvaluationSnapshot) -> str:
    """Format multi-timeframe analysis, active indicators, and winning/candidate signals."""
    lines = [
        format_chart_summary(snap.h1_analysis),
        format_chart_summary(snap.m15_analysis),
        format_chart_summary(snap.m5_analysis),
        (
            f"StrategyMode={snap.active_strategy_mode} | Killzone={snap.killzone} | "
            f"Combined HTF Bias={snap.htf_bias.value} | Sweeps={len(snap.sweeps)}"
        ),
    ]
    if snap.news_context is not None:
        nc = snap.news_context
        lines.append(
            f"News Sentiment={nc.sentiment_bias.value} ({nc.sentiment_score:+.2f}) | "
            f"Blackout={nc.in_blackout} | Events={len(nc.active_or_upcoming_events)} | "
            f"Headlines={len(nc.recent_articles)}"
        )
    if snap.indicators is not None:
        ic = snap.indicators
        lines.append(
            f"Indicators: EMA20/50={ic.ema_fast:.2f}/{ic.ema_mid:.2f} ({ic.ema_bias.value}) | "
            f"RSI={ic.rsi:.1f} | ADX={ic.adx:.1f} | "
            f"RelVol={ic.rel_volume:.2f}x (Peak={ic.recent_max_rel_volume:.2f}x, Inst={ic.institutional_pressure.value})"
        )
    if len(snap.candidate_signals) > 1:
        cand_str = ", ".join(
            f"{c.strategy_name}:{c.side.value}({c.win_probability:.0%},1:{c.rr_ratio:.1f})"
            for c in snap.candidate_signals
        )
        lines.append(f"Candidate Signals ({len(snap.candidate_signals)}): {cand_str}")
    lines.append(f"Decision: {snap.decision_reason}")
    if snap.signal:
        s = snap.signal
        lines.append(
            f"SIGNAL [{s.strategy_name}] => {s.side.value} {s.symbol} @ {s.entry_price:.2f} | "
            f"SL={s.stop_loss:.2f} | TP={s.take_profit:.2f} | R:R={s.rr_ratio:.2f}"
        )
    return "\n".join(lines)
