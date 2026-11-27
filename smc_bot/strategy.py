"""Multi-timeframe SMC + Timezone Liquidity trading strategy for XAUUSD."""

from __future__ import annotations

from dataclasses import dataclass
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


class SMCLiquidityStrategy:
    """Combines HTF SMC bias, session killzone liquidity sweeps, and LTF OB/FVG entries."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg

    def _determine_htf_bias(self, h1: ChartAnalysis, m15: ChartAnalysis) -> Bias:
        if h1.bias != Bias.NEUTRAL and m15.bias == h1.bias:
            return h1.bias
        if h1.bias == Bias.NEUTRAL and m15.bias != Bias.NEUTRAL:
            return m15.bias
        if m15.bias == Bias.NEUTRAL and h1.bias != Bias.NEUTRAL:
            return h1.bias
        # Conflict: check if M15 has a very recent CHoCH (within last 10 bars of structure)
        if m15.structure_events:
            last_m15 = m15.structure_events[-1]
            if last_m15.kind.value == "CHOCH":
                return last_m15.direction
        return Bias.NEUTRAL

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

        # Require candle reaction in trade direction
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
        """Select opposing unswept liquidity pool within [min_rr, max_tp_rr], or fixed/fallback default_tp_rr."""
        if self.cfg.risk.tp_mode.lower() == "fixed_rr":
            if side == OrderSide.BUY:
                return entry + sl_distance * self.cfg.risk.default_tp_rr
            return entry - sl_distance * self.cfg.risk.default_tp_rr

        min_tp_dist = sl_distance * self.cfg.risk.min_rr
        max_reasonable_dist = sl_distance * self.cfg.risk.max_tp_rr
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
            # Nearest high-probability opposing liquidity pool meeting min_rr
            if side == OrderSide.BUY:
                return min(candidates)
            return max(candidates)

        if side == OrderSide.BUY:
            return entry + sl_distance * self.cfg.risk.default_tp_rr
        return entry - sl_distance * self.cfg.risk.default_tp_rr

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
        sym = self.cfg.symbol
        tfs = self.cfg.timeframes

        h1 = analyze_chart(h1_df, sym, tfs.htf_bias, self.cfg.smc, is_htf=True)
        m15 = analyze_chart(m15_df, sym, tfs.htf_structure, self.cfg.smc, is_htf=True)
        m5 = analyze_chart(m5_df, sym, tfs.ltf_entry, self.cfg.smc, is_htf=False)
        m1 = (
            analyze_chart(m1_df, sym, tfs.ltf_micro, self.cfg.smc, is_htf=False)
            if m1_df is not None and not m1_df.empty
            else None
        )

        m5_sorted = m5_df.sort_values("time").reset_index(drop=True)
        last_bar = m5_sorted.iloc[-1]
        last_time = pd.to_datetime(last_bar["time"]).to_pydatetime()

        killzone = get_active_killzone(last_time, self.cfg.timezone_liquidity)
        session_pools = extract_session_liquidity_pools(m15_df, self.cfg.timezone_liquidity)
        htf_pools = extract_swing_and_equal_pools(
            h1.swings + m15.swings,
            tolerance_points=self.cfg.smc.eq_level_tolerance_points,
        )
        all_pools = session_pools + htf_pools
        sweeps = detect_liquidity_sweeps(
            m5_sorted,
            all_pools,
            lookback_bars=self.cfg.timezone_liquidity.sweep_lookback_bars,
        )

        htf_bias = self._determine_htf_bias(h1, m15)
        ind_ctx = (
            analyze_indicators(m5_sorted, self.cfg.indicators, htf_df=h1_df)
            if self.cfg.indicators.enabled
            else None
        )

        def _snap(signal: Optional[TradeSignal], reason: str) -> EvaluationSnapshot:
            return EvaluationSnapshot(
                h1_analysis=h1,
                m15_analysis=m15,
                m5_analysis=m5,
                m1_analysis=m1,
                killzone=killzone,
                pools=all_pools,
                sweeps=sweeps,
                htf_bias=htf_bias,
                signal=signal,
                decision_reason=reason,
                news_context=news_context,
                indicators=ind_ctx,
            )

        if news_context is not None and news_context.in_blackout:
            return _snap(None, news_context.blackout_reason or "High-impact news blackout active")

        if (
            current_spread_points is not None
            and current_spread_points > self.cfg.risk.max_spread_points
        ):
            return _snap(None, f"Spread too wide ({current_spread_points:.2f} > {self.cfg.risk.max_spread_points:.2f})")

        if self.cfg.timezone_liquidity.require_killzone_for_entry and killzone in ("NONE", "asian"):
            return _snap(None, f"Outside trading killzone (current={killzone})")

        if htf_bias == Bias.NEUTRAL:
            return _snap(None, "HTF bias is NEUTRAL (H1/M15 not aligned)")

        if ind_ctx is not None:
            if (
                self.cfg.indicators.use_ema
                and self.cfg.indicators.require_ema_alignment
                and ind_ctx.ema_bias != Bias.NEUTRAL
                and ind_ctx.ema_bias != htf_bias
            ):
                return _snap(
                    None,
                    f"EMA({self.cfg.indicators.ema_fast}/{self.cfg.indicators.ema_mid}) trend ({ind_ctx.ema_bias.value}) opposes HTF bias ({htf_bias.value})",
                )
            if self.cfg.indicators.use_rsi and self.cfg.indicators.avoid_rsi_extremes:
                if htf_bias == Bias.BULLISH and ind_ctx.rsi >= self.cfg.indicators.rsi_overbought:
                    return _snap(None, f"RSI overbought ({ind_ctx.rsi:.1f} >= {self.cfg.indicators.rsi_overbought:.1f}) for BUY")
                if htf_bias == Bias.BEARISH and ind_ctx.rsi <= self.cfg.indicators.rsi_oversold:
                    return _snap(None, f"RSI oversold ({ind_ctx.rsi:.1f} <= {self.cfg.indicators.rsi_oversold:.1f}) for SELL")
            if (
                self.cfg.indicators.use_volume
                and self.cfg.indicators.require_volume_confirmation
                and not (ind_ctx.volume_spike and ind_ctx.institutional_pressure == htf_bias)
            ):
                return _snap(
                    None,
                    f"Waiting for institutional volume spike in {htf_bias.value} direction (RelVol={ind_ctx.recent_max_rel_volume:.2f}x)",
                )

        if (
            news_context is not None
            and self.cfg.news.require_news_alignment
            and news_context.sentiment_bias != Bias.NEUTRAL
            and news_context.sentiment_bias != htf_bias
        ):
            return _snap(
                None,
                f"News sentiment ({news_context.sentiment_bias.value}, {news_context.sentiment_score:+.2f}) opposes HTF bias ({htf_bias.value})",
            )

        # Require a liquidity sweep aligned with HTF bias within lookback window
        aligned_sweeps = [sw for sw in sweeps if sw.direction_hint == htf_bias]
        if not aligned_sweeps:
            return _snap(None, f"No recent liquidity sweep supporting {htf_bias.value} bias")
        latest_sweep = aligned_sweeps[-1]

        # Require LTF (M5) CHoCH or BOS in HTF bias direction at/after the sweep
        aligned_ltf_events: list[StructureEvent] = [
            ev
            for ev in m5.structure_events
            if ev.direction == htf_bias and ev.index >= max(0, latest_sweep.sweep_index - 2)
        ]
        if not aligned_ltf_events:
            return _snap(None, f"Waiting for M5 BOS/CHoCH in {htf_bias.value} direction after sweep")
        ltf_event = aligned_ltf_events[-1]

        # Premium / Discount filter on M15 (or H1) dealing range
        entry_price = float(last_bar["close"])
        dr = m15.dealing_range or h1.dealing_range
        if self.cfg.smc.require_discount_premium and dr is not None:
            margin = 0.08 * (dr.high - dr.low)
            if htf_bias == Bias.BULLISH and entry_price > dr.equilibrium + margin:
                return _snap(None, f"Price {entry_price:.2f} is in M15 PREMIUM (> eq {dr.equilibrium:.2f}) for BUY")
            if htf_bias == Bias.BEARISH and entry_price < dr.equilibrium - margin:
                return _snap(None, f"Price {entry_price:.2f} is in M15 DISCOUNT (< eq {dr.equilibrium:.2f}) for SELL")

        # Entry Zone: M5 OB / FVG tapped on current bar
        min_ref = max(0, latest_sweep.sweep_index - 1)
        zone = self._find_entry_zone(htf_bias, m5, last_bar, min_ref_index=min_ref)
        if zone is None:
            return _snap(None, f"Waiting for M5 candle reaction inside active {htf_bias.value} OB/FVG")
        zone_type, zone_low, zone_high = zone

        # Optional M1 confluence check (if M1 is strongly opposing, avoid knife-catching)
        if m1 is not None and m1.structure_events:
            last_m1 = m1.structure_events[-1]
            if last_m1.direction != htf_bias and (len(m1_df) - 1 - last_m1.index) <= 3:
                return _snap(None, "M1 micro-structure just broke against HTF bias")

        # Compute structural Stop Loss & Target
        buffer = max(m5.atr * self.cfg.risk.sl_atr_buffer_mult, 0.25)
        side = OrderSide.BUY if htf_bias == Bias.BULLISH else OrderSide.SELL

        if side == OrderSide.BUY:
            recent_lows = [s.price for s in m5.swings if s.kind == "LOW" and s.index >= latest_sweep.sweep_index - 3]
            structural_low = min([zone_low, latest_sweep.wick_extreme, *recent_lows])
            sl = round(structural_low - buffer, 2)
            sl_dist = entry_price - sl
            if sl_dist < self.cfg.risk.min_sl_points:
                sl = round(entry_price - self.cfg.risk.min_sl_points, 2)
                sl_dist = entry_price - sl
        else:
            recent_highs = [s.price for s in m5.swings if s.kind == "HIGH" and s.index >= latest_sweep.sweep_index - 3]
            structural_high = max([zone_high, latest_sweep.wick_extreme, *recent_highs])
            sl = round(structural_high + buffer, 2)
            sl_dist = sl - entry_price
            if sl_dist < self.cfg.risk.min_sl_points:
                sl = round(entry_price + self.cfg.risk.min_sl_points, 2)
                sl_dist = sl - entry_price

        if sl_dist > self.cfg.risk.max_sl_points:
            return _snap(
                None,
                f"Structural SL distance {sl_dist:.2f} exceeds max_sl_points {self.cfg.risk.max_sl_points:.2f}",
            )

        tp = round(
            self._select_target(side, entry_price, sl_dist, all_pools, h1.swings + m15.swings),
            2,
        )
        tp_dist = (tp - entry_price) if side == OrderSide.BUY else (entry_price - tp)
        rr = round(tp_dist / max(sl_dist, 1e-6), 2)

        if rr < self.cfg.risk.min_rr:
            return _snap(None, f"Calculated R:R {rr:.2f} below min_rr {self.cfg.risk.min_rr:.2f}")

        m1_aligned = bool(
            m1 is not None
            and m1.structure_events
            and m1.structure_events[-1].direction == htf_bias
        )
        news_aligned = bool(
            news_context is not None
            and news_context.sentiment_bias == htf_bias
        )
        win_prob = 0.65
        if zone_type == "OB+FVG":
            win_prob += 0.12
        else:
            win_prob += 0.04
        if rr >= 3.0:
            win_prob += 0.08
        elif rr >= 2.5:
            win_prob += 0.04
        if killzone in ("london", "ny_am"):
            win_prob += 0.05
        if m1_aligned:
            win_prob += 0.05
        if news_aligned:
            win_prob += 0.05
        if ind_ctx is not None:
            if self.cfg.indicators.use_ema and ind_ctx.ema_bias == htf_bias:
                win_prob += 0.05
            if self.cfg.indicators.use_volume and ind_ctx.volume_spike and ind_ctx.institutional_pressure == htf_bias:
                win_prob += 0.06
        win_prob = round(min(0.95, win_prob), 2)

        reason = (
            f"KZ={killzone} | Bias={htf_bias.value} | Swept={latest_sweep.pool.pool_type.value}"
            f"@{latest_sweep.pool.price:.2f} | LTF={ltf_event.kind.value}@{ltf_event.broken_level:.2f} "
            f"| Zone={zone_type} | Prob={win_prob:.0%}"
        )
        signal = TradeSignal(
            symbol=sym,
            side=side,
            time=last_time,
            entry_price=round(entry_price, 2),
            stop_loss=sl,
            take_profit=tp,
            rr_ratio=rr,
            killzone=killzone,
            htf_bias=htf_bias,
            sweep=latest_sweep,
            ltf_structure=ltf_event,
            entry_zone_type=zone_type,
            reason=reason,
            win_probability=win_prob,
        )
        return _snap(signal, reason)

    @staticmethod
    def format_snapshot(snap: EvaluationSnapshot) -> str:
        lines = [
            format_chart_summary(snap.h1_analysis),
            format_chart_summary(snap.m15_analysis),
            format_chart_summary(snap.m5_analysis),
            f"Killzone={snap.killzone} | Combined HTF Bias={snap.htf_bias.value} | Sweeps={len(snap.sweeps)}",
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
                f"Volume RelVol={ic.rel_volume:.2f}x (Peak={ic.recent_max_rel_volume:.2f}x, "
                f"InstPressure={ic.institutional_pressure.value})"
            )
        lines.append(f"Decision: {snap.decision_reason}")
        if snap.signal:
            s = snap.signal
            lines.append(
                f"SIGNAL => {s.side.value} {s.symbol} @ {s.entry_price:.2f} | "
                f"SL={s.stop_loss:.2f} | TP={s.take_profit:.2f} | R:R={s.rr_ratio:.2f}"
            )
        return "\n".join(lines)
