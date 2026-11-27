"""Position sizing, daily drawdown protection, break-even, and trailing SL management."""

from __future__ import annotations

import math
from typing import Optional

from smc_bot.config import RiskConfig
from smc_bot.models import ChartAnalysis, OrderSide, Position, SymbolSpec


class RiskManager:
    """Enforces lot sizing, daily drawdown guardrails, break-even, and swing trailing."""

    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg

    def estimate_trade_risk_usd(
        self,
        sl_distance_price: float,
        lots: float,
        spec: SymbolSpec,
    ) -> float:
        """Estimate dollar risk for a trade given SL distance, lot size, and symbol spec."""
        if sl_distance_price <= 0 or lots <= 0:
            return 0.0
        ticks_in_sl = sl_distance_price / max(spec.tick_size, 1e-9)
        loss_per_lot = ticks_in_sl * max(spec.tick_value, 1e-9)
        return round(loss_per_lot * lots, 2)

    def calculate_lot_size(
        self,
        equity: float,
        sl_distance_price: float,
        spec: SymbolSpec,
    ) -> float:
        """Compute rounded lot size; locks to fixed 0.01 lot when equity < small_account_threshold_usd."""
        if equity < self.cfg.small_account_threshold_usd:
            fixed_lot = max(spec.volume_min, min(spec.volume_max, self.cfg.small_account_fixed_lot))
            return round(fixed_lot, 4)

        if equity <= 0 or sl_distance_price <= 0:
            return spec.volume_min

        risk_amount = equity * (self.cfg.risk_per_trade_pct / 100.0)
        ticks_in_sl = sl_distance_price / max(spec.tick_size, 1e-9)
        loss_per_lot = ticks_in_sl * max(spec.tick_value, 1e-9)
        if loss_per_lot <= 0:
            return spec.volume_min

        raw_lots = risk_amount / loss_per_lot
        steps = math.floor(raw_lots / spec.volume_step)
        lots = round(steps * spec.volume_step, 4)
        lots = max(spec.volume_min, min(spec.volume_max, lots))
        return lots

    def can_open_trade(
        self,
        equity: float,
        day_start_equity: float,
        open_positions: list[Position],
        spread_points: Optional[float] = None,
        trades_today: int = 0,
        win_probability: float = 0.65,
        estimated_risk_usd: Optional[float] = None,
    ) -> tuple[bool, str]:
        """Check positive equity, open trades, daily loss, small-account caps, profit protection, and spread."""
        if equity <= 0 or equity < self.cfg.min_account_equity:
            return (
                False,
                f"Account equity ${equity:.2f} insufficient (min ${self.cfg.min_account_equity:.2f})",
            )

        if len(open_positions) >= self.cfg.max_open_trades:
            return False, f"Max open trades reached ({len(open_positions)}/{self.cfg.max_open_trades})"

        if day_start_equity > 0:
            daily_dd_pct = ((day_start_equity - equity) / day_start_equity) * 100.0
            if daily_dd_pct >= self.cfg.max_daily_loss_pct:
                return False, f"Daily loss limit hit ({daily_dd_pct:.2f}% >= {self.cfg.max_daily_loss_pct:.2f}%)"

        if spread_points is not None and spread_points > self.cfg.max_spread_points:
            return False, f"Spread {spread_points:.2f} exceeds limit {self.cfg.max_spread_points:.2f}"

        is_small_account = equity < self.cfg.small_account_threshold_usd
        if is_small_account:
            if estimated_risk_usd is not None and self.cfg.small_account_max_risk_pct > 0:
                max_risk_usd = equity * (self.cfg.small_account_max_risk_pct / 100.0)
                if estimated_risk_usd > max_risk_usd:
                    return (
                        False,
                        f"Small-account risk ${estimated_risk_usd:.2f} exceeds {self.cfg.small_account_max_risk_pct:.1f}% cap (${max_risk_usd:.2f})",
                    )

            base_cap = self.cfg.small_account_max_trades_per_day
            bonus_cap = self.cfg.small_account_bonus_max_trades
            if trades_today >= bonus_cap:
                return False, f"Small-account max daily trades reached ({trades_today}/{bonus_cap})"
            if trades_today >= base_cap:
                if win_probability < self.cfg.small_account_high_prob_threshold:
                    return (
                        False,
                        f"4th trade requires high win prob (>={self.cfg.small_account_high_prob_threshold:.0%}, got {win_probability:.0%})",
                    )
                if self.cfg.protect_daily_profit:
                    daily_pnl = equity - day_start_equity if day_start_equity > 0 else 0.0
                    risk_needed = estimated_risk_usd or 0.0
                    if daily_pnl <= 0 or (daily_pnl - risk_needed) <= 0:
                        return (
                            False,
                            f"4th trade blocked to protect today's profit (daily_pnl=${daily_pnl:+.2f}, risk=${risk_needed:.2f})",
                        )

        return True, "OK"

    def compute_position_update(
        self,
        pos: Position,
        bid: float,
        ask: float,
        m5_analysis: Optional[ChartAnalysis],
        spec: SymbolSpec,
    ) -> Optional[tuple[float, float, str]]:
        """Return (new_sl, new_tp, action_label) if SL should move to Break-Even or trail."""
        risk_dist = abs(pos.open_price - pos.initial_sl)
        if risk_dist <= 0:
            return None

        min_stop_dist = spec.stops_level * spec.point
        current_price = bid if pos.side == OrderSide.BUY else ask
        favorable_dist = (
            (current_price - pos.open_price)
            if pos.side == OrderSide.BUY
            else (pos.open_price - current_price)
        )
        current_rr = favorable_dist / risk_dist

        new_sl = pos.stop_loss
        action = ""

        # 1. Break-even move
        if not pos.moved_to_be and current_rr >= self.cfg.breakeven_trigger_rr:
            if pos.side == OrderSide.BUY:
                be_sl = round(pos.open_price + self.cfg.breakeven_offset_points, spec.digits)
                if be_sl > new_sl and (bid - be_sl) >= min_stop_dist:
                    new_sl = be_sl
                    action = "BREAKEVEN"
            else:
                be_sl = round(pos.open_price - self.cfg.breakeven_offset_points, spec.digits)
                if be_sl < new_sl and (be_sl - ask) >= min_stop_dist:
                    new_sl = be_sl
                    action = "BREAKEVEN"

        # 2. Swing-based trailing stop after trailing_start_rr
        if current_rr >= self.cfg.trailing_start_rr and m5_analysis is not None:
            buffer = max(m5_analysis.atr * 0.2, 0.20)
            if pos.side == OrderSide.BUY:
                swing_lows = [s.price for s in m5_analysis.swings if s.kind == "LOW"]
                if swing_lows:
                    trail_sl = round(swing_lows[-1] - buffer, spec.digits)
                    if trail_sl > new_sl and (bid - trail_sl) >= min_stop_dist:
                        new_sl = trail_sl
                        action = "TRAIL_SL"
            else:
                swing_highs = [s.price for s in m5_analysis.swings if s.kind == "HIGH"]
                if swing_highs:
                    trail_sl = round(swing_highs[-1] + buffer, spec.digits)
                    if trail_sl < new_sl and (trail_sl - ask) >= min_stop_dist:
                        new_sl = trail_sl
                        action = "TRAIL_SL"

        if action and abs(new_sl - pos.stop_loss) >= spec.point:
            return new_sl, pos.take_profit, action
        return None
