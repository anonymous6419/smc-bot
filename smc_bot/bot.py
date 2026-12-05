"""Live and Paper trading loop coordinating MT5 data, SMC analysis, risk checks, and execution."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from smc_bot.config import BotConfig
from smc_bot.models import Position
from smc_bot.mt5_client import BrokerClient, MT5Client, MT5LinuxClient, PaperBrokerClient, RemoteMT5Client
from smc_bot.news_feed import OpenSourceNewsProvider
from smc_bot.notifier import TelegramNotifier
from smc_bot.reporting import TradePerformanceTracker, format_report_text, list_period_reports
from smc_bot.risk_manager import RiskManager
from smc_bot.strategy import EvaluationSnapshot, StrategyRouter
from smc_bot.visualizer import render_chart_understanding

logger = logging.getLogger("smc_bot")


class TradingBot:
    """Event-loop trading bot for XAUUSD SMC + Timezone Liquidity."""

    def __init__(
        self,
        cfg: BotConfig,
        broker: Optional[BrokerClient] = None,
        news_provider: Optional[OpenSourceNewsProvider] = None,
        notifier: Optional[TelegramNotifier] = None,
        strategy_mode: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.broker: BrokerClient = broker or self._build_broker(cfg)
        self.news_provider = news_provider or OpenSourceNewsProvider(cfg.news)
        seen_news_path = Path(cfg.reporting.state_path).parent / "seen_news_state.json"
        self.notifier = notifier or TelegramNotifier(cfg.telegram, seen_state_path=seen_news_path)
        self.strategy = StrategyRouter(cfg, strategy_mode=strategy_mode)
        self.risk = RiskManager(cfg.risk)
        self.tracker = TradePerformanceTracker(
            history_path=cfg.reporting.history_path,
            state_path=cfg.reporting.state_path,
        )
        self._kill_switch_path = Path(cfg.reporting.state_path).parent / "kill_switch.json"
        self._killed: bool = self._load_kill_switch()
        self._last_processed_m5_time: Optional[datetime] = None
        self._current_day = None
        self._day_start_equity = 0.0
        self._trades_today = 0
        self._tracked_positions: dict[int, Position] = {}
        self._ticket_strategy: dict[int, str] = {}

    def _load_kill_switch(self) -> bool:
        if not self._kill_switch_path.exists():
            return False
        try:
            data = json.loads(self._kill_switch_path.read_text(encoding="utf-8"))
            return bool(data.get("killed", False))
        except Exception:
            return False

    def _set_kill_switch(self, killed: bool) -> None:
        self._killed = killed
        self._kill_switch_path.parent.mkdir(parents=True, exist_ok=True)
        self._kill_switch_path.write_text(json.dumps({"killed": killed}), encoding="utf-8")

    def _handle_telegram_commands(self, equity: float, open_count: int) -> None:
        for cmd in self.notifier.poll_commands():
            if cmd == "/kill":
                self._set_kill_switch(True)
                logger.warning("KILL SWITCH ACTIVATED via Telegram /kill — new trades paused.")
                self.notifier.send_message(
                    "<b>KILL SWITCH ACTIVATED</b>\n"
                    "New trades are paused immediately.\n"
                    "Send <code>/resume</code> to re-enable trading."
                )
            elif cmd == "/resume":
                self._set_kill_switch(False)
                logger.info("Trading RESUMED via Telegram /resume.")
                self.notifier.send_message(
                    "<b>BOT RESUMED</b>\n"
                    "Automated trading is active again."
                )
            elif cmd == "/status":
                state_lbl = "PAUSED (KILL SWITCH)" if self._killed else "ACTIVE"
                self.notifier.send_message(
                    f"<b>BOT STATUS: {state_lbl}</b>\n"
                    f"Symbol: <code>{self.cfg.symbol}</code> | Strategy: <code>{self.strategy.mode}</code>\n"
                    f"Equity: <code>${equity:.2f}</code> | "
                    f"Open Positions: <code>{open_count}</code> | Trades Today: <code>{self._trades_today}</code>"
                )
            elif cmd == "/weekly_report":
                trades = self.tracker.load_closed_trades()
                reps = list_period_reports(trades, "WEEKLY", count=4)
                self.notifier.notify_report_list("WEEKLY", reps)
            elif cmd == "/monthly_report":
                trades = self.tracker.load_closed_trades()
                reps = list_period_reports(trades, "MONTHLY", count=6)
                self.notifier.notify_report_list("MONTHLY", reps)

    @staticmethod
    def _infer_strategy_from_comment(comment: str) -> str:
        upper = (comment or "").upper()
        if "TREND_PULLBACK" in upper:
            return "TREND_PULLBACK"
        if "BREAKOUT" in upper:
            return "BREAKOUT"
        return "SMC"

    @staticmethod
    def _build_broker(cfg: BotConfig) -> BrokerClient:
        mode = cfg.execution.mode.lower()
        if mode == "live":
            return MT5Client(cfg)
        if mode == "mt5linux":
            return MT5LinuxClient(cfg)
        if mode == "remote":
            return RemoteMT5Client(cfg)
        return PaperBrokerClient(
            symbol=cfg.symbol,
            initial_balance=cfg.execution.paper_initial_balance,
            slippage_points=cfg.execution.paper_slippage_points,
        )

    def step_once(self, save_chart_path: Optional[str] = None) -> Optional[EvaluationSnapshot]:
        """Execute a single evaluation & position-management cycle."""
        sym = self.cfg.symbol
        tfs = self.cfg.timeframes

        h1_df = self.broker.get_rates(sym, tfs.htf_bias, 200)
        m15_df = self.broker.get_rates(sym, tfs.htf_structure, 250)
        m5_df = self.broker.get_rates(sym, tfs.ltf_entry, 250)
        try:
            m1_df = self.broker.get_rates(sym, tfs.ltf_micro, 120)
        except Exception:
            m1_df = None

        # Use closed candle (-2) or latest bar (-1) depending on live feed; use -2..0 carefully:
        # In MT5, index -1 is forming bar; dropping forming bar ensures non-repainting closed-candle SMC!
        m5_closed = m5_df.iloc[:-1].copy() if len(m5_df) > 50 else m5_df
        latest_m5_time = m5_closed["time"].iloc[-1]

        bid, ask, now = self.broker.get_tick(sym)
        spread = round(ask - bid, 4)
        spec = self.broker.get_symbol_spec(sym)
        equity = self.broker.get_account_equity()

        if self._current_day != now.date():
            self._current_day = now.date()
            self._day_start_equity = equity
            self._trades_today = sum(
                1 for t in self.tracker.load_closed_trades() if t.open_time.date() == now.date()
            )

        if self.cfg.reporting.enabled:
            for rep in self.tracker.pop_due_reports(
                now_utc=datetime.now(timezone.utc),
                weekly_enabled=self.cfg.reporting.weekly_report_enabled,
                monthly_enabled=self.cfg.reporting.monthly_report_enabled,
            ):
                logger.info("\n%s", format_report_text(rep))
                self.notifier.notify_performance_report(rep)

        news_ctx = self.news_provider.get_context() if self.cfg.news.enabled else None
        if news_ctx is not None:
            self.notifier.notify_news_context(news_ctx)

        snap = self.strategy.evaluate(
            h1_df=h1_df,
            m15_df=m15_df,
            m5_df=m5_closed,
            m1_df=m1_df.iloc[:-1] if m1_df is not None and len(m1_df) > 30 else m1_df,
            current_spread_points=spread,
            news_context=news_ctx,
            account_equity=equity,
        )

        # Detect any tracked positions that just hit SL / TP / BE or closed
        open_positions = self.broker.get_open_positions(sym, self.cfg.magic_number)
        self._handle_telegram_commands(equity=equity, open_count=len(open_positions))
        open_by_ticket = {p.ticket: p for p in open_positions}
        for ticket, prev_pos in list(self._tracked_positions.items()):
            if ticket not in open_by_ticket:
                closed_trade = self.broker.get_closed_trade_for_position(prev_pos)
                if closed_trade is not None:
                    closed_trade.strategy = self._ticket_strategy.pop(
                        ticket,
                        self._infer_strategy_from_comment(prev_pos.comment),
                    )
                    logger.info(
                        "TRADE CLOSED [%s] (%s): ticket=%s PnL=$%+.2f (%.2fR)",
                        closed_trade.strategy,
                        closed_trade.exit_reason,
                        closed_trade.ticket,
                        closed_trade.pnl,
                        closed_trade.rr_realized,
                    )
                    if self.cfg.reporting.enabled:
                        self.tracker.record_closed_trade(closed_trade)
                    self.notifier.notify_trade_closed(closed_trade)
                del self._tracked_positions[ticket]

        # Manage existing open positions on every poll tick
        for pos in open_positions:
            prev = self._tracked_positions.get(pos.ticket)
            if prev is not None:
                pos.initial_sl = prev.initial_sl
                pos.moved_to_be = prev.moved_to_be
            upd = self.risk.compute_position_update(pos, bid, ask, snap.m5_analysis, spec)
            if upd is not None:
                new_sl, new_tp, action = upd
                if self.broker.modify_position(pos.ticket, new_sl, new_tp):
                    pos.stop_loss = new_sl
                    pos.take_profit = new_tp
                    if action == "BREAKEVEN":
                        pos.moved_to_be = True
                    logger.info("Modified ticket=%s (%s): SL=%.2f TP=%.2f", pos.ticket, action, new_sl, new_tp)
                    self.notifier.notify_position_modified(pos, new_sl, new_tp, action)
            self._tracked_positions[pos.ticket] = pos

        # Evaluate new entry only once per closed M5 candle
        if self._last_processed_m5_time != latest_m5_time:
            self._last_processed_m5_time = latest_m5_time
            logger.info("\n%s", self.strategy.format_snapshot(snap))

            if save_chart_path:
                render_chart_understanding(
                    m5_closed,
                    snap.m5_analysis,
                    save_chart_path,
                    pools=snap.pools,
                    sweeps=snap.sweeps,
                    signal=snap.signal,
                )

            if snap.signal is not None:
                if self._killed:
                    logger.warning("Signal skipped: KILL SWITCH is active (send /resume in Telegram to re-enable).")
                    return snap
                sig = snap.signal
                sl_dist = abs(sig.entry_price - sig.stop_loss)
                lots = self.risk.calculate_lot_size(equity, sl_dist, spec)
                est_risk_usd = self.risk.estimate_trade_risk_usd(sl_dist, lots, spec)
                can_trade, risk_msg = self.risk.can_open_trade(
                    equity=equity,
                    day_start_equity=self._day_start_equity,
                    open_positions=open_positions,
                    spread_points=spread,
                    trades_today=self._trades_today,
                    win_probability=sig.win_probability,
                    estimated_risk_usd=est_risk_usd,
                )
                if not can_trade:
                    logger.warning("Signal skipped by RiskManager: %s", risk_msg)
                else:
                    pos = self.broker.open_order(
                        symbol=sym,
                        side=sig.side,
                        volume=lots,
                        sl=sig.stop_loss,
                        tp=sig.take_profit,
                        magic=self.cfg.magic_number,
                        comment=f"{self.cfg.execution.comment_prefix}_{sig.strategy_name}_{sig.entry_zone_type}",
                    )
                    self._tracked_positions[pos.ticket] = pos
                    self._ticket_strategy[pos.ticket] = sig.strategy_name
                    self._trades_today += 1
                    risk_usd = est_risk_usd or round(equity * (self.cfg.risk.risk_per_trade_pct / 100.0), 2)
                    reward_usd = round(risk_usd * sig.rr_ratio, 2)
                    actual_risk_pct = round((risk_usd / equity) * 100.0, 2) if equity > 0 else self.cfg.risk.risk_per_trade_pct
                    logger.info(
                        "ORDER EXECUTED [%s]: ticket=%s %s %.2f lots @ %.2f | SL=%.2f TP=%.2f (1:%.2f, prob=%.0f%%)",
                        sig.strategy_name,
                        pos.ticket,
                        pos.side.value,
                        pos.volume,
                        pos.open_price,
                        pos.stop_loss,
                        pos.take_profit,
                        sig.rr_ratio,
                        sig.win_probability * 100.0,
                    )
                    self.notifier.notify_trade_opened(
                        pos=pos,
                        signal=sig,
                        risk_usd=risk_usd,
                        reward_usd=reward_usd,
                        risk_pct=actual_risk_pct,
                        chart_path=save_chart_path,
                    )

        return snap

    def run_forever(self, max_cycles: Optional[int] = None, save_chart_path: Optional[str] = None) -> None:
        """Connect to broker and run polling loop until interrupted or max_cycles reached."""
        self.broker.connect()
        logger.info(
            "Started SMC & Timezone Liquidity Bot | Symbol=%s | Mode=%s",
            self.cfg.symbol,
            self.cfg.execution.mode,
        )
        cycles = 0
        try:
            while max_cycles is None or cycles < max_cycles:
                try:
                    self.step_once(save_chart_path=save_chart_path)
                except Exception as exc:
                    logger.exception("Error during bot cycle: %s", exc)
                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break
                time.sleep(self.cfg.poll_interval_seconds)
        finally:
            self.broker.disconnect()
            logger.info("Bot stopped cleanly.")
