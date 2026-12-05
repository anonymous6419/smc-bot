"""Open-source Telegram Bot API notifier for news alerts, trade execution, and SL/TP hit events."""

from __future__ import annotations

import json
import logging
import re
from datetime import timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
import uuid

from smc_bot.config import TelegramConfig
from smc_bot.models import ClosedTrade, Position, TradeSignal
from smc_bot.news_feed import NewsContext
from smc_bot.reporting import PerformanceReport, format_report_date_range

logger = logging.getLogger("smc_bot.telegram")


class TelegramNotifier:
    """Sends real-time Telegram alerts using the official free Telegram Bot HTTP API."""

    def __init__(
        self,
        cfg: TelegramConfig,
        seen_state_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self._seen_state_path: Optional[Path] = Path(seen_state_path) if seen_state_path else None
        self._seen_news_keys: list[str] = []
        self._seen_event_keys: list[str] = []
        self._seen_news_set: set[str] = set()
        self._seen_event_set: set[str] = set()
        self._last_blackout_key: str = ""
        self._update_offset: Optional[int] = None
        self._initialized_updates: bool = False
        self._load_seen_state()

    def _load_seen_state(self) -> None:
        if not self._seen_state_path or not self._seen_state_path.exists():
            return
        try:
            data = json.loads(self._seen_state_path.read_text(encoding="utf-8"))
            self._seen_news_keys = [str(x) for x in data.get("news_keys", [])][-500:]
            self._seen_event_keys = [str(x) for x in data.get("event_keys", [])][-500:]
            self._seen_news_set = set(self._seen_news_keys)
            self._seen_event_set = set(self._seen_event_keys)
            self._last_blackout_key = str(data.get("last_blackout_key", ""))
        except Exception:
            pass

    def _save_seen_state(self) -> None:
        if not self._seen_state_path:
            return
        try:
            self._seen_state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "news_keys": self._seen_news_keys[-500:],
                "event_keys": self._seen_event_keys[-500:],
                "last_blackout_key": self._last_blackout_key,
            }
            self._seen_state_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to save seen news state: %s", exc)

    @property
    def is_configured(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.bot_token and self.cfg.chat_id)

    def _post_json(self, method: str, payload: dict) -> bool:
        if not self.is_configured:
            return False
        url = f"https://api.telegram.org/bot{self.cfg.bot_token}/{method}"
        body = json.dumps(payload).encode("utf-8")
        req = Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("ok", False))
        except Exception as exc:
            logger.warning("Telegram %s failed: %s", method, exc)
            return False

    def _get_json(self, method: str, params: str = "") -> Optional[dict]:
        if not self.is_configured:
            return None
        url = f"https://api.telegram.org/bot{self.cfg.bot_token}/{method}{params}"
        req = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(req, timeout=8) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.debug("Telegram %s failed: %s", method, exc)
            return None

    def poll_commands(self) -> list[str]:
        """Poll authorized Telegram bot commands (/kill, /resume, /status) without blocking."""
        if not self.is_configured:
            return []
        qs = "?timeout=0"
        if self._update_offset is not None:
            qs += f"&offset={self._update_offset}"
        data = self._get_json("getUpdates", qs)
        if not data or not data.get("ok"):
            return []

        results = data.get("result") or []
        if not self._initialized_updates:
            self._initialized_updates = True
            if results:
                self._update_offset = max(int(u["update_id"]) for u in results) + 1
            return []

        commands: list[str] = []
        for upd in results:
            uid = int(upd["update_id"])
            self._update_offset = max(self._update_offset or 0, uid + 1)
            msg = upd.get("message") or upd.get("channel_post") or {}
            chat_id = str((msg.get("chat") or {}).get("id", ""))
            if chat_id != str(self.cfg.chat_id):
                continue
            text = str(msg.get("text", "")).strip()
            if not text.startswith("/"):
                continue
            cmd = text.split()[0].split("@")[0].lower().replace("-", "_")
            if cmd in ("/kill", "/resume", "/status", "/weekly_report", "/monthly_report"):
                commands.append(cmd)
        return commands

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        return self._post_json(
            "sendMessage",
            {
                "chat_id": self.cfg.chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            },
        )

    def send_photo(self, image_path: str | Path, caption: str = "") -> bool:
        if not self.is_configured:
            return False
        path = Path(image_path)
        if not path.exists():
            return False

        boundary = uuid.uuid4().hex
        img_bytes = path.read_bytes()
        parts: list[bytes] = []

        for key, val in [("chat_id", self.cfg.chat_id), ("caption", caption[:1024]), ("parse_mode", "HTML")]:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )

        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        )
        parts.append(img_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        url = f"https://api.telegram.org/bot{self.cfg.bot_token}/sendPhoto"
        req = Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("ok", False))
        except Exception as exc:
            logger.warning("Telegram sendPhoto failed: %s", exc)
            return False

    def notify_news_context(self, ctx: NewsContext) -> int:
        """Send Telegram alerts for ForexFactory Red-Folder USD events, blackouts, and Gold headlines."""
        if not self.is_configured or not self.cfg.notify_on_news:
            return 0

        sent = 0
        state_dirty = False
        for ev in ctx.upcoming_alerts:
            ev_key = f"{ev.country}:{ev.title.strip().lower()}:{ev.time_utc.isoformat()}"
            if ev_key in self._seen_event_set:
                continue
            mins_left = max(0, int(round((ev.time_utc - ctx.as_of_utc).total_seconds() / 60.0)))
            folder = "RED-FOLDER (HIGH)" if ev.impact.lower() == "high" else f"FED/HIGH-ATTN ({ev.impact.upper()})"
            msg = (
                f"<b>FOREXFACTORY {folder} ALERT</b>\n"
                f"Currency: <b>{ev.country}</b> (Impacts XAUUSD)\n"
                f"Event: <b>{ev.title}</b>\n"
                f"Starts in: <code>{mins_left} min</code> ({ev.time_utc.strftime('%H:%M UTC')})\n"
                f"Forecast: <code>{ev.forecast or '-'}</code> | Previous: <code>{ev.previous or '-'}</code>"
            )
            if self.send_message(msg):
                self._seen_event_set.add(ev_key)
                self._seen_event_keys.append(ev_key)
                state_dirty = True
                sent += 1

        if ctx.in_blackout and ctx.blackout_reason and ctx.blackout_reason != self._last_blackout_key:
            msg = (
                f"<b>NEWS BLACKOUT ALERT</b>\n"
                f"{ctx.blackout_reason}\n"
                f"New XAUUSD trades are paused until the window clears."
            )
            if self.send_message(msg):
                self._last_blackout_key = ctx.blackout_reason
                state_dirty = True
                sent += 1
        elif not ctx.in_blackout and self._last_blackout_key:
            self._last_blackout_key = ""
            state_dirty = True

        for art in ctx.recent_articles:
            if abs(art.sentiment_score) < self.cfg.min_news_alert_score:
                continue
            src_title_key = f"{art.source.strip().lower()}:{art.title.strip().lower()}"
            norm_title = re.sub(r"\s+", " ", art.title.strip().lower())
            title_key = f"title:{norm_title}"
            link_key = f"link:{art.link.strip().lower()}" if art.link.strip() else ""
            if (
                src_title_key in self._seen_news_set
                or title_key in self._seen_news_set
                or (link_key and link_key in self._seen_news_set)
            ):
                continue

            pub_utc = art.published_utc
            if pub_utc.tzinfo is None:
                pub_utc = pub_utc.replace(tzinfo=timezone.utc)
            else:
                pub_utc = pub_utc.astimezone(timezone.utc)
            pub_ist = pub_utc.astimezone(timezone(timedelta(hours=5, minutes=30)))
            time_str = f"{pub_utc.strftime('%Y-%m-%d %H:%M UTC')} ({pub_ist.strftime('%H:%M IST')})"

            tag = "BULLISH GOLD" if art.sentiment_score > 0 else "BEARISH GOLD"
            msg = (
                f"<b>NEWS ALERT [{tag}]</b> ({art.sentiment_score:+.2f})\n"
                f"Source: {art.source}\n"
                f"Time: <code>{time_str}</code>\n"
                f"{art.title}"
            )
            if self.send_message(msg):
                for k in (src_title_key, title_key, link_key):
                    if k and k not in self._seen_news_set:
                        self._seen_news_set.add(k)
                        self._seen_news_keys.append(k)
                state_dirty = True
                sent += 1
            if sent >= 3:
                break

        if state_dirty:
            self._save_seen_state()
        return sent

    def notify_trade_opened(
        self,
        pos: Position,
        signal: TradeSignal,
        risk_usd: float,
        reward_usd: float,
        risk_pct: float,
        chart_path: Optional[str | Path] = None,
    ) -> bool:
        if not self.is_configured or not self.cfg.notify_on_trade_open:
            return False

        msg = (
            f"<b>TRADE EXECUTED: {pos.side.value} {pos.symbol}</b>\n"
            f"Strategy: <code>{signal.strategy_name}</code> | Ticket: <code>{pos.ticket}</code> | Lots: <code>{pos.volume:.2f}</code>\n"
            f"Entry: <code>{pos.open_price:.2f}</code>\n"
            f"Stop Loss: <code>{pos.stop_loss:.2f}</code>\n"
            f"Take Profit: <code>{pos.take_profit:.2f}</code>\n"
            f"Risk: <b>${risk_usd:.2f} ({risk_pct:.2f}%)</b> | "
            f"Target: <b>+${reward_usd:.2f} (1:{signal.rr_ratio:.2f})</b>\n"
            f"Setup: {signal.reason}"
        )
        if self.cfg.send_chart_on_trade and chart_path and Path(chart_path).exists():
            if self.send_photo(chart_path, caption=msg):
                return True
        return self.send_message(msg)

    def notify_position_modified(self, pos: Position, new_sl: float, new_tp: float, action: str) -> bool:
        if not self.is_configured or not self.cfg.notify_on_sl_modify:
            return False
        msg = (
            f"<b>SL UPDATED ({action}): {pos.symbol}</b>\n"
            f"Ticket: <code>{pos.ticket}</code> ({pos.side.value})\n"
            f"New SL: <code>{new_sl:.2f}</code> | TP: <code>{new_tp:.2f}</code>"
        )
        return self.send_message(msg)

    def notify_trade_closed(self, trade: ClosedTrade) -> bool:
        if not self.is_configured or not self.cfg.notify_on_trade_close:
            return False
        outcome_label = {
            "TP": "TARGET HIT (TP)",
            "SL": "STOP LOSS HIT (SL)",
            "BE": "BREAK-EVEN EXIT",
            "TRAIL_SL": "TRAILING STOP HIT",
        }.get(trade.exit_reason, f"CLOSED ({trade.exit_reason})")
        msg = (
            f"<b>{outcome_label}: {trade.symbol}</b>\n"
            f"Strategy: <code>{trade.strategy}</code> | Ticket: <code>{trade.ticket}</code> ({trade.side.value} {trade.volume:.2f} lot)\n"
            f"Entry: <code>{trade.open_price:.2f}</code> -> Exit: <code>{trade.close_price:.2f}</code>\n"
            f"PnL: <b>${trade.pnl:+.2f}</b> | R:R Realized: <b>{trade.rr_realized:+.2f}R</b>"
        )
        return self.send_message(msg)

    def notify_performance_report(self, report: PerformanceReport) -> bool:
        if not self.is_configured:
            return False
        date_rng = format_report_date_range(report)
        strat_lines = ""
        if report.by_strategy:
            parts = [
                f"• <code>{k}</code>: {v['trades']}T | {v['win_rate_pct']:.1f}% | ${v['net_pnl_usd']:+.2f}"
                for k, v in report.by_strategy.items()
            ]
            strat_lines = "\n<b>By Strategy:</b>\n" + "\n".join(parts)
        msg = (
            f"<b>{report.period_type} PERFORMANCE REPORT</b>\n"
            f"Period: <code>{report.period_label}</code> (<code>{date_rng}</code>)\n"
            f"Total Trades: <code>{report.total_trades}</code> | "
            f"W: <code>{report.wins}</code> / L: <code>{report.losses}</code> / BE: <code>{report.breakevens}</code>\n"
            f"Win Ratio: <b>{report.win_rate_pct:.2f}%</b>\n"
            f"Net PnL: <b>${report.net_pnl_usd:+.2f}</b> | "
            f"Profit Factor: <code>{report.profit_factor:.2f}</code> | Avg R:R: <code>{report.avg_rr:+.2f}R</code>\n"
            f"Best: <code>${report.best_trade_usd:+.2f}</code> | Worst: <code>${report.worst_trade_usd:+.2f}</code>"
            f"{strat_lines}"
        )
        return self.send_message(msg)

    def notify_report_list(self, period_type: str, reports: list[PerformanceReport]) -> bool:
        if not self.is_configured:
            return False
        lines = [f"<b>{period_type.upper()} REPORTS LIST</b>"]
        for rep in reports:
            date_rng = format_report_date_range(rep)
            lines.append(
                f"\n<b>{rep.period_label}</b> (<code>{date_rng}</code>)\n"
                f"Trades: <code>{rep.total_trades}</code> (W:{rep.wins}/L:{rep.losses}/BE:{rep.breakevens}) | "
                f"Win: <b>{rep.win_rate_pct:.1f}%</b> | PnL: <b>${rep.net_pnl_usd:+.2f}</b>"
            )
        return self.send_message("\n".join(lines))
