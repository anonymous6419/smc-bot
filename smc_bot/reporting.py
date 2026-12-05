"""Persistent trade history and weekly/monthly performance reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

from smc_bot.models import ClosedTrade, OrderSide


@dataclass(slots=True)
class PerformanceReport:
    period_type: str  # "WEEKLY" or "MONTHLY"
    period_label: str
    start_utc: datetime
    end_utc: datetime
    total_trades: int
    wins: int
    losses: int
    breakevens: int
    win_rate_pct: float
    net_pnl_usd: float
    gross_profit_usd: float
    gross_loss_usd: float
    profit_factor: float
    avg_rr: float
    best_trade_usd: float
    worst_trade_usd: float
    by_strategy: dict[str, dict] = field(default_factory=dict)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _trade_to_dict(t: ClosedTrade) -> dict:
    return {
        "ticket": t.ticket,
        "symbol": t.symbol,
        "side": t.side.value,
        "volume": t.volume,
        "open_price": t.open_price,
        "close_price": t.close_price,
        "stop_loss": t.stop_loss,
        "take_profit": t.take_profit,
        "open_time": _ensure_utc(t.open_time).isoformat(),
        "close_time": _ensure_utc(t.close_time).isoformat(),
        "pnl": t.pnl,
        "rr_realized": t.rr_realized,
        "exit_reason": t.exit_reason,
        "strategy": t.strategy,
    }


def _dict_to_trade(d: dict) -> ClosedTrade:
    return ClosedTrade(
        ticket=int(d["ticket"]),
        symbol=str(d["symbol"]),
        side=OrderSide(str(d["side"])),
        volume=float(d["volume"]),
        open_price=float(d["open_price"]),
        close_price=float(d["close_price"]),
        stop_loss=float(d.get("stop_loss", 0.0)),
        take_profit=float(d.get("take_profit", 0.0)),
        open_time=_ensure_utc(datetime.fromisoformat(str(d["open_time"]))),
        close_time=_ensure_utc(datetime.fromisoformat(str(d["close_time"]))),
        pnl=float(d["pnl"]),
        rr_realized=float(d.get("rr_realized", 0.0)),
        exit_reason=str(d.get("exit_reason", "CLOSED")),
        strategy=str(d.get("strategy", "SMC")),
    )


def summarize_trades(
    trades: Iterable[ClosedTrade],
    period_type: str,
    period_label: str,
    start_utc: datetime,
    end_utc: datetime,
) -> PerformanceReport:
    """Compute win ratio, total trades, PnL, profit factor, and R:R for a list of closed trades."""
    items = list(trades)
    total = len(items)
    wins = sum(1 for t in items if t.pnl > 0.0)
    losses = sum(1 for t in items if t.pnl < 0.0)
    breakevens = total - wins - losses

    win_rate = round((wins / total) * 100.0, 2) if total > 0 else 0.0
    gross_profit = round(sum(t.pnl for t in items if t.pnl > 0.0), 2)
    gross_loss = round(sum(abs(t.pnl) for t in items if t.pnl < 0.0), 2)
    net_pnl = round(sum(t.pnl for t in items), 2)
    profit_factor = (
        round(gross_profit / gross_loss, 2)
        if gross_loss > 0
        else (round(gross_profit, 2) if gross_profit > 0 else 0.0)
    )
    avg_rr = round(sum(t.rr_realized for t in items) / total, 2) if total > 0 else 0.0
    best = round(max((t.pnl for t in items), default=0.0), 2)
    worst = round(min((t.pnl for t in items), default=0.0), 2)

    grouped: dict[str, list[ClosedTrade]] = {}
    for t in items:
        grouped.setdefault(t.strategy or "SMC", []).append(t)
    by_strategy: dict[str, dict] = {}
    for s_name, s_items in grouped.items():
        sw = sum(1 for t in s_items if t.pnl > 0.0)
        by_strategy[s_name] = {
            "trades": len(s_items),
            "wins": sw,
            "win_rate_pct": round((sw / len(s_items)) * 100.0, 2) if s_items else 0.0,
            "net_pnl_usd": round(sum(t.pnl for t in s_items), 2),
        }

    return PerformanceReport(
        period_type=period_type.upper(),
        period_label=period_label,
        start_utc=_ensure_utc(start_utc),
        end_utc=_ensure_utc(end_utc),
        total_trades=total,
        wins=wins,
        losses=losses,
        breakevens=breakevens,
        win_rate_pct=win_rate,
        net_pnl_usd=net_pnl,
        gross_profit_usd=gross_profit,
        gross_loss_usd=gross_loss,
        profit_factor=profit_factor,
        avg_rr=avg_rr,
        best_trade_usd=best,
        worst_trade_usd=worst,
        by_strategy=by_strategy,
    )


def get_period_bounds(
    period_type: str,
    reference_utc: datetime,
    completed_period: bool = False,
) -> tuple[str, datetime, datetime]:
    """Return (label, start_utc, end_utc) for current or just-completed week/month."""
    ref = _ensure_utc(reference_utc)
    ptype = period_type.upper()

    if ptype == "MONTHLY":
        cur_month_start = ref.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if completed_period:
            prev_end = cur_month_start - timedelta(microseconds=1)
            start = prev_end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            end = cur_month_start
        else:
            start = cur_month_start
            next_month = (cur_month_start + timedelta(days=32)).replace(day=1)
            end = next_month
        label = start.strftime("%Y-%m")
        return label, start, end

    # WEEKLY (ISO week: Monday 00:00 UTC -> next Monday 00:00 UTC)
    cur_week_start = (ref - timedelta(days=ref.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    if completed_period:
        start = cur_week_start - timedelta(days=7)
        end = cur_week_start
    else:
        start = cur_week_start
        end = cur_week_start + timedelta(days=7)
    iso_year, iso_week, _ = start.isocalendar()
    label = f"{iso_year}-W{iso_week:02d}"
    return label, start, end


def build_period_report(
    trades: Iterable[ClosedTrade],
    period_type: str,
    reference_utc: Optional[datetime] = None,
    completed_period: bool = False,
) -> PerformanceReport:
    """Filter trades into the target weekly/monthly window and build PerformanceReport."""
    ref = _ensure_utc(reference_utc or datetime.now(timezone.utc))
    label, start, end = get_period_bounds(period_type, ref, completed_period=completed_period)
    filtered = [
        t for t in trades if start <= _ensure_utc(t.close_time) < end
    ]
    return summarize_trades(filtered, period_type=period_type, period_label=label, start_utc=start, end_utc=end)


def format_report_date_range(report: PerformanceReport) -> str:
    end_inclusive = report.end_utc - timedelta(days=1)
    return f"{report.start_utc.strftime('%Y-%m-%d')} to {end_inclusive.strftime('%Y-%m-%d')}"


def list_period_reports(
    trades: Iterable[ClosedTrade],
    period_type: str,
    count: int = 4,
    reference_utc: Optional[datetime] = None,
) -> list[PerformanceReport]:
    """Build a list of the current + recent historical weekly/monthly reports (newest first)."""
    ref = _ensure_utc(reference_utc or datetime.now(timezone.utc))
    trade_list = list(trades)
    reports: list[PerformanceReport] = []
    seen_labels: set[str] = set()
    cur_ref = ref
    for _ in range(max(1, count)):
        rep = build_period_report(trade_list, period_type, cur_ref, completed_period=False)
        if rep.period_label not in seen_labels:
            seen_labels.add(rep.period_label)
            reports.append(rep)
        # Step back into the previous period
        cur_ref = rep.start_utc - timedelta(days=1)
    return reports


def format_report_text(report: PerformanceReport) -> str:
    """Plain-text summary of a weekly or monthly performance report."""
    date_rng = format_report_date_range(report)
    lines = [
        f"{report.period_type} REPORT ({report.period_label} | {date_rng})",
        f"Total Trades: {report.total_trades} | Wins: {report.wins} | Losses: {report.losses} | BE: {report.breakevens}",
        f"Win Ratio: {report.win_rate_pct:.2f}%",
        f"Net PnL: ${report.net_pnl_usd:+.2f} | Profit Factor: {report.profit_factor:.2f} | Avg R:R: {report.avg_rr:+.2f}R",
        f"Best Trade: ${report.best_trade_usd:+.2f} | Worst Trade: ${report.worst_trade_usd:+.2f}",
    ]
    if report.by_strategy:
        lines.append("By Strategy:")
        for s_name, stats in report.by_strategy.items():
            lines.append(
                f"  - {s_name}: Trades={stats['trades']} | Win={stats['win_rate_pct']:.1f}% | PnL=${stats['net_pnl_usd']:+.2f}"
            )
    return "\n".join(lines)


class TradePerformanceTracker:
    """Persists closed trades to JSONL and triggers weekly/monthly rollover reports."""

    def __init__(
        self,
        history_path: str | Path = "output/trade_history.jsonl",
        state_path: str | Path = "output/report_state.json",
    ) -> None:
        self.history_path = Path(history_path)
        self.state_path = Path(state_path)

    def record_closed_trade(self, trade: ClosedTrade) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_trade_to_dict(trade)) + "\n")

    def load_closed_trades(self) -> list[ClosedTrade]:
        if not self.history_path.exists():
            return []
        trades: list[ClosedTrade] = []
        with self.history_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                trades.append(_dict_to_trade(json.loads(line)))
        return trades

    def _load_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_state(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def pop_due_reports(
        self,
        now_utc: Optional[datetime] = None,
        weekly_enabled: bool = True,
        monthly_enabled: bool = True,
    ) -> list[PerformanceReport]:
        """Return previous week's report on Monday and previous month's report on the 1st, once each."""
        now = _ensure_utc(now_utc or datetime.now(timezone.utc))
        state = self._load_state()

        due: list[PerformanceReport] = []
        trades: Optional[list[ClosedTrade]] = None

        # Weekly report: send previous week's report ONLY on Monday (weekday == 0)
        if weekly_enabled and now.weekday() == 0:
            prev_week_label, _, _ = get_period_bounds("WEEKLY", now, completed_period=True)
            if state.get("last_weekly_sent") != prev_week_label:
                trades = self.load_closed_trades() if trades is None else trades
                due.append(build_period_report(trades, "WEEKLY", now, completed_period=True))
                state["last_weekly_sent"] = prev_week_label

        # Monthly report: send previous month's report ONLY on the 1st of the month (day == 1)
        if monthly_enabled and now.day == 1:
            prev_month_label, _, _ = get_period_bounds("MONTHLY", now, completed_period=True)
            if state.get("last_monthly_sent") != prev_month_label:
                trades = self.load_closed_trades() if trades is None else trades
                due.append(build_period_report(trades, "MONTHLY", now, completed_period=True))
                state["last_monthly_sent"] = prev_month_label

        if due:
            self._save_state(state)
        return due
