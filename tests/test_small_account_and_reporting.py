from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from smc_bot.config import IndicatorsConfig, RiskConfig, TelegramConfig
from smc_bot.indicators import analyze_indicators
from smc_bot.models import Bias, ClosedTrade, OrderSide, SymbolSpec
from smc_bot.news_feed import NewsArticle, NewsContext
from smc_bot.notifier import TelegramNotifier
from smc_bot.reporting import TradePerformanceTracker, build_period_report, list_period_reports
from smc_bot.risk_manager import RiskManager


def _gold_spec() -> SymbolSpec:
    return SymbolSpec(
        name="GOLD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        contract_size=100.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        stops_level=0,
    )


def test_small_account_0_to_500_locks_lot_and_above_500_uses_percent_risk() -> None:
    rm = RiskManager(RiskConfig())
    spec = _gold_spec()

    # $0 or negative -> blocked
    ok_zero, _ = rm.can_open_trade(equity=0.0, day_start_equity=100.0, open_positions=[])
    assert not ok_zero

    # Below $100 (e.g. $50 or $85) STILL trades with 0.01 lot!
    ok_50, _ = rm.can_open_trade(equity=50.0, day_start_equity=50.0, open_positions=[])
    assert ok_50
    assert rm.calculate_lot_size(equity=50.0, sl_distance_price=3.0, spec=spec) == 0.01
    assert rm.calculate_lot_size(equity=250.0, sl_distance_price=2.0, spec=spec) == 0.01
    assert rm.calculate_lot_size(equity=499.0, sl_distance_price=2.0, spec=spec) == 0.01

    # At/above $500 -> switches to normal % risk management (1% of $1000 = $10 / $2 SL = 0.05 lots)
    lots_1000 = rm.calculate_lot_size(equity=1000.0, sl_distance_price=2.0, spec=spec)
    assert lots_1000 == 0.05


def test_telegram_kill_switch_commands() -> None:
    class FakePollingNotifier(TelegramNotifier):
        def __init__(self, cfg: TelegramConfig, responses: list[dict]) -> None:
            super().__init__(cfg)
            self._responses = list(responses)

        def _get_json(self, method: str, params: str = "") -> dict | None:
            return self._responses.pop(0) if self._responses else {"ok": True, "result": []}

    notifier = FakePollingNotifier(
        TelegramConfig(enabled=True, bot_token="tok", chat_id="5556697820"),
        responses=[
            {"ok": True, "result": [{"update_id": 10, "message": {"chat": {"id": 5556697820}, "text": "/kill"}}]},
            {
                "ok": True,
                "result": [
                    {"update_id": 11, "message": {"chat": {"id": 999999}, "text": "/kill"}},
                    {"update_id": 12, "message": {"chat": {"id": 5556697820}, "text": "/kill"}},
                    {"update_id": 13, "message": {"chat": {"id": 5556697820}, "text": "/status"}},
                    {"update_id": 14, "message": {"chat": {"id": 5556697820}, "text": "/resume@smc_9_bot"}},
                    {"update_id": 15, "message": {"chat": {"id": 5556697820}, "text": "/weekly-report"}},
                    {"update_id": 16, "message": {"chat": {"id": 5556697820}, "text": "/monthly-report"}},
                ],
            },
        ],
    )
    # First poll skips old backlog update_id=10
    assert notifier.poll_commands() == []
    # Second poll returns only authorized commands (ignoring chat_id 999999)
    assert notifier.poll_commands() == ["/kill", "/status", "/resume", "/weekly_report", "/monthly_report"]


def test_small_account_4th_trade_requires_high_prob_and_protects_daily_profit() -> None:
    rm = RiskManager(RiskConfig())

    # 3 trades already taken today; low probability -> blocked
    ok_low_prob, _ = rm.can_open_trade(
        equity=115.0,
        day_start_equity=100.0,
        open_positions=[],
        trades_today=3,
        win_probability=0.69,
        estimated_risk_usd=3.0,
    )
    assert not ok_low_prob

    # High probability (0.81), but today's profit is only $2.00 and risk is $3.00 -> blocked to protect profit
    ok_profit_risk, msg = rm.can_open_trade(
        equity=102.0,
        day_start_equity=100.0,
        open_positions=[],
        trades_today=3,
        win_probability=0.81,
        estimated_risk_usd=3.0,
    )
    assert not ok_profit_risk
    assert "protect today's profit" in msg

    # High probability (0.81) AND today's profit ($10.00) safely covers $3.00 risk -> 4th trade allowed
    ok_bonus, _ = rm.can_open_trade(
        equity=110.0,
        day_start_equity=100.0,
        open_positions=[],
        trades_today=3,
        win_probability=0.81,
        estimated_risk_usd=3.0,
    )
    assert ok_bonus

    # 5th trade is always blocked (< $500 max is 4)
    ok_fifth, _ = rm.can_open_trade(
        equity=120.0,
        day_start_equity=100.0,
        open_positions=[],
        trades_today=4,
        win_probability=0.90,
        estimated_risk_usd=2.0,
    )
    assert not ok_fifth


def test_weekly_and_monthly_reports_and_rollover(tmp_path: Path) -> None:
    tracker = TradePerformanceTracker(
        history_path=tmp_path / "history.jsonl",
        state_path=tmp_path / "state.json",
    )
    t1 = ClosedTrade(
        ticket=1,
        symbol="GOLD",
        side=OrderSide.BUY,
        volume=0.01,
        open_price=3650.0,
        close_price=3659.0,
        stop_loss=3647.0,
        take_profit=3659.0,
        open_time=datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc),
        close_time=datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
        pnl=9.0,
        rr_realized=3.0,
        exit_reason="TP",
    )
    t2 = ClosedTrade(
        ticket=2,
        symbol="GOLD",
        side=OrderSide.SELL,
        volume=0.01,
        open_price=3670.0,
        close_price=3673.0,
        stop_loss=3673.0,
        take_profit=3661.0,
        open_time=datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc),
        close_time=datetime(2026, 11, 25, 11, 0, tzinfo=timezone.utc),
        pnl=-3.0,
        rr_realized=-1.0,
        exit_reason="SL",
    )
    t3 = ClosedTrade(
        ticket=3,
        symbol="GOLD",
        side=OrderSide.BUY,
        volume=0.01,
        open_price=3660.0,
        close_price=3666.0,
        stop_loss=3657.0,
        take_profit=3666.0,
        open_time=datetime(2026, 11, 27, 13, 0, tzinfo=timezone.utc),
        close_time=datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc),
        pnl=6.0,
        rr_realized=2.0,
        exit_reason="TP",
    )
    for t in (t1, t2, t3):
        tracker.record_closed_trade(t)

    trades = tracker.load_closed_trades()
    weekly = build_period_report(trades, "WEEKLY", datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc))
    assert weekly.total_trades == 3
    assert weekly.wins == 2
    assert weekly.losses == 1
    assert weekly.win_rate_pct == 66.67
    assert weekly.net_pnl_usd == 12.0

    # Friday 2026-11-27 -> NOT Monday and NOT 1st of month -> emits nothing
    assert tracker.pop_due_reports(now_utc=datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)) == []

    # Monday 2026-11-30 -> sends previous week's report (2026-W48) ONCE
    due_mon = tracker.pop_due_reports(now_utc=datetime(2026, 11, 30, 0, 5, tzinfo=timezone.utc))
    assert [r.period_type for r in due_mon] == ["WEEKLY"]
    assert due_mon[0].period_label == "2026-W48"

    # Restart on same Monday -> emits nothing (deduplicated)
    assert tracker.pop_due_reports(now_utc=datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc)) == []

    # Tuesday 2026-12-01 (1st of month) -> sends previous month's report (2026-11) ONCE
    due_mon_1st = tracker.pop_due_reports(now_utc=datetime(2026, 12, 1, 0, 5, tzinfo=timezone.utc))
    assert [r.period_type for r in due_mon_1st] == ["MONTHLY"]
    assert due_mon_1st[0].period_label == "2026-11"
    assert due_mon_1st[0].win_rate_pct == 66.67

    # Second check on 1st -> emits nothing
    assert tracker.pop_due_reports(now_utc=datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc)) == []

    # Telegram formatter & list check (captures payload with date range)
    sent: list[dict] = []

    class DummyNotifier(TelegramNotifier):
        def _post_json(self, method: str, payload: dict) -> bool:
            sent.append(payload)
            return True

    notifier = DummyNotifier(TelegramConfig(enabled=True, bot_token="x", chat_id="1"))
    assert notifier.notify_performance_report(due_mon[0])
    assert "66.67%" in sent[0]["text"]
    assert "2026-11-23 to 2026-11-29" in sent[0]["text"]
    assert "Total Trades: <code>3</code>" in sent[0]["text"]

    reps_list = list_period_reports(trades, "WEEKLY", count=2, reference_utc=datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc))
    assert len(reps_list) == 2
    assert notifier.notify_report_list("WEEKLY", reps_list)
    assert "WEEKLY REPORTS LIST" in sent[1]["text"]


def test_news_deduplication_persists_across_restarts(tmp_path: Path) -> None:
    state_file = tmp_path / "seen_news.json"
    sent_texts: list[str] = []

    class CaptureNotifier(TelegramNotifier):
        def _post_json(self, method: str, payload: dict) -> bool:
            sent_texts.append(payload["text"])
            return True

    art1 = NewsArticle(
        source="FXStreet",
        title="Gold surges on Fed dovish pivot",
        published_utc=datetime(2026, 11, 27, 10, 0, tzinfo=timezone.utc),
        link="https://example.com/1",
        sentiment_score=0.60,
    )
    art2 = NewsArticle(
        source="FXStreet",
        title="US Treasury yields drop sharply",
        published_utc=datetime(2026, 11, 27, 11, 0, tzinfo=timezone.utc),
        link="https://example.com/2",
        sentiment_score=0.55,
    )

    n1 = CaptureNotifier(TelegramConfig(enabled=True, bot_token="x", chat_id="1"), seen_state_path=state_file)
    ctx1 = NewsContext(
        as_of_utc=datetime(2026, 11, 27, 10, 5, tzinfo=timezone.utc),
        in_blackout=False,
        blackout_reason="",
        active_or_upcoming_events=[],
        upcoming_alerts=[],
        recent_articles=[art1],
        sentiment_score=0.60,
        sentiment_bias=Bias.BULLISH,
    )
    assert n1.notify_news_context(ctx1) == 1
    assert len(sent_texts) == 1
    assert "2026-11-27 10:00 UTC" in sent_texts[0]

    # Simulate container restart + same headline from another source -> still NOT repeated
    art1_other_source = NewsArticle(
        source="InvestingGold",
        title="Gold surges on Fed dovish pivot",
        published_utc=datetime(2026, 11, 27, 10, 5, tzinfo=timezone.utc),
        link="https://example.com/other",
        sentiment_score=0.60,
    )
    n2 = CaptureNotifier(TelegramConfig(enabled=True, bot_token="x", chat_id="1"), seen_state_path=state_file)
    ctx2 = NewsContext(
        as_of_utc=datetime(2026, 11, 27, 11, 5, tzinfo=timezone.utc),
        in_blackout=False,
        blackout_reason="",
        active_or_upcoming_events=[],
        upcoming_alerts=[],
        recent_articles=[art1, art1_other_source, art2],
        sentiment_score=0.58,
        sentiment_bias=Bias.BULLISH,
    )
    # Only art2 should be sent, NOT art1 or art1_other_source
    assert n2.notify_news_context(ctx2) == 1
    assert len(sent_texts) == 2
    assert "US Treasury yields drop sharply" in sent_texts[1]
    assert "2026-11-27 11:00 UTC" in sent_texts[1]


def test_ema_rsi_and_institutional_volume_spike_detection() -> None:
    start = datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(60):
        base = 3650.0 + i * 0.4
        vol = 100
        open_p = base - 0.1
        high_p = base + 0.3
        low_p = base - 0.3
        close_p = base
        if i == 58:
            # Institutional buying spike with strong lower rejection wick
            vol = 320
            open_p = base - 0.2
            low_p = base - 2.5
            high_p = base + 0.5
            close_p = base + 0.4
        rows.append(
            {
                "time": start + timedelta(minutes=5 * i),
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "tick_volume": vol,
            }
        )
    df = pd.DataFrame(rows)
    ctx = analyze_indicators(df, IndicatorsConfig())
    assert ctx.ema_bias == Bias.BULLISH
    assert 0.0 < ctx.rsi <= 100.0
    assert ctx.volume_spike is True
    assert ctx.recent_max_rel_volume >= 1.4
    assert ctx.institutional_pressure == Bias.BULLISH
