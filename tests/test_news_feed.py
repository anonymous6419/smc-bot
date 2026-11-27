"""Tests for open-source news feed, economic calendar parsing, blackout, and sentiment."""

from __future__ import annotations

from datetime import datetime, timedelta
import pandas as pd

from smc_bot.backtester import resample_ohlc
from smc_bot.config import BotConfig, NewsConfig, TelegramConfig
from smc_bot.models import Bias
from smc_bot.news_feed import (
    evaluate_news_context,
    parse_calendar_json,
    parse_rss_feed,
    score_gold_headline,
)
from smc_bot.notifier import TelegramNotifier
from smc_bot.strategy import SMCLiquidityStrategy


def test_parse_calendar_json_and_blackout_window() -> None:
    sample_json = """
    [
      {
        "title": "CPI m/m",
        "country": "USD",
        "date": "2026-11-10T08:30:00-05:00",
        "impact": "High",
        "forecast": "0.3%",
        "previous": "0.2%"
      },
      {
        "title": "Retail Sales",
        "country": "EUR",
        "date": "2026-11-10T05:00:00-05:00",
        "impact": "High",
        "forecast": "0.1%",
        "previous": "0.0%"
      }
    ]
    """
    events = parse_calendar_json(sample_json)
    assert len(events) == 2
    assert events[1].title == "CPI m/m"
    # 08:30 EST = 13:30 UTC
    assert events[1].time_utc == datetime(2026, 11, 10, 13, 30)

    cfg = NewsConfig(
        currencies=["USD"],
        blackout_before_minutes=30,
        blackout_after_minutes=20,
        block_high_impact_news=True,
    )
    # 13:15 UTC is 15 min before USD CPI -> blackout active
    ctx_inside = evaluate_news_context(datetime(2026, 11, 10, 13, 15), events, [], cfg)
    assert ctx_inside.in_blackout
    assert "CPI m/m" in ctx_inside.blackout_reason

    # 14:15 UTC is 45 min after USD CPI -> outside blackout
    ctx_outside = evaluate_news_context(datetime(2026, 11, 10, 14, 15), events, [], cfg)
    assert not ctx_outside.in_blackout


def test_parse_rss_feed_and_gold_sentiment_scoring() -> None:
    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Gold Macro News</title>
        <item>
          <title>Gold rallies to fresh highs on Fed rate cut bets and safe-haven demand</title>
          <link>https://example.com/1</link>
          <pubDate>Tue, 10 Nov 2026 12:00:00 GMT</pubDate>
          <description>Dollar weakens ahead of inflation data.</description>
        </item>
        <item>
          <title>Central bank buying supports bullion amid geopolitical conflict</title>
          <link>https://example.com/2</link>
          <pubDate>Tue, 10 Nov 2026 11:00:00 GMT</pubDate>
          <description>ETF inflows accelerate.</description>
        </item>
      </channel>
    </rss>
    """
    articles = parse_rss_feed(sample_rss, source_name="TestRSS")
    assert len(articles) == 2
    assert articles[0].sentiment_score > 0
    assert score_gold_headline("Hawkish Fed triggers rate hike fears and dollar surges") < 0

    cfg = NewsConfig(sentiment_threshold=0.20)
    ctx = evaluate_news_context(datetime(2026, 11, 10, 12, 30), [], articles, cfg)
    assert ctx.sentiment_bias == Bias.BULLISH
    assert ctx.sentiment_score > 0.2


def test_strategy_blocks_entry_during_high_impact_news_blackout() -> None:
    cfg = BotConfig()
    strategy = SMCLiquidityStrategy(cfg)

    rows = []
    start = datetime(2026, 11, 10, 0, 0)
    price = 2650.0
    for i in range(180):
        o = price
        c = round(o + (0.4 if i % 2 == 0 else -0.2), 2)
        rows.append(
            {
                "time": start + timedelta(minutes=5 * i),
                "open": o,
                "high": max(o, c) + 0.5,
                "low": min(o, c) - 0.5,
                "close": c,
                "tick_volume": 100,
            }
        )
        price = c
    m5_df = pd.DataFrame(rows)
    m15_df = resample_ohlc(m5_df, "15min")
    h1_df = resample_ohlc(m5_df, "1h")

    events = parse_calendar_json(
        '[{"title":"FOMC Rate Decision","country":"USD","date":"2026-11-10T14:55:00Z","impact":"High"}]'
    )
    news_ctx = evaluate_news_context(datetime(2026, 11, 10, 14, 50), events, [], cfg.news)
    snap = strategy.evaluate(
        h1_df=h1_df,
        m15_df=m15_df,
        m5_df=m5_df,
        current_spread_points=0.25,
        news_context=news_ctx,
    )
    assert snap.signal is None
    assert "FOMC Rate Decision" in snap.decision_reason


def test_forexfactory_fed_speech_and_advance_telegram_alert() -> None:
    events = parse_calendar_json(
        """
        [
          {
            "title": "Fed Chair Powell Speaks",
            "country": "USD",
            "date": "2026-11-10T10:00:00-05:00",
            "impact": "Medium"
          },
          {
            "title": "Core CPI m/m",
            "country": "USD",
            "date": "2026-11-10T10:30:00-05:00",
            "impact": "High",
            "forecast": "0.3%",
            "previous": "0.2%"
          }
        ]
        """
    )
    cfg = NewsConfig(
        currencies=["USD", "XAU"],
        include_fed_speeches=True,
        alert_before_minutes=120,
        blackout_before_minutes=30,
        blackout_after_minutes=20,
    )
    # 13:30 UTC (08:30 EST) -> 90m before Fed Chair Powell Speaks (15:00 UTC) and 120m before Core CPI (15:30 UTC)
    ctx = evaluate_news_context(datetime(2026, 11, 10, 13, 30), events, [], cfg)
    assert not ctx.in_blackout
    assert len(ctx.upcoming_alerts) == 2

    sent_msgs: list[str] = []

    class _RecNotifier(TelegramNotifier):
        def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
            sent_msgs.append(text)
            return True

    notifier = _RecNotifier(TelegramConfig(enabled=True, bot_token="tok", chat_id="123"))
    count = notifier.notify_news_context(ctx)
    assert count == 2
    assert any("Fed Chair Powell Speaks" in m and "Impacts XAUUSD" in m for m in sent_msgs)
    assert any("Core CPI m/m" in m and "RED-FOLDER (HIGH)" in m for m in sent_msgs)
    # Second call with same context must not duplicate alerts
    assert notifier.notify_news_context(ctx) == 0
