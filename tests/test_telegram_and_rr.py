"""Tests for Telegram notification triggers (news, trade open, SL/TP hit) and fixed/liquidity R:R modes."""

from __future__ import annotations

from datetime import datetime, timedelta
import pandas as pd

from smc_bot.backtester import resample_ohlc
from smc_bot.bot import TradingBot
from smc_bot.config import BotConfig, TelegramConfig
from smc_bot.models import Bias, OrderSide, Position, TradeSignal
from smc_bot.mt5_client import PaperBrokerClient
from smc_bot.news_feed import EconomicEvent, NewsArticle, NewsContext, OpenSourceNewsProvider
from smc_bot.notifier import TelegramNotifier
from smc_bot.strategy import SMCLiquidityStrategy


class RecordingTelegramNotifier(TelegramNotifier):
    """Captures sent Telegram messages & photos offline without hitting api.telegram.org."""

    def __init__(self, cfg: TelegramConfig) -> None:
        super().__init__(cfg)
        self.messages: list[str] = []
        self.photos: list[tuple[str, str]] = []

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        self.messages.append(text)
        return True

    def send_photo(self, image_path, caption: str = "") -> bool:
        self.photos.append((str(image_path), caption))
        return True


class StubNewsProvider(OpenSourceNewsProvider):
    def __init__(self, cfg, ctx: NewsContext) -> None:
        super().__init__(cfg)
        self.ctx = ctx

    def get_context(self, now_utc=None, force_refresh: bool = False) -> NewsContext:
        return self.ctx


def test_fixed_rr_target_1_to_3() -> None:
    cfg = BotConfig()
    cfg.risk.tp_mode = "fixed_rr"
    cfg.risk.default_tp_rr = 3.0
    strategy = SMCLiquidityStrategy(cfg)

    tp_buy = strategy._select_target(OrderSide.BUY, entry=2650.0, sl_distance=4.0, pools=[], htf_swings=[])
    tp_sell = strategy._select_target(OrderSide.SELL, entry=2650.0, sl_distance=5.0, pools=[], htf_swings=[])
    assert tp_buy == 2662.0  # 1:3 exact
    assert tp_sell == 2635.0  # 1:3 exact


def test_telegram_alerts_for_news_trade_open_and_tp_hit(tmp_path) -> None:
    cfg = BotConfig()
    cfg.reporting.history_path = str(tmp_path / "trade_history.jsonl")
    cfg.reporting.state_path = str(tmp_path / "report_state.json")
    cfg.telegram = TelegramConfig(
        enabled=True,
        bot_token="dummy-token",
        chat_id="123456",
        min_news_alert_score=0.25,
    )
    notifier = RecordingTelegramNotifier(cfg.telegram)
    broker = PaperBrokerClient(symbol="XAUUSD", initial_balance=10000.0, spread_points=0.25, slippage_points=0.0)

    # Provide dummy rates so step_once runs cleanly
    start = datetime(2026, 11, 10, 10, 0)
    rows = []
    for i in range(60):
        p = 2650.0 + i * 0.05
        rows.append({"time": start + timedelta(minutes=5 * i), "open": p, "high": p + 0.5, "low": p - 0.5, "close": p, "tick_volume": 100})
    m5_df = pd.DataFrame(rows)
    m15_df = resample_ohlc(m5_df, "15min")
    h1_df = resample_ohlc(m5_df, "1h")
    broker.set_market_state(
        bid=2653.0,
        now=datetime(2026, 11, 10, 14, 55),
        rates_by_tf={"H1": h1_df, "M15": m15_df, "M5": m5_df, "M1": m5_df},
    )

    news_ctx = NewsContext(
        as_of_utc=datetime(2026, 11, 10, 14, 55),
        in_blackout=False,
        active_or_upcoming_events=[EconomicEvent("CPI m/m", "USD", datetime(2026, 11, 10, 18, 0), "High")],
        recent_articles=[
            NewsArticle(
                title="Gold surges on Fed rate cut expectations",
                source="FXStreet",
                published_utc=datetime(2026, 11, 10, 14, 30),
                sentiment_score=0.85,
            )
        ],
        sentiment_score=0.85,
        sentiment_bias=Bias.BULLISH,
    )
    bot = TradingBot(cfg, broker=broker, news_provider=StubNewsProvider(cfg.news, news_ctx), notifier=notifier)

    # 1. Cycle 1 triggers deduplicated News Alert
    bot.step_once()
    assert any("NEWS ALERT [BULLISH GOLD]" in m for m in notifier.messages)

    # 2. Simulate trade execution notification
    pos = broker.open_order("XAUUSD", OrderSide.BUY, volume=0.20, sl=2648.0, tp=2668.0, magic=cfg.magic_number, comment="SMC_XAU_OB")
    bot._tracked_positions[pos.ticket] = pos
    sig = TradeSignal(
        symbol="XAUUSD",
        side=OrderSide.BUY,
        time=datetime(2026, 11, 10, 14, 55),
        entry_price=2653.25,
        stop_loss=2648.0,
        take_profit=2668.0,
        rr_ratio=2.81,
        killzone="ny_am",
        htf_bias=Bias.BULLISH,
        sweep=None,
        ltf_structure=None,
        entry_zone_type="OB",
        reason="KZ=ny_am | Swept=ASIAN_LOW | LTF=CHOCH | Zone=OB",
    )
    notifier.notify_trade_opened(pos, sig, risk_usd=100.0, reward_usd=281.0, risk_pct=1.0)
    assert any("TRADE EXECUTED: BUY XAUUSD" in m and "1:2.81" in m for m in notifier.messages)

    # 3. Simulate TP hit on broker, then step_once detects disappearance & notifies Telegram!
    broker.process_bar(bar_high=2669.0, bar_low=2652.0, bar_time=datetime(2026, 11, 10, 15, 20), killzone="ny_am")
    bot.step_once()
    assert any("TARGET HIT (TP): XAUUSD" in m and "PnL:" in m for m in notifier.messages)
