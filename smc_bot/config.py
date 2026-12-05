"""Typed configuration loader combining config.yaml and .env secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv


@dataclass
class TimeframeConfig:
    htf_bias: str = "H1"
    htf_structure: str = "M15"
    ltf_entry: str = "M5"
    ltf_micro: str = "M1"


@dataclass
class SMCConfig:
    swing_lookback_htf: int = 3
    swing_lookback_ltf: int = 2
    fvg_min_gap_points: float = 0.30
    ob_displacement_atr_mult: float = 1.2
    require_discount_premium: bool = True
    max_ob_age_bars: int = 80
    max_fvg_age_bars: int = 60
    eq_level_tolerance_points: float = 0.80


@dataclass
class KillzoneWindow:
    enabled: bool = True
    start: str = "07:00"
    end: str = "10:00"


def _default_killzones() -> dict[str, KillzoneWindow]:
    return {
        "london": KillzoneWindow(True, "02:00", "05:00"),
        "ny_am": KillzoneWindow(True, "07:00", "10:00"),
        "ny_pm": KillzoneWindow(True, "13:30", "16:00"),
    }


@dataclass
class TimezoneLiquidityConfig:
    market_timezone: str = "America/New_York"
    broker_utc_offset_hours: int = 0
    asian_start: str = "20:00"
    asian_end: str = "00:00"
    killzones: dict[str, KillzoneWindow] = field(default_factory=_default_killzones)
    sweep_lookback_bars: int = 24
    require_killzone_for_entry: bool = True


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 1.0
    tp_mode: str = "liquidity"  # "liquidity" or "fixed_rr"
    min_rr: float = 2.0
    default_tp_rr: float = 3.0
    max_tp_rr: float = 4.0
    sl_atr_buffer_mult: float = 0.35
    min_sl_points: float = 1.50
    max_sl_points: float = 15.00
    max_spread_points: float = 0.60
    max_open_trades: int = 1
    max_daily_loss_pct: float = 3.0
    breakeven_trigger_rr: float = 1.2
    breakeven_offset_points: float = 0.15
    trailing_start_rr: float = 2.0
    min_account_equity: float = 0.0
    small_account_threshold_usd: float = 500.0
    small_account_fixed_lot: float = 0.01
    small_account_max_risk_pct: float = 0.0
    small_account_max_trades_per_day: int = 3
    small_account_bonus_max_trades: int = 4
    small_account_high_prob_threshold: float = 0.75
    protect_daily_profit: bool = True


@dataclass
class ReportingConfig:
    enabled: bool = True
    history_path: str = "output/trade_history.jsonl"
    state_path: str = "output/report_state.json"
    weekly_report_enabled: bool = True
    monthly_report_enabled: bool = True


@dataclass
class IndicatorsConfig:
    enabled: bool = True
    use_ema: bool = False
    use_rsi: bool = False
    use_volume: bool = True
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    avoid_rsi_extremes: bool = False
    volume_ma_period: int = 20
    volume_spike_mult: float = 1.4
    require_ema_alignment: bool = False
    require_volume_confirmation: bool = False


@dataclass
class ExecutionConfig:
    mode: str = "paper"  # "paper" or "live"
    paper_initial_balance: float = 10000.0
    paper_slippage_points: float = 0.10
    deviation_points: int = 30
    comment_prefix: str = "SMC_XAU"


@dataclass
class RSSFeedSource:
    name: str
    url: str


def _default_rss_feeds() -> list[RSSFeedSource]:
    return [
        RSSFeedSource("FXStreet", "https://www.fxstreet.com/rss/news"),
        RSSFeedSource("InvestingGold", "https://www.investing.com/rss/news_14.rss"),
        RSSFeedSource("FedPress", "https://www.federalreserve.gov/feeds/press_all.xml"),
        RSSFeedSource("YahooGold", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US"),
    ]


@dataclass
class NewsConfig:
    enabled: bool = True
    block_high_impact_news: bool = True
    include_fed_speeches: bool = True
    require_news_alignment: bool = False
    currencies: list[str] = field(default_factory=lambda: ["USD", "XAU"])
    alert_before_minutes: int = 120
    blackout_before_minutes: int = 30
    blackout_after_minutes: int = 20
    sentiment_threshold: float = 0.20
    cache_ttl_seconds: int = 900
    cache_dir: str = "output/cache"
    calendar_json_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    rss_feeds: list[RSSFeedSource] = field(default_factory=_default_rss_feeds)


@dataclass
class TelegramConfig:
    enabled: bool = True
    bot_token: str = ""
    chat_id: str = ""
    notify_on_news: bool = True
    notify_on_trade_open: bool = True
    notify_on_trade_close: bool = True
    notify_on_sl_modify: bool = True
    send_chart_on_trade: bool = True
    min_news_alert_score: float = 0.25


@dataclass
class RemoteBridgeConfig:
    url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    timeout_seconds: int = 10


@dataclass
class MT5LinuxConfig:
    host: str = "127.0.0.1"
    port: int = 8001


@dataclass
class MT5Credentials:
    login: Optional[int] = None
    password: str = ""
    server: str = ""
    terminal_path: str = ""


@dataclass
class BreakoutStrategyConfig:
    enabled: bool = True
    min_asian_range_atr_mult: float = 0.6
    max_asian_range_points: float = 35.0
    min_body_atr_mult: float = 0.45
    max_extension_atr_mult: float = 2.0
    min_adx: float = 16.0
    require_volume_spike: bool = False
    require_htf_alignment: bool = True
    allowed_killzones: list[str] = field(default_factory=lambda: ["london", "ny_am"])


@dataclass
class TrendPullbackStrategyConfig:
    enabled: bool = True
    min_adx: float = 20.0
    pullback_atr_tolerance: float = 0.45
    rsi_buy_min: float = 40.0
    rsi_buy_max: float = 68.0
    rsi_sell_min: float = 32.0
    rsi_sell_max: float = 60.0
    min_close_strength: float = 0.55
    require_htf_alignment: bool = True
    require_killzone: bool = True
    allowed_killzones: list[str] = field(default_factory=lambda: ["ny_am", "ny_pm"])


@dataclass
class StrategyRouterConfig:
    mode: str = "all"  # "smc", "breakout", "trend_pullback", or "all"
    small_account_mode: str = "smc"  # Auto-switch below small_account_threshold_usd ("" to disable)
    selection_mode: str = "priority"  # "best_score" or "priority"
    priority: list[str] = field(default_factory=lambda: ["smc", "trend_pullback", "breakout"])
    breakout: BreakoutStrategyConfig = field(default_factory=BreakoutStrategyConfig)
    trend_pullback: TrendPullbackStrategyConfig = field(default_factory=TrendPullbackStrategyConfig)


@dataclass
class BotConfig:
    symbol: str = "XAUUSD"
    magic_number: int = 20261126
    poll_interval_seconds: int = 15
    timeframes: TimeframeConfig = field(default_factory=TimeframeConfig)
    smc: SMCConfig = field(default_factory=SMCConfig)
    timezone_liquidity: TimezoneLiquidityConfig = field(default_factory=TimezoneLiquidityConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    news: NewsConfig = field(default_factory=NewsConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    remote_bridge: RemoteBridgeConfig = field(default_factory=RemoteBridgeConfig)
    mt5_linux: MT5LinuxConfig = field(default_factory=MT5LinuxConfig)
    mt5: MT5Credentials = field(default_factory=MT5Credentials)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    indicators: IndicatorsConfig = field(default_factory=IndicatorsConfig)
    strategy: StrategyRouterConfig = field(default_factory=StrategyRouterConfig)


def load_config(config_path: str | Path = "config.yaml", env_path: str | Path = ".env") -> BotConfig:
    """Load YAML bot configuration and optional .env credentials."""
    if Path(env_path).exists():
        load_dotenv(env_path)

    raw: dict = {}
    cfg_file = Path(config_path)
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    tf_raw = raw.get("timeframes", {})
    smc_raw = raw.get("smc", {})
    tz_raw = raw.get("timezone_liquidity", {})
    risk_raw = raw.get("risk", {})
    exec_raw = raw.get("execution", {})
    news_raw = raw.get("news", {})

    rss_feeds = [
        RSSFeedSource(name=str(item["name"]), url=str(item["url"]))
        for item in (news_raw.get("rss_feeds") or [])
        if item.get("name") and item.get("url")
    ] or _default_rss_feeds()

    news_cfg = NewsConfig(
        enabled=bool(news_raw.get("enabled", True)),
        block_high_impact_news=bool(news_raw.get("block_high_impact_news", True)),
        include_fed_speeches=bool(news_raw.get("include_fed_speeches", True)),
        require_news_alignment=bool(news_raw.get("require_news_alignment", False)),
        currencies=[str(c).upper() for c in (news_raw.get("currencies") or ["USD", "XAU"])],
        alert_before_minutes=int(news_raw.get("alert_before_minutes", 120)),
        blackout_before_minutes=int(news_raw.get("blackout_before_minutes", 30)),
        blackout_after_minutes=int(news_raw.get("blackout_after_minutes", 20)),
        sentiment_threshold=float(news_raw.get("sentiment_threshold", 0.20)),
        cache_ttl_seconds=int(news_raw.get("cache_ttl_seconds", 900)),
        cache_dir=str(news_raw.get("cache_dir", "output/cache")),
        calendar_json_url=str(
            news_raw.get("calendar_json_url", "https://nfs.faireconomy.media/ff_calendar_thisweek.json")
        ),
        rss_feeds=rss_feeds,
    )

    killzones: dict[str, KillzoneWindow] = {}
    for name, kz in (tz_raw.get("killzones") or {}).items():
        killzones[name] = KillzoneWindow(
            enabled=bool(kz.get("enabled", True)),
            start=str(kz.get("start", "07:00")),
            end=str(kz.get("end", "10:00")),
        )
    if not killzones:
        killzones = {
            "london": KillzoneWindow(True, "02:00", "05:00"),
            "ny_am": KillzoneWindow(True, "07:00", "10:00"),
            "ny_pm": KillzoneWindow(True, "13:30", "16:00"),
        }

    asian_raw = tz_raw.get("asian_range", {})
    broker_offset_env = os.getenv("BROKER_UTC_OFFSET_HOURS", "").strip()
    broker_offset = (
        int(broker_offset_env)
        if broker_offset_env
        else int(tz_raw.get("broker_utc_offset_hours", 0))
    )

    login_env = os.getenv("MT5_LOGIN", "").strip()
    mt5_creds = MT5Credentials(
        login=int(login_env) if login_env else None,
        password=os.getenv("MT5_PASSWORD", "").strip(),
        server=os.getenv("MT5_SERVER", "").strip(),
        terminal_path=os.getenv("MT5_TERMINAL_PATH", "").strip(),
    )

    tg_raw = raw.get("telegram", {})
    tg_cfg = TelegramConfig(
        enabled=bool(tg_raw.get("enabled", True)),
        bot_token=os.getenv("TELEGRAM_BOT_TOKEN", str(tg_raw.get("bot_token", ""))).strip(),
        chat_id=os.getenv("TELEGRAM_CHAT_ID", str(tg_raw.get("chat_id", ""))).strip(),
        notify_on_news=bool(tg_raw.get("notify_on_news", True)),
        notify_on_trade_open=bool(tg_raw.get("notify_on_trade_open", True)),
        notify_on_trade_close=bool(tg_raw.get("notify_on_trade_close", True)),
        notify_on_sl_modify=bool(tg_raw.get("notify_on_sl_modify", True)),
        send_chart_on_trade=bool(tg_raw.get("send_chart_on_trade", True)),
        min_news_alert_score=float(tg_raw.get("min_news_alert_score", 0.25)),
    )

    rb_raw = raw.get("remote_bridge", {})
    rb_cfg = RemoteBridgeConfig(
        url=os.getenv("REMOTE_BRIDGE_URL", str(rb_raw.get("url", "http://127.0.0.1:8000"))).strip().rstrip("/"),
        api_key=os.getenv("REMOTE_BRIDGE_API_KEY", str(rb_raw.get("api_key", ""))).strip(),
        timeout_seconds=int(rb_raw.get("timeout_seconds", 10)),
    )

    ml_raw = raw.get("mt5_linux", {})
    ml_port_env = os.getenv("MT5_LINUX_PORT", "").strip()
    ml_cfg = MT5LinuxConfig(
        host=os.getenv("MT5_LINUX_HOST", str(ml_raw.get("host", "127.0.0.1"))).strip(),
        port=int(ml_port_env) if ml_port_env else int(ml_raw.get("port", 8001)),
    )

    rep_raw = raw.get("reporting", {})
    rep_cfg = ReportingConfig(
        enabled=bool(rep_raw.get("enabled", True)),
        history_path=str(rep_raw.get("history_path", "output/trade_history.jsonl")),
        state_path=str(rep_raw.get("state_path", "output/report_state.json")),
        weekly_report_enabled=bool(rep_raw.get("weekly_report_enabled", True)),
        monthly_report_enabled=bool(rep_raw.get("monthly_report_enabled", True)),
    )

    ind_raw = raw.get("indicators", {})
    ind_cfg = IndicatorsConfig(
        enabled=bool(ind_raw.get("enabled", True)),
        use_ema=bool(ind_raw.get("use_ema", False)),
        use_rsi=bool(ind_raw.get("use_rsi", False)),
        use_volume=bool(ind_raw.get("use_volume", True)),
        ema_fast=int(ind_raw.get("ema_fast", 20)),
        ema_mid=int(ind_raw.get("ema_mid", 50)),
        ema_slow=int(ind_raw.get("ema_slow", 200)),
        rsi_period=int(ind_raw.get("rsi_period", 14)),
        rsi_overbought=float(ind_raw.get("rsi_overbought", 75.0)),
        rsi_oversold=float(ind_raw.get("rsi_oversold", 25.0)),
        avoid_rsi_extremes=bool(ind_raw.get("avoid_rsi_extremes", False)),
        volume_ma_period=int(ind_raw.get("volume_ma_period", 20)),
        volume_spike_mult=float(ind_raw.get("volume_spike_mult", 1.4)),
        require_ema_alignment=bool(ind_raw.get("require_ema_alignment", False)),
        require_volume_confirmation=bool(ind_raw.get("require_volume_confirmation", False)),
    )

    strat_raw = raw.get("strategy", {})
    brk_raw = strat_raw.get("breakout", {})
    tp_raw = strat_raw.get("trend_pullback", {})
    strat_cfg = StrategyRouterConfig(
        mode=str(os.getenv("STRATEGY_MODE", strat_raw.get("mode", "all"))).strip().lower(),
        small_account_mode=str(strat_raw.get("small_account_mode", "smc")).strip().lower(),
        selection_mode=str(strat_raw.get("selection_mode", "priority")).strip().lower(),
        priority=[str(x).strip().lower() for x in (strat_raw.get("priority") or ["smc", "trend_pullback", "breakout"])],
        breakout=BreakoutStrategyConfig(
            enabled=bool(brk_raw.get("enabled", True)),
            min_asian_range_atr_mult=float(brk_raw.get("min_asian_range_atr_mult", 0.6)),
            max_asian_range_points=float(brk_raw.get("max_asian_range_points", 35.0)),
            min_body_atr_mult=float(brk_raw.get("min_body_atr_mult", 0.45)),
            max_extension_atr_mult=float(brk_raw.get("max_extension_atr_mult", 2.0)),
            min_adx=float(brk_raw.get("min_adx", 16.0)),
            require_volume_spike=bool(brk_raw.get("require_volume_spike", False)),
            require_htf_alignment=bool(brk_raw.get("require_htf_alignment", True)),
            allowed_killzones=[
                str(x).strip().lower()
                for x in (brk_raw.get("allowed_killzones") or ["london", "ny_am"])
            ],
        ),
        trend_pullback=TrendPullbackStrategyConfig(
            enabled=bool(tp_raw.get("enabled", True)),
            min_adx=float(tp_raw.get("min_adx", 20.0)),
            pullback_atr_tolerance=float(tp_raw.get("pullback_atr_tolerance", 0.45)),
            rsi_buy_min=float(tp_raw.get("rsi_buy_min", 40.0)),
            rsi_buy_max=float(tp_raw.get("rsi_buy_max", 68.0)),
            rsi_sell_min=float(tp_raw.get("rsi_sell_min", 32.0)),
            rsi_sell_max=float(tp_raw.get("rsi_sell_max", 60.0)),
            min_close_strength=float(tp_raw.get("min_close_strength", 0.55)),
            require_htf_alignment=bool(tp_raw.get("require_htf_alignment", True)),
            require_killzone=bool(tp_raw.get("require_killzone", True)),
            allowed_killzones=[
                str(x).strip().lower()
                for x in (tp_raw.get("allowed_killzones") or ["ny_am", "ny_pm"])
            ],
        ),
    )

    symbol_env = os.getenv("SYMBOL", "").strip()
    return BotConfig(
        symbol=symbol_env or str(raw.get("symbol", "XAUUSD")),
        magic_number=int(raw.get("magic_number", 20261126)),
        poll_interval_seconds=int(raw.get("poll_interval_seconds", 15)),
        timeframes=TimeframeConfig(**tf_raw),
        smc=SMCConfig(**smc_raw),
        timezone_liquidity=TimezoneLiquidityConfig(
            market_timezone=str(tz_raw.get("market_timezone", "America/New_York")),
            broker_utc_offset_hours=broker_offset,
            asian_start=str(asian_raw.get("start", "20:00")),
            asian_end=str(asian_raw.get("end", "00:00")),
            killzones=killzones,
            sweep_lookback_bars=int(tz_raw.get("sweep_lookback_bars", 24)),
            require_killzone_for_entry=bool(tz_raw.get("require_killzone_for_entry", True)),
        ),
        risk=RiskConfig(**risk_raw),
        execution=ExecutionConfig(**exec_raw),
        news=news_cfg,
        telegram=tg_cfg,
        remote_bridge=rb_cfg,
        mt5_linux=ml_cfg,
        mt5=mt5_creds,
        reporting=rep_cfg,
        indicators=ind_cfg,
        strategy=strat_cfg,
    )
