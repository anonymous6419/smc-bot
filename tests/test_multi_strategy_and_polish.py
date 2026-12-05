"""Tests for Breakout, Trend Pullback, StrategyRouter, reporting breakdown, and SMC polish fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import pandas as pd

from smc_bot.backtester import (
    compare_strategies,
    generate_synthetic_xauusd_m5,
    resample_ohlc,
    run_backtest,
)
from smc_bot.chart_analyzer import compute_dealing_range
from smc_bot.config import BotConfig, load_config
from smc_bot.models import Bias, ClosedTrade, LiquidityPool, OrderSide, PoolType, SwingPoint
from smc_bot.reporting import TradePerformanceTracker, build_period_report, format_report_text
from smc_bot.strategy import StrategyRouter
from smc_bot.timezone_liquidity import detect_liquidity_sweeps


def test_session_breakout_strategy_triggers_on_asian_high_break() -> None:
    cfg = BotConfig()
    cfg.strategy.mode = "breakout"
    cfg.strategy.breakout.min_adx = 12.0
    router = StrategyRouter(cfg, strategy_mode="breakout")

    # H1 bullish trend
    h1_rows = []
    t_h1 = datetime(2026, 11, 9, 0, 0)
    p = 2620.0
    for i in range(60):
        c = round(p + 0.7, 2)
        h1_rows.append(
            {"time": t_h1 + timedelta(hours=i), "open": p, "high": c + 0.5, "low": p - 0.3, "close": c, "tick_volume": 400}
        )
        p = c
    h1_df = pd.DataFrame(h1_rows)

    # M5 spanning Asian range (01:00-05:00 UTC = 20:00-00:00 NY) -> London KZ (07:30 UTC = 02:30 NY)
    m5_rows = []
    start = datetime(2026, 11, 10, 1, 0)
    # 48 Asian bars ranging [2650, 2655]
    for i in range(48):
        o = 2652.0 if i % 2 == 0 else 2653.0
        c = 2653.2 if i % 2 == 0 else 2651.8
        m5_rows.append(
            {"time": start + timedelta(minutes=5 * i), "open": o, "high": 2655.0, "low": 2650.0, "close": c, "tick_volume": 120}
        )
    # Drift gently upward inside range until 07:25 UTC (30 more bars)
    for i in range(48, 78):
        prog = (i - 48) / 30.0
        base = 2651.5 + prog * 3.0
        m5_rows.append(
            {"time": start + timedelta(minutes=5 * i), "open": base - 0.2, "high": min(2654.9, base + 0.4), "low": base - 0.5, "close": min(2654.8, base + 0.1), "tick_volume": 150}
        )
    # 07:30 UTC (02:30 NY, London Killzone): decisive bullish breakout close above Asian High 2655.0
    m5_rows.append(
        {
            "time": start + timedelta(minutes=5 * 78),
            "open": 2654.4,
            "high": 2657.8,
            "low": 2654.2,
            "close": 2657.4,
            "tick_volume": 500,
        }
    )
    m5_df = pd.DataFrame(m5_rows)
    m15_df = resample_ohlc(m5_df, "15min")

    snap = router.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_df, current_spread_points=0.25)
    assert snap.signal is not None, f"Expected BREAKOUT signal, got: {snap.decision_reason}"
    assert snap.signal.strategy_name == "BREAKOUT"
    assert snap.signal.entry_zone_type == "ASIAN_BREAKOUT"
    assert snap.signal.side == OrderSide.BUY
    assert snap.signal.stop_loss < snap.signal.entry_price < snap.signal.take_profit
    assert snap.signal.rr_ratio >= cfg.risk.min_rr


def test_trend_pullback_strategy_triggers_on_ema_value_zone_rejection() -> None:
    cfg = BotConfig()
    cfg.strategy.mode = "trend_pullback"
    cfg.strategy.trend_pullback.min_adx = 15.0
    router = StrategyRouter(cfg, strategy_mode="trend_pullback")

    # Strong H1 uptrend
    h1_rows = []
    t_h1 = datetime(2026, 11, 8, 0, 0)
    p = 2600.0
    for i in range(70):
        c = round(p + 0.8, 2)
        h1_rows.append(
            {"time": t_h1 + timedelta(hours=i), "open": p, "high": c + 0.6, "low": p - 0.4, "close": c, "tick_volume": 350}
        )
        p = c
    h1_df = pd.DataFrame(h1_rows)

    # M5 realistic sawtooth uptrend into NY AM Killzone (13:30 UTC = 08:30 NY), pullback to EMA20/50, then bullish rejection
    m5_rows = []
    start = datetime(2026, 11, 10, 6, 0)  # 90 bars ends at 13:25 UTC
    px = 2640.0
    for i in range(86):
        step = 0.55 if (i % 4) != 3 else -0.45
        o = px
        c = round(o + step, 2)
        m5_rows.append(
            {
                "time": start + timedelta(minutes=5 * i),
                "open": o,
                "high": round(max(o, c) + 0.35, 2),
                "low": round(min(o, c) - 0.35, 2),
                "close": c,
                "tick_volume": 180,
            }
        )
        px = c
    # 3-bar pullback into EMA20/50 value zone
    for offset, drop in enumerate([-0.9, -1.1, -0.7]):
        o = px
        c = round(o + drop, 2)
        m5_rows.append(
            {
                "time": start + timedelta(minutes=5 * (86 + offset)),
                "open": o,
                "high": round(o + 0.15, 2),
                "low": round(c - 0.5, 2),
                "close": c,
                "tick_volume": 200,
            }
        )
        px = c
    # Bar 89: rejection candle touching EMA20/50 zone and closing strongly near high
    m5_rows.append(
        {
            "time": start + timedelta(minutes=5 * 89),
            "open": px,
            "high": round(px + 2.1, 2),
            "low": round(px - 1.1, 2),
            "close": round(px + 1.9, 2),
            "tick_volume": 420,
        }
    )
    m5_df = pd.DataFrame(m5_rows)
    m15_df = resample_ohlc(m5_df, "15min")
    # Prepend H1 bars so M15 has enough bars & aligned structure
    m15_combined = pd.concat([h1_df.iloc[:30], m15_df], ignore_index=True)

    snap = router.evaluate(h1_df=h1_df, m15_df=m15_combined, m5_df=m5_df, current_spread_points=0.25)
    assert snap.signal is not None, f"Expected TREND_PULLBACK signal, got: {snap.decision_reason}"
    assert snap.signal.strategy_name == "TREND_PULLBACK"
    assert snap.signal.entry_zone_type == "EMA_PULLBACK"
    assert snap.signal.side == OrderSide.BUY
    assert snap.signal.stop_loss < snap.signal.entry_price < snap.signal.take_profit
    assert snap.signal.rr_ratio >= cfg.risk.min_rr


def test_dealing_range_fallback_and_timezone_aware_sweeps() -> None:
    # Latest swing high (2648) <= latest swing low (2652) -> should fall back to earlier valid pair (2660, 2652)
    t0 = datetime(2026, 11, 10, 12, 0)
    swings = [
        SwingPoint(index=2, time=t0, price=2660.0, kind="HIGH"),
        SwingPoint(index=5, time=t0 + timedelta(minutes=15), price=2652.0, kind="LOW"),
        SwingPoint(index=8, time=t0 + timedelta(minutes=30), price=2648.0, kind="HIGH"),
    ]
    dr = compute_dealing_range(swings, Bias.BEARISH)
    assert dr is not None
    assert dr.high == 2660.0 and dr.low == 2652.0

    # Timezone-aware pool timestamp vs naive UTC bar timestamps
    pool = LiquidityPool(
        id="ASIAN_LOW_TEST",
        pool_type=PoolType.ASIAN_LOW,
        side="SSL",
        price=2650.0,
        created_time=datetime(2026, 11, 10, 0, 0, tzinfo=timezone(timedelta(hours=-5))),  # 05:00 UTC
    )
    df = pd.DataFrame(
        [
            {"time": datetime(2026, 11, 10, 6, 0), "open": 2651.0, "high": 2652.0, "low": 2648.5, "close": 2650.5, "tick_volume": 100},
        ]
    )
    sweeps = detect_liquidity_sweeps(df, [pool], lookback_bars=5)
    assert len(sweeps) == 1
    assert sweeps[0].direction_hint == Bias.BULLISH


def test_backtester_compare_strategies_and_reporting_breakdown(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    m5_df = generate_synthetic_xauusd_m5(days=2, seed=11)
    reports = compare_strategies(cfg, m5_df=m5_df)
    assert set(reports.keys()) == {"smc", "breakout", "trend_pullback", "all"}

    all_rep = reports["all"]
    assert all_rep.strategy_mode == "all"
    assert sum(v["trades"] for v in all_rep.strategy_breakdown.values()) == all_rep.total_trades

    # Reporting: persists strategy & reads legacy lines missing 'strategy' safely
    hist = tmp_path / "hist.jsonl"
    state = tmp_path / "state.json"
    tracker = TradePerformanceTracker(history_path=hist, state_path=state)
    t_now = datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc)
    tracker.record_closed_trade(
        ClosedTrade(
            ticket=10,
            symbol="XAUUSD",
            side=OrderSide.BUY,
            volume=0.01,
            open_price=2650.0,
            close_price=2656.0,
            stop_loss=2647.0,
            take_profit=2656.0,
            open_time=t_now - timedelta(hours=1),
            close_time=t_now,
            pnl=6.0,
            rr_realized=2.0,
            exit_reason="TP",
            strategy="BREAKOUT",
        )
    )
    # Append legacy record without 'strategy'
    legacy = {
        "ticket": 11,
        "symbol": "XAUUSD",
        "side": "SELL",
        "volume": 0.01,
        "open_price": 2660.0,
        "close_price": 2654.0,
        "stop_loss": 2663.0,
        "take_profit": 2654.0,
        "open_time": (t_now - timedelta(hours=2)).isoformat(),
        "close_time": t_now.isoformat(),
        "pnl": 6.0,
        "rr_realized": 2.0,
        "exit_reason": "TP",
    }
    with hist.open("a", encoding="utf-8") as f:
        f.write(json.dumps(legacy) + "\n")

    loaded = tracker.load_closed_trades()
    assert [t.strategy for t in loaded] == ["BREAKOUT", "SMC"]

    rep = build_period_report(loaded, "WEEKLY", reference_utc=t_now)
    assert "BREAKOUT" in rep.by_strategy and "SMC" in rep.by_strategy
    txt = format_report_text(rep)
    assert "By Strategy:" in txt and "BREAKOUT" in txt

    # Smoke check small-account backtest run
    cfg_small = BotConfig()
    cfg_small.execution.paper_initial_balance = 100.0
    small_rep = run_backtest(cfg_small, m5_df=m5_df, strategy_mode="all")
    assert small_rep.initial_balance == 100.0


def test_strategy_router_best_score_and_priority_selection(monkeypatch) -> None:
    from smc_bot.models import TradeSignal

    cfg = BotConfig()
    m5_df = generate_synthetic_xauusd_m5(days=2, seed=3)
    m15_df = resample_ohlc(m5_df, "15min")
    h1_df = resample_ohlc(m5_df, "1h")

    sig_smc = TradeSignal(
        symbol="XAUUSD",
        side=OrderSide.BUY,
        time=datetime(2026, 11, 3, 13, 0),
        entry_price=2650.0,
        stop_loss=2645.0,
        take_profit=2665.0,
        rr_ratio=3.0,
        killzone="ny_am",
        htf_bias=Bias.BULLISH,
        sweep=None,
        ltf_structure=None,
        entry_zone_type="OB",
        reason="[SMC] test",
        win_probability=0.72,
        strategy_name="SMC",
    )
    sig_brk = TradeSignal(
        symbol="XAUUSD",
        side=OrderSide.BUY,
        time=datetime(2026, 11, 3, 13, 0),
        entry_price=2650.0,
        stop_loss=2646.0,
        take_profit=2662.0,
        rr_ratio=3.0,
        killzone="ny_am",
        htf_bias=Bias.BULLISH,
        sweep=None,
        ltf_structure=None,
        entry_zone_type="ASIAN_BREAKOUT",
        reason="[BREAKOUT] test",
        win_probability=0.84,
        strategy_name="BREAKOUT",
    )

    cfg.strategy.mode = "all"
    cfg.strategy.selection_mode = "best_score"
    cfg.strategy.priority = ["smc", "breakout", "trend_pullback"]
    router = StrategyRouter(cfg)
    monkeypatch.setattr(router._strategies["smc"], "_evaluate_context", lambda ctx: (sig_smc, sig_smc.reason))
    monkeypatch.setattr(router._strategies["breakout"], "_evaluate_context", lambda ctx: (sig_brk, sig_brk.reason))
    monkeypatch.setattr(router._strategies["trend_pullback"], "_evaluate_context", lambda ctx: (None, "no setup"))

    snap_best = router.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_df, current_spread_points=0.20)
    assert snap_best.signal is not None
    assert snap_best.signal.strategy_name == "BREAKOUT"
    assert len(snap_best.candidate_signals) == 2

    cfg.strategy.selection_mode = "priority"
    router_prio = StrategyRouter(cfg)
    monkeypatch.setattr(router_prio._strategies["smc"], "_evaluate_context", lambda ctx: (sig_smc, sig_smc.reason))
    monkeypatch.setattr(router_prio._strategies["breakout"], "_evaluate_context", lambda ctx: (sig_brk, sig_brk.reason))
    monkeypatch.setattr(router_prio._strategies["trend_pullback"], "_evaluate_context", lambda ctx: (None, "no setup"))

    snap_prio = router_prio.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_df, current_spread_points=0.20)
    assert snap_prio.signal is not None
    assert snap_prio.signal.strategy_name == "SMC"


def test_equity_aware_strategy_switching_and_ny_only_trend_pullback(monkeypatch) -> None:
    from smc_bot.models import TradeSignal

    cfg = load_config("config.yaml")
    assert cfg.strategy.mode == "smc"
    assert cfg.execution.paper_initial_balance == 200.0
    assert cfg.strategy.small_account_mode == "smc"
    assert cfg.strategy.selection_mode == "priority"
    assert cfg.strategy.breakout.enabled is False
    assert cfg.strategy.trend_pullback.enabled is False
    assert cfg.strategy.trend_pullback.allowed_killzones == ["ny_am", "ny_pm"]

    cfg.strategy.mode = "all"
    cfg.strategy.trend_pullback.enabled = True

    m5_df = generate_synthetic_xauusd_m5(days=2, seed=5)
    m15_df = resample_ohlc(m5_df, "15min")
    h1_df = resample_ohlc(m5_df, "1h")

    sig_tp = TradeSignal(
        symbol="XAUUSD",
        side=OrderSide.BUY,
        time=datetime(2026, 11, 3, 13, 0),
        entry_price=2650.0,
        stop_loss=2646.0,
        take_profit=2662.0,
        rr_ratio=3.0,
        killzone="ny_am",
        htf_bias=Bias.BULLISH,
        sweep=None,
        ltf_structure=None,
        entry_zone_type="EMA_PULLBACK",
        reason="[TREND_PULLBACK] test",
        win_probability=0.80,
        strategy_name="TREND_PULLBACK",
    )

    router = StrategyRouter(cfg)
    monkeypatch.setattr(router._strategies["smc"], "_evaluate_context", lambda ctx: (None, "no smc setup"))
    monkeypatch.setattr(router._strategies["trend_pullback"], "_evaluate_context", lambda ctx: (sig_tp, sig_tp.reason))

    # Below $500: only SMC is evaluated -> no TREND_PULLBACK trade taken
    snap_small = router.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_df, current_spread_points=0.20, account_equity=200.0)
    assert snap_small.active_strategy_mode == "smc"
    assert snap_small.signal is None

    # At or above $500: SMC + NY-only TrendPullback are active
    snap_500 = router.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_df, current_spread_points=0.20, account_equity=500.0)
    assert snap_500.active_strategy_mode == "all"
    assert snap_500.signal is not None
    assert snap_500.signal.strategy_name == "TREND_PULLBACK"

    # London bar is blocked for TrendPullback when allowed_killzones=['ny_am', 'ny_pm']
    m5_london = m5_df.copy()
    m5_london["time"] = pd.date_range("2026-11-10 00:00", periods=len(m5_london), freq="5min")
    # Set final bar to 08:00 UTC = 03:00 NY (London Killzone)
    m5_london.iloc[-1, m5_london.columns.get_loc("time")] = pd.Timestamp("2026-11-10 08:00:00")
    tp_only = StrategyRouter(cfg, strategy_mode="trend_pullback")
    snap_london = tp_only.evaluate(h1_df=h1_df, m15_df=m15_df, m5_df=m5_london.tail(180), current_spread_points=0.20)
    assert snap_london.signal is None
    assert "killzone" in snap_london.decision_reason.lower()
