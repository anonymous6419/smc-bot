"""Integration tests for Strategy confluence, Risk Manager, Paper Broker, and Backtester."""

from __future__ import annotations

from datetime import datetime, timedelta
import pandas as pd

from smc_bot.backtester import generate_synthetic_xauusd_m5, resample_ohlc, run_backtest
from smc_bot.config import BotConfig
from smc_bot.models import OrderSide, Position, SymbolSpec
from smc_bot.mt5_client import PaperBrokerClient
from smc_bot.risk_manager import RiskManager
from smc_bot.strategy import SMCLiquidityStrategy
from smc_bot.visualizer import render_chart_understanding


def test_risk_manager_lot_sizing_and_breakeven() -> None:
    cfg = BotConfig()
    rm = RiskManager(cfg.risk)
    spec = SymbolSpec(
        name="XAUUSD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        contract_size=100.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        stops_level=20,
    )
    # Equity $10,000, risk 1% ($100), SL = $5.00 (500 ticks * $1 = $500/lot) -> 0.20 lots
    lots = rm.calculate_lot_size(equity=10000.0, sl_distance_price=5.0, spec=spec)
    assert lots == 0.20

    # Daily drawdown block
    ok, _ = rm.can_open_trade(equity=9600.0, day_start_equity=10000.0, open_positions=[], spread_points=0.25)
    assert not ok

    # Break-even update once price reaches >= 1.2R
    pos = Position(
        ticket=1,
        symbol="XAUUSD",
        side=OrderSide.BUY,
        volume=0.20,
        open_price=2650.0,
        open_time=datetime(2026, 11, 10, 13, 0),
        stop_loss=2645.0,
        take_profit=2665.0,
        initial_sl=2645.0,
    )
    upd = rm.compute_position_update(pos, bid=2656.5, ask=2656.75, m5_analysis=None, spec=spec)
    assert upd is not None
    new_sl, _, action = upd
    assert action == "BREAKEVEN"
    assert new_sl == 2650.15


def test_strategy_produces_valid_buy_signal_on_confluence() -> None:
    cfg = BotConfig()
    cfg.smc.swing_lookback_htf = 2
    cfg.smc.swing_lookback_ltf = 2
    cfg.smc.require_discount_premium = False
    strategy = SMCLiquidityStrategy(cfg)

    # Construct 30 H1 bars with clear bullish structure (higher highs & higher lows)
    h1_rows = []
    t_h1 = datetime(2026, 11, 9, 0, 0)
    price = 2620.0
    for i in range(40):
        step = 1.5 if (i % 6) < 4 else -1.2
        o = price
        c = round(o + step, 2)
        h = round(max(o, c) + 0.8, 2)
        l = round(min(o, c) - 0.8, 2)
        h1_rows.append({"time": t_h1 + timedelta(hours=i), "open": o, "high": h, "low": l, "close": c, "tick_volume": 500})
        price = c
    h1_df = pd.DataFrame(h1_rows)

    # Construct M5 bars spanning Asian range (01:00-05:00 UTC) into NY AM Killzone (13:00 UTC = 08:00 NY)
    m5_rows = []
    start_m5 = datetime(2026, 11, 10, 1, 0)  # 20:00 NY
    # 48 bars (4h Asian session) ranging 2650 - 2656
    for i in range(48):
        base = 2653.0 + (1.5 if i % 2 == 0 else -1.5)
        m5_rows.append({"time": start_m5 + timedelta(minutes=5 * i), "open": base - 0.5, "high": 2656.0, "low": 2650.0, "close": base + 0.5, "tick_volume": 100})
    # Fill bars until 12:30 UTC (90 more bars)
    for i in range(48, 138):
        m5_rows.append({"time": start_m5 + timedelta(minutes=5 * i), "open": 2653.0, "high": 2654.5, "low": 2651.5, "close": 2653.2, "tick_volume": 120})

    # Setup sequence during NY AM Killzone (from ~12:30 UTC / 07:30 NY):
    # Bar 138-139: form swing high at 2654.5
    # Bar 140: sweep below Asian Low (2650.0) down to 2648.5 and reclaim at 2650.5
    # Bar 141: bearish OB candle (open 2651.5, close 2650.2, low 2649.8, high 2651.8)
    # Bar 142: strong bullish displacement closing above 2654.5 -> CHoCH/BOS + FVG (low 2652.5 > high[140]=2651.2)
    # Bar 143: pullback into FVG/OB [2649.8, 2652.5] and bullish reaction close
    seq = [
        (2653.0, 2654.5, 2652.5, 2653.5),  # 138
        (2653.5, 2654.0, 2652.0, 2652.2),  # 139
        (2652.2, 2651.2, 2648.5, 2650.8),  # 140: Asian Low sweep wick=2648.5, reclaim > 2650
        (2651.5, 2651.8, 2649.8, 2650.2),  # 141: Bearish Order Block candle
        (2650.2, 2656.0, 2652.5, 2655.6),  # 142: Displacement close > 2654.5 + Bullish FVG [2651.2 - 2652.5]
        (2652.0, 2654.5, 2651.0, 2653.8),  # 143: Retest into OB/FVG and bullish close!
    ]
    for offset, (o, h, l, c) in enumerate(seq):
        idx = 138 + offset
        m5_rows.append({"time": start_m5 + timedelta(minutes=5 * idx), "open": o, "high": h, "low": l, "close": c, "tick_volume": 300})

    m5_df = pd.DataFrame(m5_rows)
    m15_df = resample_ohlc(m5_df, "15min")
    # Ensure M15 matches bullish bias by prepending prior M15 bars
    m15_pre = resample_ohlc(h1_df.iloc[:20], "15min") if False else h1_df.iloc[:25].copy()
    m15_combined = pd.concat([m15_pre, m15_df], ignore_index=True)

    snap = strategy.evaluate(h1_df=h1_df, m15_df=m15_combined, m5_df=m5_df, current_spread_points=0.25)
    assert snap.signal is not None, f"Expected signal, got: {snap.decision_reason}"
    assert snap.signal.side == OrderSide.BUY
    assert snap.signal.stop_loss < snap.signal.entry_price < snap.signal.take_profit
    assert snap.signal.rr_ratio >= cfg.risk.min_rr


def test_paper_broker_and_backtest_smoke(tmp_path) -> None:
    cfg = BotConfig()
    m5_df = generate_synthetic_xauusd_m5(days=6, seed=7)
    report = run_backtest(cfg, m5_df=m5_df)
    assert report.initial_balance == 10000.0
    assert report.last_snapshot is not None

    chart_file = tmp_path / "test_chart.png"
    out = render_chart_understanding(
        m5_df.tail(100),
        report.last_snapshot.m5_analysis,
        chart_file,
        pools=report.last_snapshot.pools,
        sweeps=report.last_snapshot.sweeps,
        signal=report.last_snapshot.signal,
    )
    assert out.exists() and out.stat().st_size > 1000

    # PaperBroker intrabar TP fill test
    pb = PaperBrokerClient(initial_balance=10000.0, spread_points=0.20, slippage_points=0.0)
    pb.set_market_state(bid=2650.0, now=datetime(2026, 11, 10, 13, 0))
    pb.open_order("XAUUSD", OrderSide.BUY, 0.10, sl=2645.0, tp=2660.0, magic=1, comment="test")
    closed = pb.process_bar(bar_high=2661.0, bar_low=2649.0, bar_time=datetime(2026, 11, 10, 13, 5))
    assert len(closed) == 1
    assert closed[0].exit_reason == "TP"
    assert closed[0].pnl > 0
