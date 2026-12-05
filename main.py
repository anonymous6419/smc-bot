"""CLI entrypoint for XAUUSD SMC & Timezone Liquidity Trading Bot."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from smc_bot.backtester import (
    compare_strategies,
    generate_synthetic_xauusd_m5,
    load_csv_rates,
    resample_ohlc,
    run_backtest,
)
from smc_bot.bot import TradingBot
from smc_bot.bridge_server import serve_bridge
from smc_bot.config import load_config
from smc_bot.mt5_client import MT5Client, MT5LinuxClient, PaperBrokerClient, RemoteMT5Client
from smc_bot.news_feed import OpenSourceNewsProvider, format_news_context
from smc_bot.notifier import TelegramNotifier
from smc_bot.reporting import TradePerformanceTracker, build_period_report, format_report_text
from smc_bot.strategy import StrategyRouter
from smc_bot.visualizer import render_chart_understanding


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    strategy = StrategyRouter(cfg, strategy_mode=getattr(args, "strategy", None))

    if args.source in ("mt5", "mt5linux", "remote"):
        if args.source == "mt5":
            client = MT5Client(cfg)
        elif args.source == "mt5linux":
            client = MT5LinuxClient(cfg)
        else:
            client = RemoteMT5Client(cfg)
        client.connect()
        try:
            h1_df = client.get_rates(cfg.symbol, cfg.timeframes.htf_bias, 250)
            m15_df = client.get_rates(cfg.symbol, cfg.timeframes.htf_structure, 300)
            m5_df = client.get_rates(cfg.symbol, cfg.timeframes.ltf_entry, 300)
            bid, ask, _ = client.get_tick(cfg.symbol)
            spread = round(ask - bid, 4)
        finally:
            client.disconnect()
    elif args.csv:
        m5_df = load_csv_rates(args.csv)
        m15_df = resample_ohlc(m5_df, "15min")
        h1_df = resample_ohlc(m5_df, "1h")
        spread = 0.25
    else:
        m5_df = generate_synthetic_xauusd_m5(days=args.days)
        m15_df = resample_ohlc(m5_df, "15min")
        h1_df = resample_ohlc(m5_df, "1h")
        spread = 0.25

    news_ctx = None
    if getattr(args, "with_news", False):
        news_ctx = OpenSourceNewsProvider(cfg.news).get_context(force_refresh=True)

    snap = strategy.evaluate(
        h1_df=h1_df,
        m15_df=m15_df,
        m5_df=m5_df,
        current_spread_points=spread,
        news_context=news_ctx,
    )
    print(strategy.format_snapshot(snap))
    out = render_chart_understanding(
        m5_df,
        snap.m5_analysis,
        args.chart_out,
        pools=snap.pools,
        sweeps=snap.sweeps,
        signal=snap.signal,
    )
    print(f"Saved annotated chart understanding image -> {out}")


def cmd_backtest(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    tf = (args.timeframe or cfg.timeframes.ltf_entry).upper()
    resample_map = {"M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}

    if args.source in ("mt5", "mt5linux", "remote"):
        if args.source == "mt5":
            client = MT5Client(cfg)
        elif args.source == "mt5linux":
            client = MT5LinuxClient(cfg)
        else:
            client = RemoteMT5Client(cfg)
        client.connect()
        try:
            ltf_df = client.get_rates(cfg.symbol, tf, args.bars)
            m15_df = client.get_rates(cfg.symbol, cfg.timeframes.htf_structure, max(300, args.bars)) if tf in ("M1", "M5") else ltf_df
            h1_df = client.get_rates(cfg.symbol, cfg.timeframes.htf_bias, max(250, args.bars))
        finally:
            client.disconnect()
    elif args.csv:
        raw_df = load_csv_rates(args.csv)
        ltf_df = raw_df if tf == "M5" else resample_ohlc(raw_df, resample_map.get(tf, "5min"))
        if args.bars and len(ltf_df) > args.bars:
            ltf_df = ltf_df.tail(args.bars).reset_index(drop=True)
        m15_df = resample_ohlc(raw_df, "15min")
        h1_df = resample_ohlc(raw_df, "1h")
    else:
        raw_df = generate_synthetic_xauusd_m5(days=args.days)
        ltf_df = raw_df if tf == "M5" else resample_ohlc(raw_df, resample_map.get(tf, "5min"))
        if args.bars and len(ltf_df) > args.bars:
            ltf_df = ltf_df.tail(args.bars).reset_index(drop=True)
        m15_df = resample_ohlc(raw_df, "15min")
        h1_df = resample_ohlc(raw_df, "1h")

    if getattr(args, "compare", False):
        reports = compare_strategies(cfg, m5_df=ltf_df, h1_df=h1_df, m15_df=m15_df)
        print("=" * 78)
        print(f"STRATEGY COMPARISON: {cfg.symbol} ({len(ltf_df)} x {tf} bars)")
        print("-" * 78)
        print(f"{'Mode':<16} {'Trades':>7} {'Wins':>6} {'WinRate':>9} {'PF':>7} {'MaxDD':>8} {'NetPnL':>12}")
        print("-" * 78)
        for mode_name, rep in reports.items():
            print(
                f"{mode_name:<16} {rep.total_trades:>7d} {rep.wins:>6d} "
                f"{rep.win_rate_pct:>8.2f}% {rep.profit_factor:>7.2f} "
                f"{rep.max_drawdown_pct:>7.2f}% ${rep.net_pnl:>+10,.2f}"
            )
        print("=" * 78)
        return

    report = run_backtest(
        cfg,
        m5_df=ltf_df,
        h1_df=h1_df,
        m15_df=m15_df,
        strategy_mode=getattr(args, "strategy", None),
    )
    start_ts = ltf_df["time"].iloc[0] if not ltf_df.empty else "-"
    end_ts = ltf_df["time"].iloc[-1] if not ltf_df.empty else "-"

    print("=" * 64)
    print(f"BACKTEST REPORT: {cfg.symbol} [{report.strategy_mode.upper()}] ({cfg.timeframes.htf_bias}/{cfg.timeframes.htf_structure} -> {tf})")
    print(f"Bars Loaded     : {len(ltf_df)} x {tf} ({start_ts} -> {end_ts})")
    print(f"Initial Balance : ${report.initial_balance:,.2f}")
    print(f"Final Balance   : ${report.final_balance:,.2f}")
    print(f"Net PnL         : ${report.net_pnl:,.2f} ({report.return_pct:+.2f}%)")
    print(f"Total Trades    : {report.total_trades} (W={report.wins}, L={report.losses}, BE={report.breakevens})")
    print(f"Win Rate        : {report.win_rate_pct:.2f}%")
    print(f"Profit Factor   : {report.profit_factor:.2f}")
    print(f"Max Drawdown    : {report.max_drawdown_pct:.2f}%")
    print(f"Killzone Bars   : {report.bars_evaluated}")
    print("=" * 64)
    if report.strategy_breakdown:
        print("Breakdown by Strategy:")
        for s_name, stats in report.strategy_breakdown.items():
            print(
                f"  {s_name:<15} | Trades={stats['trades']:3d} | W={stats['wins']:3d} "
                f"| WinRate={stats['win_rate_pct']:5.1f}% | PF={stats['profit_factor']:4.2f} "
                f"| PnL=${stats['net_pnl']:+,.2f}"
            )
        print("-" * 64)
    if report.decision_counts:
        print("Strategy Funnel / Top Decisions:")
        for reason, cnt in list(report.decision_counts.items())[:8]:
            print(f"  {cnt:4d}x | {reason}")
        print("-" * 64)

    for idx, t in enumerate(report.trades[-50:], start=max(1, len(report.trades) - 49)):
        print(
            f"#{idx:02d} [{t.strategy:<14}] {t.side.value:<4} {t.volume:.2f}lot | {t.open_time} -> {t.close_time} | "
            f"Entry={t.open_price:.2f} Exit={t.close_price:.2f} ({t.exit_reason}) | "
            f"PnL=${t.pnl:+.2f} ({t.rr_realized:+.2f}R) | {t.killzone}"
        )

    snap = report.last_signal_snapshot or report.last_snapshot
    chart_df = report.last_signal_m5_window if report.last_signal_m5_window is not None else ltf_df
    if snap is not None:
        out = render_chart_understanding(
            chart_df,
            snap.m5_analysis,
            args.chart_out,
            pools=snap.pools,
            sweeps=snap.sweeps,
            signal=snap.signal,
            title=f"{cfg.symbol} Backtest Setup Snapshot | {snap.decision_reason}",
        )
        print(f"Saved annotated setup chart -> {out}")


def cmd_news(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    provider = OpenSourceNewsProvider(cfg.news)
    ctx = provider.get_context(force_refresh=True)
    print(format_news_context(ctx))
    if getattr(args, "notify", False):
        notifier = TelegramNotifier(cfg.telegram)
        if not notifier.is_configured:
            raise SystemExit("Telegram is not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.")
        sent = notifier.notify_news_context(ctx)
        print(f"Sent {sent} Telegram news alert(s).")


def cmd_test_telegram(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    notifier = TelegramNotifier(cfg.telegram)
    if not notifier.is_configured:
        raise SystemExit(
            "Telegram is not configured. Create .env from .env.example and set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."
        )
    ok = notifier.send_message(
        f"<b>SMC XAUUSD Bot Connected</b>\n"
        f"Symbol: <code>{cfg.symbol}</code> | Risk: <code>{cfg.risk.risk_per_trade_pct:.2f}%</code> | "
        f"Target R:R: <code>1:{cfg.risk.min_rr:.1f} - 1:{cfg.risk.default_tp_rr:.1f}</code>"
    )
    if not ok:
        raise SystemExit("Failed to send Telegram test message. Verify TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
    print("Telegram test notification sent successfully.")


def cmd_bridge(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    if args.paper:
        broker = PaperBrokerClient(symbol=cfg.symbol, initial_balance=cfg.execution.paper_initial_balance)
        m5_df = generate_synthetic_xauusd_m5(days=5)
        m15_df = resample_ohlc(m5_df, "15min")
        h1_df = resample_ohlc(m5_df, "1h")
        last_close = float(m5_df["close"].iloc[-1])
        last_time = m5_df["time"].iloc[-1].to_pydatetime()
        broker.set_market_state(
            bid=last_close,
            now=last_time,
            rates_by_tf={"H1": h1_df, "M15": m15_df, "M5": m5_df, "M1": m5_df},
        )
    else:
        broker = MT5Client(cfg)
    serve_bridge(
        broker=broker,
        host=args.host,
        port=args.port,
        api_key=args.api_key or cfg.remote_bridge.api_key,
    )


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    if args.mode:
        cfg.execution.mode = args.mode
    if cfg.execution.mode in ("live", "mt5linux", "remote") and not args.confirm_live:
        raise SystemExit(
            f"Refusing to start {cfg.execution.mode.upper()} trading without --confirm-live flag. "
            "Verify your .env credentials/bridge settings and pass --confirm-live to execute orders."
        )
    bot = TradingBot(cfg, strategy_mode=getattr(args, "strategy", None))
    bot.run_forever(save_chart_path=args.chart_out)


def cmd_report(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.env)
    tracker = TradePerformanceTracker(
        history_path=cfg.reporting.history_path,
        state_path=cfg.reporting.state_path,
    )
    trades = tracker.load_closed_trades()
    rep = build_period_report(
        trades=trades,
        period_type=args.period.upper(),
        completed_period=args.previous,
    )
    print(format_report_text(rep))
    if args.notify:
        notifier = TelegramNotifier(cfg.telegram)
        ok = notifier.notify_performance_report(rep)
        print(f"Telegram report sent: {ok}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="XAUUSD Smart Money Concepts (SMC) & Timezone Liquidity MetaTrader 5 Bot"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--env", default=".env", help="Path to .env credentials")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Inspect current SMC & Timezone Liquidity chart understanding")
    p_an.add_argument("--source", choices=["synthetic", "csv", "mt5", "mt5linux", "remote"], default="synthetic")
    p_an.add_argument("--csv", help="Path to M5 OHLC CSV file")
    p_an.add_argument("--days", type=int, default=5, help="Synthetic days if source=synthetic")
    p_an.add_argument("--chart-out", default="output/chart_analysis.png", help="Output PNG path")
    p_an.add_argument("--with-news", action="store_true", help="Include live open-source RSS & economic calendar check")
    p_an.add_argument("--strategy", choices=["smc", "breakout", "trend_pullback", "all"], help="Override strategy.mode")
    p_an.set_defaults(func=cmd_analyze)

    p_news = sub.add_parser("news", help="Fetch live open-source Gold news RSS & USD economic calendar")
    p_news.add_argument("--notify", action="store_true", help="Also push matching alerts to Telegram")
    p_news.set_defaults(func=cmd_news)

    p_tg = sub.add_parser("test-telegram", help="Send a test Telegram notification to verify .env token/chat_id")
    p_tg.set_defaults(func=cmd_test_telegram)

    p_bt = sub.add_parser("backtest", help="Run historical SMC + Killzone backtest")
    p_bt.add_argument("--source", choices=["synthetic", "csv", "mt5", "mt5linux", "remote"], default="synthetic")
    p_bt.add_argument("--csv", help="Path to M5 OHLC CSV file")
    p_bt.add_argument("--days", type=int, default=14, help="Synthetic days if source=synthetic")
    p_bt.add_argument("--bars", type=int, default=3000, help="Number of bars to backtest (last N bars)")
    p_bt.add_argument("--timeframe", choices=["M1", "M5", "M15", "M30", "H1"], help="Entry timeframe for backtest (default: config ltf_entry)")
    p_bt.add_argument("--strategy", choices=["smc", "breakout", "trend_pullback", "all"], help="Override strategy.mode")
    p_bt.add_argument("--compare", action="store_true", help="Compare smc, breakout, trend_pullback, and combined router side-by-side")
    p_bt.add_argument("--chart-out", default="output/backtest_setup.png", help="Output PNG path")
    p_bt.set_defaults(func=cmd_backtest)

    p_run = sub.add_parser("run", help="Run the live/paper/mt5linux/remote trading bot loop")
    p_run.add_argument("--mode", choices=["paper", "live", "mt5linux", "remote"], help="Override execution.mode")
    p_run.add_argument("--strategy", choices=["smc", "breakout", "trend_pullback", "all"], help="Override strategy.mode")
    p_run.add_argument("--confirm-live", action="store_true", help="Required flag for live/remote order execution")
    p_run.add_argument("--chart-out", default="output/live_chart.png", help="Update PNG chart each candle")
    p_run.set_defaults(func=cmd_run)

    p_br = sub.add_parser("bridge", help="Run the open-source MT5 HTTP Bridge server on the MT5 host")
    p_br.add_argument("--host", default="0.0.0.0", help="Bind address")
    p_br.add_argument("--port", type=int, default=8000, help="Listen port")
    p_br.add_argument("--api-key", default="", help="Override REMOTE_BRIDGE_API_KEY")
    p_br.add_argument("--paper", action="store_true", help="Back bridge with PaperBrokerClient for testing")
    p_br.set_defaults(func=cmd_bridge)

    p_rep = sub.add_parser("report", help="Print or send weekly/monthly win-ratio & PnL performance report")
    p_rep.add_argument("--period", choices=["weekly", "monthly"], default="weekly")
    p_rep.add_argument("--previous", action="store_true", help="Report for previous completed week/month")
    p_rep.add_argument("--notify", action="store_true", help="Also push the report to Telegram")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.verbose)
    Path("output").mkdir(exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
