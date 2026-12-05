"""Multi-timeframe historical backtester, CSV loader, and synthetic XAUUSD data generator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from smc_bot.config import BotConfig
from smc_bot.models import ClosedTrade
from smc_bot.mt5_client import PaperBrokerClient
from smc_bot.risk_manager import RiskManager
from smc_bot.strategy import EvaluationSnapshot, StrategyRouter
from smc_bot.timezone_liquidity import get_active_killzone


@dataclass
class BacktestReport:
    initial_balance: float
    final_balance: float
    net_pnl: float
    return_pct: float
    total_trades: int
    wins: int
    losses: int
    breakevens: int
    win_rate_pct: float
    profit_factor: float
    max_drawdown_pct: float
    trades: list[ClosedTrade]
    last_snapshot: Optional[EvaluationSnapshot] = None
    last_signal_snapshot: Optional[EvaluationSnapshot] = None
    last_signal_m5_window: Optional[pd.DataFrame] = None
    bars_evaluated: int = 0
    decision_counts: dict[str, int] = field(default_factory=dict)
    strategy_mode: str = "all"
    strategy_breakdown: dict[str, dict] = field(default_factory=dict)


def resample_ohlc(df_m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample lower-timeframe OHLC DataFrame into H1/M15 cleanly."""
    work = df_m5.copy()
    work["time"] = pd.to_datetime(work["time"])
    work = work.set_index("time")
    agg = work.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "tick_volume": "sum" if "tick_volume" in work.columns else "count",
        }
    ).dropna()
    agg = agg.reset_index()
    return agg


def load_csv_rates(csv_path: str | Path) -> pd.DataFrame:
    """Load OHLC data from a CSV file with columns time, open, high, low, close."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {csv_path} missing required columns: {sorted(missing)}")
    df["time"] = pd.to_datetime(df["time"])
    if "tick_volume" not in df.columns:
        df["tick_volume"] = 100
    return df[["time", "open", "high", "low", "close", "tick_volume"]].sort_values("time").reset_index(drop=True)


def generate_synthetic_xauusd_m5(days: int = 10, seed: int = 42) -> pd.DataFrame:
    """Generate realistic XAUUSD M5 bars with Asian ranges, London/NY sweeps, and institutional trends."""
    rng = np.random.default_rng(seed)
    start_utc = datetime(2026, 11, 2, 0, 0)  # Monday 00:00 UTC (19:00 NY Sunday)
    bars_per_day = 288
    total_bars = days * bars_per_day

    rows: list[dict] = []
    price = 2645.0

    for idx in range(total_bars):
        bar_time = start_utc + timedelta(minutes=5 * idx)
        # Skip weekend gap if any
        if bar_time.weekday() >= 5:
            continue

        # Approximate NY hour (EST = UTC-5 in Nov)
        ny_hour = (bar_time.hour - 5) % 24
        day_cycle = (idx // bars_per_day) % 3
        macro_dir = 1.0 if day_cycle in (0, 1) else -1.0

        # Asian session (20:00 - 00:00 NY): tight range consolidation
        if ny_hour >= 20:
            drift = 0.0
            vol = 0.55
        # London Killzone (02:00 - 05:00 NY): early sweep opposite macro_dir, then reversal displacement
        elif 2 <= ny_hour < 5:
            if ny_hour == 2 and bar_time.minute < 35:
                drift = -macro_dir * 0.70  # Liquidity sweep wick/move
                vol = 1.15
            elif ny_hour == 2:
                drift = macro_dir * 1.10   # Displacement + CHoCH + FVG
                vol = 1.25
            elif ny_hour == 3 and bar_time.minute < 25:
                drift = -macro_dir * 0.35  # Pullback into OB/FVG
                vol = 0.70
            else:
                drift = macro_dir * 0.45
                vol = 0.90
        # NY AM Killzone (07:00 - 10:00 NY): continuation sweep & rally/selloff
        elif 7 <= ny_hour < 10:
            if ny_hour == 7 and bar_time.minute < 30:
                drift = -macro_dir * 0.65
                vol = 1.10
            elif ny_hour == 7:
                drift = macro_dir * 1.05
                vol = 1.30
            elif ny_hour == 8 and bar_time.minute < 25:
                drift = -macro_dir * 0.40
                vol = 0.75
            else:
                drift = macro_dir * 0.50
                vol = 0.95
        else:
            drift = macro_dir * 0.05
            vol = 0.60

        open_p = price
        delta = drift + float(rng.normal(0.0, vol))
        close_p = round(open_p + delta, 2)
        wick_up = abs(float(rng.normal(0.35, 0.30)))
        wick_dn = abs(float(rng.normal(0.35, 0.30)))
        high_p = round(max(open_p, close_p) + wick_up, 2)
        low_p = round(min(open_p, close_p) - wick_dn, 2)
        price = close_p

        rows.append(
            {
                "time": bar_time,
                "open": round(open_p, 2),
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "tick_volume": int(rng.integers(120, 950)),
            }
        )

    return pd.DataFrame(rows)


def _build_strategy_breakdown(trades: list[ClosedTrade]) -> dict[str, dict]:
    grouped: dict[str, list[ClosedTrade]] = {}
    for t in trades:
        grouped.setdefault(t.strategy or "SMC", []).append(t)
    breakdown: dict[str, dict] = {}
    for name, items in grouped.items():
        w = sum(1 for t in items if t.pnl > 0)
        l = sum(1 for t in items if t.pnl < 0)
        gp = sum(t.pnl for t in items if t.pnl > 0)
        gl = abs(sum(t.pnl for t in items if t.pnl < 0))
        pf = round(gp / gl, 2) if gl > 0 else (99.9 if gp > 0 else 0.0)
        breakdown[name] = {
            "trades": len(items),
            "wins": w,
            "losses": l,
            "win_rate_pct": round((w / len(items)) * 100.0, 2) if items else 0.0,
            "net_pnl": round(sum(t.pnl for t in items), 2),
            "profit_factor": pf,
        }
    return breakdown


def run_backtest(
    cfg: BotConfig,
    m5_df: pd.DataFrame,
    h1_df: Optional[pd.DataFrame] = None,
    m15_df: Optional[pd.DataFrame] = None,
    strategy_mode: Optional[str] = None,
) -> BacktestReport:
    """Walk forward bar-by-bar on M5 without lookahead bias."""
    m5_work = m5_df.sort_values("time").reset_index(drop=True)
    if m15_df is None:
        m15_work = resample_ohlc(m5_work, "15min")
    else:
        m15_work = m15_df.sort_values("time").reset_index(drop=True)

    if h1_df is None:
        h1_work = resample_ohlc(m5_work, "1h")
    else:
        h1_work = h1_df.sort_values("time").reset_index(drop=True)

    broker = PaperBrokerClient(
        symbol=cfg.symbol,
        initial_balance=cfg.execution.paper_initial_balance,
        spread_points=0.25,
        slippage_points=cfg.execution.paper_slippage_points,
    )
    risk = RiskManager(cfg.risk)
    strategy = StrategyRouter(cfg, strategy_mode=strategy_mode)

    warmup = min(288, max(50, len(m5_work) // 4))  # Wait enough bars for HTF/Asian range while supporting shorter N-bar backtests
    peak_equity = broker.balance
    max_dd_pct = 0.0
    current_day = None
    day_start_equity = broker.balance
    trades_today = 0
    ticket_strategy: dict[int, str] = {}

    last_snap: Optional[EvaluationSnapshot] = None
    last_sig_snap: Optional[EvaluationSnapshot] = None
    last_sig_m5: Optional[pd.DataFrame] = None
    decision_counter: Counter[str] = Counter()
    bars_evaluated = 0

    m5_times = pd.to_datetime(m5_work["time"]).to_numpy()
    m15_times = pd.to_datetime(m15_work["time"]).to_numpy()
    h1_times = pd.to_datetime(h1_work["time"]).to_numpy()

    for i in range(warmup, len(m5_work)):
        bar = m5_work.iloc[i]
        bar_time = pd.to_datetime(bar["time"]).to_pydatetime()
        bar_day = bar_time.date()
        if current_day != bar_day:
            current_day = bar_day
            day_start_equity = broker.get_account_equity()
            trades_today = 0

        kz = get_active_killzone(bar_time, cfg.timezone_liquidity)

        # 1. Process open positions against intrabar High/Low
        broker.set_market_state(bid=float(bar["close"]), now=bar_time)
        closed_now = broker.process_bar(float(bar["high"]), float(bar["low"]), bar_time, killzone=kz)
        for ct in closed_now:
            ct.strategy = ticket_strategy.pop(ct.ticket, "SMC")

        # Track drawdown
        eq = broker.get_account_equity()
        peak_equity = max(peak_equity, eq)
        if peak_equity > 0:
            max_dd_pct = max(max_dd_pct, ((peak_equity - eq) / peak_equity) * 100.0)

        # Only run heavy MTF analysis during active killzones or while managing open positions
        open_pos = broker.get_open_positions(cfg.symbol, cfg.magic_number)
        if not open_pos and cfg.timezone_liquidity.require_killzone_for_entry and kz in ("NONE", "asian"):
            continue

        # Slice non-lookahead windows
        cur_ts = m5_times[i]
        m5_slice = m5_work.iloc[max(0, i - 180) : i + 1]
        m15_end = int(np.searchsorted(m15_times, cur_ts, side="right"))
        h1_end = int(np.searchsorted(h1_times, cur_ts, side="right"))
        m15_slice = m15_work.iloc[max(0, m15_end - 160) : m15_end]
        h1_slice = h1_work.iloc[max(0, h1_end - 120) : h1_end]

        if len(m15_slice) < 20 or len(h1_slice) < 15:
            continue

        snap = strategy.evaluate(
            h1_df=h1_slice,
            m15_df=m15_slice,
            m5_df=m5_slice,
            current_spread_points=broker.spread_points,
            account_equity=eq,
        )
        last_snap = snap
        bars_evaluated += 1
        decision_counter[
            f"SIGNAL:{snap.signal.strategy_name}" if snap.signal is not None else snap.decision_reason
        ] += 1

        # 2. Manage open positions (Break-even & trailing stop)
        if open_pos:
            bid, ask, _ = broker.get_tick(cfg.symbol)
            for pos in open_pos:
                upd = risk.compute_position_update(pos, bid, ask, snap.m5_analysis, broker.spec)
                if upd is not None:
                    new_sl, new_tp, _ = upd
                    broker.modify_position(pos.ticket, new_sl, new_tp)

        # 3. Open new trade if signal fired and risk passes (parity with TradingBot.step_once)
        if snap.signal is not None:
            sig = snap.signal
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            lots = risk.calculate_lot_size(eq, sl_dist, broker.spec)
            est_risk_usd = risk.estimate_trade_risk_usd(sl_dist, lots, broker.spec)
            can_trade, _ = risk.can_open_trade(
                equity=eq,
                day_start_equity=day_start_equity,
                open_positions=open_pos,
                spread_points=broker.spread_points,
                trades_today=trades_today,
                win_probability=sig.win_probability,
                estimated_risk_usd=est_risk_usd,
            )
            if can_trade:
                pos = broker.open_order(
                    symbol=cfg.symbol,
                    side=sig.side,
                    volume=lots,
                    sl=sig.stop_loss,
                    tp=sig.take_profit,
                    magic=cfg.magic_number,
                    comment=f"{cfg.execution.comment_prefix}_{sig.strategy_name}_{sig.entry_zone_type}",
                )
                ticket_strategy[pos.ticket] = sig.strategy_name
                trades_today += 1
                last_sig_snap = snap
                last_sig_m5 = m5_slice.copy()

    trades = broker.closed_trades
    wins = sum(1 for t in trades if t.pnl > 0)
    losses = sum(1 for t in trades if t.pnl < 0)
    breakevens = sum(1 for t in trades if t.pnl == 0)
    gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
    gross_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))
    pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    win_rate = round((wins / len(trades)) * 100.0, 2) if trades else 0.0
    net_pnl = round(broker.balance - cfg.execution.paper_initial_balance, 2)
    ret_pct = round((net_pnl / cfg.execution.paper_initial_balance) * 100.0, 2)

    return BacktestReport(
        initial_balance=cfg.execution.paper_initial_balance,
        final_balance=broker.balance,
        net_pnl=net_pnl,
        return_pct=ret_pct,
        total_trades=len(trades),
        wins=wins,
        losses=losses,
        breakevens=breakevens,
        win_rate_pct=win_rate,
        profit_factor=pf,
        max_drawdown_pct=round(max_dd_pct, 2),
        trades=trades,
        last_snapshot=last_snap,
        last_signal_snapshot=last_sig_snap,
        last_signal_m5_window=last_sig_m5,
        bars_evaluated=bars_evaluated,
        decision_counts=dict(decision_counter.most_common(10)),
        strategy_mode=strategy.mode,
        strategy_breakdown=_build_strategy_breakdown(trades),
    )


def compare_strategies(
    cfg: BotConfig,
    m5_df: pd.DataFrame,
    h1_df: Optional[pd.DataFrame] = None,
    m15_df: Optional[pd.DataFrame] = None,
    modes: Optional[list[str]] = None,
) -> dict[str, BacktestReport]:
    """Run identical walk-forward backtests across each strategy mode for direct comparison."""
    target_modes = modes or list(StrategyRouter.VALID_MODES)
    return {
        mode: run_backtest(cfg, m5_df=m5_df, h1_df=h1_df, m15_df=m15_df, strategy_mode=mode)
        for mode in target_modes
    }
