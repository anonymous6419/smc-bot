"""Chart understanding visualizer: plots candlesticks with SMC structure, FVGs, OBs, liquidity, and signals."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd

from smc_bot.models import Bias, ChartAnalysis, LiquidityPool, LiquiditySweep, PoolType, TradeSignal


def render_chart_understanding(
    df: pd.DataFrame,
    analysis: ChartAnalysis,
    output_path: str | Path,
    pools: Optional[list[LiquidityPool]] = None,
    sweeps: Optional[list[LiquiditySweep]] = None,
    signal: Optional[TradeSignal] = None,
    max_bars: int = 120,
    title: Optional[str] = None,
) -> Path:
    """Render an annotated candlestick chart showing SMC zones, liquidity pools, and trade setup."""
    work = df.sort_values("time").reset_index(drop=True)
    total = len(work)
    start_idx = max(0, total - max_bars)
    view = work.iloc[start_idx:].reset_index(drop=True)
    n = len(view)

    fig, ax = plt.subplots(figsize=(16, 9), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    # 1. Candlesticks
    for i, row in view.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = "#22c55e" if c >= o else "#ef4444"
        ax.plot([i, i], [l, h], color=color, linewidth=1.0, zorder=3)
        body_low = min(o, c)
        body_h = max(abs(c - o), 0.05)
        rect = patches.Rectangle(
            (i - 0.32, body_low),
            0.64,
            body_h,
            facecolor=color,
            edgecolor=color,
            linewidth=0.6,
            zorder=4,
        )
        ax.add_patch(rect)

    # 2. Fair Value Gaps (FVGs)
    for fvg in analysis.active_fvgs:
        x0 = max(0, fvg.created_index - start_idx)
        if x0 >= n:
            continue
        color = "#38bdf8" if fvg.direction == Bias.BULLISH else "#fb923c"
        rect = patches.Rectangle(
            (x0, fvg.bottom),
            n - x0,
            fvg.size,
            facecolor=color,
            alpha=0.18,
            edgecolor=color,
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + 0.3,
            fvg.midpoint,
            f"FVG ({fvg.direction.value[0]})",
            color=color,
            fontsize=7,
            va="center",
        )

    # 3. Order Blocks (OBs)
    for ob in analysis.active_order_blocks[-8:]:
        x0 = max(0, ob.candle_index - start_idx)
        if x0 >= n:
            continue
        color = "#10b981" if ob.direction == Bias.BULLISH else "#f43f5e"
        rect = patches.Rectangle(
            (x0, ob.low),
            n - x0,
            max(ob.high - ob.low, 0.1),
            facecolor=color,
            alpha=0.20,
            edgecolor=color,
            linewidth=1.0,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + 0.3,
            ob.high if ob.direction == Bias.BULLISH else ob.low,
            f"OB ({ob.direction.value[0]})",
            color=color,
            fontsize=7.5,
            fontweight="bold",
            va="bottom" if ob.direction == Bias.BULLISH else "top",
        )

    # 4. BOS / CHoCH Structure Lines
    for ev in analysis.structure_events[-10:]:
        x_start = max(0, ev.broken_swing_index - start_idx)
        x_end = ev.index - start_idx
        if x_end < 0 or x_end >= n:
            continue
        col = "#4ade80" if ev.direction == Bias.BULLISH else "#f87171"
        style = "-" if ev.kind.value == "BOS" else ":"
        ax.plot([x_start, x_end], [ev.broken_level, ev.broken_level], color=col, linestyle=style, linewidth=1.3, zorder=5)
        ax.text(
            (x_start + x_end) * 0.5,
            ev.broken_level,
            f"{ev.kind.value}",
            color=col,
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="bottom" if ev.direction == Bias.BULLISH else "top",
        )

    # 5. Session & Liquidity Pools (Asian H/L, PDH/PDL, EQH/EQL)
    if pools:
        labeled_types = set()
        for pool in pools:
            if pool.pool_type in (PoolType.SWING_HIGH, PoolType.SWING_LOW):
                continue
            col = "#eab308" if "ASIAN" in pool.pool_type.value else "#c084fc"
            ax.axhline(pool.price, color=col, linestyle="-.", linewidth=0.9, alpha=0.75, zorder=2)
            label = f"{pool.pool_type.value} {pool.price:.2f}"
            if pool.pool_type not in labeled_types:
                ax.text(1, pool.price, label, color=col, fontsize=7.5, va="bottom")
                labeled_types.add(pool.pool_type)

    # 6. Liquidity Sweeps
    if sweeps:
        for sw in sweeps:
            xi = sw.sweep_index - start_idx
            if 0 <= xi < n:
                marker = "^" if sw.direction_hint == Bias.BULLISH else "v"
                col = "#facc15"
                ax.scatter([xi], [sw.wick_extreme], marker=marker, s=90, color=col, zorder=6)
                ax.text(
                    xi,
                    sw.wick_extreme,
                    f"SWEEP {sw.pool.pool_type.value}",
                    color=col,
                    fontsize=7,
                    ha="center",
                    va="top" if sw.direction_hint == Bias.BULLISH else "bottom",
                )

    # 7. Trade Signal Entry / SL / TP Overlay
    if signal is not None:
        x_sig = max(0, n - 8)
        ax.plot([x_sig, n - 1], [signal.entry_price, signal.entry_price], color="#ffffff", linewidth=1.6, zorder=7)
        ax.plot([x_sig, n - 1], [signal.stop_loss, signal.stop_loss], color="#ef4444", linewidth=1.6, linestyle="--", zorder=7)
        ax.plot([x_sig, n - 1], [signal.take_profit, signal.take_profit], color="#22c55e", linewidth=1.6, linestyle="--", zorder=7)
        ax.text(n - 1, signal.entry_price, f" ENTRY {signal.entry_price:.2f}", color="#ffffff", fontsize=8, va="center")
        ax.text(n - 1, signal.stop_loss, f" SL {signal.stop_loss:.2f}", color="#ef4444", fontsize=8, va="center")
        ax.text(n - 1, signal.take_profit, f" TP {signal.take_profit:.2f} ({signal.rr_ratio:.1f}R)", color="#22c55e", fontsize=8, va="center")

    # X-axis timestamps
    step = max(1, n // 10)
    ticks = list(range(0, n, step))
    labels = [pd.to_datetime(view["time"].iloc[t]).strftime("%m-%d %H:%M") for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=20)
    ax.grid(color="#1e293b", linestyle="-", linewidth=0.6, alpha=0.7)

    chart_title = title or f"{analysis.symbol} ({analysis.timeframe}) | Bias: {analysis.bias.value} | Close: {analysis.last_close:.2f}"
    ax.set_title(chart_title, color="#f8fafc", fontsize=12, fontweight="bold", pad=12)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
