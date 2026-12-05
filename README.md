# XAUUSD Smart Money Concepts (SMC) & Timezone Liquidity MT5 Bot

A modular Python trading bot built for **Gold (`XAUUSD`)** and **MetaTrader 5** that reads market structure, timezone-based liquidity pools, and institutional order flow before placing risk-managed Buy/Sell orders with dynamic Stop Loss and Take Profit targets.

## Strategy Architecture

1. **Multi-Timeframe Chart Understanding (`smc_bot/chart_analyzer.py`)**
   - **H1 & M15 (HTF Bias & Dealing Range):** Non-repainting confirmed Swing Highs/Lows, **BOS** (Break of Structure), **CHoCH** (Change of Character), and Premium/Discount equilibrium (50% dealing range).
   - **M5 & M1 (LTF Execution):** Displacement detection, **Fair Value Gaps (FVG)** with partial/full mitigation tracking, and **Order Blocks (OB)** (last opposing candle prior to impulsive displacement).
2. **Timezone & Session Liquidity (`smc_bot/timezone_liquidity.py`)**
   - Converts broker timestamps into **`America/New_York` (EST/EDT)**.
   - Maps **Asian Range High/Low** (`20:00–00:00 NY`), **Previous Day High/Low (PDH/PDL)**, **Equal Highs/Lows (EQH/EQL)**, and **Swing Pools**.
   - Restricts entries to institutional **Killzones** (London `02:00–05:00`, NY AM `07:00–10:00`, NY PM `13:30–16:00` NY time).
   - Detects wick **Liquidity Sweeps** & reclaims prior to LTF CHoCH/BOS.
3. **Everyday Complementary Strategies & Multi-Strategy Router (`smc_bot/strategy.py`)**
   - **SMC Liquidity (`smc`)**: Sweep + LTF BOS/CHoCH + OB/FVG reversal setups.
   - **Asian Session Breakout (`breakout`)**: Daily London/NY AM range expansion breakouts out of Asian High/Low with ATR body displacement, ADX trend strength, and HTF alignment.
   - **EMA Trend Pullback (`trend_pullback`)**: Intraday EMA(20/50) value-zone pullbacks aligned with HTF trend, ADX, and RSI continuation band.
   - **Router (`strategy.mode: "all"`)**: Evaluates enabled strategies together and selects the highest-scoring setup (`best_score` or `priority`), or run any single strategy via `--strategy`.
4. **Risk & Trade Management (`smc_bot/risk_manager.py`)**
   - Exact XAUUSD lot sizing based on account equity and `risk_per_trade_pct`.
   - Structural Stop Loss placed beyond the swept swing / OB extreme + ATR cushion.
   - Take Profit targeted at the nearest opposing unswept liquidity pool (`>= min_rr`), with automatic **Break-Even** and **Swing Trailing Stop** management.
4. **Open-Source Live News & Economic Calendar (`smc_bot/news_feed.py`)**
   - Uses public weekly USD/XAU economic calendar JSON (`nfs.faireconomy.media`) and public RSS feeds (FXStreet, Investing Gold, Federal Reserve, Yahoo Finance `GC=F`) — **zero API keys or paid subscriptions required**.
   - Enforces a configurable pre/post high-impact news blackout window (CPI, NFP, FOMC, etc.) and computes Gold macro sentiment (`BULLISH` / `BEARISH` / `NEUTRAL`).
5. **Telegram Notifications (`smc_bot/notifier.py`)**
   - Uses the official free Telegram Bot HTTP API (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` in `.env`).
   - Sends real-time alerts for **High-Impact News Blackouts / Gold Headlines**, **Trade Executed** (with lots, SL, TP, risk `$`/`%`, `1:R` ratio, and optional chart PNG), **Break-Even / Trailing SL updates**, and **SL / Target Hit exits** with realized PnL.
6. **Open-Source Remote MT5 Bridge (`smc_bot/bridge_server.py`, `RemoteMT5Client`, `Dockerfile`)**
   - Deploy the **SMC Bot** on any Linux/cloud server (`requirements-bot.txt` + `Dockerfile`) with **zero MT5 installed** on the bot server.
   - Run the open-source HTTP JSON bridge (`python main.py bridge`) wherever your MT5 terminal lives (a Windows/Wine VPS or your PC over Tailscale/HTTPS) with `X-API-Key` authentication.
7. **Execution & Visualization (`smc_bot/mt5_client.py`, `smc_bot/visualizer.py`)**
   - `PaperBrokerClient` (dry-run & backtesting), `MT5Client` (local MT5), and `RemoteMT5Client` (cloud/Linux remote HTTP bridge).
   - Annotated PNG chart snapshots showing candles, BOS/CHoCH, FVGs, Order Blocks, Asian H/L, PDH/PDL, Sweeps, and Entry/SL/TP.

## Setup

```powershell
# 1. Activate virtual environment (or create one and install requirements)
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure MT5 credentials for Demo/Live (optional for offline paper/backtest)
copy .env.example .env
```

## Usage

```powershell
# Inspect SMC & Timezone Liquidity chart understanding (offline synthetic data)
python main.py analyze --source synthetic

# Inspect live open-source Gold RSS headlines & USD high-impact economic calendar
python main.py news

# Test your Telegram bot notification setup (.env TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID)
python main.py test-telegram

# Run walk-forward backtest (synthetic, CSV, or MT5 history)
python main.py backtest --source synthetic --days 14
python main.py backtest --source synthetic --days 14 --compare
python main.py backtest --source synthetic --days 14 --strategy breakout
python main.py backtest --source csv --csv path\to\XAUUSD_M5.csv
python main.py backtest --source mt5 --bars 4000

# Live Chart Inspection & Trading with MetaTrader 5 terminal open locally
python main.py analyze --source mt5
python main.py run --mode live --confirm-live

# Open-Source Docker MT5 + Bot (ZERO MetaTrader 5 installed on your PC/server!)
# Starts open-source gmag11/metatrader5_vnc container (browser login at http://localhost:3000)
# and the SMC Python bot connected via mt5linux (port 8001):
docker compose up -d --build

# Or run only the MT5 Docker container and run the bot from Python locally:
docker compose up -d mt5
python main.py analyze --source mt5linux
python main.py run --mode mt5linux --confirm-live

# Or use the self-hosted HTTP bridge if MT5 runs on a separate Windows VPS:
python main.py bridge --host 0.0.0.0 --port 8000
python main.py run --mode remote --confirm-live
```
