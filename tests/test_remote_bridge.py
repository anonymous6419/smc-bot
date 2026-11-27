"""End-to-end HTTP tests for the open-source MT5 Bridge server and RemoteMT5Client."""

from __future__ import annotations

from datetime import datetime, timedelta
import sys
import threading
import types
from urllib.error import HTTPError
import pandas as pd
import pytest

from smc_bot.backtester import resample_ohlc
from smc_bot.bot import TradingBot
from smc_bot.bridge_server import create_bridge_server
from smc_bot.config import BotConfig, MT5LinuxConfig, RemoteBridgeConfig
from smc_bot.models import OrderSide
from smc_bot.mt5_client import MT5LinuxClient, PaperBrokerClient, RemoteMT5Client
from smc_bot.news_feed import NewsContext, OpenSourceNewsProvider


class _DummyNews(OpenSourceNewsProvider):
    def get_context(self, now_utc=None, force_refresh: bool = False) -> NewsContext:
        return NewsContext(as_of_utc=datetime(2026, 11, 10, 14, 0))


def _make_sample_rates() -> dict[str, pd.DataFrame]:
    start = datetime(2026, 11, 10, 8, 0)
    rows = []
    for i in range(60):
        p = 2650.0 + i * 0.05
        rows.append(
            {
                "time": start + timedelta(minutes=5 * i),
                "open": p,
                "high": p + 0.4,
                "low": p - 0.4,
                "close": p,
                "tick_volume": 100,
            }
        )
    m5_df = pd.DataFrame(rows)
    return {
        "H1": resample_ohlc(m5_df, "1h"),
        "M15": resample_ohlc(m5_df, "15min"),
        "M5": m5_df,
        "M1": m5_df,
    }


def test_remote_bridge_roundtrip_and_auth() -> None:
    broker = PaperBrokerClient(symbol="XAUUSD", initial_balance=10000.0, spread_points=0.25, slippage_points=0.0)
    rates = _make_sample_rates()
    broker.set_market_state(bid=2653.0, now=datetime(2026, 11, 10, 13, 0), rates_by_tf=rates)

    server = create_bridge_server(broker, host="127.0.0.1", port=0, api_key="secret-test-key")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Wrong API key rejected with 401
        bad_cfg = BotConfig(
            remote_bridge=RemoteBridgeConfig(url=f"http://127.0.0.1:{port}", api_key="wrong-key", timeout_seconds=5)
        )
        bad_client = RemoteMT5Client(bad_cfg)
        with pytest.raises(HTTPError) as exc_info:
            bad_client.get_tick("XAUUSD")
        assert exc_info.value.code == 401

        # 2. Valid API key works end-to-end without MetaTrader5 package
        cfg = BotConfig(
            remote_bridge=RemoteBridgeConfig(url=f"http://127.0.0.1:{port}", api_key="secret-test-key", timeout_seconds=5)
        )
        cfg.execution.mode = "remote"
        client = RemoteMT5Client(cfg)
        client.connect()

        spec = client.get_symbol_spec("XAUUSD")
        assert spec.name == "XAUUSD"
        bid, ask, _ = client.get_tick("XAUUSD")
        assert bid == 2653.0 and ask == 2653.25
        m5 = client.get_rates("XAUUSD", "M5", 50)
        assert len(m5) == 50
        assert client.get_account_equity() == 10000.0

        # Open, inspect, modify, close, and resolve closed trade over HTTP
        pos = client.open_order("XAUUSD", OrderSide.BUY, 0.20, sl=2648.0, tp=2668.0, magic=cfg.magic_number, comment="remote_test")
        open_pos = client.get_open_positions("XAUUSD", cfg.magic_number)
        assert len(open_pos) == 1
        assert open_pos[0].ticket == pos.ticket

        assert client.modify_position(pos.ticket, sl=2653.40, tp=2668.0)
        broker.process_bar(bar_high=2669.0, bar_low=2653.5, bar_time=datetime(2026, 11, 10, 13, 20), killzone="ny_am")
        closed = client.get_closed_trade_for_position(pos)
        assert closed is not None
        assert closed.exit_reason == "TP"
        assert closed.pnl > 0

        # TradingBot in remote mode runs step_once cleanly
        bot = TradingBot(cfg, news_provider=_DummyNews(cfg.news))
        assert isinstance(bot.broker, RemoteMT5Client)
        bot.step_once()
    finally:
        server.shutdown()
        server.server_close()


def test_mt5linux_client_connects_to_docker_bridge(monkeypatch) -> None:
    captured: dict = {}

    class _FakeMt5Linux:
        def __init__(self, host: str, port: int) -> None:
            captured["host"] = host
            captured["port"] = port

        def initialize(self, **kwargs) -> bool:
            captured["init_kwargs"] = kwargs
            return True

        def symbol_select(self, symbol: str, enable: bool) -> bool:
            captured["symbol"] = symbol
            return True

        def account_info(self):
            return types.SimpleNamespace(equity=12500.0)

        def shutdown(self) -> None:
            captured["shutdown"] = True

    fake_mod = types.ModuleType("mt5linux")
    fake_mod.MetaTrader5 = _FakeMt5Linux
    monkeypatch.setitem(sys.modules, "mt5linux", fake_mod)

    cfg = BotConfig(mt5_linux=MT5LinuxConfig(host="mt5", port=8001))
    cfg.execution.mode = "mt5linux"
    bot = TradingBot(cfg, news_provider=_DummyNews(cfg.news))
    assert isinstance(bot.broker, MT5LinuxClient)

    bot.broker.connect()
    assert captured["host"] == "mt5"
    assert captured["port"] == 8001
    assert captured["symbol"] == "XAUUSD"
    assert bot.broker.get_account_equity() == 12500.0
    bot.broker.disconnect()
    assert captured["shutdown"] is True
