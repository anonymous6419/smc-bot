"""MetaTrader 5 broker client and Paper/Backtest simulation broker."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import time
from typing import Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import pandas as pd

from smc_bot.config import BotConfig
from smc_bot.models import ClosedTrade, OrderSide, Position, SymbolSpec

logger = logging.getLogger("smc_bot.mt5")


class BrokerClient(ABC):
    """Unified interface for MetaTrader 5 live/demo trading and paper simulation."""

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def get_symbol_spec(self, symbol: str) -> SymbolSpec:
        ...

    @abstractmethod
    def get_rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        ...

    @abstractmethod
    def get_tick(self, symbol: str) -> tuple[float, float, datetime]:
        """Return (bid, ask, time)."""
        ...

    @abstractmethod
    def get_account_equity(self) -> float:
        ...

    @abstractmethod
    def get_open_positions(self, symbol: str, magic: int) -> list[Position]:
        ...

    @abstractmethod
    def open_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float,
        tp: float,
        magic: int,
        comment: str,
    ) -> Position:
        ...

    @abstractmethod
    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        ...

    @abstractmethod
    def get_closed_trade_for_position(self, pos: Position) -> Optional[ClosedTrade]:
        """Resolve closing deal details once a tracked position is no longer open."""
        ...


class MT5Client(BrokerClient):
    """Live/Demo MetaTrader 5 terminal bridge."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self._mt5 = None
        self._connected = False

    def _import_mt5(self):
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise RuntimeError(
                    "MetaTrader5 package is not installed. Run: pip install MetaTrader5"
                ) from exc
            self._mt5 = mt5
        return self._mt5

    def _tf_map(self, timeframe: str) -> int:
        mt5 = self._import_mt5()
        mapping = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }
        tf = timeframe.upper()
        if tf not in mapping:
            raise ValueError(f"Unsupported MT5 timeframe: {timeframe}")
        return mapping[tf]

    def connect(self) -> None:
        mt5 = self._import_mt5()
        kwargs: dict = {}
        if self.cfg.mt5.terminal_path:
            kwargs["path"] = self.cfg.mt5.terminal_path
        if self.cfg.mt5.login:
            kwargs["login"] = self.cfg.mt5.login
        if self.cfg.mt5.password:
            kwargs["password"] = self.cfg.mt5.password
        if self.cfg.mt5.server:
            kwargs["server"] = self.cfg.mt5.server

        if not mt5.initialize(**kwargs):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        if not mt5.symbol_select(self.cfg.symbol, True):
            raise RuntimeError(f"MT5 failed to select symbol {self.cfg.symbol}: {mt5.last_error()}")

        self._connected = True


class MT5LinuxClient(MT5Client):
    """Connects over RPyC (mt5linux) to an open-source Wine+MT5 Docker container (no local MT5 install)."""

    def _import_mt5(self):
        if self._mt5 is None:
            try:
                from mt5linux import MetaTrader5 as Mt5LinuxBridge
            except ImportError as exc:
                raise RuntimeError(
                    "mt5linux package is not installed. Run: pip install mt5linux 'rpyc>=5.3.0,<6.0.0'"
                ) from exc
            self._mt5 = Mt5LinuxBridge(
                host=self.cfg.mt5_linux.host,
                port=self.cfg.mt5_linux.port,
            )
        return self._mt5

    def connect(self, max_attempts: int = 12, retry_delay_seconds: float = 5.0) -> None:
        kwargs: dict = {}
        if self.cfg.mt5.login and self.cfg.mt5.password and self.cfg.mt5.server:
            kwargs["login"] = self.cfg.mt5.login
            kwargs["password"] = self.cfg.mt5.password
            kwargs["server"] = self.cfg.mt5.server

        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                self._mt5 = None
                mt5 = self._import_mt5()
                if not mt5.initialize(**kwargs):
                    raise RuntimeError(f"mt5linux initialize failed: {mt5.last_error()}")
                if not mt5.symbol_select(self.cfg.symbol, True):
                    raise RuntimeError(f"mt5linux failed to select symbol {self.cfg.symbol}: {mt5.last_error()}")
                self._connected = True
                return
            except Exception as exc:
                last_err = exc
                if attempt < max_attempts:
                    logger.info(
                        "Waiting for MT5 Docker container at %s:%s (attempt %d/%d): %s",
                        self.cfg.mt5_linux.host,
                        self.cfg.mt5_linux.port,
                        attempt,
                        max_attempts,
                        exc,
                    )
                    time.sleep(retry_delay_seconds)
        raise RuntimeError(f"Could not connect to mt5linux after {max_attempts} attempts: {last_err}")

    def disconnect(self) -> None:
        if self._mt5 is not None and self._connected:
            self._mt5.shutdown()
            self._connected = False

    def get_symbol_spec(self, symbol: str) -> SymbolSpec:
        mt5 = self._import_mt5()
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"MT5 symbol_info({symbol}) returned None: {mt5.last_error()}")
        return SymbolSpec(
            name=symbol,
            digits=int(info.digits),
            point=float(info.point),
            tick_size=float(info.trade_tick_size or info.point),
            tick_value=float(info.trade_tick_value or 1.0),
            contract_size=float(info.trade_contract_size or 100.0),
            volume_min=float(info.volume_min),
            volume_max=float(info.volume_max),
            volume_step=float(info.volume_step),
            stops_level=int(info.trade_stops_level),
            spread_points=int(info.spread),
        )

    def get_rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        mt5 = self._import_mt5()
        rates = mt5.copy_rates_from_pos(symbol, self._tf_map(timeframe), 0, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 copy_rates_from_pos failed for {symbol} {timeframe}: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df[["time", "open", "high", "low", "close", "tick_volume"]].copy()

    def get_tick(self, symbol: str) -> tuple[float, float, datetime]:
        mt5 = self._import_mt5()
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"MT5 symbol_info_tick({symbol}) failed: {mt5.last_error()}")
        t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
        return float(tick.bid), float(tick.ask), t

    def get_account_equity(self) -> float:
        mt5 = self._import_mt5()
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError(f"MT5 account_info() failed: {mt5.last_error()}")
        return float(acc.equity)

    def get_open_positions(self, symbol: str, magic: int) -> list[Position]:
        mt5 = self._import_mt5()
        raw = mt5.positions_get(symbol=symbol)
        if raw is None:
            return []
        positions: list[Position] = []
        for p in raw:
            if magic and int(p.magic) != magic:
                continue
            side = OrderSide.BUY if int(p.type) == mt5.POSITION_TYPE_BUY else OrderSide.SELL
            positions.append(
                Position(
                    ticket=int(p.ticket),
                    symbol=str(p.symbol),
                    side=side,
                    volume=float(p.volume),
                    open_price=float(p.price_open),
                    open_time=datetime.fromtimestamp(p.time, tz=timezone.utc).replace(tzinfo=None),
                    stop_loss=float(p.sl),
                    take_profit=float(p.tp),
                    initial_sl=float(p.sl),
                    comment=str(p.comment),
                    magic=int(p.magic),
                    profit=float(p.profit),
                )
            )
        return positions

    def _resolve_filling_mode(self, symbol: str) -> int:
        mt5 = self._import_mt5()
        info = mt5.symbol_info(symbol)
        filling = getattr(info, "filling_mode", 0) if info else 0
        if filling & 1:
            return mt5.ORDER_FILLING_FOK
        if filling & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def open_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float,
        tp: float,
        magic: int,
        comment: str,
    ) -> Position:
        mt5 = self._import_mt5()
        bid, ask, t = self.get_tick(symbol)
        spec = self.get_symbol_spec(symbol)
        price = ask if side == OrderSide.BUY else bid
        order_type = mt5.ORDER_TYPE_BUY if side == OrderSide.BUY else mt5.ORDER_TYPE_SELL

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": round(price, spec.digits),
            "sl": round(sl, spec.digits),
            "tp": round(tp, spec.digits),
            "deviation": self.cfg.execution.deviation_points,
            "magic": magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._resolve_filling_mode(symbol),
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = mt5.last_error() if result is None else f"retcode={result.retcode} ({result.comment})"
            raise RuntimeError(f"MT5 order_send failed: {err}")

        return Position(
            ticket=int(result.order),
            symbol=symbol,
            side=side,
            volume=float(volume),
            open_price=float(result.price or price),
            open_time=t,
            stop_loss=round(sl, spec.digits),
            take_profit=round(tp, spec.digits),
            initial_sl=round(sl, spec.digits),
            comment=comment,
            magic=magic,
        )

    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        mt5 = self._import_mt5()
        pos_list = mt5.positions_get(ticket=ticket)
        if not pos_list:
            return False
        pos = pos_list[0]
        spec = self.get_symbol_spec(pos.symbol)
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": pos.symbol,
            "sl": round(sl, spec.digits),
            "tp": round(tp, spec.digits),
        }
        result = mt5.order_send(request)
        return result is not None and result.retcode == mt5.TRADE_RETCODE_DONE

    def get_closed_trade_for_position(self, pos: Position) -> Optional[ClosedTrade]:
        mt5 = self._import_mt5()
        from datetime import timedelta

        from_dt = pos.open_time - timedelta(minutes=5)
        to_dt = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)
        deals = mt5.history_deals_get(from_dt, to_dt, position=pos.ticket)
        if not deals:
            return None

        close_deals = [d for d in deals if int(getattr(d, "entry", 0)) in (1, 2)]  # DEAL_ENTRY_OUT / INOUT
        if not close_deals:
            return None
        deal = close_deals[-1]
        close_price = float(deal.price)
        pnl = round(float(deal.profit) + float(getattr(deal, "swap", 0.0)) + float(getattr(deal, "commission", 0.0)), 2)

        reason_code = getattr(deal, "reason", None)
        if reason_code == getattr(mt5, "DEAL_REASON_TP", -1):
            exit_reason = "TP"
        elif reason_code == getattr(mt5, "DEAL_REASON_SL", -1):
            if pos.moved_to_be and (
                (pos.side == OrderSide.BUY and close_price >= pos.open_price)
                or (pos.side == OrderSide.SELL and close_price <= pos.open_price)
            ):
                exit_reason = "BE"
            else:
                exit_reason = "SL"
        else:
            exit_reason = "CLOSED"

        diff = (close_price - pos.open_price) if pos.side == OrderSide.BUY else (pos.open_price - close_price)
        init_risk = abs(pos.open_price - pos.initial_sl)
        rr_realized = round(diff / max(init_risk, 1e-6), 2)

        return ClosedTrade(
            ticket=pos.ticket,
            symbol=pos.symbol,
            side=pos.side,
            volume=pos.volume,
            open_time=pos.open_time,
            close_time=datetime.fromtimestamp(deal.time, tz=timezone.utc).replace(tzinfo=None),
            open_price=pos.open_price,
            close_price=close_price,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            pnl=pnl,
            rr_realized=rr_realized,
            exit_reason=exit_reason,
            reason=pos.comment,
        )


class PaperBrokerClient(BrokerClient):
    """Realistic offline / dry-run paper broker for XAUUSD simulation and backtesting."""

    def __init__(
        self,
        symbol: str = "XAUUSD",
        initial_balance: float = 10000.0,
        spread_points: float = 0.25,
        slippage_points: float = 0.10,
    ) -> None:
        self.symbol = symbol
        self.balance = float(initial_balance)
        self.spread_points = float(spread_points)
        self.slippage_points = float(slippage_points)
        self.positions: list[Position] = []
        self.closed_trades: list[ClosedTrade] = []
        self._next_ticket = 1000
        self._current_bid = 2650.0
        self._current_time = datetime.now(timezone.utc).replace(tzinfo=None)
        self.spec = SymbolSpec(
            name=symbol,
            digits=2,
            point=0.01,
            tick_size=0.01,
            tick_value=1.0,       # 1.00 lot XAUUSD = 100 oz -> $0.01 tick = $1.00 per tick
            contract_size=100.0,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            stops_level=20,       # $0.20 minimum distance
            spread_points=int(round(spread_points / 0.01)),
        )
        self._rates_cache: dict[str, pd.DataFrame] = {}

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def set_market_state(
        self,
        bid: float,
        now: datetime,
        rates_by_tf: Optional[dict[str, pd.DataFrame]] = None,
    ) -> None:
        self._current_bid = float(bid)
        self._current_time = now
        if rates_by_tf is not None:
            self._rates_cache = rates_by_tf

    def get_symbol_spec(self, symbol: str) -> SymbolSpec:
        return self.spec

    def get_rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        df = self._rates_cache.get(timeframe)
        if df is None:
            raise RuntimeError(f"PaperBroker has no cached rates for {timeframe}")
        return df.tail(count).reset_index(drop=True)

    def get_tick(self, symbol: str) -> tuple[float, float, datetime]:
        bid = self._current_bid
        ask = round(bid + self.spread_points, self.spec.digits)
        return bid, ask, self._current_time

    def get_account_equity(self) -> float:
        unrealized = 0.0
        bid, ask, _ = self.get_tick(self.symbol)
        for p in self.positions:
            mark = bid if p.side == OrderSide.BUY else ask
            diff = (mark - p.open_price) if p.side == OrderSide.BUY else (p.open_price - mark)
            unrealized += (diff / self.spec.tick_size) * self.spec.tick_value * p.volume
        return round(self.balance + unrealized, 2)

    def get_open_positions(self, symbol: str, magic: int) -> list[Position]:
        return [p for p in self.positions if p.symbol == symbol]

    def open_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float,
        tp: float,
        magic: int,
        comment: str,
    ) -> Position:
        bid, ask, now = self.get_tick(symbol)
        fill = (
            ask + self.slippage_points
            if side == OrderSide.BUY
            else bid - self.slippage_points
        )
        fill = round(fill, self.spec.digits)
        self._next_ticket += 1
        pos = Position(
            ticket=self._next_ticket,
            symbol=symbol,
            side=side,
            volume=round(volume, 2),
            open_price=fill,
            open_time=now,
            stop_loss=round(sl, self.spec.digits),
            take_profit=round(tp, self.spec.digits),
            initial_sl=round(sl, self.spec.digits),
            comment=comment,
            magic=magic,
        )
        self.positions.append(pos)
        return pos

    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        for p in self.positions:
            if p.ticket == ticket:
                p.stop_loss = round(sl, self.spec.digits)
                p.take_profit = round(tp, self.spec.digits)
                if (p.side == OrderSide.BUY and p.stop_loss >= p.open_price) or (
                    p.side == OrderSide.SELL and p.stop_loss <= p.open_price
                ):
                    p.moved_to_be = True
                return True
        return False

    def get_closed_trade_for_position(self, pos: Position) -> Optional[ClosedTrade]:
        for t in reversed(self.closed_trades):
            if t.ticket == pos.ticket:
                return t
        return None

    def process_bar(self, bar_high: float, bar_low: float, bar_time: datetime, killzone: str = "") -> list[ClosedTrade]:
        """Simulate intrabar SL/TP fills conservatively (SL checked first if both hit)."""
        closed_now: list[ClosedTrade] = []
        remaining: list[Position] = []

        for pos in self.positions:
            exit_price: Optional[float] = None
            exit_reason = ""

            if pos.side == OrderSide.BUY:
                if bar_low <= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "BE" if pos.moved_to_be and pos.stop_loss >= pos.open_price else "SL"
                elif bar_high >= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "TP"
            else:
                ask_high = bar_high + self.spread_points
                ask_low = bar_low + self.spread_points
                if ask_high >= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "BE" if pos.moved_to_be and pos.stop_loss <= pos.open_price else "SL"
                elif ask_low <= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "TP"

            if exit_price is not None:
                diff = (
                    (exit_price - pos.open_price)
                    if pos.side == OrderSide.BUY
                    else (pos.open_price - exit_price)
                )
                pnl = round((diff / self.spec.tick_size) * self.spec.tick_value * pos.volume, 2)
                init_risk = abs(pos.open_price - pos.initial_sl)
                rr_realized = round(diff / max(init_risk, 1e-6), 2)
                self.balance = round(self.balance + pnl, 2)
                trade = ClosedTrade(
                    ticket=pos.ticket,
                    symbol=pos.symbol,
                    side=pos.side,
                    volume=pos.volume,
                    open_time=pos.open_time,
                    close_time=bar_time,
                    open_price=pos.open_price,
                    close_price=round(exit_price, self.spec.digits),
                    stop_loss=pos.stop_loss,
                    take_profit=pos.take_profit,
                    pnl=pnl,
                    rr_realized=rr_realized,
                    exit_reason=exit_reason,
                    killzone=killzone,
                    reason=pos.comment,
                )
                self.closed_trades.append(trade)
                closed_now.append(trade)
            else:
                remaining.append(pos)

        self.positions = remaining
        return closed_now


class RemoteMT5Client(BrokerClient):
    """Pure-Python HTTP client talking to the open-source MT5 Bridge Server (zero MT5 install needed on bot server)."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.base_url = cfg.remote_bridge.url.rstrip("/")
        self.api_key = cfg.remote_bridge.api_key
        self.timeout = cfg.remote_bridge.timeout_seconds

    def _request(self, method: str, path: str, params: Optional[dict] = None, body: Optional[dict] = None) -> dict:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, default=lambda o: o.isoformat() if isinstance(o, datetime) else getattr(o, "value", str(o))).encode("utf-8")

        req = Request(url, data=data, headers=headers, method=method)
        with urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def connect(self, max_attempts: int = 24, retry_delay_seconds: float = 5.0) -> None:
        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                res = self._request("GET", "/health")
                if res.get("status") == "ok":
                    return
                raise RuntimeError(f"Remote MT5 Bridge not ready: {res}")
            except Exception as exc:
                last_err = exc
                if attempt < max_attempts:
                    logger.info(
                        "Waiting for Remote MT5 Bridge at %s (attempt %d/%d): %s",
                        self.base_url,
                        attempt,
                        max_attempts,
                        exc,
                    )
                    time.sleep(retry_delay_seconds)
        raise RuntimeError(f"Remote MT5 Bridge health check failed after {max_attempts} attempts: {last_err}")

    def disconnect(self) -> None:
        return None

    def get_symbol_spec(self, symbol: str) -> SymbolSpec:
        d = self._request("GET", "/spec", params={"symbol": symbol})
        return SymbolSpec(
            name=str(d["name"]),
            digits=int(d["digits"]),
            point=float(d["point"]),
            tick_size=float(d["tick_size"]),
            tick_value=float(d["tick_value"]),
            contract_size=float(d["contract_size"]),
            volume_min=float(d["volume_min"]),
            volume_max=float(d["volume_max"]),
            volume_step=float(d["volume_step"]),
            stops_level=int(d["stops_level"]),
            spread_points=int(d.get("spread_points", 20)),
        )

    def get_rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        d = self._request("GET", "/rates", params={"symbol": symbol, "timeframe": timeframe, "count": count})
        df = pd.DataFrame(d.get("rates", []))
        if df.empty:
            raise RuntimeError(f"Remote bridge returned empty rates for {symbol} {timeframe}")
        df["time"] = pd.to_datetime(df["time"])
        if "tick_volume" not in df.columns:
            df["tick_volume"] = 100
        return df[["time", "open", "high", "low", "close", "tick_volume"]].copy()

    def get_tick(self, symbol: str) -> tuple[float, float, datetime]:
        d = self._request("GET", "/tick", params={"symbol": symbol})
        return float(d["bid"]), float(d["ask"]), datetime.fromisoformat(str(d["time"]))

    def get_account_equity(self) -> float:
        d = self._request("GET", "/equity")
        return float(d["equity"])

    def get_open_positions(self, symbol: str, magic: int) -> list[Position]:
        d = self._request("GET", "/positions", params={"symbol": symbol, "magic": magic})
        out: list[Position] = []
        for p in d.get("positions", []):
            out.append(
                Position(
                    ticket=int(p["ticket"]),
                    symbol=str(p["symbol"]),
                    side=OrderSide(str(p["side"]).upper()),
                    volume=float(p["volume"]),
                    open_price=float(p["open_price"]),
                    open_time=datetime.fromisoformat(str(p["open_time"])),
                    stop_loss=float(p["stop_loss"]),
                    take_profit=float(p["take_profit"]),
                    initial_sl=float(p["initial_sl"]),
                    comment=str(p.get("comment", "")),
                    magic=int(p.get("magic", 0)),
                    moved_to_be=bool(p.get("moved_to_be", False)),
                    profit=float(p.get("profit", 0.0)),
                )
            )
        return out

    def open_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float,
        tp: float,
        magic: int,
        comment: str,
    ) -> Position:
        p = self._request(
            "POST",
            "/order",
            body={
                "symbol": symbol,
                "side": side.value,
                "volume": volume,
                "sl": sl,
                "tp": tp,
                "magic": magic,
                "comment": comment,
            },
        )
        return Position(
            ticket=int(p["ticket"]),
            symbol=str(p["symbol"]),
            side=OrderSide(str(p["side"]).upper()),
            volume=float(p["volume"]),
            open_price=float(p["open_price"]),
            open_time=datetime.fromisoformat(str(p["open_time"])),
            stop_loss=float(p["stop_loss"]),
            take_profit=float(p["take_profit"]),
            initial_sl=float(p["initial_sl"]),
            comment=str(p.get("comment", "")),
            magic=int(p.get("magic", 0)),
        )

    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        d = self._request("POST", "/modify", body={"ticket": ticket, "sl": sl, "tp": tp})
        return bool(d.get("ok", False))

    def get_closed_trade_for_position(self, pos: Position) -> Optional[ClosedTrade]:
        d = self._request("POST", "/closed_trade", body=asdict(pos))
        ct = d.get("closed_trade")
        if not ct:
            return None
        return ClosedTrade(
            ticket=int(ct["ticket"]),
            symbol=str(ct["symbol"]),
            side=OrderSide(str(ct["side"]).upper()),
            volume=float(ct["volume"]),
            open_time=datetime.fromisoformat(str(ct["open_time"])),
            close_time=datetime.fromisoformat(str(ct["close_time"])),
            open_price=float(ct["open_price"]),
            close_price=float(ct["close_price"]),
            stop_loss=float(ct["stop_loss"]),
            take_profit=float(ct["take_profit"]),
            pnl=float(ct["pnl"]),
            rr_realized=float(ct["rr_realized"]),
            exit_reason=str(ct["exit_reason"]),
            killzone=str(ct.get("killzone", "")),
            reason=str(ct.get("reason", "")),
        )
