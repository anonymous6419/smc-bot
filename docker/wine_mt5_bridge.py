"""Standalone pure-stdlib + MetaTrader5 HTTP JSON bridge running inside Wine Python."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import threading
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import MetaTrader5 as mt5

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] wine-bridge: %(message)s")
logger = logging.getLogger("wine_mt5_bridge")


class WineMT5Backend:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.initialized = False
        self.login = int(os.getenv("MT5_LOGIN", "0") or 0)
        self.password = os.getenv("MT5_PASSWORD", "").strip()
        self.server = os.getenv("MT5_SERVER", "").strip()
        self.default_symbol = os.getenv("SYMBOL", "XAUUSD").strip() or "XAUUSD"
        self.deviation = int(os.getenv("MT5_DEVIATION", "30"))

    def ensure_connected(self, symbol: Optional[str] = None) -> None:
        if not self.initialized:
            kwargs: dict[str, Any] = {
                "path": os.getenv("MT5_EXE_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
            }
            if self.login and self.password and self.server:
                kwargs["login"] = self.login
                kwargs["password"] = self.password
                kwargs["server"] = self.server
            if not mt5.initialize(**kwargs):
                raise RuntimeError(f"mt5.initialize failed: {mt5.last_error()}")
            self.initialized = True
        sym = symbol or self.default_symbol
        if sym and not mt5.symbol_select(sym, True):
            raise RuntimeError(f"mt5.symbol_select({sym}) failed: {mt5.last_error()}")

    @staticmethod
    def _tf_map(tf: str) -> int:
        mapping = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }
        key = tf.upper()
        if key not in mapping:
            raise ValueError(f"Unsupported timeframe: {tf}")
        return mapping[key]

    def get_spec(self, symbol: str) -> dict[str, Any]:
        self.ensure_connected(symbol)
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"symbol_info({symbol}) failed: {mt5.last_error()}")
        return {
            "name": symbol,
            "digits": int(info.digits),
            "point": float(info.point),
            "tick_size": float(info.trade_tick_size or info.point),
            "tick_value": float(info.trade_tick_value or 1.0),
            "contract_size": float(info.trade_contract_size or 100.0),
            "volume_min": float(info.volume_min),
            "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step),
            "stops_level": int(info.trade_stops_level),
            "spread_points": int(info.spread),
        }

    def get_tick(self, symbol: str) -> dict[str, Any]:
        self.ensure_connected(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"symbol_info_tick({symbol}) failed: {mt5.last_error()}")
        t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
        return {"bid": float(tick.bid), "ask": float(tick.ask), "time": t.isoformat()}

    def get_rates(self, symbol: str, timeframe: str, count: int) -> dict[str, Any]:
        self.ensure_connected(symbol)
        rates = mt5.copy_rates_from_pos(symbol, self._tf_map(timeframe), 0, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"copy_rates_from_pos({symbol}, {timeframe}) failed: {mt5.last_error()}")
        records = []
        for r in rates:
            t = datetime.fromtimestamp(int(r["time"]), tz=timezone.utc).replace(tzinfo=None)
            records.append(
                {
                    "time": t.isoformat(),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "tick_volume": int(r["tick_volume"]),
                }
            )
        return {"rates": records}

    def get_equity(self) -> dict[str, Any]:
        self.ensure_connected()
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError(f"account_info failed: {mt5.last_error()}")
        return {"equity": float(acc.equity)}

    def get_positions(self, symbol: str, magic: int) -> dict[str, Any]:
        self.ensure_connected(symbol)
        raw = mt5.positions_get(symbol=symbol) or []
        out = []
        for p in raw:
            if magic and int(p.magic) != magic:
                continue
            side = "BUY" if int(p.type) == mt5.POSITION_TYPE_BUY else "SELL"
            t = datetime.fromtimestamp(int(p.time), tz=timezone.utc).replace(tzinfo=None)
            out.append(
                {
                    "ticket": int(p.ticket),
                    "symbol": str(p.symbol),
                    "side": side,
                    "volume": float(p.volume),
                    "open_price": float(p.price_open),
                    "open_time": t.isoformat(),
                    "stop_loss": float(p.sl),
                    "take_profit": float(p.tp),
                    "initial_sl": float(p.sl),
                    "comment": str(p.comment),
                    "magic": int(p.magic),
                    "profit": float(p.profit),
                }
            )
        return {"positions": out}

    def open_order(self, body: dict[str, Any]) -> dict[str, Any]:
        symbol = str(body["symbol"])
        side = str(body["side"]).upper()
        volume = float(body["volume"])
        sl = float(body["sl"])
        tp = float(body["tp"])
        magic = int(body.get("magic", 0))
        comment = str(body.get("comment", ""))[:31]

        self.ensure_connected(symbol)
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if info is None or tick is None:
            raise RuntimeError(f"Missing symbol/tick for {symbol}: {mt5.last_error()}")

        digits = int(info.digits)
        price = float(tick.ask if side == "BUY" else tick.bid)
        order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        filling = getattr(info, "filling_mode", 0)
        if filling & 1:
            fill_mode = mt5.ORDER_FILLING_FOK
        elif filling & 2:
            fill_mode = mt5.ORDER_FILLING_IOC
        else:
            fill_mode = mt5.ORDER_FILLING_RETURN

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": round(price, digits),
            "sl": round(sl, digits),
            "tp": round(tp, digits),
            "deviation": self.deviation,
            "magic": magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": fill_mode,
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            err = mt5.last_error() if res is None else f"retcode={res.retcode} ({res.comment})"
            raise RuntimeError(f"order_send failed: {err}")

        t = datetime.fromtimestamp(int(tick.time), tz=timezone.utc).replace(tzinfo=None)
        return {
            "ticket": int(res.order),
            "symbol": symbol,
            "side": side,
            "volume": volume,
            "open_price": float(res.price or price),
            "open_time": t.isoformat(),
            "stop_loss": round(sl, digits),
            "take_profit": round(tp, digits),
            "initial_sl": round(sl, digits),
            "comment": comment,
            "magic": magic,
        }

    def modify_position(self, body: dict[str, Any]) -> dict[str, Any]:
        ticket = int(body["ticket"])
        sl = float(body["sl"])
        tp = float(body["tp"])
        self.ensure_connected()
        pos_list = mt5.positions_get(ticket=ticket)
        if not pos_list:
            return {"ok": False}
        pos = pos_list[0]
        info = mt5.symbol_info(pos.symbol)
        digits = int(info.digits) if info else 2
        res = mt5.order_send(
            {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "symbol": pos.symbol,
                "sl": round(sl, digits),
                "tp": round(tp, digits),
            }
        )
        return {"ok": res is not None and res.retcode == mt5.TRADE_RETCODE_DONE}

    def get_closed_trade(self, body: dict[str, Any]) -> dict[str, Any]:
        ticket = int(body["ticket"])
        open_time = datetime.fromisoformat(str(body["open_time"]))
        self.ensure_connected()
        deals = mt5.history_deals_get(
            open_time - timedelta(minutes=5),
            datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1),
            position=ticket,
        )
        if not deals:
            return {"closed_trade": None}
        close_deals = [d for d in deals if int(getattr(d, "entry", 0)) in (1, 2)]
        if not close_deals:
            return {"closed_trade": None}

        deal = close_deals[-1]
        side = str(body["side"]).upper()
        open_price = float(body["open_price"])
        initial_sl = float(body["initial_sl"])
        close_price = float(deal.price)
        pnl = round(float(deal.profit) + float(getattr(deal, "swap", 0.0)) + float(getattr(deal, "commission", 0.0)), 2)

        reason_code = getattr(deal, "reason", None)
        if reason_code == getattr(mt5, "DEAL_REASON_TP", -1):
            exit_reason = "TP"
        elif reason_code == getattr(mt5, "DEAL_REASON_SL", -1):
            moved_to_be = bool(body.get("moved_to_be", False))
            if moved_to_be and ((side == "BUY" and close_price >= open_price) or (side == "SELL" and close_price <= open_price)):
                exit_reason = "BE"
            else:
                exit_reason = "SL"
        else:
            exit_reason = "CLOSED"

        diff = (close_price - open_price) if side == "BUY" else (open_price - close_price)
        rr = round(diff / max(abs(open_price - initial_sl), 1e-6), 2)
        close_time = datetime.fromtimestamp(int(deal.time), tz=timezone.utc).replace(tzinfo=None)
        return {
            "closed_trade": {
                "ticket": ticket,
                "symbol": str(body["symbol"]),
                "side": side,
                "volume": float(body["volume"]),
                "open_time": open_time.isoformat(),
                "close_time": close_time.isoformat(),
                "open_price": open_price,
                "close_price": close_price,
                "stop_loss": float(body["stop_loss"]),
                "take_profit": float(body["take_profit"]),
                "pnl": pnl,
                "rr_realized": rr,
                "exit_reason": exit_reason,
                "reason": str(body.get("comment", "")),
            }
        }


def run_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    backend = WineMT5Backend()
    api_key = os.getenv("REMOTE_BRIDGE_API_KEY", "").strip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _auth(self) -> bool:
            if not api_key:
                return True
            got = self.headers.get("X-API-Key", "")
            if not got or not hmac.compare_digest(got, api_key):
                self._send(401, {"error": "Unauthorized"})
                return False
            return True

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/health"):
                try:
                    with backend.lock:
                        backend.ensure_connected()
                    self._send(200, {"status": "ok", "mt5_initialized": True})
                except Exception as exc:
                    self._send(503, {"status": "starting", "error": str(exc)})
                return

            if not self._auth():
                return
            try:
                with backend.lock:
                    if parsed.path == "/spec":
                        self._send(200, backend.get_spec(qs.get("symbol", [backend.default_symbol])[0]))
                    elif parsed.path == "/tick":
                        self._send(200, backend.get_tick(qs.get("symbol", [backend.default_symbol])[0]))
                    elif parsed.path == "/rates":
                        self._send(
                            200,
                            backend.get_rates(
                                qs.get("symbol", [backend.default_symbol])[0],
                                qs.get("timeframe", ["M5"])[0],
                                int(qs.get("count", ["250"])[0]),
                            ),
                        )
                    elif parsed.path == "/equity":
                        self._send(200, backend.get_equity())
                    elif parsed.path == "/positions":
                        self._send(
                            200,
                            backend.get_positions(
                                qs.get("symbol", [backend.default_symbol])[0],
                                int(qs.get("magic", ["0"])[0]),
                            ),
                        )
                    else:
                        self._send(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.exception("GET %s error: %s", parsed.path, exc)
                self._send(500, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._auth():
                return
            parsed = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                with backend.lock:
                    if parsed.path == "/order":
                        self._send(200, backend.open_order(body))
                    elif parsed.path == "/modify":
                        self._send(200, backend.modify_position(body))
                    elif parsed.path == "/closed_trade":
                        self._send(200, backend.get_closed_trade(body))
                    else:
                        self._send(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.exception("POST %s error: %s", parsed.path, exc)
                self._send(500, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    logger.info("Wine MT5 HTTP Bridge listening on http://%s:%s", host, port)
    server.serve_forever()


if __name__ == "__main__":
    run_server(port=int(os.getenv("MT5_BRIDGE_PORT", "8000")))
