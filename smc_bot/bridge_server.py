"""Open-source self-hosted HTTP JSON bridge server for MetaTrader 5."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from smc_bot.models import OrderSide, Position
from smc_bot.mt5_client import BrokerClient

logger = logging.getLogger("smc_bot.bridge")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, "value"):
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def create_bridge_server(
    broker: BrokerClient,
    host: str = "127.0.0.1",
    port: int = 8000,
    api_key: str = "",
) -> ThreadingHTTPServer:
    """Create a thread-safe HTTP JSON bridge wrapping any BrokerClient."""
    broker_lock = threading.Lock()

    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("Bridge HTTP: " + format, *args)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, default=_json_default).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            provided = self.headers.get("X-API-Key", "")
            if not provided or not hmac.compare_digest(provided, api_key):
                self._send_json(401, {"error": "Unauthorized"})
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                self._send_json(
                    200,
                    {
                        "service": "SMC Open-Source MT5 Bridge",
                        "status": "ok",
                        "endpoints": [
                            "/health",
                            "/spec",
                            "/tick",
                            "/rates",
                            "/equity",
                            "/positions",
                            "/order",
                            "/modify",
                            "/closed_trade",
                        ],
                    },
                )
                return

            if parsed.path == "/health":
                self._send_json(200, {"status": "ok"})
                return

            if not self._check_auth():
                return

            try:
                with broker_lock:
                    if parsed.path == "/spec":
                        symbol = qs.get("symbol", ["XAUUSD"])[0]
                        self._send_json(200, asdict(broker.get_symbol_spec(symbol)))
                    elif parsed.path == "/tick":
                        symbol = qs.get("symbol", ["XAUUSD"])[0]
                        bid, ask, t = broker.get_tick(symbol)
                        self._send_json(200, {"bid": bid, "ask": ask, "time": t.isoformat()})
                    elif parsed.path == "/rates":
                        symbol = qs.get("symbol", ["XAUUSD"])[0]
                        tf = qs.get("timeframe", ["M5"])[0]
                        count = int(qs.get("count", ["250"])[0])
                        df = broker.get_rates(symbol, tf, count)
                        records = []
                        for row in df.to_dict(orient="records"):
                            row["time"] = (
                                row["time"].isoformat()
                                if hasattr(row["time"], "isoformat")
                                else str(row["time"])
                            )
                            records.append(row)
                        self._send_json(200, {"rates": records})
                    elif parsed.path == "/equity":
                        self._send_json(200, {"equity": broker.get_account_equity()})
                    elif parsed.path == "/positions":
                        symbol = qs.get("symbol", ["XAUUSD"])[0]
                        magic = int(qs.get("magic", ["0"])[0])
                        positions = [asdict(p) for p in broker.get_open_positions(symbol, magic)]
                        self._send_json(200, {"positions": positions})
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.exception("Bridge GET %s failed: %s", parsed.path, exc)
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            parsed = urlparse(self.path)
            try:
                body = self._read_json_body()
                with broker_lock:
                    if parsed.path == "/order":
                        pos = broker.open_order(
                            symbol=str(body["symbol"]),
                            side=OrderSide(str(body["side"]).upper()),
                            volume=float(body["volume"]),
                            sl=float(body["sl"]),
                            tp=float(body["tp"]),
                            magic=int(body.get("magic", 0)),
                            comment=str(body.get("comment", "")),
                        )
                        self._send_json(200, asdict(pos))
                    elif parsed.path == "/modify":
                        ok = broker.modify_position(
                            ticket=int(body["ticket"]),
                            sl=float(body["sl"]),
                            tp=float(body["tp"]),
                        )
                        self._send_json(200, {"ok": bool(ok)})
                    elif parsed.path == "/closed_trade":
                        pos = Position(
                            ticket=int(body["ticket"]),
                            symbol=str(body["symbol"]),
                            side=OrderSide(str(body["side"]).upper()),
                            volume=float(body["volume"]),
                            open_price=float(body["open_price"]),
                            open_time=datetime.fromisoformat(str(body["open_time"])),
                            stop_loss=float(body["stop_loss"]),
                            take_profit=float(body["take_profit"]),
                            initial_sl=float(body["initial_sl"]),
                            comment=str(body.get("comment", "")),
                            magic=int(body.get("magic", 0)),
                            moved_to_be=bool(body.get("moved_to_be", False)),
                        )
                        closed = broker.get_closed_trade_for_position(pos)
                        self._send_json(200, {"closed_trade": asdict(closed) if closed else None})
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.exception("Bridge POST %s failed: %s", parsed.path, exc)
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), BridgeHandler)


def serve_bridge(
    broker: BrokerClient,
    host: str = "0.0.0.0",
    port: int = 8000,
    api_key: str = "",
) -> None:
    """Connect broker and serve the open-source MT5 HTTP bridge until interrupted."""
    if not api_key:
        logger.warning("REMOTE_BRIDGE_API_KEY is empty! Set a strong API key before exposing beyond localhost.")
    broker.connect()
    server = create_bridge_server(broker, host=host, port=port, api_key=api_key)
    logger.info("Open-source MT5 Bridge listening on http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down MT5 Bridge...")
    finally:
        server.server_close()
        broker.disconnect()
