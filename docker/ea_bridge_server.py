"""Linux-native HTTP JSON bridge communicating with SMCBridgeEA via MQL5/Files atomic IPC."""

from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] ea-bridge: %(message)s")
logger = logging.getLogger("ea_bridge")

DEFAULT_FILES_DIR = "/config/.wine/drive_c/Program Files/MetaTrader 5/MQL5/Files"


class FileIPCEABridge:
    def __init__(self, files_dir: str | Path) -> None:
        self.files_dir = Path(files_dir)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.cmd_lock = threading.Lock()
        self.cmd_seq = int(time.time() * 10) % 1000000

    def read_heartbeat(self) -> Optional[dict[str, Any]]:
        hb_path = self.files_dir / "smc_heartbeat.json"
        if not hb_path.exists():
            return None
        age = time.time() - hb_path.stat().st_mtime
        if age > 15.0:
            return None
        try:
            data = json.loads(hb_path.read_text(encoding="utf-8", errors="replace"))
            if float(data.get("bid", 0.0)) <= 0:
                return None
            return data
        except Exception:
            return None

    def read_rates(self, timeframe: str) -> Optional[list[dict[str, Any]]]:
        tf = timeframe.upper()
        p = self.files_dir / f"smc_rates_{tf}.json"
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return list(data.get("rates", []))
        except Exception:
            return None

    def run_command(self, action_line: str, timeout: float = 12.0) -> dict[str, Any]:
        with self.cmd_lock:
            self.cmd_seq += 1
            cmd_id = str(self.cmd_seq)
            cmd_path = self.files_dir / "smc_cmd.txt"
            tmp_path = self.files_dir / "smc_cmd.tmp"
            res_path = self.files_dir / f"smc_res_{cmd_id}.json"

            # Wait briefly if a previous command file wasn't consumed yet
            wait_prev = time.monotonic() + 3.0
            while cmd_path.exists() and time.monotonic() < wait_prev:
                time.sleep(0.05)

            tmp_path.write_text(f"CMD|{cmd_id}|{action_line}\n", encoding="utf-8")
            os.replace(tmp_path, cmd_path)

            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if res_path.exists():
                    try:
                        data = json.loads(res_path.read_text(encoding="utf-8", errors="replace"))
                        res_path.unlink(missing_ok=True)
                        return data
                    except Exception:
                        pass
                time.sleep(0.05)
            raise TimeoutError(f"Timed out waiting for SMCBridgeEA response to CMD {cmd_id}")


def run_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    files_dir = os.getenv("MT5_FILES_DIR", DEFAULT_FILES_DIR)
    bridge = FileIPCEABridge(files_dir)
    api_key = os.getenv("REMOTE_BRIDGE_API_KEY", "").strip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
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
                self._send_json(401, {"error": "Unauthorized"})
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8", errors="replace"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/health"):
                hb = bridge.read_heartbeat()
                if hb:
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "ea_connected": True,
                            "symbol": hb.get("symbol"),
                            "bid": hb.get("bid"),
                            "equity": hb.get("equity"),
                        },
                    )
                else:
                    self._send_json(503, {"status": "waiting_for_ea", "ea_connected": False})
                return

            if not self._auth():
                return

            try:
                if parsed.path == "/spec":
                    hb = bridge.read_heartbeat()
                    if not hb or not hb.get("spec"):
                        raise RuntimeError("Waiting for EA symbol spec")
                    self._send_json(200, hb["spec"])
                elif parsed.path == "/tick":
                    hb = bridge.read_heartbeat()
                    if not hb:
                        raise RuntimeError("Waiting for EA tick")
                    self._send_json(200, {"bid": hb["bid"], "ask": hb["ask"], "time": hb["time"]})
                elif parsed.path == "/equity":
                    hb = bridge.read_heartbeat()
                    if not hb:
                        raise RuntimeError("Waiting for EA equity")
                    self._send_json(200, {"equity": hb["equity"]})
                elif parsed.path == "/positions":
                    hb = bridge.read_heartbeat()
                    if not hb:
                        raise RuntimeError("Waiting for EA positions")
                    ea_sym = hb["symbol"]
                    sym = qs.get("symbol", [ea_sym])[0]
                    magic = int(qs.get("magic", ["0"])[0])
                    pos_list = [
                        p
                        for p in hb.get("positions", [])
                        if p["symbol"] in (sym, ea_sym) and (not magic or int(p.get("magic", 0)) == magic)
                    ]
                    self._send_json(200, {"positions": pos_list})
                elif parsed.path == "/rates":
                    hb = bridge.read_heartbeat()
                    ea_sym = hb["symbol"] if hb else "XAUUSD"
                    sym = qs.get("symbol", [ea_sym])[0]
                    tf = qs.get("timeframe", ["M5"])[0].upper()
                    count = int(qs.get("count", ["250"])[0])
                    bars = bridge.read_rates(tf)
                    if not bars or len(bars) < count:
                        res = bridge.run_command(f"RATES|{ea_sym}|{tf}|{count}", timeout=15.0)
                        if res.get("ok"):
                            bars = bridge.read_rates(tf) or []
                        elif not bars:
                            raise RuntimeError(f"EA failed to supply rates for {ea_sym} {tf}")
                    self._send_json(200, {"rates": bars[-count:]})
                else:
                    self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.warning("GET %s error: %s", parsed.path, exc)
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._auth():
                return
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/order":
                    hb = bridge.read_heartbeat()
                    sym = str(hb["symbol"] if hb else body["symbol"])
                    side = str(body["side"]).upper()
                    vol = float(body["volume"])
                    sl = float(body["sl"])
                    tp = float(body["tp"])
                    magic = int(body.get("magic", 0))
                    comment = str(body.get("comment", "")).replace("|", "_")[:31]
                    res = bridge.run_command(
                        f"ORDER|{sym}|{side}|{vol:.4f}|{sl:.5f}|{tp:.5f}|{magic}|{comment}",
                        timeout=15.0,
                    )
                    if not res.get("ok"):
                        raise RuntimeError(f"EA order failed: retcode={res.get('retcode')} ({res.get('error')})")
                    self._send_json(200, res)
                elif parsed.path == "/modify":
                    ticket = int(body["ticket"])
                    sl = float(body["sl"])
                    tp = float(body["tp"])
                    res = bridge.run_command(f"MODIFY|{ticket}|{sl:.5f}|{tp:.5f}", timeout=10.0)
                    self._send_json(200, {"ok": bool(res.get("ok", False))})
                elif parsed.path == "/closed_trade":
                    ticket = int(body["ticket"])
                    res = bridge.run_command(f"CLOSED|{ticket}", timeout=10.0)
                    ct = res.get("closed_trade")
                    if not ct:
                        self._send_json(200, {"closed_trade": None})
                        return
                    open_price = float(body["open_price"])
                    initial_sl = float(body["initial_sl"])
                    close_price = float(ct["close_price"])
                    side = str(body["side"]).upper()
                    diff = (close_price - open_price) if side == "BUY" else (open_price - close_price)
                    rr = round(diff / max(abs(open_price - initial_sl), 1e-6), 2)
                    exit_reason = str(ct["exit_reason"])
                    if exit_reason == "SL" and body.get("moved_to_be"):
                        if (side == "BUY" and close_price >= open_price) or (side == "SELL" and close_price <= open_price):
                            exit_reason = "BE"
                    self._send_json(
                        200,
                        {
                            "closed_trade": {
                                "ticket": ticket,
                                "symbol": str(body["symbol"]),
                                "side": side,
                                "volume": float(body["volume"]),
                                "open_time": str(body["open_time"]),
                                "close_time": str(ct["close_time"]),
                                "open_price": open_price,
                                "close_price": close_price,
                                "stop_loss": float(body["stop_loss"]),
                                "take_profit": float(body["take_profit"]),
                                "pnl": float(ct["pnl"]),
                                "rr_realized": rr,
                                "exit_reason": exit_reason,
                                "reason": str(body.get("comment", "")),
                            }
                        },
                    )
                else:
                    self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})
            except Exception as exc:
                logger.exception("POST %s error: %s", parsed.path, exc)
                self._send_json(500, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    logger.info("Open-source File-IPC EA MT5 Bridge listening on http://%s:%s (dir=%s)", host, port, files_dir)
    server.serve_forever()


if __name__ == "__main__":
    run_server(port=int(os.getenv("MT5_BRIDGE_PORT", "8000")))
