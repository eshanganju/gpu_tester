"""Threaded HTTP + Server-Sent Events (SSE) server for the GPU Telemetry & Stress Dashboard."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import signal
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gpu_telemetry import GPUCollector
from stress_engine import StressEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SSEBroker:
    """Fan-out broker for SSE clients so NVML is polled once per tick regardless of tab count."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: set[queue.Queue[str]] = set()

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=32)
        with self._lock:
            self._clients.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            self._clients.discard(q)

    def publish(self, event_name: str, payload: dict[str, Any]) -> None:
        data = f"event: {event_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
        with self._lock:
            dead: list[queue.Queue[str]] = []
            for q in self._clients:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    # Drop oldest if slow consumer
                    try:
                        q.get_nowait()
                        q.put_nowait(data)
                    except Exception:
                        dead.append(q)
            for q in dead:
                self._clients.discard(q)


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        collector: GPUCollector,
        engine: StressEngine,
        broker: SSEBroker,
    ):
        super().__init__(server_address, DashboardHandler)
        self.collector = collector
        self.engine = engine
        self.broker = broker


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request logs except errors
        pass

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1024 * 64))
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/info":
            srv: DashboardServer = self.server  # type: ignore[assignment]
            self._send_json(
                {
                    "gpu": srv.collector.get_static_info(),
                    "opencl": srv.engine.backend.device_info,
                    "catalog": srv.engine.get_catalog(),
                }
            )
            return

        if path == "/api/telemetry":
            srv = self.server  # type: ignore[assignment]
            self._send_json(
                {
                    "telemetry": srv.collector.get_latest(),
                    "history": srv.collector.get_history(),
                    "stress": srv.engine.get_status(),
                    "runs": srv.engine.get_history(),
                }
            )
            return

        if path == "/api/stress/status":
            srv = self.server  # type: ignore[assignment]
            self._send_json(
                {
                    "stress": srv.engine.get_status(),
                    "runs": srv.engine.get_history(),
                }
            )
            return

        if path == "/api/stream":
            self._handle_sse()
            return

        # Static file serving
        self._serve_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        srv: DashboardServer = self.server  # type: ignore[assignment]

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/stress/start":
            try:
                test_id = str(body.get("test_id", ""))
                intensity = int(body.get("intensity", 100))
                duration_s = int(body.get("duration_s", 60))
                vram_gb = float(body.get("vram_gb", 6.0))
                status = srv.engine.start_test(
                    test_id=test_id,
                    intensity=intensity,
                    duration_s=duration_s,
                    vram_gb=vram_gb,
                )
                self._send_json({"ok": True, "stress": status})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/stress/stop":
            status = srv.engine.stop_test(reason="user_stopped")
            self._send_json({"ok": True, "stress": status, "runs": srv.engine.get_history()})
            return

        if path == "/api/peaks/reset":
            peaks = srv.collector.reset_peaks()
            self._send_json({"ok": True, "peaks": peaks})
            return

        if path == "/api/config/safety":
            try:
                cutoff = srv.engine.set_thermal_cutoff(int(body.get("thermal_cutoff_c", 85)))
                self._send_json({"ok": True, "thermal_cutoff_c": cutoff})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)

    def _handle_sse(self) -> None:
        srv: DashboardServer = self.server  # type: ignore[assignment]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        q = srv.broker.subscribe()
        try:
            # Send immediate initial snapshot
            init_payload = {
                "telemetry": srv.collector.get_latest(),
                "stress": srv.engine.get_status(),
                "runs": srv.engine.get_history(),
            }
            init_msg = f"event: tick\ndata: {json.dumps(init_payload, separators=(',', ':'))}\n\n"
            self.wfile.write(init_msg.encode("utf-8"))
            self.wfile.flush()

            while True:
                try:
                    msg = q.get(timeout=15.0)
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            srv.broker.unsubscribe(q)

    def _serve_static(self, req_path: str) -> None:
        rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        try:
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
            return

        if not target.is_file():
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if not ctype:
            ctype = "application/octet-stream"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") or ctype.endswith("javascript") else ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Telemetry & Stress Test Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open dashboard in default browser")
    args = parser.parse_args()

    collector = GPUCollector(poll_interval=0.25, history_len=480)
    engine = StressEngine(collector, default_thermal_cutoff_c=85)
    broker = SSEBroker()

    def on_telemetry(sample: dict[str, Any]) -> None:
        broker.publish(
            "tick",
            {
                "telemetry": sample,
                "stress": engine.get_status(),
                "runs": engine.get_history(),
            },
        )

    collector.add_listener(on_telemetry)
    collector.start()

    server = DashboardServer((args.host, args.port), collector, engine, broker)
    url = f"http://{args.host}:{args.port}"
    gpu_info = collector.get_static_info()
    print(f"GPU Telemetry & Stress Dashboard")
    print(f"  GPU     : {gpu_info['name']} ({gpu_info['architecture']}, {gpu_info['sm_count']} SMs, {gpu_info['vram_total_gb']} GiB)")
    print(f"  Driver  : {gpu_info['driver_version']} | CUDA {gpu_info['cuda_version']} | VBIOS {gpu_info['vbios_version']}")
    print(f"  URL     : {url}")
    print(f"  Safety  : Auto thermal cutoff at 85°C (adjustable in UI)")
    print("Press Ctrl+C to stop.", flush=True)

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    def _shutdown(signum: int, frame: Any) -> None:
        print("\nShutting down cleanly...", flush=True)
        engine.stop_test(reason="server_shutdown")
        collector.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    finally:
        engine.stop_test(reason="server_shutdown")
        collector.stop()
        server.server_close()


if __name__ == "__main__":
    main()
