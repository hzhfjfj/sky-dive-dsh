"""Local HTTP bridge used by the DSH plugin.

The bridge is read-only with respect to voice commands: only the Voice Ring
runtime appends to the pending queue. The DSH client polls ``/pending`` and
may send DSH's final reply to ``/reply`` for TTS playback.

Endpoints (bound to 127.0.0.1 by default):
  GET  /status          runtime/queue status
  GET  /pending?since=N pending voice commands with id > N
  POST /reply           {"text": "..."} -> speak a DSH final reply
  POST /warmup          {"enabled": true|false} -> toggle warm-up
  OPTIONS *             CORS preflight for the DSH Web page
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from . import __version__

LOGGER = logging.getLogger("voice_ring.dsh_bridge")
MAX_PENDING = 256
MAX_REPLY_BYTES = 200_000
MAX_CLIENT_EVENT_BYTES = 16_000


class _BridgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self) -> None:
        # On Windows SO_REUSEADDR can let a second process bind the same port;
        # the bridge must be exclusive so the DSH plugin cannot spawn a second
        # Voice Ring beside an already running bridge.
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive is not None:
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
            except OSError:
                pass
        super().server_bind()


class DshBridge:
    def __init__(
        self,
        port: int = 8765,
        *,
        host: str = "127.0.0.1",
        on_reply: Callable[[str], None] | None = None,
        status_provider: Callable[[], dict] | None = None,
        on_warmup: Callable[[bool], dict] | None = None,
    ) -> None:
        self.host = host
        self._requested_port = int(port)
        self._port = int(port)
        self._on_reply = on_reply
        self._status_provider = status_provider
        self._on_warmup = on_warmup
        self._lock = threading.RLock()
        self._lines: list[dict] = []
        self._last = 0
        self._pending_polls = 0
        self._last_pending_at = 0
        self._last_pending_origin = ""
        self._reply_posts = 0
        self._last_reply_at = 0
        self._last_reply_text = ""
        self._client_events = 0
        self._last_client_event: dict | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._active = False
        self.last_error = ""

    @property
    def active(self) -> bool:
        return self._active

    @property
    def port(self) -> int:
        return self._port

    @property
    def last(self) -> int:
        with self._lock:
            return self._last

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> tuple[bool, str]:
        if self._server is not None:
            return True, "DSH bridge already running"
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            server_version = f"VoiceRingDshBridge/{__version__}"

            def log_message(self, fmt, *args):  # noqa: A003
                LOGGER.debug("dsh bridge: " + fmt, *args)

            def _origin_allowed(self, origin: str) -> bool:
                if not origin:
                    return False
                try:
                    parsed = urlsplit(origin)
                except ValueError:
                    return False
                # The Web profile is served over loopback HTTP. The Desktop app
                # loads its renderer from the trusted custom dsh-app scheme, so
                # that origin must be accepted too.
                if parsed.scheme == "dsh-app":
                    return True
                return parsed.scheme in ("http", "https") and parsed.hostname in (
                    "127.0.0.1",
                    "localhost",
                    "::1",
                )

            def _cors(self) -> None:
                origin = self.headers.get("Origin", "")
                if self._origin_allowed(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header(
                    "Access-Control-Allow-Private-Network", "true"
                )

            def _json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self._cors()
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self):  # noqa: N802
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self._cors()
                self.end_headers()

            def do_GET(self):  # noqa: N802
                parsed = urlsplit(self.path)
                if parsed.path == "/status":
                    self._json(200, bridge.status())
                    return
                if parsed.path == "/pending":
                    bridge.note_pending(self.headers.get("Origin", ""))
                    query = parse_qs(parsed.query)
                    since_raw = (query.get("since") or ["0"])[0]
                    try:
                        since = int(since_raw)
                    except (TypeError, ValueError):
                        since = 0
                    self._json(200, bridge.pending(since))
                    return
                self._json(404, {"ok": False, "error": "not found"})

            def do_POST(self):  # noqa: N802
                parsed = urlsplit(self.path)
                if parsed.path == "/client-event":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        length = 0
                    if length <= 0 or length > MAX_CLIENT_EVENT_BYTES:
                        self._json(413, {"ok": False, "error": "body too large or missing"})
                        return
                    try:
                        event = json.loads(self.rfile.read(length).decode("utf-8"))
                    except Exception as exc:  # noqa: BLE001
                        self._json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                        return
                    if not isinstance(event, dict):
                        self._json(400, {"ok": False, "error": "event must be an object"})
                        return
                    bridge.note_client_event(event)
                    self._json(200, {"ok": True})
                    return
                if parsed.path == "/warmup":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        length = 0
                    if length <= 0 or length > MAX_CLIENT_EVENT_BYTES:
                        self._json(
                            413, {"ok": False, "error": "body too large or missing"}
                        )
                        return
                    try:
                        payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    except Exception as exc:  # noqa: BLE001
                        self._json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                        return
                    if (
                        not isinstance(payload, dict)
                        or not isinstance(payload.get("enabled"), bool)
                    ):
                        self._json(
                            400,
                            {"ok": False, "error": "enabled must be true or false"},
                        )
                        return
                    result = bridge.set_warmup_enabled(payload["enabled"])
                    self._json(200 if result.get("ok") else 503, result)
                    return
                if parsed.path != "/reply":
                    self._json(404, {"ok": False, "error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > MAX_REPLY_BYTES:
                    self._json(413, {"ok": False, "error": "body too large or missing"})
                    return
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception as exc:  # noqa: BLE001
                    self._json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                    return
                text = str(payload.get("text", "")).strip() if isinstance(payload, dict) else ""
                if not text:
                    self._json(400, {"ok": False, "error": "text is required"})
                    return
                try:
                    bridge.note_reply(text)
                    if bridge._on_reply is not None:
                        bridge._on_reply(text)
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"ok": False, "error": str(exc)})
                    return
                self._json(200, {"ok": True})

        try:
            server = _BridgeServer((self.host, self._requested_port), Handler)
        except OSError as exc:
            self.last_error = f"DSH bridge 启动失败（{self.host}:{self._requested_port}）：{exc}"
            LOGGER.warning(self.last_error)
            return False, self.last_error
        self._port = int(server.server_address[1])
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="voice-ring-dsh-bridge",
            daemon=True,
        )
        self._thread.start()
        self._active = True
        self.last_error = ""
        LOGGER.info("DSH bridge listening on http://%s:%s", self.host, self._port)
        return True, f"http://{self.host}:{self._port}"

    def stop(self) -> None:
        server, self._server = self._server, None
        thread, self._thread = self._thread, None
        self._active = False
        if server is not None:
            try:
                server.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                server.server_close()
            except Exception:  # noqa: BLE001
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    # ------------------------------------------------------------------ queue
    def publish(self, text: str) -> int | None:
        """Append one recognized command. Only the Voice Ring runtime calls this."""
        value = (text or "").strip()
        if not value:
            return None
        with self._lock:
            self._last += 1
            line = {
                "i": self._last,
                "text": value,
                "ts": int(time.time() * 1000),
            }
            self._lines.append(line)
            if len(self._lines) > MAX_PENDING:
                del self._lines[: len(self._lines) - MAX_PENDING]
            return self._last

    def pending(self, since: int = 0) -> dict:
        with self._lock:
            return {
                "ok": True,
                "last": self._last,
                "lines": [dict(line) for line in self._lines if line["i"] > since],
            }

    def note_pending(self, origin: str = "") -> None:
        with self._lock:
            self._pending_polls += 1
            self._last_pending_at = int(time.time() * 1000)
            self._last_pending_origin = origin

    def set_warmup_enabled(self, enabled: bool) -> dict:
        if self._on_warmup is None:
            return {"ok": False, "error": "暖场控制未接入"}
        try:
            result = self._on_warmup(bool(enabled))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        if isinstance(result, dict):
            return result
        return {"ok": True, "enabled": bool(enabled)}

    def note_reply(self, text: str = "") -> None:
        with self._lock:
            self._reply_posts += 1
            self._last_reply_at = int(time.time() * 1000)
            self._last_reply_text = (text or "")[-1000:]

    def note_client_event(self, event: dict) -> None:
        kind = str(event.get("kind", "")).strip()[:80]
        if not kind:
            return
        detail = event.get("detail")
        if not isinstance(detail, (dict, list, str, int, float, bool, type(None))):
            detail = str(detail)
        with self._lock:
            self._client_events += 1
            self._last_client_event = {
                "kind": kind,
                "detail": detail,
                "ts": int(time.time() * 1000),
            }

    def status(self) -> dict:
        base: dict = {
            "ok": True,
            "name": "voice-ring",
            "version": __version__,
            "bridge": "dsh",
        }
        if self._status_provider is not None:
            try:
                extra = self._status_provider()
                if isinstance(extra, dict):
                    base.update(extra)
            except Exception as exc:  # noqa: BLE001
                base["status_error"] = str(exc)
        with self._lock:
            base["last"] = self._last
            base["queued"] = len(self._lines)
            base["pending_polls"] = self._pending_polls
            base["last_pending_at"] = self._last_pending_at
            base["last_pending_origin"] = self._last_pending_origin
            base["reply_posts"] = self._reply_posts
            base["last_reply_at"] = self._last_reply_at
            base["last_reply_text"] = self._last_reply_text
            base["client_events"] = self._client_events
            base["last_client_event"] = self._last_client_event
        return base
