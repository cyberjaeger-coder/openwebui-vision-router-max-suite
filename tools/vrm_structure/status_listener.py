"""The Vision Service's second address: read only, for monitors on other machines, one key per client.

The service itself answers on 127.0.0.1 only and has no login, so nothing on the network can reach it. A monitor on another
machine (the SAMPO cockpit, say) still has to see whether it is alive and what it is doing. This module opens one more listener,
off until VRM_STATUS_HOST is set, which serves two paths and nothing else:

    GET /health     the JSON of the loopback address
    GET /status     the JSON of the loopback address (counts, queue, timings, size of the store; never image data or text)

Every request needs a client key, ``Authorization: Bearer <key>``. There is no way to analyse, change or stop anything through this
address: GET only, two paths. Keys are made per client with ``python3 -m vrm_structure.clients add NAME``; only the SHA-256 of a key
is kept, in VRM_STATUS_CLIENTS (default /etc/vrm-vision/status-clients, one ``name sha256`` per line). The file is read again when
it changes, so a client can be added or taken away without a restart. Requests are not logged one by one: refusals are counted
(and noted at most once a minute, with the count only) and a client address that is refused 30 times in a minute is answered 429
for the rest of that minute. Keys are never logged or kept.
"""

import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger("vrm_structure")

DEFAULT_CLIENTS = "/etc/vrm-vision/status-clients"
DEFAULT_PORT = 8792
FAIL_LIMIT = 30  # refused requests per client address and minute; the rest of that minute is answered 429
BIND_RETRY_S = 30  # the address may not exist yet when the service starts (network not up): try again
NOTE_EVERY_S = 60  # at most one log line about refusals per this long
MAX_KEY_CHARS = 200

NAME_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def digest(key: str) -> str:
    """What is kept of a key: its SHA-256 as 64 hex digits."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def parse_clients(text: str) -> Dict[str, str]:
    """``name sha256`` per line, # starts a comment; lines that do not fit are ignored."""
    table: Dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) == 2 and NAME_OK.match(parts[0]) and _DIGEST.match(parts[1]):
            table[parts[0]] = parts[1]
    return table


class Clients:
    """The clients file, read again whenever it changes. A missing file means no clients."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._sig: Optional[Tuple[int, int]] = None
        self._table: Dict[str, str] = {}
        self._lock = threading.Lock()

    def table(self) -> Dict[str, str]:
        try:
            st = os.stat(self.path)
            sig: Optional[Tuple[int, int]] = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        with self._lock:
            if sig != self._sig:
                table: Dict[str, str] = {}
                if sig is not None:
                    try:
                        with open(self.path, "r", encoding="utf-8") as fh:
                            table = parse_clients(fh.read())
                    except (OSError, UnicodeDecodeError):
                        table = {}
                self._table, self._sig = table, sig
            return dict(self._table)

    def check(self, key: str) -> Optional[str]:
        """The name of the client this key belongs to, or None. Every stored digest is compared, so the time taken tells nothing."""
        want = digest(key)
        found = None
        for name, have in self.table().items():
            if hmac.compare_digest(have, want):
                found = name
        return found


def bearer(header: Optional[str]) -> Optional[str]:
    """The key of ``Authorization: Bearer <key>``, or None."""
    parts = (header or "").strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    key = parts[1].strip()
    return key if 0 < len(key) <= MAX_KEY_CHARS else None


class Listener:
    """The read-only server. ``health`` and ``status`` return the JSON payloads, ``count(name)`` adds one to a counter."""

    def __init__(
        self,
        host: str,
        port: int,
        clients: Clients,
        health: Callable[[], Dict[str, Any]],
        status: Callable[[], Dict[str, Any]],
        count: Callable[[str], None] = lambda name: None,
    ) -> None:
        self.host, self.port, self.clients = host, port, clients
        self.health, self.status, self.count = health, status, count
        self.clock: Callable[[], float] = time.time  # a test can set its own
        self.server: Optional[ThreadingHTTPServer] = None
        self.bound = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._fails: Dict[str, List[int]] = (
            {}
        )  # client address -> [minute, refused so far in it]
        self._refused_unreported = 0
        self._noted_at = 0.0

    # ------------------------------------------------------------------ refusals
    def _blocked(self, ip: str) -> bool:
        minute = int(self.clock() // 60)
        with self._lock:
            f = self._fails.get(ip)
            return bool(f and f[0] == minute and f[1] >= FAIL_LIMIT)

    def _refused(self, ip: str) -> None:
        now = self.clock()
        minute = int(now // 60)
        with self._lock:
            if len(self._fails) > 512:
                self._fails = {k: v for k, v in self._fails.items() if v[0] == minute}
            f = self._fails.get(ip)
            if not f or f[0] != minute:
                f = self._fails[ip] = [minute, 0]
            f[1] += 1
            self._refused_unreported += 1
            note = now - self._noted_at >= NOTE_EVERY_S
            n = self._refused_unreported
            if note:
                self._noted_at, self._refused_unreported = now, 0
        self.count("status_refused")
        if note:
            log.warning(
                "vrm-vision: status address: %d request(s) refused since the last note (no key, or a key no client has)",
                n,
            )

    # ------------------------------------------------------------------ the server
    def _handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "vrm-vision-status/1"
            timeout = 10  # seconds a connection may sit idle

            def log_message(self, fmt, *args):  # no access log
                pass

            def _send(
                self, code: int, payload: Any, extra: Optional[Dict[str, str]] = None
            ) -> None:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                ip = self.client_address[0]
                if owner._blocked(ip):
                    self._send(
                        429,
                        {"error": "too many refused requests; try again in a minute"},
                        {"Retry-After": "60"},
                    )
                    return
                key = bearer(self.headers.get("Authorization"))
                if key is None or owner.clients.check(key) is None:
                    owner._refused(ip)
                    self._send(
                        401,
                        {"error": "a client key is needed"},
                        {"WWW-Authenticate": "Bearer"},
                    )
                    return
                path = self.path.split("?")[0]
                if path == "/health":
                    payload = owner.health()
                elif path == "/status":
                    payload = owner.status()
                else:
                    self._send(404, {"error": "not found"})
                    return
                owner.count("status_requests")
                self._send(200, payload)

            def _not_allowed(self):
                self._send(
                    405,
                    {"error": "read only: GET /health and GET /status"},
                    {"Allow": "GET"},
                )

            do_POST = do_PUT = do_DELETE = do_PATCH = _not_allowed

        return Handler

    def make_server(self) -> ThreadingHTTPServer:
        return ThreadingHTTPServer((self.host, self.port), self._handler())

    def address(self) -> Tuple[str, int]:
        """(host, port) actually in use (the port is the real one when 0 was asked for); needs the server to be bound."""
        assert self.server is not None
        host, port = self.server.server_address[:2]
        return str(host), int(port)

    def serve(self) -> None:
        """Bind (trying again every BIND_RETRY_S while the address is not there) and serve until stop()."""
        warned = False
        while not self._stop.is_set():
            try:
                srv = self.make_server()
            except OSError as e:
                if not warned:
                    log.warning(
                        "vrm-vision: status address %s:%d cannot be opened (%s); trying again every %d s",
                        self.host,
                        self.port,
                        type(e).__name__,
                        BIND_RETRY_S,
                    )
                    warned = True
                self._stop.wait(BIND_RETRY_S)
                continue
            self.server = srv
            log.info(
                "vrm-vision: status address on %s:%d (read only, %d client key(s))",
                self.host,
                srv.server_address[1],
                len(self.clients.table()),
            )
            self.bound.set()  # the socket has been listening since the server was made; requests wait in its queue
            try:
                srv.serve_forever()
            finally:
                srv.server_close()
            return

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.serve, name="vrm-status", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self._stop.set()
        if self.server is not None:
            self.server.shutdown()
