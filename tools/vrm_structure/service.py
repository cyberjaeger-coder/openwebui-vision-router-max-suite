"""The Vision Service: everything the Vision Router filter can hand off, in one small local HTTP service.

    python3 -m vrm_structure.service                      # 127.0.0.1:8791   (install.sh sets it up as a systemd unit)

    GET  /health      -> {"ok", "service": "vrm-vision", "protocol": 2, "version", "features": ["structure", "analyze"]}
    GET  /status      -> counts, queue, timings, size of the stored-analysis file (JSON)        GET / -> the same as a page
    POST /analyze     {"image_b64", "crops": N}
                      -> {"report", "figures": [{"id", "bbox", "facts", "png_b64"}], "n_figures", "size"}
                      pixel analysis only (protocol 1; used by filters older than 0.6.0)
    POST /v1/analyze  {"image_b64", "question", "valves": {...the filter's valves...}}
                      -> JSON lines: {"status": "..."} while it works, then {"block": {...}, "cached": bool, "ms": N}
                         or {"error": "..."}; the block is exactly what the filter would have made itself

`/v1/analyze` runs the filter's own analysis code (see engine.py) with the pixel analysis, the cut-out drawings, the
vision model calls and the stored analyses all in this one process. The vision backend (Ollama-compatible) is taken
from the valves the filter sends, so the service has nothing to configure.

Safety: it listens on 127.0.0.1 by default (run it on the machine that runs Open WebUI) and, while it does, refuses requests
whose Host header is not a loopback name. There is no login: start it on another address (VRM_HOST) only on a network you
trust. It logs counts and timings only, never image data, text or questions.
One pixel analysis runs at a time; analyses of whole images queue (VRM_MAX_CONCURRENT, default 1: the vision model on
a CPU takes one at a time anyway).

For a monitor on another machine there is a second, read-only address (VRM_STATUS_HOST, off by default): GET /health and
GET /status only, with a key per client (see status_listener.py and clients.py). The analysis itself stays on loopback.
"""

import argparse
import asyncio
import base64
import binascii
import collections
import contextlib
import hashlib
import html
import io
import json
import logging
import os
import tempfile
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

# OpenCV refuses pictures above this many pixels (read when OpenCV first decodes something)
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(100_000_000))

from . import REPORT_FORMAT, engine, status_listener, store  # noqa: E402

log = logging.getLogger("vrm_structure")

PROTOCOL = 2
MAX_BODY = 32 * 1024 * 1024  # bytes of request body
MAX_IMAGE_BYTES = 24 * 1024 * 1024  # bytes of one picture
MAX_CROPS = 8
# The pixel analysis is tuned on pictures up to about this many pixels on the long side: the same table gave the same
# 12 arrow facts at 1672, 2000 and 2400 px, lost two of them at 3000 px and took 34 s (and 860 MB) at 5016 px.
MAX_SIDE = 2400
MAX_PIXELS = 100_000_000
_LOOPBACK = ("127.0.0.1", "localhost", "[::1]", "::1")
_PIXEL_LOCK = threading.Lock()  # one pixel analysis at a time


# ----------------------------------------------------------------------------------------------- pixel analysis
def _header_size(raw: bytes) -> Optional[Tuple[int, int]]:
    """Width and height from the picture's header, without decoding it (None when Pillow cannot tell)."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(raw)) as im:
                return im.size
    except Image.DecompressionBombError:
        return (1 << 20, 1 << 20)
    except Exception:
        return None


def prepare(raw: bytes) -> Tuple[bytes, Tuple[int, int], Tuple[int, int]]:
    """-> (bytes to analyse, original size, analysed size). Raises ValueError for a picture that cannot be used.

    A picture whose long side exceeds MAX_SIDE is scaled down (INTER_AREA) and re-encoded as PNG.
    """
    import cv2
    import numpy as np

    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"the picture is larger than {MAX_IMAGE_BYTES // (1 << 20)} MB"
        )
    size = _header_size(raw)
    if size and size[0] * size[1] > MAX_PIXELS:
        raise ValueError(
            f"the picture has {size[0] * size[1] / 1e6:.0f} megapixels; the limit is {MAX_PIXELS // 1_000_000}"
        )
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("the data is not an image that OpenCV can read")
    h, w = img.shape[:2]
    if max(h, w) <= MAX_SIDE:
        return raw, (w, h), (w, h)
    scale = MAX_SIDE / max(h, w)
    small = cv2.resize(
        img,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    ok, png = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("the picture could not be scaled down")
    return png.tobytes(), (w, h), (small.shape[1], small.shape[0])


def analyze_bytes(raw: bytes, max_crops: int = 3) -> dict:
    """Runs all layers on the bytes of one image. Raises ValueError when they are not an image."""
    from . import report

    data, original, analysed = prepare(raw)
    with _PIXEL_LOCK, tempfile.TemporaryDirectory(prefix="vrm_structure_") as tmp:
        path = os.path.join(tmp, "image")
        with open(path, "wb") as fh:
            fh.write(data)
        info = report.analyze_full(path, crops_dir=os.path.join(tmp, "crops"))
        figures = []
        for f in info["figures"][: max(0, int(max_crops))]:
            with open(f["crop_file"], "rb") as fh:
                png = fh.read()
            figures.append(
                {
                    "id": f["id"],
                    "bbox": f["bbox"],
                    "facts": "\n".join(report.figure_fact_lines(f)),
                    "png_b64": base64.b64encode(png).decode("ascii"),
                }
            )
        text = report.render(info)
        out = {
            "report": text,
            "figures": figures,
            "n_figures": len(info["figures"]),
            "size": info["size"],
        }
    if original != analysed:
        out["scaled_from"] = list(original)
        head, _, rest = text.partition("\n")
        out["report"] = (
            f"{head}\n(the picture was {original[0]}x{original[1]} px; it was scaled down to "
            f"{analysed[0]}x{analysed[1]} for the analysis, and every position below is in the scaled picture)"
            + ("\n" + rest if rest else "")
        )
    return out


# ----------------------------------------------------------------------------------------------- process state
class Slots:
    """How many whole-image analyses run at once; the others wait in line (and say so)."""

    def __init__(self, n: int):
        self.n = max(1, int(n))
        self._sem = threading.Semaphore(self.n)
        self._lock = threading.Lock()
        self.active = 0
        self.waiting = 0

    @contextlib.contextmanager
    def take(self, on_wait: Callable[[int], None]):
        with self._lock:
            busy = self.active >= self.n or self.waiting > 0
            self.waiting += 1
            position = self.waiting
        if busy:
            on_wait(position)
        self._sem.acquire()
        with self._lock:
            self.waiting -= 1
            self.active += 1
        try:
            yield
        finally:
            with self._lock:
                self.active -= 1
            self._sem.release()


class State:
    def __init__(self) -> None:
        self.started = time.time()
        self.store = store.BlockStore(None)
        self.slots = Slots(int(os.environ.get("VRM_MAX_CONCURRENT", "1") or 1))
        self.loopback_only = True
        self.lock = threading.Lock()
        self.counts: "collections.Counter[str]" = collections.Counter()
        self.recent_ms: "collections.deque[int]" = collections.deque(maxlen=20)
        self.engine_error = ""
        self.engine_checked = 0.0

    def count(self, name: str, n: int = 1) -> None:
        with self.lock:
            self.counts[name] += n


STATE = State()


def engine_module() -> Any:
    """The filter file as the engine; raises engine.EngineUnavailable (remembered for a minute)."""
    now = time.time()
    if STATE.engine_error and now - STATE.engine_checked < 60:
        raise engine.EngineUnavailable(STATE.engine_error)
    try:
        mod = engine.load(analyze_bytes)
    except engine.EngineUnavailable as e:
        STATE.engine_error, STATE.engine_checked = str(e), now
        raise
    STATE.engine_error = ""
    return mod


def features() -> list:
    out = ["structure"]
    try:
        engine_module()
        out.append("analyze")
    except engine.EngineUnavailable:
        pass
    return out


# ----------------------------------------------------------------------------------------------- whole analysis
_SECRET_WORDS = ("key", "token", "secret", "password")
_VOLATILE = ("status", "priority", "cache_ttl_s", "cache_max_entries")


def _clean_valves(mod: Any, sent: Dict[str, Any]) -> Any:
    """The filter's valves as the engine's own model. Unknown names are dropped (another version), secrets never used."""
    known = set(mod.Filter.Valves.model_fields)
    clean = {
        k: v
        for k, v in (sent or {}).items()
        if k in known and not any(w in k.lower() for w in _SECRET_WORDS)
    }
    try:
        valves = mod.Filter.Valves(**clean)
    except Exception as e:
        raise ValueError(f"the valves are not valid ({type(e).__name__})")
    valves.status = True  # the progress lines are what the filter shows in the chat
    return valves


def decode_image(text: Any) -> bytes:
    """The bytes of a picture sent as base64 (white space and a data: prefix are tolerated)."""
    text = str(text or "").strip()
    if text.lower().startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    text = "".join(text.split())
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the picture is not valid base64")


def _cache_key(mod: Any, raw: bytes, valves: Any, question: str) -> str:
    settings = {
        k: v
        for k, v in valves.model_dump().items()
        if k not in _VOLATILE and not k.endswith("_timeout_s")
    }
    sh = hashlib.sha256(
        json.dumps(settings, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    qh = hashlib.sha256(" ".join(question.lower().split()).encode()).hexdigest()[:12]
    ih = hashlib.sha256(raw).hexdigest()[:40]
    return f"{getattr(mod, '_CACHE_FORMAT', '?')}|{engine.version()}|r{REPORT_FORMAT}|{ih}|{qh}|{sh}"


def run_v1(
    image_b64: str,
    question: str,
    sent_valves: Dict[str, Any],
    emit: Callable[[Dict[str, Any]], None],
) -> Dict[str, Any]:
    """The whole analysis of one image (what the filter does when it works alone). -> {"block", "cached", "ms"}"""
    started = time.time()
    mod = engine_module()
    valves = _clean_valves(mod, sent_valves)
    raw = decode_image(image_b64)
    if not raw:
        raise ValueError("the picture is empty")
    key = _cache_key(mod, raw, valves, question)
    hit = STATE.store.get(key)
    if hit is not None:
        STATE.count("stored_hits")
        emit({"status": "Vision service: using the stored analysis"})
        return {"block": hit, "cached": True, "ms": int((time.time() - started) * 1000)}

    def waiting(position: int) -> None:
        emit({"status": f"Vision service: waiting in line (place {position})…"})

    with STATE.slots.take(waiting):
        f = mod.Filter()
        f.valves = valves

        async def emitter(event: Dict[str, Any]) -> None:
            text = str((event.get("data") or {}).get("description") or "").strip()
            if text:
                emit({"status": text})

        message = {"role": "user", "content": question}
        block = asyncio.run(f._analyze_one_image(message, image_b64, emitter, label=""))
    if mod.Filter._block_cacheable(block):
        STATE.store.put(key, block)
    ms = int((time.time() - started) * 1000)
    STATE.count("analyses")
    STATE.recent_ms.append(ms)
    return {"block": block, "cached": False, "ms": ms}


# ----------------------------------------------------------------------------------------------- HTTP
def _host_name(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):
        return host.split("]")[0] + "]"
    return host.split(":")[0]


def health_payload() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "vrm-vision",
        "protocol": PROTOCOL,
        "version": engine.version(),
        "features": features(),
    }


def status_payload() -> Dict[str, Any]:
    ms = list(STATE.recent_ms)
    try:
        engine_ok, engine_note = True, ""
        engine_module()
    except engine.EngineUnavailable as e:
        engine_ok, engine_note = False, str(e)
    with STATE.lock:
        counts = dict(STATE.counts)
    return {
        "ok": True,
        "service": "vrm-vision",
        "protocol": PROTOCOL,
        "version": engine.version(),
        "uptime_s": int(time.time() - STATE.started),
        "engine": {"available": engine_ok, "note": engine_note},
        "queue": {
            "running": STATE.slots.active,
            "waiting": STATE.slots.waiting,
            "slots": STATE.slots.n,
        },
        "counts": counts,
        "recent_analysis_ms": ms,
        "store": {
            "persistent": STATE.store.persistent,
            "entries": STATE.store.count(),
            "hits": STATE.store.hits,
            "misses": STATE.store.misses,
        },
    }


def status_page(s: Dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in (
            ("version", s["version"]),
            ("up for (s)", s["uptime_s"]),
            (
                "whole-image analysis",
                (
                    "available"
                    if s["engine"]["available"]
                    else "NOT available: " + s["engine"]["note"]
                ),
            ),
            ("running / waiting", f'{s["queue"]["running"]} / {s["queue"]["waiting"]}'),
            ("analyses made", s["counts"].get("analyses", 0)),
            ("served from the store", s["counts"].get("stored_hits", 0)),
            ("pixel analyses", s["counts"].get("pixel", 0)),
            ("errors", s["counts"].get("errors", 0)),
            (
                "stored analyses",
                f'{s["store"]["entries"]} ({"on disk" if s["store"]["persistent"] else "memory only"})',
            ),
            (
                "last analysis times (ms)",
                ", ".join(str(m) for m in s["recent_analysis_ms"]) or "-",
            ),
        )
    )
    return (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10">'
        "<title>Vision Service</title>"
        "<style>body{font:15px system-ui,sans-serif;margin:2rem;max-width:44rem}td{padding:.2rem 1rem .2rem 0}"
        "h1{font-size:1.3rem}.ok{color:#1a7f37}</style>"
        '<h1>Vision Service <span class="ok">running</span></h1>'
        f"<table>{rows}</table>"
    )


class Handler(BaseHTTPRequestHandler):
    server_version = "vrm-vision/2"

    def log_message(
        self, fmt, *args
    ):  # no access log: counts only, written where the work is done
        pass

    def _send(
        self, code: int, payload: Any, ctype: str = "application/json; charset=utf-8"
    ) -> None:
        data = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self) -> bool:
        if (
            STATE.loopback_only
            and _host_name(self.headers.get("Host") or "") not in _LOOPBACK
        ):
            self._send(
                403, {"error": "this service answers on the loopback address only"}
            )
            return False
        return True

    def _read_json(self) -> Optional[Dict[str, Any]]:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "bad Content-Length"})
            return None
        if n <= 0 or n > MAX_BODY:
            self._send(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
            return None
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(req, dict) or not str(req["image_b64"]).strip():
                raise ValueError
            return req
        except (ValueError, KeyError, TypeError):
            self._send(400, {"error": 'expected JSON with an "image_b64" field'})
            return None

    def do_GET(self):
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path == "/health":
            self._send(200, health_payload())
        elif path == "/status":
            self._send(200, status_payload())
        elif path == "/":
            self._send(200, status_page(status_payload()), "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path == "/analyze":
            return self._pixel()
        if path == "/v1/analyze":
            return self._whole()
        self._send(404, {"error": "not found"})

    def _pixel(self) -> None:
        req = self._read_json()
        if req is None:
            return
        try:
            raw = decode_image(req["image_b64"])
            crops = min(MAX_CROPS, max(0, int(req.get("crops", 3))))
        except (ValueError, TypeError) as e:
            return self._send(
                400,
                {"error": str(e) or 'expected JSON {"image_b64": "...", "crops": N}'},
            )
        started = time.time()
        try:
            out = analyze_bytes(raw, crops)
        except ValueError as e:
            STATE.count("rejected")
            return self._send(400, {"error": str(e)})
        except Exception as e:  # report the kind of failure, never the content
            STATE.count("errors")
            log.warning("vrm-vision: pixel analysis failed (%s)", type(e).__name__)
            return self._send(500, {"error": f"analysis failed: {type(e).__name__}"})
        STATE.count("pixel")
        log.info(
            "vrm-vision: pixel analysis bytes=%d figures=%d sent_crops=%d ms=%d",
            len(raw),
            out["n_figures"],
            len(out["figures"]),
            int((time.time() - started) * 1000),
        )
        self._send(200, out)

    def _whole(self) -> None:
        req = self._read_json()
        if req is None:
            return
        try:
            engine_module()
        except engine.EngineUnavailable as e:
            return self._send(503, {"error": str(e)})
        alive = [True]

        def emit(obj: Dict[str, Any]) -> None:  # one JSON object per line, sent at once
            if not alive[0]:
                return
            try:
                self.wfile.write(
                    json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"
                )
                self.wfile.flush()
            except (
                OSError
            ):  # the filter stopped waiting; the analysis still finishes and is stored
                alive[0] = False

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()
        valves = req.get("valves")
        try:
            result = run_v1(
                str(req["image_b64"]),
                str(req.get("question") or ""),
                valves if isinstance(valves, dict) else {},
                emit,
            )
        except ValueError as e:
            STATE.count("rejected")
            return emit({"error": str(e)})
        except Exception as e:
            STATE.count("errors")
            log.warning("vrm-vision: analysis failed (%s)", type(e).__name__)
            return emit({"error": f"analysis failed: {type(e).__name__}"})
        b = result["block"]
        log.info(
            "vrm-vision: analyzed stored=%s ms=%d structure=%s",
            result["cached"],
            result["ms"],
            (
                "failed"
                if b.get("structure_error")
                else ("yes" if b.get("structure_text") else "no")
            ),
        )
        emit(result)


def make_server(host: str = "127.0.0.1", port: int = 8791) -> ThreadingHTTPServer:
    STATE.loopback_only = host in ("127.0.0.1", "localhost", "::1")
    return ThreadingHTTPServer((host, port), Handler)


def open_store() -> store.BlockStore:
    """The stored-analysis file under VRM_STATE_DIR (default /var/lib/vrm-vision), or memory only (VRM_CACHE=off)."""
    if (os.environ.get("VRM_CACHE") or "").lower() in ("off", "0", "no", "false"):
        return store.BlockStore(None)
    folder = os.environ.get("VRM_STATE_DIR") or "/var/lib/vrm-vision"
    return store.BlockStore(
        os.path.join(folder, "analyses.sqlite3"),
        max_entries=int(os.environ.get("VRM_CACHE_ENTRIES", "3000") or 3000),
        ttl_s=float(os.environ.get("VRM_CACHE_TTL_DAYS", "30") or 30) * 86400,
    )


def start_status_listener() -> Optional[status_listener.Listener]:
    """The read-only second address, when VRM_STATUS_HOST is set (VRM_STATUS_PORT, VRM_STATUS_CLIENTS); None when it is off.
    A bad setting never stops the service: the address just stays off and one line says why.
    """
    host = (os.environ.get("VRM_STATUS_HOST") or "").strip()
    if not host:
        return None
    try:
        port = int(os.environ.get("VRM_STATUS_PORT") or status_listener.DEFAULT_PORT)
        if not 0 <= port <= 65535:
            raise ValueError
    except ValueError:
        log.warning(
            "vrm-vision: VRM_STATUS_PORT is not a port number; the status address stays off"
        )
        return None
    clients = status_listener.Clients(
        os.environ.get("VRM_STATUS_CLIENTS") or status_listener.DEFAULT_CLIENTS
    )
    lst = status_listener.Listener(
        host, port, clients, health_payload, status_payload, STATE.count
    )
    lst.start()
    return lst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default=os.environ.get("VRM_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VRM_PORT", "8791")))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    STATE.store = open_store()
    srv = make_server(args.host, args.port)
    log.info(
        "vrm-vision: listening on %s:%d (engine %s, analyses %s)",
        args.host,
        args.port,
        engine.version(),
        "stored on disk" if STATE.store.persistent else "kept in memory",
    )
    status = start_status_listener()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if status is not None:
            status.stop()


if __name__ == "__main__":
    main()
