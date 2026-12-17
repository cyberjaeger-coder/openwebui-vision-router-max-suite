"""Checks the Vision Service with a picture of its own. Used by install.sh, and handy any time:

    python3 -m vrm_structure.selftest                      # the service at http://127.0.0.1:8791
    python3 -m vrm_structure.selftest --url http://127.0.0.1:8791 --wait 60
    python3 -m vrm_structure.selftest --spawn              # start a private temporary service, test it, stop it

Exit code 0 = everything works, 1 = a problem (each one is printed on its own line). Prints counts and timings only.
"""

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

WORDS = (
    "VRM",
    "CHECK",
)  # written in the test picture; the OCR layer has to read them back


def picture() -> bytes:
    """A small flow diagram: two boxes with text and an arrow between them (PNG bytes)."""
    import cv2
    import numpy as np

    img = np.full((360, 640, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(img, (30, 110), (250, 250), (0, 0, 0), 3)
    cv2.putText(img, "VRM TEST", (52, 192), font, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.arrowedLine(img, (250, 180), (390, 180), (0, 0, 0), 3, tipLength=0.22)
    cv2.rectangle(img, (390, 110), (610, 250), (0, 0, 0), 3)
    cv2.putText(img, "CHECK OK", (412, 192), font, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("the test picture could not be drawn")
    return png.tobytes()


def _get(url: str, timeout: float) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_for_health(url: str, seconds: float) -> Tuple[Optional[Dict[str, Any]], str]:
    """-> (health, "") once the service answers, or (None, why not) after ``seconds``."""
    deadline = time.time() + max(0.0, seconds)
    why = "no answer"
    while True:
        try:
            health = _get(url + "/health", 3)
            if health.get("service") == "vrm-vision":
                return health, ""
            why = "something else answers at that address"
        except (OSError, ValueError) as e:
            why = f"{type(e).__name__}"
        if time.time() >= deadline:
            return None, why
        time.sleep(0.5)


def check(url: str, wait_s: float = 0.0, need_analyze: bool = True) -> List[str]:
    """Runs the checks against a running service. -> list of problems (empty = all good); prints what it found."""
    problems: List[str] = []
    health, why = wait_for_health(url, wait_s)
    if health is None:
        return [f"the service does not answer at {url} ({why})"]
    features = health.get("features") or []
    print(
        f"selftest: service answers (protocol {health.get('protocol')}, "
        f"version {health.get('version')}, features: {', '.join(features) or 'none'})"
    )
    if int(health.get("protocol") or 0) < 2:
        problems.append("the service speaks an old protocol (it needs 2 or newer)")
    if "structure" not in features:
        problems.append("the pixel analysis is not offered")
    if need_analyze and "analyze" not in features:
        problems.append(
            "the whole-image analysis is not offered (the engine file is missing or cannot be loaded)"
        )
    started = time.time()
    try:
        out = _post(
            url + "/analyze",
            {"image_b64": base64.b64encode(picture()).decode("ascii"), "crops": 2},
            300,
        )
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", "")
        except Exception:
            detail = ""
        return problems + [
            f"the pixel analysis answered HTTP {e.code} {detail}".strip()
        ]
    except (OSError, ValueError) as e:
        return problems + [f"the pixel analysis failed ({type(e).__name__})"]
    ms = int((time.time() - started) * 1000)
    text = str(out.get("report") or "")
    missing = [w for w in WORDS if w.lower() not in text.lower()]
    print(
        f"selftest: pixel analysis ran in {ms} ms; report has {len(text)} characters, "
        f"{out.get('n_figures', 0)} figure(s)"
    )
    if missing:
        problems.append(
            "the text recognition did not read the test picture back (missing: "
            + ", ".join(missing)
            + "); are the OCR models in place?"
        )
    return problems


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def spawn_and_check(wait_s: float) -> List[str]:
    """Starts a private temporary service (no stored analyses, a free port), checks it, stops it."""
    port = _free_port()
    env = dict(os.environ, VRM_CACHE="off", VRM_PORT=str(port), VRM_HOST="127.0.0.1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "vrm_structure.service"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        return check(f"http://127.0.0.1:{port}", wait_s)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=None, help="address of a running service")
    ap.add_argument(
        "--spawn", action="store_true", help="start a private temporary service"
    )
    ap.add_argument(
        "--wait",
        type=float,
        default=0.0,
        help="seconds to wait for the service to answer",
    )
    ap.add_argument(
        "--no-analyze-check",
        action="store_true",
        help="do not require the whole-image analysis (engine file)",
    )
    args = ap.parse_args(argv)
    if args.spawn:
        problems = spawn_and_check(args.wait or 60)
    else:
        host = os.environ.get("VRM_HOST", "127.0.0.1")
        port = os.environ.get("VRM_PORT", "8791")
        problems = check(
            args.url or f"http://{host}:{port}",
            args.wait,
            need_analyze=not args.no_analyze_check,
        )
    for p in problems:
        print("selftest: PROBLEM:", p)
    print("selftest:", "FAILED" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
