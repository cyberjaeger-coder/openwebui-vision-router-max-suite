#!/usr/bin/env python3
"""A/B of the vision model's thinking through the Vision Service (POST /v1/analyze).

Run it inside the container that runs Open WebUI and the service:

    python3 ab_think.py --modes default,off --sizes 602727,567152

It reads the filter's saved valves (secrets dropped), sets ``vision_thinking`` to each mode, analyses every picture
once per mode and prints one line per run: time, length of the vision model's own text, the filter's quality score
and the share of the OCR words (taken from the pixel report) that the model's text contains. Pictures are chosen by
file size from Open WebUI's upload folder, so no file name is ever printed or stored. Texts go to ``--out``.
"""

import argparse
import base64
import json
import os
import re
import sqlite3
import time
import urllib.request

SERVICE = "http://127.0.0.1:8791/v1/analyze"
DB = "/root/.open-webui/webui.db"
UPLOADS = "/root/.open-webui/uploads"
FUNCTION_ID = "dynamic_vision_router_max"
QUESTION = "Describe this image in detail and read all the text in it."
SECRET_WORDS = ("key", "token", "secret", "password")


def saved_valves() -> dict:
    """The filter's saved valves without the secret ones."""
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    row = con.execute(
        "select valves from function where id = ?", (FUNCTION_ID,)
    ).fetchone()
    valves = json.loads(row[0]) if row and row[0] else {}
    return {
        k: v for k, v in valves.items() if not any(w in k.lower() for w in SECRET_WORDS)
    }


def words(text: str) -> set:
    return set(re.findall(r"[^\W\d_]{4,}", (text or "").lower()))


def find_pictures(sizes) -> list:
    """First upload of each wanted size (png or jpg)."""
    names = sorted(os.listdir(UPLOADS))
    found = []
    for size in sizes:
        for name in names:
            path = os.path.join(UPLOADS, name)
            if (
                name.lower().endswith((".png", ".jpg", ".jpeg"))
                and os.path.getsize(path) == size
            ):
                found.append((size, path))
                break
    return found


def analyse(path: str, valves: dict) -> dict:
    raw = open(path, "rb").read()
    body = json.dumps(
        {
            "image_b64": base64.b64encode(raw).decode(),
            "question": QUESTION,
            "valves": valves,
        }
    ).encode()
    request = urllib.request.Request(
        SERVICE, body, {"Content-Type": "application/json"}
    )
    last = {}
    with urllib.request.urlopen(request, timeout=1500) as response:
        for line in response:
            if line.strip():
                last = json.loads(line)
    return last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modes", default="default,off")
    ap.add_argument(
        "--sizes", required=True, help="comma-separated file sizes in bytes"
    )
    ap.add_argument("--out", default="/tmp/ab")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = saved_valves()
    pictures = find_pictures([int(s) for s in args.sizes.split(",")])
    print(
        "pictures found: %d of %s" % (len(pictures), len(args.sizes.split(","))),
        flush=True,
    )
    for n, (size, path) in enumerate(pictures, 1):
        for mode in args.modes.split(","):
            t0 = time.time()
            try:
                res = analyse(path, dict(base, vision_thinking=mode))
            except Exception as e:  # report, never hide
                print(
                    "pic%d size=%d mode=%s FAILED %s"
                    % (n, size, mode, type(e).__name__),
                    flush=True,
                )
                continue
            if "error" in res:
                print(
                    "pic%d size=%d mode=%s ERROR %s" % (n, size, mode, res["error"]),
                    flush=True,
                )
                continue
            block = res.get("block") or {}
            text = block.get("vision_text") or ""
            ref = words(block.get("structure_text") or "")
            recall = len(ref & words(text)) / len(ref) if ref else float("nan")
            with open(
                os.path.join(args.out, "pic%d_%s.txt" % (n, mode)),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(text)
            print(
                "pic%d size=%d mode=%-7s sec=%5.1f cached=%s chars=%5d score=%s gate=%s err=%s ref_words=%d recall=%.2f"
                % (
                    n,
                    size,
                    mode,
                    time.time() - t0,
                    res.get("cached"),
                    len(text),
                    block.get("score"),
                    block.get("gate_tripped"),
                    bool(block.get("vision_error")),
                    len(ref),
                    recall,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
