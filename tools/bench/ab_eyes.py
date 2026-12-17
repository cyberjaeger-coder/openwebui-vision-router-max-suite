#!/usr/bin/env python3
"""Compare vision models ("eyes") and an OCR model on the same pictures, through the Vision Service.

Run it inside the container that runs Open WebUI and the Vision Service (stdlib only):

    python3 ab_eyes.py --sizes 602727,567152,277198,267515,46069 \\
        --variant cpu:vision_model_id=minicpm-v-4.6,vision_thinking=off \\
        --variant gpu:vision_model_id=qwen3-vl-8b,vision_thinking=default \\
        --gt /root/eyes/gt.json \\
        --ocr-url http://192.168.22.50:18090 --ocr-prompts "OCR:,Table Recognition:"

What it does
- reads the filter's saved valves (secrets dropped) and, for each ``--variant``, overrides the named valves;
- warms the variant's vision model up with a one-word request first (so a GPU model swap is not counted as
  per-picture time), then analyses every picture once through ``POST /v1/analyze`` and prints one line per run:
  time, length of the vision model's text, the filter's quality score, the share of the ground-truth words found
  (``--gt``) and the share of the pixel report's OCR words found;
- with ``--ocr-url`` it also sends every picture to an OpenAI-compatible OCR endpoint (llama-server running a
  document-OCR model such as PaddleOCR-VL) once per ``--ocr-prompts`` entry and scores the text the same way;
- prints, per picture, how much of the ground truth the pixel analysis (RapidOCR in the service) read, for reference.

Pictures are chosen by file size from Open WebUI's upload folder, so no file name is ever printed or stored.
The ground-truth file is JSON ``{"<size in bytes>": "text of the picture", ...}``; it holds the pictures' own
text and stays on the machine, never in the repository. Texts of the runs go to ``--out``; a metrics-only
``results.json`` goes there as well.
"""

import argparse
import base64
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.request

SERVICE = "http://127.0.0.1:8791/v1/analyze"
DB = "/root/.open-webui/webui.db"
UPLOADS = "/root/.open-webui/uploads"
FUNCTION_ID = "dynamic_vision_router_max"
QUESTION = "Describe this image in detail and read all the text in it."
SECRET_WORDS = ("key", "token", "secret", "password")


def saved_valves(db: str = DB) -> dict:
    """The filter's saved valves without the secret ones."""
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        row = con.execute(
            "select valves from function where id = ?", (FUNCTION_ID,)
        ).fetchone()
    finally:
        con.close()
    valves = json.loads(row[0]) if row and row[0] else {}
    return {
        k: v for k, v in valves.items() if not any(w in k.lower() for w in SECRET_WORDS)
    }


def tokens(text: str) -> list:
    """Lower-case words and numbers (Polish letters kept), the unit of the ground-truth score."""
    text = unicodedata.normalize("NFC", (text or "").lower())
    return re.findall(r"[a-ząćęłńóśźż0-9]+", text)


def recall_ms(gt_text: str, text: str):
    """(hits, total): how many ground-truth tokens appear in ``text``, each occurrence counted once."""
    have = {}
    for w in tokens(text):
        have[w] = have.get(w, 0) + 1
    hits = 0
    gt = tokens(gt_text)
    for w in gt:
        if have.get(w, 0) > 0:
            have[w] -= 1
            hits += 1
    return hits, len(gt)


def words(text: str) -> set:
    """Words of four letters or more, the unit of the reference score taken from the pixel report."""
    return set(re.findall(r"[^\W\d_]{4,}", (text or "").lower()))


def parse_value(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return text


def parse_variant(spec: str):
    """``name:key=value,key=value`` -> (name, {key: value})."""
    name, _, rest = spec.partition(":")
    if not name or not rest:
        raise ValueError("variant must look like name:key=value,key=value: %r" % spec)
    overrides = {}
    for part in rest.split(","):
        key, eq, value = part.partition("=")
        if not key or not eq:
            raise ValueError("bad override %r in variant %r" % (part, name))
        overrides[key.strip()] = parse_value(value.strip())
    return name, overrides


def find_pictures(sizes, uploads: str = UPLOADS) -> list:
    """First upload of each wanted size (png or jpg)."""
    names = sorted(os.listdir(uploads))
    found = []
    for size in sizes:
        for name in names:
            path = os.path.join(uploads, name)
            if (
                name.lower().endswith((".png", ".jpg", ".jpeg"))
                and os.path.getsize(path) == size
            ):
                found.append((size, path))
                break
    return found


def post_json(url: str, payload: dict, timeout: int):
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def warm_up(valves: dict, timeout: int) -> str:
    """One tiny text request to the vision model, so a model swap on the GPU is paid here, not in a picture's time."""
    url = (valves.get("ollama_base_url") or "").rstrip("/") + "/api/chat"
    t0 = time.time()
    try:
        post_json(
            url,
            {
                "model": valves.get("vision_model_id"),
                "messages": [{"role": "user", "content": "Say OK."}],
                "stream": False,
                "options": {"num_predict": 4},
            },
            timeout,
        )
    except Exception as e:  # report, never hide
        return "FAILED %s" % type(e).__name__
    return "%.1f s" % (time.time() - t0)


def analyse(service: str, path: str, valves: dict) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    body = json.dumps(
        {
            "image_b64": base64.b64encode(raw).decode(),
            "question": QUESTION,
            "valves": valves,
        }
    ).encode()
    request = urllib.request.Request(
        service, body, {"Content-Type": "application/json"}
    )
    last = {}
    with urllib.request.urlopen(request, timeout=1500) as response:
        for line in response:
            if line.strip():
                last = json.loads(line)
    return last


def ocr_call(url: str, path: str, prompt: str, max_tokens: int, timeout: int):
    """One OpenAI-style chat call with the picture and a short OCR prompt; returns (text, completion tokens)."""
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    reply = post_json(
        url.rstrip("/") + "/v1/chat/completions",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:%s;base64,%s" % (mime, data)},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        },
        timeout,
    )
    text = (reply.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return text, (reply.get("usage") or {}).get("completion_tokens")


def gt_text(gt: dict, size: int):
    value = gt.get(str(size))
    return value if isinstance(value, str) and value.strip() else None


def score_text(gt: dict, size: int, text: str) -> str:
    ref = gt_text(gt, size)
    if ref is None:
        return "gt=-"
    hits, total = recall_ms(ref, text)
    return "gt=%d/%d(%3.0f%%)" % (hits, total, 100.0 * hits / total if total else 0.0)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--sizes", required=True, help="comma-separated file sizes in bytes"
    )
    ap.add_argument(
        "--variant",
        action="append",
        default=[],
        help="name:key=value,key=value (valve overrides); repeat for more variants",
    )
    ap.add_argument("--gt", help="JSON file {size: text} with the pictures' own text")
    ap.add_argument("--ocr-url", help="base URL of an OpenAI-compatible OCR endpoint")
    ap.add_argument("--ocr-prompts", default="OCR:", help="comma-separated prompts")
    ap.add_argument("--ocr-max-tokens", type=int, default=2048)
    ap.add_argument("--ocr-timeout", type=int, default=600)
    ap.add_argument("--warmup-timeout", type=int, default=600)
    ap.add_argument("--out", default="/tmp/eyes")
    ap.add_argument("--service", default=SERVICE)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--uploads", default=UPLOADS)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    base = saved_valves(args.db)
    gt = {}
    if args.gt:
        with open(args.gt, encoding="utf-8") as f:
            gt = json.load(f)
    variants = [parse_variant(v) for v in args.variant]
    sizes = [int(s) for s in args.sizes.split(",")]
    pictures = find_pictures(sizes, args.uploads)
    print("pictures found: %d of %d" % (len(pictures), len(sizes)), flush=True)
    print(
        "saved valves: vision_model_id=%s ollama_base_url=%s vision_thinking=%s max_output_tokens=%s"
        % (
            base.get("vision_model_id"),
            base.get("ollama_base_url"),
            base.get("vision_thinking"),
            base.get("max_output_tokens"),
        ),
        flush=True,
    )
    results = []
    pixel_done = set()

    for name, overrides in variants:
        valves = dict(base, **overrides)
        print(
            "== variant %s: %s"
            % (name, " ".join("%s=%s" % kv for kv in overrides.items())),
            flush=True,
        )
        print("warm-up %s" % warm_up(valves, args.warmup_timeout), flush=True)
        for n, (size, path) in enumerate(pictures, 1):
            t0 = time.time()
            try:
                res = analyse(args.service, path, valves)
            except Exception as e:  # report, never hide
                print(
                    "pic%d size=%d variant=%s FAILED %s"
                    % (n, size, name, type(e).__name__),
                    flush=True,
                )
                results.append(
                    {"pic": n, "size": size, "variant": name, "failed": True}
                )
                continue
            if "error" in res:
                print(
                    "pic%d size=%d variant=%s ERROR %s" % (n, size, name, res["error"]),
                    flush=True,
                )
                results.append(
                    {"pic": n, "size": size, "variant": name, "failed": True}
                )
                continue
            sec = time.time() - t0
            block = res.get("block") or {}
            text = block.get("vision_text") or ""
            structure = block.get("structure_text") or ""
            ref = words(structure)
            ref_recall = len(ref & words(text)) / len(ref) if ref else float("nan")
            with open(
                os.path.join(args.out, "pic%d_%s.txt" % (n, safe_name(name))),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(text)
            print(
                "pic%d size=%d variant=%-8s sec=%5.1f svc_ms=%s cached=%s chars=%5d score=%s gate=%s err=%s %s ref_recall=%.2f"
                % (
                    n,
                    size,
                    name,
                    sec,
                    res.get("ms"),
                    res.get("cached"),
                    len(text),
                    block.get("score"),
                    block.get("gate_tripped"),
                    bool(block.get("vision_error")),
                    score_text(gt, size, text),
                    ref_recall,
                ),
                flush=True,
            )
            results.append(
                {
                    "pic": n,
                    "size": size,
                    "variant": name,
                    "sec": round(sec, 1),
                    "cached": res.get("cached"),
                    "chars": len(text),
                    "score": block.get("score"),
                    "gate": block.get("gate_tripped"),
                    "err": bool(block.get("vision_error")),
                    "gt": (
                        recall_ms(gt_text(gt, size), text)
                        if gt_text(gt, size)
                        else None
                    ),
                }
            )
            if size not in pixel_done and structure:
                pixel_done.add(size)
                print(
                    "pic%d size=%d pixel-ocr (service report) %s chars=%d"
                    % (n, size, score_text(gt, size, structure), len(structure)),
                    flush=True,
                )

    if args.ocr_url:
        prompts = [p for p in args.ocr_prompts.split(",") if p.strip()]
        print("== OCR endpoint %s" % args.ocr_url, flush=True)
        for n, (size, path) in enumerate(pictures, 1):
            for prompt in prompts:
                label = "ocr[%s]" % prompt.strip().rstrip(":")
                t0 = time.time()
                try:
                    text, ntok = ocr_call(
                        args.ocr_url,
                        path,
                        prompt,
                        args.ocr_max_tokens,
                        args.ocr_timeout,
                    )
                except Exception as e:  # report, never hide
                    print(
                        "pic%d size=%d %s FAILED %s"
                        % (n, size, label, type(e).__name__),
                        flush=True,
                    )
                    results.append(
                        {"pic": n, "size": size, "variant": label, "failed": True}
                    )
                    continue
                sec = time.time() - t0
                with open(
                    os.path.join(args.out, "pic%d_%s.txt" % (n, safe_name(label))),
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(text)
                print(
                    "pic%d size=%d %-16s sec=%5.1f tokens=%s chars=%5d %s"
                    % (
                        n,
                        size,
                        label,
                        sec,
                        ntok,
                        len(text),
                        score_text(gt, size, text),
                    ),
                    flush=True,
                )
                results.append(
                    {
                        "pic": n,
                        "size": size,
                        "variant": label,
                        "sec": round(sec, 1),
                        "tokens": ntok,
                        "chars": len(text),
                        "gt": (
                            recall_ms(gt_text(gt, size), text)
                            if gt_text(gt, size)
                            else None
                        ),
                    }
                )

    print("== summary", flush=True)
    for label in sorted({r["variant"] for r in results}):
        rows = [r for r in results if r["variant"] == label]
        good = [r for r in rows if not r.get("failed")]
        hits = sum(r["gt"][0] for r in good if r.get("gt"))
        total = sum(r["gt"][1] for r in good if r.get("gt"))
        print(
            "%-16s runs=%d failed=%d total_sec=%.1f gt=%s"
            % (
                label,
                len(rows),
                len(rows) - len(good),
                sum(r.get("sec", 0) for r in good),
                "%d/%d(%.0f%%)" % (hits, total, 100.0 * hits / total) if total else "-",
            ),
            flush=True,
        )
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
