#!/usr/bin/env python3
"""Prototype, NOT used by the filter: OCR text blocks with pixel coordinates.

Why: plain OCR text fixes the wording of a diagram but not its layout (see CLAUDE.md, backlog). Text blocks with
positions let a text model decide which text belongs to which box. Tried by hand on 2026-12-16; results are in
CLAUDE.md and in the handoff notes.

How it works (needs Tesseract with the language data you ask for, and Pillow):
  1. dense pass: grayscale, upscaled x2, Tesseract --psm 3 (page segmentation, good for paragraphs and boxes);
  2. sparse pass: upscaled x3, --psm 11, used ONLY for text the dense pass missed (box overlap below 50 %);
  3. a line that crosses a wide gap (more than three line heights) is split, because it runs through two boxes;
  4. lines are grouped into blocks by geometry: a line joins the block above it only if it is close and aligned
     (same left edge or same centre); noise (fewer than 3 letters, low confidence) is dropped.
Output, one block per line, in pixels of the ORIGINAL picture (origin top left):
  [x568-881 y342-404] - na przeciwleglej scianie tego samego zeba,

Known limits: text in coloured shapes (pills, white text on dark fill) is often missed; table borders, merged cells,
arrows and drawings are not seen, so the structure of a table still needs lines or a vision model.

Usage: python3 tools/ocr_blocks_prototype.py picture.png [lang]      (lang defaults to "pol")
"""

import csv
import io
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def _run_tesseract(path, lang, psm):
    out = subprocess.run(
        [
            "tesseract",
            str(path),
            "stdout",
            "-l",
            lang,
            "--psm",
            str(psm),
            "--oem",
            "1",
            "tsv",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return list(
        csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE)
    )


def _lines(rows, scale):
    """Tesseract word rows -> text lines (boxes in original pixels); a line is split at wide gaps."""
    groups = {}
    for r in rows:
        if r["level"] == "5" and r["text"].strip() and float(r["conf"]) >= 0:
            groups.setdefault((r["block_num"], r["par_num"], r["line_num"]), []).append(
                r
            )
    result = []
    for words in groups.values():
        words.sort(key=lambda w: int(w["left"]))
        runs, current = [], [words[0]]
        for w in words[1:]:
            prev = current[-1]
            gap = int(w["left"]) - (int(prev["left"]) + int(prev["width"]))
            if gap > 3 * max(int(prev["height"]), int(w["height"])):
                runs.append(current)
                current = [w]
            else:
                current.append(w)
        runs.append(current)
        for run in runs:
            result.append(
                {
                    "x0": min(int(w["left"]) for w in run) / scale,
                    "y0": min(int(w["top"]) for w in run) / scale,
                    "x1": max(int(w["left"]) + int(w["width"]) for w in run) / scale,
                    "y1": max(int(w["top"]) + int(w["height"]) for w in run) / scale,
                    "text": " ".join(w["text"] for w in run),
                    "conf": statistics.mean(float(w["conf"]) for w in run),
                }
            )
    return result


def _covered(a, b):
    w = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    h = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-9, (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]))


def _aligned(a, b):
    wa, wb = a["x1"] - a["x0"], b["x1"] - b["x0"]
    overlap = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    if overlap <= 0.5 * min(wa, wb):
        return False
    wide = max(wa, wb)
    same_left = abs(a["x0"] - b["x0"]) <= 0.15 * wide
    same_centre = abs((a["x0"] + a["x1"]) / 2 - (b["x0"] + b["x1"]) / 2) <= 0.15 * wide
    return same_left or same_centre


def group_lines(lines):
    """Greedy grouping: a line joins a block when it sits right under its last line and is aligned with it."""
    groups = []
    for line in sorted(lines, key=lambda x: (x["y0"], x["x0"])):
        height = line["y1"] - line["y0"]
        for group in groups:
            last = group[-1]
            gap = line["y0"] - last["y1"]
            if -0.3 * height <= gap <= 0.9 * height and _aligned(line, last):
                group.append(line)
                break
        else:
            groups.append([line])
    return groups


def ocr_blocks(path, lang="pol"):
    """Return [(x0, y0, x1, y1, text, from_sparse_pass), ...] in reading order, original pixel coordinates."""
    with tempfile.TemporaryDirectory() as tmp:
        scaled = {}
        base = Image.open(path).convert("L")
        for factor in (2, 3):
            target = Path(tmp) / f"x{factor}.png"
            base.resize(
                (base.width * factor, base.height * factor), Image.BICUBIC
            ).save(target)
            scaled[factor] = target
        dense = _lines(_run_tesseract(scaled[2], lang, 3), 2)
        extra = []
        for line in _lines(_run_tesseract(scaled[3], lang, 11), 3):
            if max((_covered(line, d) for d in dense), default=0.0) < 0.5:
                line["sparse"] = True
                extra.append(line)
    keep = [
        x
        for x in dense + extra
        if not (len(x["text"].strip()) <= 2 and x["x1"] - x["x0"] < 30)
    ]
    blocks = []
    for group in group_lines(keep):
        text = " ".join(x["text"] for x in group).strip()
        if (
            sum(ch.isalpha() for ch in text) < 3
            or statistics.mean(x["conf"] for x in group) < 25
        ):
            continue
        blocks.append(
            (
                min(x["x0"] for x in group),
                min(x["y0"] for x in group),
                max(x["x1"] for x in group),
                max(x["y1"] for x in group),
                text,
                all(x.get("sparse") for x in group),
            )
        )
    blocks.sort(key=lambda b: (round(b[1]), b[0]))
    return blocks


def format_blocks(blocks):
    return "\n".join(
        f"[x{round(x0)}-{round(x1)} y{round(y0)}-{round(y1)}] {text}"
        + ("   (sparse pass)" if sparse else "")
        for x0, y0, x1, y1, text, sparse in blocks
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(
        format_blocks(
            ocr_blocks(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "pol")
        )
    )
