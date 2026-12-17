"""Scores the structure analysis on the synthetic pictures of synth.py (every fact has a known ground truth).

Usage (with the repo's `tools` folder on PYTHONPATH and the OCR models fetched):
    python3 -m vrm_structure.synth DIR 8          # writes 8 pictures + JSON per kind into DIR
    python3 -m vrm_structure.synth_bench DIR      # prints one score line per kind
"""

import difflib
import glob
import json
import os
import re
import sys
import unicodedata

from . import report


def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t.lower())).strip()


def same(a, b, thr=0.8):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() >= thr


def find_box(boxes, text):
    best = None
    for b in boxes:
        r = difflib.SequenceMatcher(None, norm(text), norm(b["text"])).ratio()
        if best is None or r > best[0]:
            best = (r, b)
    return best[1] if best and best[0] >= 0.8 else None


def score(kind, info, gt):
    facts = []
    if kind == "tree":
        m = {}
        for t in gt["nodes"]:
            b = find_box(info["boxes"], t)
            facts.append(("node", b is not None))
            if b:
                m[t] = b["id"]
        det = set(info["edges"])
        for a, b in gt["edges"]:
            facts.append(("edge", a in m and b in m and (m[a], m[b]) in det))
        good = {(m[a], m[b]) for a, b in gt["edges"] if a in m and b in m}
        return facts, len(det - good)
    if kind == "table":
        tabs = info["tables"]
        t = tabs[0] if tabs else None
        facts.append(
            (
                "table",
                t is not None
                and (len(t["ys"]) - 1, len(t["xs"]) - 1) == (gt["rows"], gt["cols"]),
            )
        )
        for c in gt["cells"]:
            ok = False
            if t:
                for dc in t["cells"]:
                    if same(c["text"], dc["box"]["text"]) and (
                        dc["r0"] + 1,
                        dc["c0"] + 1,
                        dc["r1"] - dc["r0"],
                        dc["c1"] - dc["c0"],
                    ) == (c["r"], c["c"], c["rs"], c["cs"]):
                        ok = True
            facts.append(("cell", ok))
        return facts, 0
    if kind == "columns":
        byid = {b["id"]: b for b in info["boxes"]}
        for col in gt["cols"]:
            hb = find_box(info["boxes"], col["title"])
            dc = next(
                (c for c in info["columns"] if hb and c["members"][0] == hb["id"]), None
            )
            facts.append(
                (
                    "column",
                    dc is not None and len(dc["members"]) - 1 == len(col["steps"]),
                )
            )
            for i, s in enumerate(col["steps"]):
                facts.append(
                    (
                        "step",
                        bool(
                            dc
                            and i + 1 < len(dc["members"])
                            and same(s, byid[dc["members"][i + 1]]["text"])
                        ),
                    )
                )
        return facts, 0
    if kind == "arrows":
        arrows = info["links"]
        used = set()
        for fct in gt["facts"]:
            ok = False
            for i, lk in enumerate(arrows):
                a, l = lk["arrow"], lk["line"]
                cy = (a["bbox"][1] + a["bbox"][3]) / 2
                if (
                    i not in used
                    and abs(cy - fct["y"]) < 60
                    and a["label"] == fct["label"]
                    and fct["color"] in a["color"]
                    and a["direction"] == fct["direction"]
                    and l
                    and l["kind"] == fct["line"]
                ):
                    ok = True
                    used.add(i)
            facts.append(("arrow", ok))
        return facts, max(0, len(arrows) - len(used))
    raise SystemExit(kind)


if __name__ == "__main__":
    d = sys.argv[1]
    kinds = sys.argv[2:] or ["tree", "table", "columns", "arrows"]
    tot = {}
    for kind in kinds:
        ok = n = extra = 0
        bad = []
        for gtp in sorted(glob.glob(f"{d}/{kind}_*.json")):
            gt = json.load(open(gtp))
            png = gtp[:-5] + ".png"
            info = report.analyze_full(png)
            facts, ex = score(kind, info, gt)
            o = sum(1 for _, v in facts if v)
            ok += o
            n += len(facts)
            extra += ex
            if o < len(facts):
                bad.append((os.path.basename(png), o, len(facts)))
        print(
            f"{kind:8s} {ok}/{n} = {100.0 * ok / n:.1f}%  extra/spurious: {extra}   images with a miss: {bad}",
            flush=True,
        )
