"""Full layered analysis of one image and the text report that would be injected for the text model."""

import os
import sys

import cv2
import numpy as np

from . import detect, layers
from . import tables as tables_mod

# How many characters of a box or line text the sections of the report show; the rest is repeated in full in the
# FULL TEXT section at the end (so the structure stays easy to read and no word of the OCR is lost).
TREE_CLIP = 60
BOX_CLIP = 90
LINE_CLIP = 110
FULL_TEXT_MAX_CHARS = (
    4000  # the FULL TEXT section stops here; what is left out is counted in a note
)
FULL_TEXT_ENTRY_MAX = (
    1200  # one single box or line is cut at this length even in the FULL TEXT section
)


def norm(t):
    return " ".join(t.split())


def clip(t, n=TREE_CLIP):
    t = norm(t)
    return t if len(t) <= n else t[: n - 1] + "…"


MAX_FIGURE_LINES = 6  # a picture region with more OCR lines than this is treated as text, not as a drawing


def lines_inside(bbox, lines):
    x0, y0, x1, y1 = bbox
    return sum(
        1
        for l in lines
        if x0 <= (l["x0"] + l["x1"]) / 2 <= x1 and y0 <= (l["y0"] + l["y1"]) / 2 <= y1
    )


def figure_regions(bgr, boxes, lines, edges_dbg_ink=None, min_ink=2500):
    """Picture-like regions: thick, compact clusters of ink that are neither boxes, text nor thin connectors."""
    h, w = bgr.shape[:2]
    bg = detect.page_bg(bgr)
    ink = detect.chan_max(np.abs(bgr.astype(np.int16) - bg.astype(np.int16))) > 14
    for l in lines:
        ink[
            max(0, int(l["y0"]) - 1) : int(l["y1"]) + 2,
            max(0, int(l["x0"]) - 1) : int(l["x1"]) + 2,
        ] = False
    ink &= ~detect.box_mask(boxes, (h, w), 4)
    m8 = ink.astype(np.uint8)
    # thin things (connectors, bars of lines, outlines) are not pictures: keep only pixels with thickness > 8 px
    dt = cv2.distanceTransform(m8, cv2.DIST_L2, 3)
    thick = (dt >= 4.5).astype(np.uint8)
    thick = (
        cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) & m8
    )
    merged = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    figs = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        real = int(
            thick[y : y + bh, x : x + bw][lab[y : y + bh, x : x + bw] == i].sum()
        )
        if real < min_ink or max(bw, bh) / float(max(1, min(bw, bh))) >= 4.0:
            continue
        # tighten to the ink
        ys, xs = np.where(
            (lab[y : y + bh, x : x + bw] == i) & (m8[y : y + bh, x : x + bw] > 0)
        )
        figs.append(
            dict(
                bbox=[
                    int(x + xs.min()),
                    int(y + ys.min()),
                    int(x + xs.max() + 1),
                    int(y + ys.max() + 1),
                ],
                ink=real,
            )
        )
    figs.sort(key=lambda f: (f["bbox"][1], f["bbox"][0]))
    return figs


def analyze_full(path, crops_dir=None, lines=None):
    """All layers for one image. `lines` (OCR lines) can be injected for tests."""
    res = detect.analyze(path, lines=lines)
    bgr, boxes, lines = res["bgr"], res["boxes"], res["lines"]
    h, w = bgr.shape[:2]
    photo = bool(res.get("photo"))
    plain = photo or bool(
        res.get("text_page")
    )  # no shapes are looked for in a photograph or a page of text
    out = dict(
        path=path,
        size=[w, h],
        lines=lines,
        boxes=boxes,
        edges=res["edges"],
        notes=res["notes"],
        photo=photo,
        text_page=bool(res.get("text_page")),
        adjust=res.get("adjust"),
    )
    # text colours per word
    layers.word_styles(bgr, lines)
    for l in lines:
        l["color"] = layers.text_color(bgr, l)
    # tables first: their boxes are cells, not diagram nodes
    tables = tables_mod.find_tables(boxes)
    cell_ids = {c["box"]["id"] for t in tables for c in t["cells"]}
    out["tables"] = tables
    # columns (process stacks) among the remaining boxes
    out["columns"] = layers.find_columns(
        bgr, boxes, skip_ids=cell_ids, explicit_edges=res["edges"]
    )
    # arrows and lines (not in a photograph or a page of text: noise and glyph edges there look like block arrows and drawings)
    if plain:
        arrows, vlines, links = [], [], []
    else:
        arrows = layers.block_arrows(bgr, lines, boxes)
        ignore = [a["bbox"] for a in arrows] + [
            (int(l["x0"]), int(l["y0"]), int(l["x1"]), int(l["y1"])) for l in lines
        ]
        ignore += [b["bbox"] for b in boxes]
        vlines = layers.vertical_lines(bgr, ignore)
        links = layers.link_arrows(arrows, vlines)
    out["arrows"], out["vlines"], out["links"] = arrows, vlines, links
    # picture regions
    figs = [] if plain else figure_regions(bgr, boxes, lines)
    for f in figs:
        f.update(layers.figure_facts(bgr, f, arrows, vlines, links))
        xs0 = (
            [f["bbox"][0]]
            + [a["bbox"][0] for a in f["arrows"]]
            + [l["x"] - 3 for l in f["lines"]]
        )
        ys0 = (
            [f["bbox"][1]]
            + [a["bbox"][1] for a in f["arrows"]]
            + [l["y0"] for l in f["lines"]]
        )
        xs1 = (
            [f["bbox"][2]]
            + [a["bbox"][2] for a in f["arrows"]]
            + [l["x"] + 3 for l in f["lines"]]
        )
        ys1 = (
            [f["bbox"][3]]
            + [a["bbox"][3] for a in f["arrows"]]
            + [l["y1"] for l in f["lines"]]
        )
        f["bbox"] = [int(min(xs0)), int(min(ys0)), int(max(xs1)), int(max(ys1))]
    figs.sort(key=lambda f: ((f["bbox"][1] + f["bbox"][3]) // 2 // 120, f["bbox"][0]))
    stem = os.path.basename(path).split(".")[0]
    for i, f in enumerate(figs, 1):
        f["id"] = f"f{i}"
        if crops_dir:
            os.makedirs(crops_dir, exist_ok=True)
            x0, y0, x1, y1 = f["bbox"]
            pad = 12
            f["crop_file"] = os.path.join(crops_dir, f"{stem}_{f['id']}.png")
            cv2.imwrite(
                f["crop_file"],
                bgr[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad],
            )
        # figures beside a table: which table row band they are in
        cy = (f["bbox"][1] + f["bbox"][3]) / 2
        for t in tables:
            if (
                f["bbox"][0] >= t["bbox"][2] - 5
                and t["bbox"][1] - 10 <= cy <= t["bbox"][3] + 10
            ):
                for ri in range(len(t["ys"]) - 1):
                    if t["ys"][ri] - 5 <= cy <= t["ys"][ri + 1] + 5:
                        f["beside_table_row"] = ri + 1
    keep = []
    for f in figs:
        x0, y0, x1, y1 = f["bbox"]
        reg = bgr[y0:y1, x0:x1] // 24
        keys = (
            reg[..., 0].astype(np.int32) * 400
            + reg[..., 1].astype(np.int32) * 20
            + reg[..., 2]
        )
        f["colors"] = int((np.unique(keys, return_counts=True)[1] >= 20).sum())
        # a region that holds a page of text lines is text, not a drawing: its lines must reach the report
        if (f["colors"] >= 25 or f["arrows"]) and lines_inside(
            f["bbox"], lines
        ) <= MAX_FIGURE_LINES:
            keep.append(f)
    for i, f in enumerate(keep, 1):
        if f["id"] != f"f{i}" and f.get("crop_file"):
            new = f["crop_file"].replace(f"_{f['id']}.png", f"_f{i}.png")
            os.replace(f["crop_file"], new)
            f["crop_file"] = new
        f["id"] = f"f{i}"
    figs = keep
    out["figures"] = figs
    # free text = OCR lines not inside a box or figure
    out["free"] = res["free"]
    return out


def table_text(t):
    nr, nc = len(t["ys"]) - 1, len(t["xs"]) - 1
    rows = [
        f"TABLE: {nr} rows x {nc} columns at x{t['bbox'][0]}-{t['bbox'][2]} y{t['bbox'][1]}-{t['bbox'][3]}",
        "(rows and columns count from 1; rowspan/colspan mark merged cells; [colour]…[/] marks coloured words)",
    ]
    for c in sorted(t["cells"], key=lambda c: (c["r0"], c["c0"])):
        rs, cs = c["r1"] - c["r0"], c["c1"] - c["c0"]
        span = (f" rowspan={rs}" if rs > 1 else "") + (
            f" colspan={cs}" if cs > 1 else ""
        )
        txt = (
            " ".join(layers.styled_text(l) for l in c["box"]["lines"])
            or c["box"]["text"]
        )
        rows.append(f"  row {c['r0'] + 1}, col {c['c0'] + 1}{span}: {txt}")
    return "\n".join(rows)


def tree_lines(boxes, edges, skip_ids, limits=None):
    """The outline of the arrow connections; ``limits`` (id -> characters shown) collects what the outline shortened."""
    byid = {b["id"]: b for b in boxes}
    kids, has_parent = {}, set()
    for a, b in edges:
        if a in skip_ids or b in skip_ids:
            continue
        kids.setdefault(a, []).append(b)
        has_parent.add(b)
    roots = [b["id"] for b in boxes if b["id"] in kids and b["id"] not in has_parent]
    lines, seen = [], set()

    def rec(i, depth):
        b = byid[i]
        label = clip(b["text"], TREE_CLIP) or "(no text)"
        if limits is not None:
            limits[i] = min(limits.get(i, TREE_CLIP), TREE_CLIP)
        mark = " (again)" if i in seen else ""
        lines.append("  " * depth + f'- [{i}] "{label}"{mark}')
        if i in seen:
            return
        seen.add(i)
        for k in sorted(kids.get(i, []), key=lambda j: byid[j]["bbox"][0]):
            rec(k, depth + 1)

    for r in sorted(roots, key=lambda j: byid[j]["bbox"][0]):
        rec(r, 0)
    return lines


def figure_fact_lines(f):
    """The exact facts about the arrows and lines inside one picture region, one line each."""
    out = []
    if f["arrows"]:
        for lk in f["links"]:
            a, l = lk["arrow"], lk["line"]
            tgt = (
                f"; its tip touches a {l['kind']} vertical line at x={l['x']}"
                if l
                else "; no line next to its tip"
            )
            out.append(
                f"  - block arrow labelled \"{a['label']}\", {a['color']}, points {a['direction']}{tgt}"
            )
    for l in f["lines"]:
        out.append(
            f"  - {l['kind']} vertical line at x={l['x']} from y={l['y0']} to y={l['y1']}"
        )
    return out


def figure_text(f):
    """Header and facts of one picture region, as lines."""
    x0, y0, x1, y1 = f["bbox"]
    beside = (
        f" - it sits to the right of table row {f['beside_table_row']}"
        if f.get("beside_table_row")
        else ""
    )
    head = (
        f"FIGURE {f['id']} at x{x0}-{x1} y{y0}-{y1}{beside} "
        "(a drawing or picture; cut out as a separate crop for the vision model):"
    )
    return [head] + figure_fact_lines(f)


def render(info):
    boxes = info["boxes"]
    byid = {b["id"]: b for b in boxes}
    W, H = info["size"]
    cell_ids = {c["box"]["id"] for t in info["tables"] for c in t["cells"]}
    col_ids = {m for c in info["columns"] for m in c["members"]}
    # what the sections shortened: box id -> characters of its text shown; free lines
    limits, long_lines = {}, []
    out = [
        f"IMAGE STRUCTURE (found by pixel analysis, not by a language model; image {W}x{H} px, x to the right, y downward)"
    ]
    adj = info.get("adjust")
    if adj and adj.get("used"):
        out.append(
            f"NOTE: the letters are small (about {adj['median_h']:.0f} px), so the text was read again from a copy enlarged "
            f"{adj['k']:g}x, which gave {adj['after'] / max(adj['before'], 1):.1f} times the readable letters of the first reading. "
            "All positions are in the pixels of the original picture."
        )
    if info.get("photo") or info.get("text_page"):
        what = (
            "a photograph"
            if info.get("photo")
            else "a page of text lines (a document, a terminal, a photo of a screen)"
        )
        out.append(
            f"NOTE: this looks like {what}, so arrows, drawings and connections are not looked for. "
            "Letters can be misread: digits (0 and 8, 1 and 7), punctuation and letters that look alike are the least reliable."
        )
    seq = {
        frozenset(p)
        for c in info["columns"]
        for p in zip(c["members"], c["members"][1:])
    }
    edges = [
        e
        for e in info["edges"]
        if e[0] not in cell_ids and e[1] not in cell_ids and frozenset(e) not in seq
    ]
    if edges:
        out.append("")
        out.append("CONNECTIONS (arrows run parent -> child; indentation = depth):")
        out += tree_lines(boxes, edges, cell_ids, limits)
        out.append("(boxes not in this tree are listed below only if they carry text)")
    for t in info["tables"]:
        out.append("")
        out.append(table_text(t))
    for i, c in enumerate(info["columns"], 1):
        out.append("")
        how = (
            "joined by a bar or line between consecutive boxes"
            if c["linked"] == c["pairs"]
            else f"bars/lines visible between {c['linked']} of {c['pairs']} consecutive boxes"
        )
        out.append(f"COLUMN {i} (a vertical sequence, read top to bottom; {how}):")
        for j, m in enumerate(c["members"]):
            b = byid[m]
            limits[m] = min(limits.get(m, BOX_CLIP), BOX_CLIP)
            out.append(
                f"  {j + 1}. [{m}] \"{clip(b['text'], BOX_CLIP)}\""
                + (
                    "  (column title; filled "
                    + layers.color_name(b["fill"][::-1])
                    + ")"
                    if j == 0 and b["kind"] == "color"
                    else ""
                )
            )
    shown = cell_ids | col_ids
    structured = bool(edges or info["tables"] or info["columns"])
    loose = [
        b
        for b in boxes
        if b["id"] not in shown and b["text"] and not any(b["id"] in e for e in edges)
    ]
    if not structured:
        loose = (
            []
        )  # boxes of a screenshot are nested containers, not nodes: list the text lines with positions instead
    if loose:
        out.append("")
        out.append("OTHER TEXT BOXES:")
        for b in loose:
            limits[b["id"]] = min(limits.get(b["id"], BOX_CLIP), BOX_CLIP)
            out.append(
                f"  [{b['id']}] x{b['bbox'][0]}-{b['bbox'][2]} y{b['bbox'][1]}-{b['bbox'][3]} \"{clip(b['text'], BOX_CLIP)}\""
            )
    for f in info["figures"]:
        out.append("")
        out += figure_text(f)
    in_fig = {id(lk["arrow"]) for f in info["figures"] for lk in f["links"]}
    orphans = [lk for lk in info.get("links", []) if id(lk["arrow"]) not in in_fig]
    if orphans:
        out.append("")
        out.append("BLOCK ARROWS (not inside a detected picture region):")
        for lk in orphans:
            a, l = lk["arrow"], lk["line"]
            tgt = (
                f"; its tip touches a {l['kind']} vertical line at x={l['x']}"
                if l
                else "; no line next to its tip"
            )
            out.append(
                f"  - at x{a['bbox'][0]}-{a['bbox'][2]} y{a['bbox'][1]}-{a['bbox'][3]}: arrow labelled \"{a['label']}\", {a['color']}, points {a['direction']}{tgt}"
            )

    def in_any(l, rects):
        cx, cy = (l["x0"] + l["x1"]) / 2, (l["y0"] + l["y1"]) / 2
        return any(a <= cx <= c and b <= cy <= d for (a, b, c, d) in rects)

    rects = [f["bbox"] for f in info["figures"]] + [a["bbox"] for a in info["arrows"]]
    pool = info["free"] if structured else info["lines"]
    free = [l for l in pool if l["text"].strip() and not in_any(l, rects)]
    if not structured:
        free.sort(key=lambda l: (round((l["y0"] + l["y1"]) / 2 / 14), l["x0"]))
    if free:
        out.append("")
        out.append(
            "OTHER TEXT (outside boxes and tables):"
            if structured
            else "TEXT LINES (no boxes, tables or arrows were found; each line with its position, reading order):"
        )
        for l in free:
            where = f"x{int(l['x0'])}-{int(l['x1'])} y{int(l['y0'])}-{int(l['y1'])}"
            text = layers.styled_text(l)
            if len(norm(text)) > LINE_CLIP:
                long_lines.append((where, text))
            out.append(f'  {where} "{clip(text, LINE_CLIP)}"')
    out += full_text_lines(boxes, limits, long_lines)
    return "\n".join(out)


def full_text_lines(boxes, limits, long_lines):
    """The FULL TEXT section: every box text and free line that a section above shortened, in full (last, so a cut at
    the end of the report takes it first). Nothing is added when nothing was shortened.
    """
    entries = []
    for b in boxes:
        limit = limits.get(b["id"])
        if limit is not None and len(norm(b["text"])) > limit:
            entries.append(f"  [{b['id']}] \"{clip(b['text'], FULL_TEXT_ENTRY_MAX)}\"")
    for where, text in long_lines:
        entries.append(f'  {where} "{clip(text, FULL_TEXT_ENTRY_MAX)}"')
    if not entries:
        return []
    out = [
        "",
        "FULL TEXT (the OCR text of the boxes and lines whose text is shortened above; [bN] is the box with that id; "
        "keep these words unless they are clearly garbled):",
    ]
    used = 0
    for n, entry in enumerate(entries):
        if used + len(entry) > FULL_TEXT_MAX_CHARS and n:
            out.append(
                f"  (… {len(entries) - n} more shortened texts are not repeated here)"
            )
            break
        out.append(entry)
        used += len(entry) + 1
    return out


if __name__ == "__main__":
    p = sys.argv[1]
    info = analyze_full(p, crops_dir="/tmp/crops")
    print(render(info))
