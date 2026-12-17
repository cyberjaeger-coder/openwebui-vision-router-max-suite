"""Layers on top of detect.py: colour names, columns (process stacks), block arrows, vertical lines, figure facts."""

import cv2
import numpy as np

from . import detect


# ---------------------------------------------------------------- colour names
def color_name(bgr_mean):
    b, g, r = [float(v) for v in bgr_mean]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 70:
        return "black"
    if mx - mn < 14:
        return "white" if mx > 215 else ("light gray" if mx > 150 else "gray")
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if h < 8 or h >= 170:
        name = "red"
    elif h < 20:
        name = "orange"
    elif h < 36:
        name = "yellow"
    elif h < 85:
        name = "green"
    elif h < 100:
        name = "teal"
    elif h < 130:
        name = "blue"
    elif h < 160:
        name = "purple"
    else:
        name = "pink"
    return ("light " + name) if (s < 130 and v > 190) else name


def text_color(bgr, line):
    """Colour of the glyphs of an OCR line ('black' for ordinary dark text, 'white' for light text on a dark fill)."""
    x0, y0, x1, y1 = [int(v) for v in (line["x0"], line["y0"], line["x1"], line["y1"])]
    crop = bgr[max(0, y0) : y1, max(0, x0) : x1]
    if crop.size == 0:
        return "black"
    flat = crop.reshape(-1, 3).astype(np.float32)
    lum = flat[:, 2] * 0.299 + flat[:, 1] * 0.587 + flat[:, 0] * 0.114
    if np.median(lum) < 110:
        return "white"
    dark = flat[lum <= np.percentile(lum, 8)]
    name = color_name(dark.mean(axis=0))
    return "black" if name in ("black", "gray", "light gray", "white") else name


def word_styles(bgr, lines):
    """Adds colour and bold flag to every word of every OCR line (words come from the OCR engine)."""
    pending = []
    for l in lines:
        for wd in l.get("words", []):
            x0, y0, x1, y1 = [int(v) for v in (wd["x0"], wd["y0"], wd["x1"], wd["y1"])]
            crop = bgr[max(0, y0) : y1, max(0, x0) : x1]
            if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 4:
                wd["color"], wd["ink"], wd["h"] = "black", 0.0, 0
                pending.append(wd)
                continue
            flat = crop.reshape(-1, 3).astype(np.float32)
            lum = flat[:, 2] * 0.299 + flat[:, 1] * 0.587 + flat[:, 0] * 0.114
            med = float(np.median(lum))
            if med < 110:
                wd["color"], wd["ink"] = "white", 0.0
            else:
                sel = lum < 0.62 * med
                if sel.sum() < 6:
                    wd["color"], wd["ink"] = "black", 0.0
                else:
                    px = flat[sel]
                    px = px[np.argsort(px.mean(axis=1))[: max(6, int(len(px) * 0.4))]]
                    mean_px = px.mean(axis=0)
                    hsv = cv2.cvtColor(np.uint8([[mean_px]]), cv2.COLOR_BGR2HSV)[0, 0]
                    name = color_name(mean_px)
                    strong = (
                        int(hsv[1]) >= 90 and int(hsv[2]) >= 110
                    )  # weaker tints are anti-aliasing, not colour
                    wd["color"] = (
                        name
                        if (
                            strong
                            and name not in ("black", "gray", "light gray", "white")
                        )
                        else "black"
                    )
                    wd["ink"] = float(sel.mean())
            wd["h"] = y1 - y0
            pending.append(wd)
    # bold: clearly more ink than other words of the same height on the page
    for wd in pending:
        ref = [
            o["ink"]
            for o in pending
            if o["ink"] > 0 and abs(o["h"] - wd["h"]) <= 0.2 * max(wd["h"], 1)
        ]
        wd["bold"] = bool(
            len(ref) >= 8
            and wd["ink"] > 0
            and len(wd["text"]) >= 2
            and wd["ink"] >= 1.28 * float(np.median(ref))
        )


USE_BOLD = False


def styled_text(line):
    """Line text with inline marks only where style differs: [colour]…[/] (and **bold** when USE_BOLD)."""
    ws = line.get("words") or []
    if not ws:
        return line["text"]
    parts, i = [], 0
    while i < len(ws):
        c, b = ws[i].get("color", "black"), (ws[i].get("bold", False) and USE_BOLD)
        j = i
        while (
            j + 1 < len(ws)
            and ws[j + 1].get("color", "black") == c
            and (ws[j + 1].get("bold", False) and USE_BOLD) == b
        ):
            j += 1
        seg = " ".join(w["text"] for w in ws[i : j + 1])
        if b:
            seg = "**" + seg + "**"
        if c not in ("black", "white"):
            seg = f"[{c}]{seg}[/]"
        parts.append(seg)
        i = j + 1
    return " ".join(parts)


# ---------------------------------------------------------------- columns (process stacks)
def _aligned(a, b, tol_frac=0.10):
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    w = max(ax1 - ax0, bx1 - bx0)
    tol = max(12, tol_frac * w)
    return abs(ax0 - bx0) <= tol and abs(ax1 - bx1) <= tol


def find_columns(bgr, boxes, skip_ids=(), explicit_edges=(), max_gap=45, min_members=3):
    """Vertical stacks of equally wide boxes (a process drawn as a column). Bars or lines in the gaps are evidence of order."""
    cand = [b for b in boxes if b["text"] and b["id"] not in skip_ids]
    cand.sort(key=lambda b: b["bbox"][1])
    linked_explicit = {frozenset(e) for e in explicit_edges}
    parent = {b["id"]: b["id"] for b in cand}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(cand):
        for b in cand[i + 1 :]:
            gap = b["bbox"][1] - a["bbox"][3]
            if gap < 3 or gap > max_gap or not _aligned(a, b):
                continue
            parent[find(a["id"])] = find(b["id"])
    groups = {}
    for b in cand:
        groups.setdefault(find(b["id"]), []).append(b)
    bg = detect.page_bg(bgr)
    out = []
    all_group_ids = [
        {b["id"] for b in g} for g in groups.values() if len(g) >= min_members
    ]
    for g in groups.values():
        if len(g) < min_members:
            continue
        g.sort(key=lambda b: b["bbox"][1])
        if all(
            frozenset((a["id"], b["id"])) in linked_explicit for a, b in zip(g, g[1:])
        ):
            continue
        pairs, linked = 0, 0
        for a, b in zip(g, g[1:]):
            gy0, gy1 = a["bbox"][3] + 2, b["bbox"][1] - 2
            if gy1 - gy0 < 3:
                continue
            cx = (
                max(a["bbox"][0], b["bbox"][0]) + min(a["bbox"][2], b["bbox"][2])
            ) // 2
            strip = bgr[gy0:gy1, max(0, cx - 25) : cx + 25].astype(np.int16)
            ink = (
                (detect.chan_max(np.abs(strip - bg.astype(np.int16))) > 28).mean()
                if strip.size
                else 0
            )
            pairs += 1
            linked += 1 if ink >= 0.35 else 0
        members = [b["id"] for b in g]
        # a title box above the stack (not aligned with its members, so not part of it)
        first = g[0]["bbox"]
        in_group = set(members)
        best = None
        for hb in cand:
            if hb["id"] in in_group:
                continue
            hy = first[1] - hb["bbox"][3]
            ov = min(first[2], hb["bbox"][2]) - max(first[0], hb["bbox"][0])
            stack_w = max(b["bbox"][2] for b in g) - min(b["bbox"][0] for b in g)
            wide = (
                hb["bbox"][2] - hb["bbox"][0]
            ) > 1.25 * stack_w  # a box spanning several columns is a parent, not a title
            if (
                not wide
                and 0 <= hy <= 110
                and ov >= 0.6 * min(first[2] - first[0], hb["bbox"][2] - hb["bbox"][0])
                and frozenset((hb["id"], g[0]["id"])) not in linked_explicit
            ):
                if best is None or hy < best[0]:
                    best = (hy, hb)
        if best and not any(best[1]["id"] in o for o in all_group_ids):
            members.insert(0, best[1]["id"])
        out.append(
            dict(
                members=members,
                pairs=pairs,
                linked=linked,
                bbox=[
                    min(b["bbox"][0] for b in g),
                    g[0]["bbox"][1],
                    max(b["bbox"][2] for b in g),
                    g[-1]["bbox"][3],
                ],
            )
        )
    out.sort(key=lambda c: c["bbox"][0])
    return out


# ---------------------------------------------------------------- flat-colour components, block arrows
def flat_components(bgr, tol=10, min_area=500, max_area=40000, skip_mask=None):
    h, w = bgr.shape[:2]
    mx = detect.chan_max(bgr)
    bgr16 = bgr.astype(np.int16)
    cand = (~detect.bg_mask(bgr, 9)) & (mx > 80)
    if skip_mask is not None:
        cand &= ~skip_mask
    key = (
        (bgr[..., 0] // 8).astype(np.int32) * 1024
        + (bgr[..., 1] // 8).astype(np.int32) * 32
        + (bgr[..., 2] // 8).astype(np.int32)
    )
    keys, counts = np.unique(key[cand], return_counts=True)
    used = np.zeros((h, w), bool)
    out = []
    for idx in np.argsort(-counts)[:80]:
        if counts[idx] < min_area * 0.4:
            break
        sel = (key == keys[idx]) & cand & ~used
        if sel.sum() < min_area * 0.4:
            continue
        mean = detect.mean_color(bgr, sel)
        mask = (
            (detect.chan_max(np.abs(bgr16 - mean.astype(np.int16))) <= tol)
            & ~used
            & cand
        ).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, a = st[i]
            if a < min_area or a > max_area:
                continue
            comp = (lab[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
            closed = cv2.morphologyEx(
                comp,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
            )
            filled = detect.fill_holes(closed) > 0
            used[y : y + bh, x : x + bw] |= filled
            inner = cv2.erode(filled.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            dark = int(
                (inner & (detect.chan_max(bgr[y : y + bh, x : x + bw]) < 110)).sum()
            )
            own = detect.mean_color(bgr[y : y + bh, x : x + bw], comp > 0)
            out.append(
                dict(
                    bbox=[int(x), int(y), int(x + bw), int(y + bh)],
                    mask=filled,
                    color=[int(c) for c in own[::-1]],
                    area=int(filled.sum()),
                    fill=float(filled.sum()) / (bw * bh),
                    glyph_px=dark,
                )
            )
    return out


def arrow_direction(mask):
    """Direction of a block arrow from its silhouette. Returns (name, tip_xy_in_mask_coords) or (None, None).

    The head is where the silhouette is wider than the stem and then narrows to a point; the tip end is the end of the
    long axis whose extreme cross-section is thinner."""
    h, w = mask.shape
    horizontal = w >= h
    prof = mask.sum(axis=0) if horizontal else mask.sum(axis=1)
    n = len(prof)
    k = max(3, int(n * 0.12))
    a, b = float(prof[:k].mean()), float(prof[-k:].mean())
    if abs(a - b) < 0.15 * max(a, b, 1):
        return None, None
    if horizontal:
        if a < b:
            ys = np.where(mask[:, :k].any(axis=1))[0]
            return "left", (0, int(ys.mean()) if len(ys) else h // 2)
        ys = np.where(mask[:, -k:].any(axis=1))[0]
        return "right", (w - 1, int(ys.mean()) if len(ys) else h // 2)
    if a < b:
        xs = np.where(mask[:k, :].any(axis=0))[0]
        return "up", (int(xs.mean()) if len(xs) else w // 2, 0)
    xs = np.where(mask[-k:, :].any(axis=0))[0]
    return "down", (int(xs.mean()) if len(xs) else w // 2, h - 1)


def read_letter(bgr, bbox, mask):
    """Letter inside a labelled block: OCR of the glyph (black pixels, away from the silhouette's border), upscaled on white."""
    x0, y0, x1, y1 = bbox
    crop = bgr[y0:y1, x0:x1]
    glyph = detect.chan_max(crop) < 50
    glyph[:4, :] = glyph[-4:, :] = False
    glyph[:, :4] = glyph[:, -4:] = False
    ys, xs = np.where(glyph)
    if len(xs) < 10:
        return "?"
    g = np.full((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1), 255, np.uint8)
    g[ys - ys.min(), xs - xs.min()] = 0
    g = cv2.resize(g, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    g = cv2.copyMakeBorder(g, 20, 20, 40, 40, cv2.BORDER_CONSTANT, value=255)
    r = detect.ocr_array(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    txt = "".join(c for l in r for c in l["text"] if c.isalnum()).strip()
    return txt[:3].upper() if txt else "?"


def block_arrows(bgr, lines, skip_boxes=()):
    """Labelled block arrows: a flat colour shape with a dark glyph inside and an arrow-like silhouette."""
    h, w = bgr.shape[:2]
    skip = np.zeros((h, w), bool)
    for b in skip_boxes:
        x, y, m = b["_m"]
        skip[y : y + m.shape[0], x : x + m.shape[1]] |= m
    out = []
    for c in flat_components(bgr, min_area=700, max_area=20000, skip_mask=skip):
        x0, y0, x1, y1 = c["bbox"]
        bw, bh = x1 - x0, y1 - y0
        if (
            not (0.40 <= c["fill"] <= 0.90)
            or c["glyph_px"] < 25
            or max(bw, bh) / float(max(1, min(bw, bh))) < 1.0
        ):
            continue
        d, tip = arrow_direction(c["mask"])
        if d is None:
            continue
        label = read_letter(bgr, c["bbox"], c["mask"])
        out.append(
            dict(
                bbox=c["bbox"],
                color=color_name(c["color"][::-1]),
                direction=d,
                tip=[x0 + tip[0], y0 + tip[1]],
                label=label,
            )
        )
    out.sort(key=lambda a: (a["bbox"][1], a["bbox"][0]))
    return out


# ---------------------------------------------------------------- vertical lines (solid and dashed)
def vertical_lines(bgr, ignore_boxes=(), dark=70):
    h, w = bgr.shape[:2]
    m = (detect.chan_max(bgr) < dark).astype(np.uint8)
    for x0, y0, x1, y1 in ignore_boxes:
        m[max(0, y0 - 2) : y1 + 3, max(0, x0 - 2) : x1 + 3] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    solid, segs = [], []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw <= 10 and bh >= 70 and a / float(bw * bh) >= 0.7:
            solid.append(
                dict(kind="solid", x=int(x + bw / 2), y0=int(y), y1=int(y + bh))
            )
        elif bw <= 10 and 8 <= bh <= 45:
            segs.append((x + bw / 2.0, y, y + bh))
    dashed = []
    used = set()
    segs.sort()
    for i, (sx, sy0, sy1) in enumerate(segs):
        if i in used:
            continue
        grp = [(sx, sy0, sy1)]
        for j in range(i + 1, len(segs)):
            if j not in used and abs(segs[j][0] - sx) <= 4:
                grp.append(segs[j])
                used.add(j)
        if len(grp) >= 3:
            ys0 = min(g[1] for g in grp)
            ys1 = max(g[2] for g in grp)
            if ys1 - ys0 >= 60:
                dashed.append(
                    dict(
                        kind="dashed",
                        x=int(sum(g[0] for g in grp) / len(grp)),
                        y0=int(ys0),
                        y1=int(ys1),
                    )
                )
    return sorted(solid + dashed, key=lambda l: (l["x"], l["y0"]))


# ---------------------------------------------------------------- figure facts
def link_arrows(arrows, vlines, reach=40):
    """Each block arrow gets the vertical line its tip touches (nearest within `reach` px, overlapping in y)."""
    links = []
    for a in arrows:
        tx, ty = a["tip"]
        best = None
        for l in vlines:
            if l["y0"] - 20 <= ty <= l["y1"] + 20:
                d = abs(l["x"] - tx)
                if d <= reach and (best is None or d < best[0]):
                    best = (d, l)
        links.append(
            dict(
                arrow=a,
                line=best[1] if best else None,
                gap=int(best[0]) if best else None,
            )
        )
    return links


def figure_facts(bgr, fig, arrows, vlines, links=None):
    x0, y0, x1, y1 = fig["bbox"]
    inside = lambda cx, cy: x0 - 4 <= cx <= x1 + 4 and y0 - 4 <= cy <= y1 + 4
    f_arrows = [
        a
        for a in arrows
        if inside((a["bbox"][0] + a["bbox"][2]) / 2, (a["bbox"][1] + a["bbox"][3]) / 2)
    ]
    f_lines = [l for l in vlines if inside(l["x"], (l["y0"] + l["y1"]) / 2)]
    links = links if links is not None else link_arrows(arrows, vlines)
    ids = {id(a) for a in f_arrows}
    return dict(
        arrows=f_arrows,
        lines=f_lines,
        links=[lk for lk in links if id(lk["arrow"]) in ids],
    )
