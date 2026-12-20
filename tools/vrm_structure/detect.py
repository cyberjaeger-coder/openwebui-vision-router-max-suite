"""Boxes, text assignment and arrow-anchored connections (classical image analysis plus OCR lines)."""

import sys

import cv2
import numpy as np

from . import adjust
from .ocr_engine import engine

_ENG = {}


def _to_lines(r):
    out = []
    if r.txts is None:
        return out
    wr = getattr(r, "word_results", None)
    for i, (b, t, s_) in enumerate(zip(r.boxes, r.txts, r.scores)):
        xs = [p[0] for p in b]
        ys = [p[1] for p in b]
        words = []
        if wr is not None and i < len(wr) and wr[i]:
            for wt, ws, wb in wr[i]:
                wxs = [p[0] for p in wb]
                wys = [p[1] for p in wb]
                words.append(
                    dict(text=wt, x0=min(wxs), y0=min(wys), x1=max(wxs), y1=max(wys))
                )
        out.append(
            dict(
                x0=min(xs),
                y0=min(ys),
                x1=max(xs),
                y1=max(ys),
                text=t,
                conf=float(s_),
                words=words,
            )
        )
    return out


def ocr_lines(path, det="pp-ocrv5_mobile_det.onnx"):
    if det not in _ENG:
        _ENG[det] = engine(det=det)
    return _to_lines(_ENG[det](path, return_word_box=True))


def ocr_image(img, det="pp-ocrv5_mobile_det.onnx", side=1600):
    """Lines (with words) read from an image array; `side` is the detector's size limit, one engine is kept per size."""
    key = (det, side)
    if key not in _ENG:
        _ENG[key] = engine(det=det, side=side)
    return _to_lines(_ENG[key](img, return_word_box=True))


def ocr_array(img, det="pp-ocrv5_mobile_det.onnx"):
    if det not in _ENG:
        _ENG[det] = engine(det=det)
    r = _ENG[det](img)
    out = []
    if r.txts is None:
        return out
    for b, tx, s in zip(r.boxes, r.txts, r.scores):
        xs = [p[0] for p in b]
        ys = [p[1] for p in b]
        out.append(
            dict(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), text=tx, conf=float(s))
        )
    return out


def fill_holes(mask):
    h, w = mask.shape
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = pad.copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return mask | cv2.bitwise_not(ff)[1:-1, 1:-1]


def chan_max(a):
    """Maximum over the last axis (the three colour channels) of an H x W x 3 array: the values of ``a.max(axis=2)``.

    NumPy 2.5.5 needs about 17 times longer for that reduction over a short axis than 2.5.3 did (107 ms against 6 ms for
    a 3.8 megapixel picture; 22 s instead of 8 s for the analysis of one large table photo). Two ``np.maximum`` calls on
    the planes take 4 ms in both, whatever the NumPy version.
    """
    return np.maximum(np.maximum(a[..., 0], a[..., 1]), a[..., 2])


def mean_color(bgr, mask):
    """Mean B, G, R of the pixels where ``mask`` is true: the very numbers that ``bgr[mask].reshape(-1, 3).mean(axis=0)``
    gave (NaN for an empty selection), without copying the pixels, and quick in every NumPy version.

    ``cv2.mean`` multiplies by 1/count, which differs from NumPy's division in the last bit and would turn an exact 255.0
    into 254.99999999999997 (255 into 254 once the callers truncate it), so the whole-number sums are recovered from it
    and divided as NumPy does."""
    sel = mask.astype(np.uint8)
    n = cv2.countNonZero(sel)
    if n == 0:
        return np.full(3, np.nan)
    sums = np.round(np.array(cv2.mean(bgr, mask=sel)[:3]) * n)
    return sums / n


def page_bg(bgr):
    q = (bgr // 4).astype(np.int32)
    key = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]
    keys, counts = np.unique(key, return_counts=True)
    k = keys[np.argmax(counts)]
    return mean_color(bgr, key == k)


def bg_mask(bgr, tol=7):
    bg = page_bg(bgr)
    return chan_max(np.abs(bgr.astype(np.int16) - bg.astype(np.int16))) <= tol


def white_boxes(bgr, min_area=1500, min_fill=0.80):
    white = bg_mask(bgr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    border = set(
        np.unique(
            np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
        ).tolist()
    )
    out = []
    for i in range(1, n):
        if i in border:
            continue
        x, y, w, h, a = st[i]
        if a < min_area or min(w, h) < 18:
            continue
        comp = (lab[y : y + h, x : x + w] == i).astype(np.uint8) * 255
        fa = int((fill_holes(comp) > 0).sum())
        if fa / float(w * h) < min_fill:
            continue
        out.append(
            dict(
                bbox=[int(x), int(y), int(x + w), int(y + h)],
                kind="white",
                fill=[255, 255, 255],
                area=fa,
                solid=a / float(w * h),
                _m=(int(x), int(y), fill_holes(comp) > 0),
            )
        )
    return out


def color_boxes(bgr, min_area=1500, tol=14, min_solid=0.45, min_fill=0.75):
    h, w = bgr.shape[:2]
    mx = chan_max(bgr)
    bgr16 = bgr.astype(np.int16)
    cand = (~bg_mask(bgr, 9)) & (mx > 80)
    key = (
        (bgr[..., 0] // 8).astype(np.int32) * 1024
        + (bgr[..., 1] // 8).astype(np.int32) * 32
        + (bgr[..., 2] // 8).astype(np.int32)
    )
    keys, counts = np.unique(key[cand], return_counts=True)
    used = np.zeros((h, w), bool)
    out = []
    for idx in np.argsort(-counts)[:60]:
        if counts[idx] < min_area * 0.4:
            break
        sel = (key == keys[idx]) & cand & ~used
        if sel.sum() < min_area * 0.4:
            continue
        mean = mean_color(bgr, sel)
        mask = (
            (chan_max(np.abs(bgr16 - mean.astype(np.int16))) <= tol) & ~used & cand
        ).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, a = st[i]
            if a < min_area or min(bw, bh) < 18:
                continue
            comp = (lab[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
            filled = fill_holes(comp)
            fa = int((filled > 0).sum())
            if a / float(bw * bh) < min_solid or fa / float(bw * bh) < min_fill:
                continue
            used[y : y + bh, x : x + bw] |= filled > 0
            out.append(
                dict(
                    bbox=[int(x), int(y), int(x + bw), int(y + bh)],
                    kind="color",
                    fill=[int(c) for c in mean[::-1]],
                    area=fa,
                    solid=a / float(bw * bh),
                    _m=(int(x), int(y), filled > 0),
                )
            )
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(ua) if ua else 0.0


def detect_boxes(bgr):
    cands = white_boxes(bgr) + color_boxes(bgr)
    cands.sort(key=lambda b: -b["area"])
    keep = []
    for c in cands:
        if any(iou(c["bbox"], k["bbox"]) > 0.6 for k in keep):
            continue
        keep.append(c)
    keep.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    for i, b in enumerate(keep):
        b["id"] = f"b{i+1}"
    return keep


def assign_text(boxes, lines):
    for b in boxes:
        b["lines"] = []
    free = []
    for l in lines:
        cx, cy = (l["x0"] + l["x1"]) / 2, (l["y0"] + l["y1"]) / 2
        best = None
        for b in boxes:
            x0, y0, x1, y1 = b["bbox"]
            if x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2:
                ar = (x1 - x0) * (y1 - y0)
                if best is None or ar < best[0]:
                    best = (ar, b)
        (best[1]["lines"] if best else free).append(l)
    for b in boxes:
        b["lines"].sort(key=lambda l: (round(l["y0"] / 8), l["x0"]))
        b["text"] = " ".join(l["text"] for l in b["lines"]).strip()
    return free


def box_mask(boxes, shape, grow=3):
    m = np.zeros(shape, np.uint8)
    for b in boxes:
        x, y, mm = b["_m"]
        m[y : y + mm.shape[0], x : x + mm.shape[1]] |= mm.astype(np.uint8)
    if grow:
        m = cv2.dilate(
            m,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)),
        )
    return m > 0


def bbox_dist(b, pt):
    x0, y0, x1, y1 = b["bbox"]
    dx = max(x0 - pt[0], 0, pt[0] - x1)
    dy = max(y0 - pt[1], 0, pt[1] - y1)
    return (dx * dx + dy * dy) ** 0.5


def nearest_box(boxes, pt, reach, skip=()):
    best = None
    for b in boxes:
        if b["id"] in skip:
            continue
        d = bbox_dist(b, pt)
        if d <= reach and (best is None or d < best[0]):
            best = (d, b)
    return best[1] if best else None


def detect_edges(bgr, boxes, lines, debug=None):
    from skimage.morphology import skeletonize

    h, w = bgr.shape[:2]
    bg = page_bg(bgr)
    ink = chan_max(np.abs(bgr.astype(np.int16) - bg.astype(np.int16))) > 28
    for l in lines:
        # OCR often reads an arrowhead as a bullet or a symbol: such tiny symbol-only "text" must not erase the ink
        if (
            not any(ch.isalnum() for ch in l["text"])
            and (l["x1"] - l["x0"]) <= 32
            and (l["y1"] - l["y0"]) <= 32
        ):
            continue
        ink[
            max(0, int(l["y0"]) - 2) : int(l["y1"]) + 3,
            max(0, int(l["x0"]) - 2) : int(l["x1"]) + 3,
        ] = False
    ink &= ~box_mask(boxes, (h, w), 3)
    inkm = ink.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inkm, connectivity=8)
    thick = cv2.morphologyEx(
        inkm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    )
    nb, labb, stb, cenb = cv2.connectedComponentsWithStats(thick, connectivity=8)
    heads = []
    headmask = np.zeros((h, w), np.uint8)
    for j in range(1, nb):
        x, y, bw, bh, a = stb[j]
        if not (18 <= a <= 600) or max(bw, bh) > 40:
            continue
        ys, xs = np.where(labb == j)
        comp = int(lab[ys[0], xs[0]])
        if comp == 0:
            continue
        headmask[ys, xs] = 1
        heads.append(
            dict(
                comp=comp,
                centroid=[float(xs.mean()), float(ys.mean())],
                area=int(a),
                bbox=[int(x), int(y), int(x + bw), int(y + bh)],
            )
        )
    headzone = cv2.dilate(headmask, np.ones((9, 9), np.uint8)) > 0
    lines_only = ink & ~headzone
    skel = skeletonize(lines_only)
    nbr = cv2.filter2D(
        skel.astype(np.uint8),
        -1,
        np.ones((3, 3), np.float32),
        borderType=cv2.BORDER_CONSTANT,
    ) - skel.astype(np.uint8)
    ends = np.argwhere(skel & (nbr == 1))
    tails = {}
    for ey, ex in ends:
        if headzone[max(0, ey - 3) : ey + 4, max(0, ex - 3) : ex + 4].any():
            continue
        c = int(lab[ey, ex])
        if c:
            tails.setdefault(c, []).append((float(ex), float(ey)))
    comps_heads = {}
    for hd in heads:
        tgt = nearest_box(boxes, hd["centroid"], 18)
        hd["target"] = tgt["id"] if tgt else None
        comps_heads.setdefault(hd["comp"], []).append(hd)
    edges, notes = [], []
    for comp, hs in comps_heads.items():
        tids = {hd["target"] for hd in hs if hd["target"]}
        srcs = []
        for p in tails.get(comp, []):
            sb = nearest_box(boxes, p, 14, skip=tids)
            if sb and sb["id"] not in [s_["id"] for s_ in srcs]:
                srcs.append(sb)
        for hd in hs:
            if not hd["target"]:
                notes.append(
                    f"arrowhead at {[round(v) for v in hd['centroid']]} has no box"
                )
        if not srcs:
            notes.append(
                f"component {comp}: arrowheads to {sorted(tids)} but no source box at a line end"
            )
        for sb in srcs:
            for t in tids:
                if sb["id"] != t:
                    edges.append((sb["id"], t))
    if debug is not None:
        debug.update(heads=heads, ink=inkm, skel=skel, tails=tails)
    return sorted(set(edges)), notes


def analyze(path, det="pp-ocrv5_mobile_det.onnx", lines=None):
    """Boxes and connections of one image. `lines` (OCR lines) can be injected, which is what the tests do."""
    bgr = cv2.imread(path)
    boxes = detect_boxes(bgr)
    adjusted = None
    photo = adjust.is_photo(bgr)
    if lines is None:
        lines = ocr_lines(path, det)
        # small letters (a photo of a screen or page): the text region is read again from an enlarged copy when that reads more
        lines, adjusted = adjust.improve(
            bgr,
            lines,
            lambda im, side: ocr_image(im, det, side),
            plain=photo or adjust.is_text_page(lines, boxes),
        )
    text_page = adjust.is_text_page(lines, boxes)
    free = assign_text(boxes, lines)
    dbg = {}
    if (
        photo or text_page
    ):  # noise, text edges and uneven light look like thin connectors to the search
        edges, notes = [], [
            "connections are not looked for (photograph or page of text)"
        ]
    else:
        edges, notes = detect_edges(bgr, boxes, lines, dbg)
    return dict(
        bgr=bgr,
        lines=lines,
        boxes=boxes,
        free=free,
        edges=edges,
        notes=notes,
        dbg=dbg,
        adjust=adjusted,
        photo=photo,
        text_page=text_page,
    )


def draw(res, out):
    im = res["bgr"].copy()
    byid = {b["id"]: b for b in res["boxes"]}
    for b in res["boxes"]:
        x0, y0, x1, y1 = b["bbox"]
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 160, 0), 2)
        cv2.putText(
            im,
            b["id"],
            (x0 + 3, y0 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    for a, b in res["edges"]:
        ca = byid[a]["bbox"]
        cb = byid[b]["bbox"]
        p = ((ca[0] + ca[2]) // 2, (ca[1] + ca[3]) // 2)
        q = ((cb[0] + cb[2]) // 2, (cb[1] + cb[3]) // 2)
        cv2.arrowedLine(im, p, q, (0, 0, 255), 2, tipLength=0.05)
    for hd in res["dbg"].get("heads", []):
        cv2.circle(
            im, (int(hd["centroid"][0]), int(hd["centroid"][1])), 4, (255, 0, 0), -1
        )
    cv2.imwrite(out, im)


if __name__ == "__main__":
    res = analyze(sys.argv[1])
    for b in res["boxes"]:
        print(b["id"], b["bbox"], b["kind"], b["fill"], "|", b["text"][:70])
    print("edges:", res["edges"])
    print("notes:", res["notes"])
    print("free text:", [l["text"] for l in res["free"]][:10])
    draw(res, sys.argv[2] if len(sys.argv) > 2 else "/tmp/vrm_structure_boxes.png")
