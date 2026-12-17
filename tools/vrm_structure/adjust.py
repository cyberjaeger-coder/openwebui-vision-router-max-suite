"""Small letters and photographs: read the text again, enlarged, when the first reading shows that the letters are small.

The first reading is what the analysis always did. When it shows small letters (a photo of a screen or a page, a screenshot of a
large display) the region that holds the text is read again from an enlarged copy, and that reading is used only when it
clearly reads more. Pictures with letters of a normal size are not touched, so they cost nothing and read exactly as before.
Every position is mapped back to the pixels of the original picture; nothing else in the report changes.

Measured on one real photo of a console (about 490 words, text 9 px high): the first reading found 46 % of the words, a
reading from a 2x enlargement 63 to 68 %, 2.5x and 3x about 70 %. The result swings with the factor (1.5x found 21 %, with the
detector missing half of the lines, 1.25x and 1.75x found 53 to 65 %), which is why a second factor is tried when the first one
does not gain enough. Straightening the tilt, CLAHE and level stretching were tried and did not help.
"""

import math
import os
import time

import cv2
import numpy as np

# letters are small when the OCR boxes are lower than SMALL_BOX_H (px), or lower than PLAIN_SMALL_H in a photograph or on a page
# of text (a terminal, a document, a photo of a screen): blurred small text makes tall merged boxes there, and enlarging costs
# little; the enlargement aims at boxes of TARGET_BOX_H
SMALL_BOX_H = 17.0
PLAIN_SMALL_H = 28.0
TARGET_BOX_H = 30.0
# lines read with confidence that the decision needs
MIN_LINES = 8
# the enlarged reading must give this many times the readable letters of the first one; when the first enlarged reading
# gains less than RETRY_GAIN, another factor is tried
MIN_GAIN = 1.10
RETRY_GAIN = 1.30
MIN_FACTOR, MAX_FACTOR = 1.25, 3.0
# detector sizes: one engine is kept per size
SIDES = (1024, 1600, 2048, 2560, 3200, 4000)
# the text region is cut this many line heights wider than the lines found
MARGIN_LINES = 2.0

# megapixels of an enlarged copy (memory: about 250 MB per MP) and seconds one picture may take
MAX_MP = float(os.environ.get("VRM_ADJUST_MAX_MP", "3.2"))
MAX_SECONDS = float(os.environ.get("VRM_ADJUST_MAX_SECONDS", "45"))
ENABLED = os.environ.get("VRM_ADJUST", "on").lower() not in ("off", "0", "no", "false")

# a photograph: this share of the pixels differs from its 5x5 median by 2 grey levels or more, and the picture has this many
# colours (24-level bins of 50 px, measured on a copy of at most 1280 px). Clean diagrams measured 0.0 to 0.16 and 11 to 203.
PHOTO_NOISE = 0.30
PHOTO_COLOURS = 100
# a picture with this many lines of text and (almost) no boxes is a page of text, not a diagram
TEXT_PAGE_LINES = 30
TEXT_PAGE_MAX_BOXES = 2


def good_lines(lines):
    return [l for l in lines if l.get("conf", 0) >= 0.6 and len(l["text"].strip()) >= 3]


def readable(lines):
    """How much was read with some confidence: the letters of the lines whose confidence is 0.6 or more."""
    return sum(
        sum(c.isalpha() for c in l["text"]) for l in lines if l.get("conf", 0) >= 0.6
    )


def median_box_height(lines):
    good = good_lines(lines)
    return float(np.median([l["y1"] - l["y0"] for l in good])) if good else 0.0


def photo_stats(bgr):
    """(noise share, colour count) of a picture, measured on a copy of at most 1280 px: a photograph has noise and many colours."""
    h, w = bgr.shape[:2]
    s = 1280.0 / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    nz = float(
        (np.abs(g.astype(np.int16) - cv2.medianBlur(g, 5).astype(np.int16)) >= 2).mean()
    )
    q = (bgr // 24).astype(np.int32)
    keys = q[..., 0] * 400 + q[..., 1] * 20 + q[..., 2]
    ncol = int((np.unique(keys, return_counts=True)[1] >= 50).sum())
    return nz, ncol


def is_photo(bgr):
    """True for a photograph (noise and many colours): flat-colour shapes found in one are noise, not arrows or drawings."""
    nz, ncol = photo_stats(bgr)
    return nz >= PHOTO_NOISE and ncol >= PHOTO_COLOURS


def is_text_page(lines, boxes):
    """True for a page of text (a document, a terminal, a photo of a screen): many lines and no boxes or tables around them.
    Such a picture holds no connections, block arrows or drawings; shapes found in one are noise.
    """
    return (
        len(good_lines(lines)) >= TEXT_PAGE_LINES and len(boxes) <= TEXT_PAGE_MAX_BOXES
    )


def plan(bgr, lines, plain=False):
    """What to read again: None, or dict(k=factor, region=(x0, y0, x1, y1), median_h=...). Needs small letters."""
    good = good_lines(lines)
    if not ENABLED or len(good) < MIN_LINES:
        return None
    mh = median_box_height(lines)
    if mh <= 0 or mh >= (PLAIN_SMALL_H if plain else SMALL_BOX_H):
        return None
    h, w = bgr.shape[:2]
    pad = int(MARGIN_LINES * max(mh, 10.0))
    x0 = max(0, int(min(l["x0"] for l in lines)) - pad)
    y0 = max(0, int(min(l["y0"] for l in lines)) - pad)
    x1 = min(w, int(max(l["x1"] for l in lines)) + pad)
    y1 = min(h, int(max(l["y1"] for l in lines)) + pad)
    k = min(MAX_FACTOR, max(MIN_FACTOR, TARGET_BOX_H / mh))
    return dict(k=round(k * 4) / 4.0, region=(x0, y0, x1, y1), median_h=mh)


def fit_factor(k, region):
    """The factor, lowered when the enlarged copy would be larger than MAX_MP megapixels; None when it would be under MIN_FACTOR."""
    x0, y0, x1, y1 = region
    area = float((x1 - x0) * (y1 - y0))
    cap = math.sqrt(MAX_MP * 1e6 / max(area, 1.0))
    k = min(k, cap)
    return None if k < MIN_FACTOR else math.floor(k * 4) / 4.0


def side_for(img):
    need = max(img.shape[:2])
    for s in SIDES:
        if s >= need:
            return s
    return SIDES[-1]


def read_enlarged(bgr, region, k, reader):
    """One reading of the region from a copy enlarged k times; the lines come back in the pixels of the original picture."""
    x0, y0, x1, y1 = region
    crop = bgr[y0:y1, x0:x1]
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    lines = reader(big, side_for(big))
    for l in lines:
        for key, off in (("x0", x0), ("x1", x0), ("y0", y0), ("y1", y0)):
            l[key] = round(l[key] / k + off, 2)
        for wd in l.get("words", []):
            for key, off in (("x0", x0), ("x1", x0), ("y0", y0), ("y1", y0)):
                wd[key] = round(wd[key] / k + off, 2)
    return lines


def improve(bgr, lines, reader, plain=False):
    """(lines, info). `reader(image, side)` reads an image array into lines; `plain`: a photograph or a page of text. info is None
    when there were no small letters to read again."""
    p = plan(bgr, lines, plain)
    if p is None:
        return lines, None
    t0 = time.time()
    base = readable(lines)
    tried = []
    best = (base, lines, 1.0)
    k = fit_factor(p["k"], p["region"])
    factors = [k] if k else []
    for step in range(2):
        if not factors:
            break
        kk = factors.pop(0)
        got = read_enlarged(bgr, p["region"], kk, reader)
        r = readable(got)
        tried.append((kk, r))
        if r > best[0]:
            best = (r, got, kk)
        gained = best[0] / float(max(base, 1))
        if step == 0 and gained < RETRY_GAIN and time.time() - t0 < MAX_SECONDS / 2:
            alt = fit_factor(max(MIN_FACTOR, kk * 0.625), p["region"])
            if alt and abs(alt - kk) >= 0.25:
                factors.append(alt)
    if best[2] == 1.0 or best[0] < MIN_GAIN * max(base, 1):
        return lines, dict(
            used=False,
            median_h=p["median_h"],
            before=base,
            tried=tried,
            secs=round(time.time() - t0, 1),
        )
    return best[1], dict(
        used=True,
        k=best[2],
        median_h=p["median_h"],
        before=base,
        after=best[0],
        tried=tried,
        region=p["region"],
        secs=round(time.time() - t0, 1),
    )
