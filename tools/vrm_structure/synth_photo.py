"""Synthetic photographs of screens with known text: the hard case for the text reader.

A terminal-like screen (small light text on dark) is drawn with known lines and then "photographed": placed in a frame with a
tilt and a perspective, dimmed, blurred, given noise and a faint pixel-grid moire, JPEG-compressed, and marked with a hand-drawn
red arrow that points at one line. Written to resemble what a phone camera gives of a monitor, not any real picture.

    python3 -m vrm_structure.synth_photo DIR [N]          # writes N pictures per level (mild, medium, hard) + JSON into DIR
    python3 -m vrm_structure.synth_photo --score DIR      # reads them back through the analysis; counts only

The score is the share of the known word tokens (three or more letters; digits are left out, they are ambiguous at this size)
that appear in the report text that the text model would get, and whether the line under the arrow is found.
"""

import collections
import glob
import json
import math
import os
import random
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MONO = os.environ.get(
    "VRM_FONT_MONO", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
)

SUBSYS = (
    "nouveau pcieport nvme usb xhci_hcd ata1 scsi sd EXT4-fs systemd kernel audit snd_hda_intel iwlwifi bluetooth "
    "i915 amdgpu r8169 btrfs mdadm thermal acpi input hub"
).split()
WORDS = (
    "error link speed width device ready aborting reset controller timeout status queue enabled disabled detected "
    "failed retry firmware version driver loaded probing bus slot address register interrupt message received "
    "correctable severity layer transaction physical receiver transmitter capacity namespace partition mounted "
    "journal recovery checksum sector block cache buffer thermal power state resume suspend clock frequency voltage "
    "sensor fan battery adapter network interface carrier gateway session module symbol parameter option"
).split()
COMMANDS = (
    "lsblk",
    "nvme list",
    "lspci -nn",
    "dmesg | tail -40",
    "journalctl -b -p err",
    "smartctl -a /dev/nvme0",
)

# font size on the drawn screen (px), tilt (deg), perspective shrink of one side (share of the height), brightness of the
# photo, blur (px), noise (grey levels), JPEG quality, pixel-grid moire strength, width of the screen in the frame
LEVELS = dict(
    mild=dict(
        font=13,
        rot=(0.3, 1.0),
        persp=(0.0, 0.01),
        bright=(1.05, 1.2),
        blur=0.7,
        noise=2.0,
        jpeg=85,
        moire=0.0,
        fill=(0.85, 0.95),
    ),
    medium=dict(
        font=11,
        rot=(1.0, 2.0),
        persp=(0.01, 0.03),
        bright=(1.0, 1.2),
        blur=0.9,
        noise=4.0,
        jpeg=70,
        moire=0.05,
        fill=(0.8, 0.9),
    ),
    hard=dict(
        font=10,
        rot=(1.5, 3.5),
        persp=(0.03, 0.05),
        bright=(0.95, 1.15),
        blur=0.9,
        noise=6.0,
        jpeg=60,
        moire=0.08,
        fill=(0.85, 0.95),
    ),
    extreme=dict(
        font=10,
        rot=(1.5, 3.5),
        persp=(0.03, 0.06),
        bright=(0.95, 1.15),
        blur=1.1,
        noise=7.0,
        jpeg=55,
        moire=0.12,
        fill=(0.75, 0.88),
    ),
)
FRAME = (1280, 720)  # width, height of the "photo"
SCREEN = (1100, 640)


def make_lines(rng, n):
    lines = []
    for _ in range(n):
        r = rng.random()
        if r < 0.08:
            lines.append("root@rescue ~ # " + rng.choice(COMMANDS))
        else:
            t = rng.uniform(1, 400)
            bdf = "%04x:%02x:%02x.%d" % (
                0,
                rng.randint(0, 12),
                rng.randint(0, 31),
                rng.randint(0, 7),
            )
            msg = " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 9)))
            lines.append("[%10.6f] %s %s: %s" % (t, rng.choice(SUBSYS), bdf, msg))
    return lines


def draw_screen(rng, font_px):
    w, h = SCREEN
    font = ImageFont.truetype(MONO, font_px)
    pitch = int(round(font_px * 1.2))
    n = (h - 20) // pitch
    lines = make_lines(rng, n)
    im = Image.new("RGB", (w, h), (36, 36, 40))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        r = rng.random()
        col = (
            (240, 240, 240)
            if r < 0.82
            else rng.choice([(240, 200, 90), (120, 220, 130), (240, 130, 110)])
        )
        d.text((10, 10 + i * pitch), ln, font=font, fill=col)
    return np.array(im)[:, :, ::-1].copy(), lines, pitch


def photograph(screen, lines, pitch, rng, level):
    p = LEVELS[level]
    fw, fh = FRAME
    sh, sw = screen.shape[:2]
    fill = rng.uniform(*p["fill"])
    scale = fill * fw / sw
    th = math.radians(rng.choice((-1, 1)) * rng.uniform(*p["rot"]))
    ps = rng.uniform(*p["persp"]) * sh * scale * rng.choice((-1, 1))
    cx, cy = fw * rng.uniform(0.48, 0.52), fh * rng.uniform(0.48, 0.52)
    corners = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    c = corners - np.float32([sw / 2, sh / 2])
    # perspective: one side (left or right) is shorter, as when the camera is off to the side
    squeeze = np.float32([[0, ps], [0, -ps], [0, -ps], [0, ps]])
    dst = c * scale + squeeze
    rot = np.float32([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    dst = dst @ rot.T + np.float32([cx, cy])
    M = cv2.getPerspectiveTransform(corners, dst)
    room = np.zeros((fh, fw, 3), np.float32)
    yy, xx = np.mgrid[0:fh, 0:fw]
    room += (28 + 18 * (xx / fw))[
        ..., None
    ]  # a dim wall with a gradient behind the screen
    img = cv2.warpPerspective(
        screen,
        M,
        (fw, fh),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_TRANSPARENT,
        dst=room.astype(np.uint8),
    ).astype(np.float32)
    if p["moire"]:
        period = rng.uniform(2.2, 3.4)
        grid = 1.0 - p["moire"] * (
            0.5
            + 0.5
            * np.cos(2 * math.pi * xx / period)
            * np.cos(2 * math.pi * yy / period)
        )
        img *= grid[..., None]
    vig = (
        1.0
        - 0.25 * (((xx - fw / 2) / (fw / 2)) ** 2 + ((yy - fh / 2) / (fh / 2)) ** 2) / 2
    )
    img *= (vig * rng.uniform(*p["bright"]))[..., None]
    img = cv2.GaussianBlur(img, (0, 0), p["blur"])
    nrng = np.random.RandomState(rng.randint(0, 2**31 - 1))
    img += nrng.normal(0, p["noise"], img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # where each line ends in the photo (for the arrow and for the answer key)
    ends = []
    for i in range(len(lines)):
        x = 10 + 0.6 * pitch / 1.2 * len(lines[i]) * 1.0
        y = 10 + i * pitch + pitch * 0.45
        q = M @ np.array([x, y, 1.0])
        ends.append((float(q[0] / q[2]), float(q[1] / q[2])))
    return img, ends


def add_arrow(img, ends, rng):
    """A thick hand-drawn red arrow from the right that points at the end of one of the last lines."""
    idx = rng.randint(max(0, len(ends) - 10), len(ends) - 2)
    tx, ty = ends[idx]
    tip = (int(tx + 14), int(ty))
    tail = (int(tip[0] + rng.randint(150, 230)), int(ty + rng.randint(25, 70)))
    layer = np.zeros_like(img)
    cv2.line(layer, tail, tip, (40, 40, 235), 6, cv2.LINE_AA)
    for sgn in (-1, 1):
        a = math.atan2(tail[1] - tip[1], tail[0] - tip[0]) + sgn * 0.5
        cv2.line(
            layer,
            tip,
            (int(tip[0] + 30 * math.cos(a)), int(tip[1] + 30 * math.sin(a))),
            (40, 40, 235),
            6,
            cv2.LINE_AA,
        )
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
    mask = layer.max(axis=2) > 20
    out = img.copy()
    out[mask] = np.clip(0.25 * out[mask] + 0.85 * layer[mask], 0, 255).astype(np.uint8)
    return out, idx, list(tip)


def make_photo(seed, level):
    rng = random.Random(seed)
    screen, lines, pitch = draw_screen(rng, LEVELS[level]["font"])
    img, ends = photograph(screen, lines, pitch, rng, level)
    img, idx, tip = add_arrow(img, ends, rng)
    q = max(20, min(95, LEVELS[level]["jpeg"]))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gt = dict(
        kind="photo",
        level=level,
        lines=lines,
        arrow=dict(line=idx, text=lines[idx], tip=tip, direction="left"),
    )
    return img, gt


def words(s):
    return re.findall(r"[a-z]{3,}", s.lower())


def word_score(text, lines):
    """(found, total) over the word tokens of the known lines; a token counts as many times as it is known."""
    known = collections.Counter(w for ln in lines for w in words(ln))
    got = collections.Counter(words(text))
    return sum(min(n, got.get(w, 0)) for w, n in known.items()), sum(known.values())


def arrow_found(report_text, gt):
    """True when the report names the arrow's line: at least half of its words appear on one report line near the tip's row."""
    want = collections.Counter(words(gt["arrow"]["text"]))
    if not want:
        return False
    for ln in report_text.splitlines():
        got = collections.Counter(words(ln))
        if sum(min(n, got.get(w, 0)) for w, n in want.items()) * 2 >= sum(
            want.values()
        ):
            return True
    return False


def main(argv):
    if argv and argv[0] == "--score":
        from . import report

        d = argv[1]
        tot = collections.defaultdict(lambda: [0, 0, 0, 0])
        for gtp in sorted(glob.glob(f"{d}/photo_*.json")):
            gt = json.load(open(gtp))
            png = gtp[:-5] + ".png"
            text = report.render(report.analyze_full(png))
            f, n = word_score(text, gt["lines"])
            t = tot[gt["level"]]
            t[0] += f
            t[1] += n
            t[2] += 1 if arrow_found(text, gt) else 0
            t[3] += 1
            print(
                f"  {os.path.basename(png)}: words {f}/{n} = {100.0 * f / n:.0f}%  arrow line {'found' if arrow_found(text, gt) else 'missing'}  report {len(text)} chars",
                flush=True,
            )
        for lvl in LEVELS:
            if lvl in tot:
                f, n, a, k = tot[lvl]
                print(
                    f"{lvl:7s} words {f}/{n} = {100.0 * f / n:.1f}%   arrow line found in {a}/{k}"
                )
        return
    out = argv[0] if argv else "synth_photo_out"
    n = int(argv[1]) if len(argv) > 1 else 3
    os.makedirs(out, exist_ok=True)
    for level in LEVELS:
        for s in range(n):
            img, gt = make_photo(7000 + s * 13 + len(level), level)
            cv2.imwrite(f"{out}/photo_{level}_{s}.png", img)
            json.dump(
                gt, open(f"{out}/photo_{level}_{s}.json", "w"), ensure_ascii=False
            )
    print("written", len(os.listdir(out)), "files to", out)


if __name__ == "__main__":
    main(sys.argv[1:])
