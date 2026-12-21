"""Synthetic test images with known ground truth (never used while the detectors were written)."""

import sys, os, json, random
from PIL import Image, ImageDraw, ImageFont

F = os.environ.get("VRM_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FB = os.environ.get(
    "VRM_FONT_BOLD", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
)
WORDS = (
    "ząb korona ramię klamra powierzchnia retencyjna oporowy łuk zębowy wzorzec model kanał ceramika porcelana warstwa wypalenie "
    "frezarka skan projekt cement pierścień masa forma tłok piec żucie bruzda kontakt glazura barwienie nakładka wkład"
).split()
PASTEL = [
    ("green", (198, 226, 169)),
    ("yellow", (251, 233, 164)),
    ("purple", (200, 181, 203)),
    ("blue", (193, 225, 243)),
    ("orange", (252, 215, 170)),
]
FILLS = [
    (255, 255, 255),
    (255, 243, 205),
    (226, 239, 218),
    (222, 235, 247),
    (237, 226, 240),
    (252, 228, 214),
    (217, 217, 217),
]


def phrase(rng, lo=2, hi=4):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def put_text(draw, box, text, font, fill=(0, 0, 0)):
    x0, y0, x1, y1 = box
    lines = wrap(draw, text, font, x1 - x0 - 16)
    lh = font.size + 4
    y = (y0 + y1) / 2 - lh * len(lines) / 2
    for ln in lines:
        w = draw.textlength(ln, font=font)
        draw.text(((x0 + x1) / 2 - w / 2, y), ln, font=font, fill=fill)
        y += lh
    return lines


def arrowhead(draw, x, y, direction, size=11, color=(60, 60, 60)):
    if direction == "down":
        draw.polygon(
            [(x - size * 0.6, y - size), (x + size * 0.6, y - size), (x, y)], fill=color
        )
    elif direction == "right":
        draw.polygon(
            [(x - size, y - size * 0.6), (x - size, y + size * 0.6), (x, y)], fill=color
        )


def make_tree(seed):
    rng = random.Random(seed)
    W, H = 1150, 520
    bg = rng.choice([(255, 255, 255), (243, 243, 243)])
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(F, rng.choice([15, 16, 17]))
    nch = rng.randint(2, 4)
    kids = []
    for i in range(nch):
        k = rng.randint(0, 2)
        kids.append(k)
    slots = sum(max(1, k) for k in kids)
    slot_w = (W - 40) / slots
    nodes, edges = [], []
    line_col = rng.choice([(60, 60, 60), (46, 125, 50), (30, 30, 30)])
    lw = rng.choice([2, 3])
    root = dict(
        text=phrase(rng, 3, 5), cx=W / 2, y=20, w=300, h=52, fill=rng.choice(FILLS)
    )
    nodes.append(root)
    cur = 0.0
    child_nodes = []
    for i in range(nch):
        span = max(1, kids[i]) * slot_w
        cx = 20 + cur + span / 2
        cur += span
        c = dict(
            text=phrase(rng, 1, 3),
            cx=cx,
            y=150,
            w=min(190, span - 20),
            h=48,
            fill=rng.choice(FILLS[1:]),
        )
        nodes.append(c)
        edges.append((0, len(nodes) - 1))
        child_nodes.append((len(nodes) - 1, cx, span, kids[i]))
    for ci, cx, span, k in child_nodes:
        for j in range(k):
            gx = cx - span / 2 + slot_w * (j + 0.5)
            g = dict(
                text=phrase(rng, 2, 4),
                cx=gx,
                y=300,
                w=min(200, slot_w - 14),
                h=84,
                fill=rng.choice(FILLS),
            )
            nodes.append(g)
            edges.append((ci, len(nodes) - 1))
    for a, b in edges:
        A, B = nodes[a], nodes[b]
        x0, y0 = A["cx"], A["y"] + A["h"]
        x1, y1 = B["cx"], B["y"]
        ym = (y0 + y1) / 2
        d.line([(x0, y0), (x0, ym), (x1, ym), (x1, y1 - 11)], fill=line_col, width=lw)
        arrowhead(d, x1, y1, "down", 11, line_col)
    for n in nodes:
        box = (n["cx"] - n["w"] / 2, n["y"], n["cx"] + n["w"] / 2, n["y"] + n["h"])
        d.rounded_rectangle(
            box,
            radius=rng.choice([0, 6, 12]),
            fill=n["fill"],
            outline=(
                (40, 40, 40)
                if n["fill"] == (255, 255, 255)
                else rng.choice([(40, 40, 40), n["fill"]])
            ),
            width=2,
        )
        n["lines"] = put_text(d, box, n["text"], font)
    gt = dict(
        kind="tree",
        nodes=[n["text"] for n in nodes],
        edges=[(nodes[a]["text"], nodes[b]["text"]) for a, b in edges],
    )
    return im, gt


def make_table(seed):
    rng = random.Random(seed)
    nr, nc = rng.randint(3, 6), rng.randint(2, 4)
    cw = [rng.randint(150, 260) for _ in range(nc)]
    rh = [rng.randint(60, 100) for _ in range(nr)]
    W, H = sum(cw) + 60, sum(rh) + 60
    bg = (255, 255, 255)
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(F, rng.choice([15, 16, 18]))
    occ = [[None] * nc for _ in range(nr)]
    cells = []
    merges = []
    if rng.random() < 0.8:
        merges.append((0, 0, 1, nc))  # header across the table
    for _ in range(rng.randint(1, 2)):
        c = rng.randrange(nc)
        r = rng.randrange(1, nr - 1) if nr > 2 else 1
        rs = rng.randint(2, min(3, nr - r)) if nr - r >= 2 else 1
        if rs >= 2:
            merges.append((r, c, rs, 1))
    for r, c, rs, cs in merges:
        if all(
            occ[rr][cc] is None for rr in range(r, r + rs) for cc in range(c, c + cs)
        ):
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    occ[rr][cc] = len(cells)
            cells.append(dict(r=r, c=c, rs=rs, cs=cs))
    for r in range(nr):
        for c in range(nc):
            if occ[r][c] is None:
                occ[r][c] = len(cells)
                cells.append(dict(r=r, c=c, rs=1, cs=1))
    xs = [30]
    for w in cw:
        xs.append(xs[-1] + w)
    ys = [30]
    for h in rh:
        ys.append(ys[-1] + h)
    fills = [
        rng.choice([(255, 255, 255), (255, 243, 205), (253, 246, 224)]) for _ in cells
    ]
    for i, cell in enumerate(cells):
        box = (
            xs[cell["c"]],
            ys[cell["r"]],
            xs[cell["c"] + cell["cs"]],
            ys[cell["r"] + cell["rs"]],
        )
        fill = (249, 216, 164) if cell["r"] == 0 else fills[i]
        d.rectangle(box, fill=fill, outline=(0, 0, 0), width=2)
        cell["text"] = phrase(rng, 2, 6)
        put_text(d, box, cell["text"], font)
    return im, dict(
        kind="table",
        rows=nr,
        cols=nc,
        cells=[
            dict(text=c["text"], r=c["r"] + 1, c=c["c"] + 1, rs=c["rs"], cs=c["cs"])
            for c in cells
        ],
    )


def make_columns(seed):
    rng = random.Random(seed)
    ncol = rng.randint(2, 4)
    cw = 330
    W = ncol * (cw + 40) + 20
    nsteps = [rng.randint(3, 6) for _ in range(ncol)]
    H = 200 + max(nsteps) * 85 + 80
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(F, 16)
    cols = []
    for ci in range(ncol):
        x0 = 20 + ci * (cw + 40)
        name, col = PASTEL[ci % len(PASTEL)]
        dark = tuple(int(v * 0.55) for v in col)
        cx = x0 + cw / 2
        # bar behind the boxes with an arrowhead below
        bot = 170 + nsteps[ci] * 85 + 40
        d.rectangle((cx - 14, 130, cx + 14, bot), fill=dark)
        d.polygon([(cx - 30, bot), (cx + 30, bot), (cx, bot + 36)], fill=dark)
        head = dict(text=phrase(rng, 2, 3), box=(x0, 20, x0 + cw, 90))
        d.rounded_rectangle(head["box"], radius=4, fill=col, outline=dark, width=2)
        put_text(d, head["box"], head["text"], font)
        steps = []
        for si in range(nsteps[ci]):
            y = 150 + si * 85
            box = (
                x0 + rng.choice([0, 0, 20]),
                y,
                x0 + cw - rng.choice([0, 0, 20]),
                y + 62,
            )
            d.rounded_rectangle(
                box, radius=4, fill=(255, 255, 255), outline=dark, width=2
            )
            t = phrase(rng, 3, 6)
            put_text(d, box, t, font)
            steps.append(t)
        cols.append(dict(title=head["text"], steps=steps))
    return im, dict(kind="columns", cols=cols)


def make_arrows(seed):
    """Tooth-like blobs with a vertical line (solid or dashed) and a labelled block arrow pointing at it."""
    rng = random.Random(seed)
    n = rng.randint(2, 4)
    W, H = 760, 40 + n * 230
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    fb = ImageFont.truetype(FB, 26)
    facts = []
    for i in range(n):
        cy = 120 + i * 230
        cx = rng.randint(330, 430)
        # picture-like blob: shaded ellipse
        for k in range(70):
            t = k / 70.0
            g = int(250 - 45 * t)
            d.ellipse(
                (
                    cx - 110 + k * 0.8,
                    cy - 90 + k * 0.6,
                    cx + 110 - k * 0.8,
                    cy + 90 - k * 0.6,
                ),
                fill=(g, g, min(255, g + 3)),
            )
        d.ellipse(
            (cx - 110, cy - 90, cx + 110, cy + 90), outline=(120, 120, 120), width=2
        )
        side = rng.choice(["left", "right"])
        lx = cx - 125 if side == "left" else cx + 125
        kind = rng.choice(["solid", "dashed"])
        if kind == "solid":
            d.rectangle((lx - 2, cy - 100, lx + 2, cy + 100), fill=(0, 0, 0))
        else:
            for y in range(cy - 100, cy + 100, 24):
                d.rectangle((lx - 2, y, lx + 2, y + 12), fill=(0, 0, 0))
        name, col = rng.choice(PASTEL)
        label = rng.choice(["K", "R", "L", "M", "T"])
        L, hw, hh, sh = 110, 34, 34, 22
        gap = rng.randint(3, 20)
        if side == "left":
            # arrow sits left of the line, points right at it
            tip = lx - gap
            x0 = tip - L
            poly = [
                (x0, cy - sh),
                (tip - hw, cy - sh),
                (tip - hw, cy - hh),
                (tip, cy),
                (tip - hw, cy + hh),
                (tip - hw, cy + sh),
                (x0, cy + sh),
            ]
            direction = "right"
            letter_x = x0 + 30
        else:
            tip = lx + gap
            x0 = tip + L
            poly = [
                (x0, cy - sh),
                (tip + hw, cy - sh),
                (tip + hw, cy - hh),
                (tip, cy),
                (tip + hw, cy + hh),
                (tip + hw, cy + sh),
                (x0, cy + sh),
            ]
            direction = "left"
            letter_x = x0 - 50
        d.polygon(poly, fill=col, outline=(40, 40, 40))
        d.line(poly + [poly[0]], fill=(40, 40, 40), width=2)
        d.text((letter_x, cy - 17), label, font=fb, fill=(0, 0, 0))
        facts.append(
            dict(label=label, color=name, direction=direction, line=kind, y=cy)
        )
    return im, dict(kind="arrows", facts=facts)


MAKERS = dict(
    tree=make_tree, table=make_table, columns=make_columns, arrows=make_arrows
)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synth_out"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    os.makedirs(out, exist_ok=True)
    for kind, fn in MAKERS.items():
        for s in range(n):
            im, gt = fn(1000 + s)
            im.save(f"{out}/{kind}_{s}.png")
            json.dump(gt, open(f"{out}/{kind}_{s}.json", "w"), ensure_ascii=False)
    print("written", len(os.listdir(out)), "files to", out)
