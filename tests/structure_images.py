"""Synthetic pictures (drawn with OpenCV) for the structure tests, together with the OCR lines an OCR engine would give.

The pictures are drawn in the style of the real diagrams the tools were built for: boxes with thin connectors and small
arrowheads, tables with merged cells, stacks of equally wide boxes joined by bars, flat-colour block arrows with a letter,
vertical lines (solid or dashed). Text is drawn with OpenCV's built-in font, and the OCR lines are returned alongside so
that the tests need neither an OCR engine nor any font file.
"""

import math

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
BLACK, GREEN, PURPLE = (0, 0, 0), (0, 150, 0), (160, 40, 120)  # BGR


def put_words(img, words, x, y, scale=0.6, thick=1):
    """Draws words in one row, each in its own colour; returns the OCR line (with per-word boxes) for them."""
    parts, cx, line_h, base_max = [], x, 0, 0
    for text, color in words:
        (w, h), base = cv2.getTextSize(text, FONT, scale, thick)
        cv2.putText(img, text, (cx, y + h), FONT, scale, color, thick, cv2.LINE_AA)
        parts.append(dict(text=text, x0=cx, y0=y, x1=cx + w, y1=y + h + base))
        (space_w, _), _ = cv2.getTextSize(text + " ", FONT, scale, thick)
        cx += space_w
        line_h, base_max = max(line_h, h), max(base_max, base)
    return dict(
        x0=x,
        y0=y,
        x1=parts[-1]["x1"],
        y1=y + line_h + base_max,
        text=" ".join(p["text"] for p in parts),
        conf=0.99,
        words=parts,
    )


def put(img, text, x, y, scale=0.6, color=BLACK):
    return put_words(img, [(w, color) for w in text.split(" ")], x, y, scale)


def box(img, x0, y0, x1, y1, fill=None, text=None, scale=0.6):
    """A rectangle with a 2 px outline, optionally filled, with centred text; returns the OCR lines."""
    if fill is not None:
        cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), BLACK, 2)
    if text is None:
        return []
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    return [
        put(img, text, x0 + (x1 - x0 - w) // 2, y0 + (y1 - y0 - h - base) // 2, scale)
    ]


def arrow(img, p0, p1, head=14):
    """A thin line from p0 to p1 ending in a small filled arrowhead."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    base = (p1[0] - ux * head, p1[1] - uy * head)
    cv2.line(img, p0, (int(base[0]), int(base[1])), BLACK, 1, cv2.LINE_AA)
    px, py = -uy, ux
    tri = np.array(
        [
            p1,
            (base[0] + px * head * 0.45, base[1] + py * head * 0.45),
            (base[0] - px * head * 0.45, base[1] - py * head * 0.45),
        ],
        np.int32,
    )
    cv2.fillConvexPoly(img, tri, BLACK, cv2.LINE_AA)


def tree_image(path):
    """Root -> three children (trunk, bus, one arrow each) and one grandchild below the middle child."""
    img = np.full((520, 900, 3), 255, np.uint8)
    lines = box(img, 330, 20, 570, 80, fill=(120, 190, 250), text="Root node")
    kids = [
        (60, 200, 300, 260, "Left child"),
        (330, 200, 570, 260, "Middle child"),
        (600, 200, 840, 260, "Right child"),
    ]
    for k in kids:
        lines += box(img, *k[:4], text=k[4])
    lines += box(img, 330, 360, 570, 420, text="Grandchild")
    cv2.line(img, (450, 82), (450, 140), BLACK, 1, cv2.LINE_AA)
    cv2.line(img, (180, 140), (720, 140), BLACK, 1, cv2.LINE_AA)
    for k in kids:
        cx = (k[0] + k[2]) // 2
        arrow(img, (cx, 140), (cx, k[1] - 2))
    arrow(img, (450, 262), (450, 358))
    cv2.imwrite(path, img)
    return lines


def table_image(path):
    """4 rows x 2 columns: a header spanning both columns, a left cell spanning rows 2-3, two coloured words."""
    img = np.full((340, 820, 3), 255, np.uint8)
    lines = []
    cells = [  # rows 20-80, 80-140, 140-200, 200-260; columns 40-300, 300-780
        (40, 20, 780, 80, [("Surface", BLACK), ("conditions:", BLACK)]),
        (40, 80, 300, 200, [("Placed", BLACK), ("opposite", BLACK)]),
        (
            300,
            80,
            780,
            140,
            [("on", BLACK), ("the", BLACK), ("same", GREEN), ("tooth", GREEN)],
        ),
        (300, 140, 780, 200, [("on", BLACK), ("another", PURPLE), ("tooth", PURPLE)]),
        (40, 200, 300, 260, [("Width", BLACK), ("rule", BLACK)]),
        (
            300,
            200,
            780,
            260,
            [("at", BLACK), ("least", BLACK), ("one", BLACK), ("wall", BLACK)],
        ),
    ]
    for x0, y0, x1, y1, words in cells:
        cv2.rectangle(img, (x0, y0), (x1, y1), BLACK, 2)
        (_, h), base = cv2.getTextSize(" ".join(t for t, _ in words), FONT, 0.6, 1)
        lines.append(put_words(img, words, x0 + 12, y0 + (y1 - y0 - h - base) // 2))
    cv2.imwrite(path, img)
    return lines


def columns_image(path):
    """A coloured title box above three equally wide step boxes, joined by wide bars."""
    img = np.full((460, 420, 3), 255, np.uint8)
    lines = box(img, 60, 30, 300, 80, fill=(150, 200, 250), text="Process A")
    for y, text in zip((120, 210, 300), ("Step one", "Step two", "Step three")):
        lines += box(img, 60, y, 300, y + 50, text=text)
    for y0, y1 in ((82, 118), (172, 208), (262, 298)):
        cv2.rectangle(img, (165, y0), (195, y1), BLACK, -1)
    cv2.imwrite(path, img)
    return lines


def block_arrow(img, x, y, w, h, direction, color, letter):
    """A flat-colour block arrow (body and head) with a black letter on its body."""
    head_w = int(h * 0.7)
    if direction == "right":
        pts = [
            (x, y + h // 4),
            (x + w - head_w, y + h // 4),
            (x + w - head_w, y),
            (x + w, y + h // 2),
        ]
        pts += [
            (x + w - head_w, y + h),
            (x + w - head_w, y + 3 * h // 4),
            (x, y + 3 * h // 4),
        ]
        letter_x = x + 12
    else:
        pts = [
            (x + w, y + h // 4),
            (x + head_w, y + h // 4),
            (x + head_w, y),
            (x, y + h // 2),
        ]
        pts += [
            (x + head_w, y + h),
            (x + head_w, y + 3 * h // 4),
            (x + w, y + 3 * h // 4),
        ]
        letter_x = x + w - 34
    poly = np.array(pts, np.int32)
    cv2.fillPoly(img, [poly], color, cv2.LINE_8)
    cv2.polylines(img, [poly], True, BLACK, 1, cv2.LINE_8)
    cv2.putText(
        img, letter, (letter_x, y + h // 2 + 9), FONT, 0.9, BLACK, 2, cv2.LINE_AA
    )


def vertical_line(img, x, y0, y1, dashed=False):
    if not dashed:
        cv2.line(img, (x, y0), (x, y1), BLACK, 2, cv2.LINE_8)
        return
    y = y0
    while y < y1:
        cv2.line(img, (x, y), (x, min(y + 14, y1)), BLACK, 2, cv2.LINE_8)
        y += 22


def arrows_image(path):
    """A light green K arrow pointing right at a solid line, a light yellow R arrow pointing left at a dashed line."""
    img = np.full((340, 640, 3), 255, np.uint8)
    block_arrow(img, 40, 50, 150, 56, "right", (150, 225, 150), "K")
    vertical_line(img, 204, 20, 160)
    block_arrow(img, 440, 200, 150, 56, "left", (140, 235, 250), "R")
    vertical_line(img, 426, 170, 310, dashed=True)
    cv2.imwrite(path, img)
    return []


def text_page_image(path):
    """Only text on a white page (no boxes, no table, no arrows): the 'plain' case, like a screenshot of a dialog."""
    img = np.full((200, 500, 3), 255, np.uint8)
    lines = [
        put(img, "Settings", 30, 20),
        put(img, "Name", 30, 80),
        put(img, "Save", 380, 150),
        put(img, "Cancel", 290, 150),
    ]
    cv2.imwrite(path, img)
    return lines


LONG_A = [  # three lines in one box: together longer than the 60 characters the outline shows
    "stabilizes the denture during",
    "horizontal movements and keeps",
    "contact with the tooth ALPHA",
]
LONG_B = [
    "resists the vertical forces that",
    "pull the denture off the ridge",
    "thanks to the spring BRAVO",
]


def long_text_tree_image(path):
    """Root -> two children whose boxes hold three lines of text each (more than the outline shows)."""
    img = np.full((560, 900, 3), 255, np.uint8)
    lines = box(img, 330, 20, 570, 80, fill=(120, 190, 250), text="Root node")
    kids = [(40, 200, 440, 340, LONG_A), (470, 200, 860, 340, LONG_B)]
    for x0, y0, x1, y1, words in kids:
        lines += box(img, x0, y0, x1, y1)
        lines += [put(img, w, x0 + 14, y0 + 16 + 38 * i) for i, w in enumerate(words)]
    cv2.line(img, (450, 82), (450, 140), BLACK, 1, cv2.LINE_AA)
    cv2.line(img, (240, 140), (665, 140), BLACK, 1, cv2.LINE_AA)
    for x0, y0, x1, _, _ in kids:
        arrow(img, ((x0 + x1) // 2, 140), ((x0 + x1) // 2, y0 - 2))
    cv2.imwrite(path, img)
    return lines


LONG_LINE = (
    "one single line of a plain text page that is longer than the hundred and ten characters "
    "the list of lines shows, ending in THE LAST WORDS"
)


def long_line_page_image(path):
    """Only one very long line of text on a white page (no boxes, no table, no arrows)."""
    (w, _), _ = cv2.getTextSize(LONG_LINE, FONT, 0.6, 1)
    img = np.full((90, w + 60, 3), 255, np.uint8)
    lines = [put(img, LONG_LINE, 30, 30)]
    cv2.imwrite(path, img)
    return lines
