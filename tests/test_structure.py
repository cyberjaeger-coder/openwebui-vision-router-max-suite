"""Offline tests for tools/vrm_structure (pixel analysis of diagrams, tables and drawings).

They draw small pictures with OpenCV (tests/structure_images.py) and pass the OCR lines in by hand, so no OCR engine,
no model file and no font is needed. The whole module is skipped when numpy, OpenCV or scikit-image is not installed.
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

# the structure tools are optional: only a missing third-party package may skip these tests
HAVE_DEPS = all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "skimage"))

if HAVE_DEPS:  # a real import error in our own modules must fail loudly, not skip
    import cv2
    import structure_images as images
    from vrm_structure import detect, layers, report, tables


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class StructureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def analyze(self, draw, **kwargs):
        path = os.path.join(self.dir, draw.__name__ + ".png")
        lines = draw(path)
        return report.analyze_full(path, lines=lines, **kwargs)

    # ------------------------------------------------------------------ boxes, text and arrow-anchored edges
    def test_tree_boxes_text_and_edges(self):
        info = self.analyze(images.tree_image)
        text_of = {b["id"]: b["text"] for b in info["boxes"]}
        self.assertEqual(
            sorted(text_of.values()),
            ["Grandchild", "Left child", "Middle child", "Right child", "Root node"],
        )
        got = {(text_of[a], text_of[b]) for a, b in info["edges"]}
        self.assertEqual(
            got,
            {
                ("Root node", "Left child"),
                ("Root node", "Middle child"),
                ("Root node", "Right child"),
                ("Middle child", "Grandchild"),
            },
        )
        self.assertEqual(info["tables"], [])
        self.assertEqual(info["columns"], [])

    def test_tree_report_is_an_indented_outline(self):
        text = report.render(self.analyze(images.tree_image))
        self.assertIn(
            "CONNECTIONS (arrows run parent -> child; indentation = depth):", text
        )
        outline = [l for l in text.splitlines() if l.lstrip().startswith("- [")]
        self.assertEqual(
            [(len(l) - len(l.lstrip()), l.split('"')[1]) for l in outline],
            [
                (0, "Root node"),
                (2, "Left child"),
                (2, "Middle child"),
                (4, "Grandchild"),
                (2, "Right child"),
            ],
        )

    # ------------------------------------------------------------------ tables
    def test_table_with_merged_cells_and_coloured_words(self):
        info = self.analyze(images.table_image)
        self.assertEqual(len(info["tables"]), 1)
        t = info["tables"][0]
        self.assertEqual((len(t["ys"]) - 1, len(t["xs"]) - 1), (4, 2))
        # (first row, first column, row span, column span) -> text
        cells = {
            (c["r0"] + 1, c["c0"] + 1, c["r1"] - c["r0"], c["c1"] - c["c0"]): c["box"][
                "text"
            ]
            for c in t["cells"]
        }
        self.assertEqual(
            cells,
            {
                (1, 1, 1, 2): "Surface conditions:",
                (2, 1, 2, 1): "Placed opposite",
                (2, 2, 1, 1): "on the same tooth",
                (3, 2, 1, 1): "on another tooth",
                (4, 1, 1, 1): "Width rule",
                (4, 2, 1, 1): "at least one wall",
            },
        )
        text = report.render(info)
        self.assertIn("TABLE: 4 rows x 2 columns", text)
        self.assertIn("row 1, col 1 colspan=2: Surface conditions:", text)
        self.assertIn("row 2, col 1 rowspan=2: Placed opposite", text)
        self.assertIn("row 2, col 2: on the [green]same tooth[/]", text)
        self.assertIn("row 3, col 2: on [purple]another tooth[/]", text)
        self.assertNotIn("CONNECTIONS", text)

    def test_no_table_without_a_grid(self):
        self.assertEqual(tables.find_tables([]), [])
        self.assertEqual(self.analyze(images.tree_image)["tables"], [])

    # ------------------------------------------------------------------ process columns
    def test_column_of_boxes_joined_by_bars(self):
        info = self.analyze(images.columns_image)
        self.assertEqual(len(info["columns"]), 1)
        col = info["columns"][0]
        text_of = {b["id"]: b["text"] for b in info["boxes"]}
        self.assertEqual(
            [text_of[m] for m in col["members"]],
            ["Process A", "Step one", "Step two", "Step three"],
        )
        self.assertEqual((col["linked"], col["pairs"]), (3, 3))
        text = report.render(info)
        self.assertIn(
            "COLUMN 1 (a vertical sequence, read top to bottom; joined by a bar or line",
            text,
        )
        self.assertIn('1. [b1] "Process A"  (column title; filled light orange)', text)

    # ------------------------------------------------------------------ block arrows, lines, pictures
    def letters(self, *letters):
        """A stand-in for the OCR call that reads the letter on an arrow (one call per arrow, in reading order)."""
        answers = iter(letters)
        return mock.patch.object(
            detect,
            "ocr_array",
            side_effect=lambda img, *a, **k: [
                dict(text=next(answers), x0=0, y0=0, x1=1, y1=1, conf=0.9)
            ],
        )

    def test_labelled_block_arrows_with_their_lines(self):
        with self.letters("K", "R"):
            info = self.analyze(images.arrows_image)
        got = [
            (
                lk["arrow"]["label"],
                lk["arrow"]["color"],
                lk["arrow"]["direction"],
                lk["line"]["kind"],
            )
            for lk in info["links"]
        ]
        self.assertEqual(
            got,
            [
                ("K", "light green", "right", "solid"),
                ("R", "light yellow", "left", "dashed"),
            ],
        )
        text = report.render(info)
        self.assertIn(
            'block arrow labelled "K", light green, points right; its tip touches a solid vertical line at x=204',
            text,
        )
        self.assertIn(
            'block arrow labelled "R", light yellow, points left; its tip touches a dashed vertical line at x=426',
            text,
        )
        self.assertEqual(len(info["figures"]), 2)

    def test_unreadable_letter_is_a_question_mark_not_a_guess(self):
        with self.letters("", ""):
            info = self.analyze(images.arrows_image)
        self.assertEqual([lk["arrow"]["label"] for lk in info["links"]], ["?", "?"])

    def test_pictures_are_cut_out_as_crops(self):
        crops = os.path.join(self.dir, "crops")
        with self.letters("K", "R"):
            info = self.analyze(images.arrows_image, crops_dir=crops)
        files = sorted(os.listdir(crops))
        self.assertEqual(files, ["arrows_image_f1.png", "arrows_image_f2.png"])
        for f in info["figures"]:
            crop = cv2.imread(f["crop_file"])
            x0, y0, x1, y1 = f["bbox"]
            self.assertGreaterEqual(crop.shape[1], x1 - x0)
            self.assertGreaterEqual(crop.shape[0], y1 - y0)

    # ------------------------------------------------------------------ pages without structure
    def test_text_only_page_lists_lines_with_positions(self):
        info = self.analyze(images.text_page_image)
        text = report.render(info)
        self.assertIn("TEXT LINES (no boxes, tables or arrows were found", text)
        rows = [l.strip() for l in text.splitlines() if l.startswith("  x")]
        self.assertEqual(
            rows,
            [
                'x30-94 y20-40 "Settings"',
                'x30-75 y80-97 "Name"',
                'x290-343 y150-167 "Cancel"',
                'x380-418 y150-167 "Save"',
            ],
        )
        self.assertNotIn("TABLE", text)
        self.assertNotIn("CONNECTIONS", text)

    # ------------------------------------------------------------------ colour names
    def test_colour_names(self):
        bgr = {
            "black": (10, 10, 10),
            "white": (250, 250, 250),
            "red": (0, 0, 220),
            "green": (0, 160, 0),
            "blue": (200, 60, 0),
            "light green": (150, 225, 150),
            "light yellow": (140, 235, 250),
        }
        for name, value in bgr.items():
            self.assertEqual(layers.color_name(value), name, name)

    def test_styled_text_marks_only_coloured_words(self):
        line = {
            "text": "a b c d",
            "words": [
                {"text": "a", "color": "black"},
                {"text": "b", "color": "green"},
                {"text": "c", "color": "green"},
                {"text": "d", "color": "black"},
            ],
        }
        self.assertEqual(layers.styled_text(line), "a [green]b c[/] d")
        self.assertEqual(layers.styled_text({"text": "no words"}), "no words")


if __name__ == "__main__":
    unittest.main()
