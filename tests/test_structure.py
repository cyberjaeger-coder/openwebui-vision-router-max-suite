"""Offline tests for tools/vrm_structure (pixel analysis of diagrams, tables and drawings).

They draw small pictures with OpenCV (tests/structure_images.py) and pass the OCR lines in by hand, so no OCR engine,
no model file and no font is needed. The whole module is skipped when numpy, OpenCV or scikit-image is not installed.
"""

import base64
import importlib.util
import io
import json
import re
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

# the structure tools are optional: only a missing third-party package may skip these tests
HAVE_DEPS = all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "skimage"))

if HAVE_DEPS:  # a real import error in our own modules must fail loudly, not skip
    import cv2
    import structure_images as images
    from vrm_structure import detect, layers, report, service, tables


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

    # ------------------------------------------------------------------ nothing is lost to the shortening
    def test_long_box_texts_are_repeated_in_full_after_the_structure(self):
        text = report.render(self.analyze(images.long_text_tree_image))
        outline = [l for l in text.splitlines() if l.lstrip().startswith("- [")]
        self.assertTrue(
            [l for l in outline if l.endswith('…"')], "the outline shortens long boxes"
        )
        head, sep, full = text.partition("\nFULL TEXT (")
        self.assertTrue(sep, "the report has a FULL TEXT section")
        for words in (images.LONG_A, images.LONG_B):
            self.assertIn(
                '"%s"' % " ".join(words), full
            )  # the whole text of the box, in one entry
            self.assertNotIn(
                " ".join(words), head
            )  # and only there: the outline stays short
        self.assertNotIn(
            "Root node", full
        )  # a text that was not shortened is not repeated
        self.assertEqual(
            [l for l in full.splitlines() if l.startswith("  [")].__len__(), 2
        )
        self.assertTrue(
            text.rstrip().endswith('BRAVO"'), "FULL TEXT is the last section"
        )

    def test_nothing_is_added_when_nothing_was_shortened(self):
        text = report.render(self.analyze(images.tree_image))
        self.assertNotIn("FULL TEXT", text)

    def test_the_full_text_section_is_bounded(self):
        info = self.analyze(images.long_text_tree_image)
        with mock.patch.object(report, "FULL_TEXT_MAX_CHARS", 120):
            text = report.render(info)
        full = text.partition("\nFULL TEXT (")[2]
        self.assertEqual(len([l for l in full.splitlines() if l.startswith("  [")]), 1)
        self.assertIn("(… 1 more shortened texts are not repeated here)", full)
        with mock.patch.object(
            report, "FULL_TEXT_ENTRY_MAX", 40
        ):  # one single text is cut as well
            text = report.render(info)
        self.assertIn('…"', text.partition("\nFULL TEXT (")[2])
        self.assertNotIn("BRAVO", text)

    def test_a_long_free_line_is_repeated_in_full(self):
        text = report.render(self.analyze(images.long_line_page_image))
        self.assertIn("TEXT LINES (no boxes, tables or arrows were found", text)
        head, sep, full = text.partition("\nFULL TEXT (")
        self.assertTrue(sep)
        self.assertIn(images.LONG_LINE, full)
        self.assertNotIn(
            "THE LAST WORDS", head
        )  # the list of lines showed 110 characters of it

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
        # The words and their order must match exactly. The box edges come from a neural detector and move by a few
        # pixels between versions of onnxruntime and OpenCV (seen: 94 against 99 px), so they get a tolerance.
        want = [
            'x30-94 y20-40 "Settings"',
            'x30-75 y80-97 "Name"',
            'x290-343 y150-167 "Cancel"',
            'x380-418 y150-167 "Save"',
        ]
        pattern = re.compile(r'x(\d+)-(\d+) y(\d+)-(\d+) "(.*)"')
        self.assertEqual(len(rows), len(want), rows)
        for got, expected in zip(rows, want):
            g, w = pattern.fullmatch(got), pattern.fullmatch(expected)
            self.assertTrue(g, got)
            self.assertEqual(g.group(5), w.group(5))
            for i, tolerance in ((1, 8), (2, 8), (3, 3), (4, 3)):
                self.assertAlmostEqual(
                    int(g.group(i)), int(w.group(i)), delta=tolerance, msg=got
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


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class ChannelReductionTests(unittest.TestCase):
    """detect.chan_max and detect.mean_color replace NumPy calls that became about 17 times slower in NumPy 2.5.5
    (a reduction over the short colour axis of a big picture: 107 ms against 6 ms for 3.8 megapixels). They must return
    exactly what those calls returned, and the slow calls must not creep back into the package.
    """

    def rng(self):
        import numpy as np

        return np.random.default_rng(20261217)

    def test_chan_max_returns_what_max_over_the_colour_axis_returned(self):
        import numpy as np

        rng = self.rng()
        cases = [
            rng.integers(0, 256, (7, 9, 3), dtype=np.uint8),
            rng.integers(0, 256, (1, 1, 3), dtype=np.uint8),
            rng.integers(-255, 256, (40, 50, 3), dtype=np.int16),
            rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)[
                5:50, 7:70
            ],  # a view, as the crops are
        ]
        for a in cases:
            want = a.max(axis=2)
            got = detect.chan_max(a)
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(np.array_equal(got, want), a.shape)

    def test_mean_color_returns_what_the_mean_of_the_selected_pixels_returned(self):
        import numpy as np

        rng = self.rng()
        bgr = rng.integers(0, 256, (50, 60, 3), dtype=np.uint8)
        masks = [
            rng.random((50, 60)) > 0.5,
            np.ones((50, 60), bool),
            np.zeros((50, 60), bool),
        ]
        masks[2][17, 23] = True  # a single pixel
        for count in (
            7,
            97,
            255,
            1000,
            1494,
            2999,
        ):  # sizes whose reciprocal is not exact
            flat = np.zeros(bgr.shape[:2], bool)
            flat.flat[:count] = True
            masks.append(flat)
        for mask in masks:
            want = bgr[mask].reshape(-1, 3).mean(axis=0)
            got = detect.mean_color(bgr, mask)
            self.assertEqual(got.shape, (3,))
            self.assertTrue(np.array_equal(got, want), (mask.sum(), got, want))
        # a flat colour must come out as exactly that colour, whatever the pixel count (255 must not become 254.99999999999997)
        for count in (3, 7, 49, 97, 1494, 2999):
            flat = np.full((60, 60, 3), (255, 254, 1), np.uint8)
            mask = np.zeros((60, 60), bool)
            mask.flat[:count] = True
            self.assertEqual(
                detect.mean_color(flat, mask).tolist(), [255.0, 254.0, 1.0]
            )
        # an empty selection gives NaN, as the mean of no pixels did (without NumPy's warning)
        self.assertTrue(
            np.isnan(detect.mean_color(bgr, np.zeros((50, 60), bool))).all()
        )
        # a crop (a view with its own strides), as layers.py passes it
        view = bgr[5:40, 8:52]
        mask = rng.random(view.shape[:2]) > 0.3
        want = view[mask].reshape(-1, 3).mean(axis=0)
        self.assertTrue(np.array_equal(detect.mean_color(view, mask), want))

    def test_page_background_is_the_mean_of_the_commonest_colour(self):
        import numpy as np

        bgr = np.full((30, 40, 3), (250, 251, 252), np.uint8)
        bgr[:5] = (10, 20, 30)
        self.assertTrue(np.array_equal(detect.page_bg(bgr), [250.0, 251.0, 252.0]))

    def test_the_slow_reduction_is_not_used_in_the_package(self):
        folder = os.path.join(HERE, "..", "tools", "vrm_structure")
        for name in (
            "detect.py",
            "layers.py",
            "report.py",
            "tables.py",
            "service.py",
            "engine.py",
        ):
            with open(os.path.join(folder, name), encoding="utf-8") as fh:
                src = fh.read()
            src = re.sub(
                r"``[^`]*``", "", src
            )  # the helper's docstring names the call it replaces
            src = re.sub(r"#.*", "", src)
            self.assertNotRegex(src, r"\.max\(axis=2\)", name)


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class ServiceTests(unittest.TestCase):
    """The HTTP service the filter talks to, with the OCR calls faked (no OCR engine, no models)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(cls.tmp.name, "arrows.png")
        images.arrows_image(path)
        with open(path, "rb") as fh:
            cls.png = fh.read()
        cls.server = service.make_server("127.0.0.1", 0)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        answers = iter(["K", "R", "K", "R", "K", "R"])
        patches = [
            mock.patch.object(detect, "ocr_lines", return_value=[]),
            mock.patch.object(
                detect,
                "ocr_array",
                side_effect=lambda img, *a, **k: [
                    dict(text=next(answers), x0=0, y0=0, x1=1, y1=1, conf=0.9)
                ],
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def post(self, body, path="/analyze"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(
            self.url + path, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_health_and_status(self):
        with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
            health = json.loads(r.read().decode())
        self.assertEqual(
            (health["ok"], health["service"], health["protocol"]),
            (True, "vrm-vision", service.PROTOCOL),
        )
        self.assertIn("structure", health["features"])
        with urllib.request.urlopen(self.url + "/status", timeout=10) as r:
            status = json.loads(r.read().decode())
        self.assertEqual(status["service"], "vrm-vision")
        self.assertIn("queue", status)
        with urllib.request.urlopen(self.url + "/", timeout=10) as r:
            page = r.read().decode()
        self.assertIn("Vision Service", page)

    def test_only_loopback_host_names_are_answered(self):
        req = urllib.request.Request(
            self.url + "/health", headers={"Host": "evil.example"}
        )
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 403)

    def test_a_big_picture_is_scaled_down_before_the_analysis(self):
        big = images.np.full((2400, 3600, 3), 255, images.np.uint8)
        cv2.rectangle(big, (400, 400), (1400, 1000), (0, 0, 0), 4)
        ok, png = cv2.imencode(".png", big)
        status, out = self.post({"image_b64": base64.b64encode(png.tobytes()).decode()})
        self.assertEqual(status, 200)
        self.assertEqual(out["scaled_from"], [3600, 2400])
        self.assertEqual(max(out["size"]), service.MAX_SIDE)
        self.assertIn("scaled down to 2400x1600", out["report"])
        # an ordinary picture is left alone
        _, normal = self.post({"image_b64": base64.b64encode(self.png).decode()})
        self.assertNotIn("scaled_from", normal)
        self.assertNotIn("scaled down", normal["report"])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is needed")
    def test_a_picture_with_too_many_pixels_is_refused_before_it_is_decoded(self):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("1", (12000, 12000), 1).save(
            buf, "PNG"
        )  # 144 megapixels, a few KB as a file
        status, out = self.post(
            {"image_b64": base64.b64encode(buf.getvalue()).decode()}
        )
        self.assertEqual(status, 400)
        self.assertIn("megapixels", out["error"])

    def test_analyze_returns_report_and_crops(self):
        status, out = self.post(
            {"image_b64": base64.b64encode(self.png).decode(), "crops": 3}
        )
        self.assertEqual(status, 200)
        self.assertIn(
            'block arrow labelled "K", light green, points right; its tip touches a solid vertical line',
            out["report"],
        )
        self.assertEqual((out["n_figures"], len(out["figures"])), (2, 2))
        first = out["figures"][0]
        self.assertEqual(first["id"], "f1")
        self.assertIn('labelled "K"', first["facts"])
        self.assertNotIn(
            "FIGURE", first["facts"]
        )  # the facts only, without the header line
        self.assertEqual(base64.b64decode(first["png_b64"])[:4], b"\x89PNG")
        self.assertEqual(out["size"], [640, 340])

    def test_crops_can_be_limited_or_switched_off(self):
        body = {"image_b64": base64.b64encode(self.png).decode()}
        _, one = self.post({**body, "crops": 1})
        self.assertEqual((one["n_figures"], len(one["figures"])), (2, 1))
        _, none = self.post({**body, "crops": 0})
        self.assertEqual((none["n_figures"], none["figures"]), (2, []))

    def test_bad_requests_are_refused_without_a_crash(self):
        status, out = self.post(
            {"image_b64": base64.b64encode(b"not an image").decode()}
        )
        self.assertEqual(status, 400)
        self.assertIn("not an image", out["error"])
        self.assertEqual(self.post(b"{broken")[0], 400)
        self.assertEqual(self.post({"nothing": 1})[0], 400)
        self.assertEqual(self.post({"image_b64": ""}, path="/elsewhere")[0], 404)

    def test_log_has_counts_only(self):
        with self.assertLogs("vrm_structure", level="INFO") as cm:
            self.post({"image_b64": base64.b64encode(self.png).decode(), "crops": 2})
        line = " ".join(cm.output)
        self.assertRegex(
            line, r"pixel analysis bytes=\d+ figures=2 sent_crops=2 ms=\d+"
        )
        self.assertNotIn("block arrow", line)
        self.assertNotIn("iVBOR", line)  # no base64 of an image


if __name__ == "__main__":
    unittest.main()
