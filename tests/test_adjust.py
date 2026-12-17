"""Offline tests for tools/vrm_structure/adjust.py: small letters, photographs and pages of text.

The OCR engine is replaced by small fake readers, so no model file and no font is needed; the pictures are drawn with NumPy
and OpenCV. The whole module is skipped when numpy, OpenCV or scikit-image is not installed (the synthetic-photo helpers
are skipped on their own when Pillow or the monospaced font is missing).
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

HAVE_DEPS = all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "skimage"))

if HAVE_DEPS:  # a real import error in our own modules must fail loudly, not skip
    import cv2
    import numpy as np
    import structure_images as images
    from vrm_structure import adjust, detect, report


def make_line(text, x0, y0, x1, y1, conf=0.9):
    """An OCR line with one box per word, spread evenly over the line."""
    words = text.split()
    step = (x1 - x0) / float(len(words))
    return dict(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        text=text,
        conf=conf,
        words=[
            dict(
                text=w,
                x0=x0 + i * step,
                y0=y0,
                x1=x0 + (i + 1) * step - 2,
                y1=y1,
            )
            for i, w in enumerate(words)
        ],
    )


def small_lines(n, h=10, text="line number %d here", conf=0.9):
    """The first reading of a photo of a screen: n lines of small letters, one under the other (pitch h + 4 px)."""
    return [
        make_line(text % i, 20, 20 + i * (h + 4), 320, 20 + i * (h + 4) + h, conf)
        for i in range(n)
    ]


def noisy_photo(seed=1, size=(480, 640)):
    """A colourful gradient with camera-like noise: what the photograph test looks for (not a clean diagram)."""
    h, w = size
    xs = np.linspace(0, 255, w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.linspace(0, 255, h, dtype=np.float32)[:, None].repeat(w, 1)
    img = np.stack([xs, ys, (xs + ys) / 2], axis=2)
    img += np.random.RandomState(seed).normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def figure_page(path, n_lines):
    """A white page with a colourful gradient patch (what the figure search takes for a drawing) and n_lines text lines on it."""
    img = np.full((300, 500, 3), 255, np.uint8)
    xs = np.linspace(0, 255, 300, dtype=np.float32)[None, :].repeat(200, 0)
    ys = np.linspace(0, 255, 200, dtype=np.float32)[:, None].repeat(300, 1)
    img[50:250, 100:400] = np.stack([xs, ys, np.full_like(xs, 128)], axis=2).astype(
        np.uint8
    )
    cv2.imwrite(path, img)
    return [
        make_line("caption %d" % i, 150, 70 + 20 * i, 250, 82 + 20 * i, 0.99)
        for i in range(n_lines)
    ]


def enlarged_reader(truth, region):
    """A fake OCR engine for the enlarged copy: it 'reads' the true lines, in the pixels of the copy cut out of `region`."""

    def read(im, det, side):
        k = im.shape[1] / float(region[2] - region[0])

        def move(box):
            out = dict(box)
            for key, off in (
                ("x0", region[0]),
                ("x1", region[0]),
                ("y0", region[1]),
                ("y1", region[1]),
            ):
                out[key] = (box[key] - off) * k
            return out

        return [dict(move(l), words=[move(w) for w in l["words"]]) for l in truth]

    return read


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class AdjustPlanTests(unittest.TestCase):
    def test_small_letters_get_a_region_and_a_factor(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        lines = small_lines(20, h=10)
        plan = adjust.plan(bgr, lines)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["median_h"], 10.0)
        self.assertGreaterEqual(plan["k"], adjust.MIN_FACTOR)
        self.assertLessEqual(plan["k"], adjust.MAX_FACTOR)
        self.assertEqual(plan["k"] * 4, round(plan["k"] * 4))  # steps of 0.25
        x0, y0, x1, y1 = plan["region"]
        # the region holds every line with a margin, and stays inside the picture
        self.assertTrue(x0 <= 20 and y0 <= 20 and x1 >= 320 and y1 >= lines[-1]["y1"])
        self.assertTrue(0 <= x0 and x1 <= 500 and 0 <= y0 and y1 <= 400)

    def test_the_factor_aims_at_the_target_height(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        # 15 px boxes: 30 / 15 = 2.0; 12 px boxes: 30 / 12 = 2.5
        self.assertEqual(adjust.plan(bgr, small_lines(10, h=15))["k"], 2.0)
        self.assertEqual(adjust.plan(bgr, small_lines(10, h=12))["k"], 2.5)

    def test_letters_of_normal_size_are_left_alone(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        self.assertIsNone(adjust.plan(bgr, small_lines(10, h=20)))
        self.assertIsNone(adjust.plan(bgr, small_lines(10, h=17)))  # the limit itself

    def test_a_photograph_or_page_of_text_gets_the_wider_limit(self):
        # blurred small text makes tall merged boxes there, so the limit is higher
        bgr = np.zeros((400, 500, 3), np.uint8)
        lines = small_lines(10, h=22)
        self.assertIsNone(adjust.plan(bgr, lines))
        plan = adjust.plan(bgr, lines, plain=True)
        self.assertIsNotNone(plan)
        self.assertEqual(
            plan["k"], adjust.MIN_FACTOR
        )  # 30 / 22 is below the least factor
        self.assertIsNone(adjust.plan(bgr, small_lines(10, h=28), plain=True))

    def test_few_lines_or_a_switch_give_no_plan(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        self.assertIsNone(adjust.plan(bgr, small_lines(adjust.MIN_LINES - 1)))
        self.assertIsNotNone(adjust.plan(bgr, small_lines(adjust.MIN_LINES)))
        with mock.patch.object(adjust, "ENABLED", False):
            self.assertIsNone(adjust.plan(bgr, small_lines(20)))

    def test_lines_that_were_read_with_doubt_do_not_count(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        self.assertIsNone(adjust.plan(bgr, small_lines(20, conf=0.3)))

    def test_the_enlarged_copy_stays_within_the_memory_budget(self):
        with mock.patch.object(adjust, "MAX_MP", 3.2):
            self.assertEqual(adjust.fit_factor(2.0, (0, 0, 300, 200)), 2.0)
            # 0.6 MP at 3x would be 5.4 MP: lowered to what fits (2.31 -> 2.25)
            self.assertEqual(adjust.fit_factor(3.0, (0, 0, 1000, 600)), 2.25)
            # a region of 3.84 MP does not fit even once enlarged 1.25x
            self.assertIsNone(adjust.fit_factor(2.0, (0, 0, 2400, 1600)))

    def test_the_detector_side_is_the_smallest_that_holds_the_copy(self):
        self.assertEqual(adjust.side_for(np.zeros((300, 900, 3), np.uint8)), 1024)
        self.assertEqual(adjust.side_for(np.zeros((300, 1025, 3), np.uint8)), 1600)
        self.assertEqual(adjust.side_for(np.zeros((9000, 300, 3), np.uint8)), 4000)


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class AdjustReadTests(unittest.TestCase):
    def test_enlarged_readings_are_mapped_back_to_the_original_pixels(self):
        bgr = np.zeros((300, 400, 3), np.uint8)
        seen = {}

        def reader(img, side):
            seen["shape"], seen["side"] = img.shape[:2], side
            return [
                dict(
                    x0=100.0,
                    y0=40.0,
                    x1=300.0,
                    y1=80.0,
                    text="x",
                    conf=0.9,
                    words=[dict(text="x", x0=100.0, y0=40.0, x1=140.0, y1=80.0)],
                )
            ]

        got = adjust.read_enlarged(bgr, (50, 30, 250, 130), 2.0, reader)
        self.assertEqual(seen["shape"], (200, 400))  # the region, twice as large
        self.assertEqual(seen["side"], 1024)
        line = got[0]
        self.assertEqual(
            (line["x0"], line["y0"], line["x1"], line["y1"]), (100, 50, 200, 70)
        )
        word = line["words"][0]
        self.assertEqual(
            (word["x0"], word["y0"], word["x1"], word["y1"]), (100, 50, 120, 70)
        )

    def test_mapped_positions_are_rounded_to_two_decimals(self):
        bgr = np.zeros((300, 400, 3), np.uint8)

        def reader(img, side):
            return [make_line("x y", 100.123456, 40.987654, 300.55555, 80.11111)]

        line = adjust.read_enlarged(bgr, (50, 30, 250, 130), 3.0, reader)[0]
        self.assertEqual(line["x0"], round(100.123456 / 3 + 50, 2))
        self.assertEqual(line["y1"], round(80.11111 / 3 + 30, 2))
        self.assertEqual(line["words"][0]["x0"], round(100.123456 / 3 + 50, 2))

    def test_the_enlarged_reading_is_used_when_it_reads_clearly_more(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=10)  # 14 letters in each of 20 lines
        calls = []

        def reader(img, side):
            calls.append(img.shape)
            return [make_line("a" * 500, 0, 0, 100, 20)]

        lines, info = adjust.improve(bgr, first, reader)
        self.assertTrue(info["used"])
        self.assertEqual((info["before"], info["after"]), (280, 500))
        self.assertEqual(len(calls), 1)  # a clear gain: no second try
        self.assertIsNot(lines, first)
        self.assertEqual(lines[0]["text"], "a" * 500)
        self.assertEqual(info["k"], 3.0)

    def test_the_first_reading_is_kept_when_the_enlarged_one_gains_nothing(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=10)
        calls = []

        def reader(img, side):
            calls.append(img.shape)
            return small_lines(20, h=10)

        lines, info = adjust.improve(bgr, first, reader)
        self.assertIs(lines, first)
        self.assertFalse(info["used"])
        self.assertEqual(len(calls), 2)  # a second factor was tried
        self.assertEqual([k for k, _ in info["tried"]], [3.0, 1.75])

    def test_a_small_gain_is_below_the_threshold(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=10)  # 280 readable letters

        def reader(img, side):
            return [make_line("a" * 300, 0, 0, 100, 20)]  # 1.07 times: not enough

        lines, info = adjust.improve(bgr, first, reader)
        self.assertIs(lines, first)
        self.assertFalse(info["used"])

    def test_another_factor_is_tried_and_the_better_reading_wins(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=10)
        answers = iter([300, 500])  # 3.0x: 1.07 times, 1.75x: 1.79 times

        def reader(img, side):
            return [make_line("a" * next(answers), 0, 0, 100, 20)]

        lines, info = adjust.improve(bgr, first, reader)
        self.assertTrue(info["used"])
        self.assertEqual(info["k"], 1.75)
        self.assertEqual(info["after"], 500)
        self.assertEqual(len(info["tried"]), 2)

    def test_a_modest_gain_is_kept_when_the_other_factor_does_no_better(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=10)
        answers = iter(
            [340, 330]
        )  # 1.21 and 1.18 times: both modest, the first is kept

        def reader(img, side):
            return [make_line("a" * next(answers), 0, 0, 100, 20)]

        lines, info = adjust.improve(bgr, first, reader)
        self.assertTrue(info["used"])
        self.assertEqual(info["k"], 3.0)
        self.assertEqual(info["after"], 340)

    def test_letters_of_normal_size_are_not_read_again(self):
        bgr = np.zeros((400, 500, 3), np.uint8)
        first = small_lines(20, h=22)

        def reader(img, side):
            raise AssertionError("a normal-size picture must not be read again")

        lines, info = adjust.improve(bgr, first, reader)
        self.assertIs(lines, first)
        self.assertIsNone(info)


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class PhotoGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def test_a_noisy_colourful_picture_is_a_photograph(self):
        self.assertTrue(adjust.is_photo(noisy_photo()))

    def test_a_clean_diagram_is_not(self):
        path = os.path.join(self.dir, "tree.png")
        images.tree_image(path)
        self.assertFalse(adjust.is_photo(cv2.imread(path)))

    def test_a_page_of_text_has_many_lines_and_no_boxes(self):
        many = small_lines(adjust.TEXT_PAGE_LINES)
        self.assertTrue(adjust.is_text_page(many, []))
        self.assertTrue(adjust.is_text_page(many, [{}] * adjust.TEXT_PAGE_MAX_BOXES))
        self.assertFalse(
            adjust.is_text_page(many, [{}] * (adjust.TEXT_PAGE_MAX_BOXES + 1))
        )
        self.assertFalse(
            adjust.is_text_page(small_lines(adjust.TEXT_PAGE_LINES - 1), [])
        )
        # lines read with doubt do not make a page
        self.assertFalse(
            adjust.is_text_page(small_lines(adjust.TEXT_PAGE_LINES, conf=0.3), [])
        )

    def test_a_figure_with_many_text_lines_is_text_and_reaches_the_report(self):
        # control: with three lines on the patch it is a drawing and stays one
        path = os.path.join(self.dir, "few.png")
        info = report.analyze_full(path, lines=figure_page(path, 3))
        self.assertEqual(len(info["figures"]), 1)
        # with eight lines the same patch is a page of text: the lines must not vanish into a figure
        path = os.path.join(self.dir, "many.png")
        lines = figure_page(path, 8)
        info = report.analyze_full(path, lines=lines)
        self.assertEqual(info["figures"], [])
        text = report.render(info)
        for l in lines:
            self.assertIn('"%s"' % l["text"], text)


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class AdjustPipelineTests(unittest.TestCase):
    """detect.analyze and report.analyze_full with a fake OCR engine: what the whole analysis does with a photographed page."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "photo.png")
        cv2.imwrite(self.path, noisy_photo())
        n = 34
        self.truth = [
            make_line(
                "line number %d error detected here" % i,
                30,
                30 + 12 * i,
                330,
                40 + 12 * i,
            )
            for i in range(n)
        ]
        # the first reading finds only the start of every line
        self.first = [
            make_line("line number %d" % i, 30, 30 + 12 * i, 120, 40 + 12 * i)
            for i in range(n)
        ]
        bgr = cv2.imread(self.path)
        self.region = adjust.plan(bgr, self.first, plain=True)["region"]

    def analyze(self):
        with mock.patch.object(
            detect, "ocr_lines", return_value=self.first
        ), mock.patch.object(
            detect, "ocr_image", side_effect=enlarged_reader(self.truth, self.region)
        ):
            return report.analyze_full(self.path)

    def test_a_photographed_page_is_read_again_and_said_so(self):
        info = self.analyze()
        self.assertTrue(info["adjust"]["used"])
        self.assertTrue(info["photo"])
        self.assertTrue(info["text_page"])
        self.assertEqual(len(info["lines"]), len(self.truth))
        text = report.render(info)
        self.assertIn("NOTE: the letters are small (about 10 px)", text)
        self.assertIn("enlarged %gx" % info["adjust"]["k"], text)
        self.assertIn("NOTE: this looks like a photograph", text)
        self.assertIn("arrows, drawings and connections are not looked for", text)
        # every line reaches the model, at its place in the original picture (the 8th line: y 30 + 12 * 7)
        self.assertIn('x30-330 y114-124 "line number 7 error detected here"', text)
        for l in self.truth:
            self.assertIn('"%s"' % l["text"], text)

    def test_no_shapes_are_looked_for_in_a_photograph(self):
        info = self.analyze()
        self.assertEqual((info["edges"], info["arrows"], info["vlines"]), ([], [], []))
        self.assertEqual(info["figures"], [])
        text = report.render(info)
        self.assertNotIn("BLOCK ARROWS", text)
        self.assertNotIn("CONNECTIONS", text)

    def test_the_first_reading_stays_when_the_enlarged_one_is_no_better(self):
        with mock.patch.object(
            detect, "ocr_lines", return_value=self.first
        ), mock.patch.object(detect, "ocr_image", return_value=[]):
            info = report.analyze_full(self.path)
        self.assertFalse(info["adjust"]["used"])
        self.assertEqual(len(info["lines"]), len(self.first))
        self.assertNotIn("NOTE: the letters are small", report.render(info))

    def test_lines_that_are_passed_in_are_never_read_again(self):
        with mock.patch.object(
            detect, "ocr_lines", side_effect=AssertionError("no OCR")
        ), mock.patch.object(detect, "ocr_image", side_effect=AssertionError("no OCR")):
            info = report.analyze_full(self.path, lines=self.first)
        self.assertIsNone(info["adjust"])

    def test_the_switch_turns_the_second_reading_off(self):
        with mock.patch.object(adjust, "ENABLED", False), mock.patch.object(
            detect, "ocr_lines", return_value=self.first
        ), mock.patch.object(
            detect, "ocr_image", side_effect=AssertionError("switched off")
        ):
            info = report.analyze_full(self.path)
        self.assertIsNone(info["adjust"])


def synth_photo_module():
    """The synthetic-photo generator, or None when Pillow or its monospaced font is missing."""
    if not HAVE_DEPS or not importlib.util.find_spec("PIL"):
        return None
    from vrm_structure import synth_photo

    return synth_photo if os.path.exists(synth_photo.MONO) else None


@unittest.skipUnless(
    HAVE_DEPS, "numpy, opencv-python-headless and scikit-image are needed"
)
class SynthPhotoScoringTests(unittest.TestCase):
    """The scoring helpers of tools/vrm_structure/synth_photo.py (they need no font)."""

    @classmethod
    def setUpClass(cls):
        if not importlib.util.find_spec("PIL"):
            raise unittest.SkipTest("Pillow is needed")
        from vrm_structure import synth_photo

        cls.sp = synth_photo

    def test_words_are_lower_case_letter_runs_of_three_or_more(self):
        self.assertEqual(
            self.sp.words("[ 1.5] NVMe: ab link-speed 0x1f"), ["nvme", "link", "speed"]
        )

    def test_the_word_score_counts_every_known_token_once_per_occurrence(self):
        found, total = self.sp.word_score(
            "alpha beta alpha", ["alpha alpha beta gamma"]
        )
        self.assertEqual((found, total), (3, 4))
        self.assertEqual(
            self.sp.word_score("alpha alpha alpha", ["alpha beta"]), (1, 2)
        )

    def test_the_arrow_line_is_found_when_half_of_its_words_share_a_report_line(self):
        gt = dict(arrow=dict(text="[ 12.5] nvme error link speed degraded"))
        text = 'x1-9 y1-9 "something else"\n  x1-9 y2-9 "nvme error link speed"\n'
        self.assertTrue(self.sp.arrow_found(text, gt))
        # the words are spread over different report lines: not found
        spread = (
            'x1-9 y1-9 "nvme error"\n  x1-9 y2-9 "link speed"\n  x1-9 y3-9 "degraded"'
        )
        self.assertFalse(self.sp.arrow_found(spread, gt))
        self.assertFalse(self.sp.arrow_found("nothing here", gt))
        self.assertFalse(
            self.sp.arrow_found("anything", dict(arrow=dict(text="[ 1.5]")))
        )


@unittest.skipUnless(
    synth_photo_module() is not None,
    "numpy, OpenCV, scikit-image, Pillow and the monospaced font are needed",
)
class SynthPhotoGeneratorTests(unittest.TestCase):
    def test_a_photo_and_its_answer_key(self):
        sp = synth_photo_module()
        img, gt = sp.make_photo(3, "mild")
        self.assertEqual(img.shape, (sp.FRAME[1], sp.FRAME[0], 3))
        self.assertEqual(gt["level"], "mild")
        self.assertEqual(gt["arrow"]["text"], gt["lines"][gt["arrow"]["line"]])
        self.assertGreater(len(gt["lines"]), 30)

    def test_the_same_seed_gives_the_same_lines_and_other_levels_other_pictures(self):
        sp = synth_photo_module()
        _, a = sp.make_photo(5, "medium")
        _, b = sp.make_photo(5, "medium")
        self.assertEqual(a["lines"], b["lines"])
        self.assertEqual(sorted(sp.LEVELS), ["extreme", "hard", "medium", "mild"])
        img_mild, _ = sp.make_photo(5, "mild")
        img_hard, _ = sp.make_photo(5, "hard")
        self.assertGreater(
            float(np.abs(img_mild.astype(int) - img_hard.astype(int)).mean()), 1.0
        )


if __name__ == "__main__":
    unittest.main()
