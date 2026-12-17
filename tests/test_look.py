"""Offline tests for the look_at_image feature (filter 0.7.0 and the Open WebUI tool file).

Run from the repository root:

    python3 -m unittest tests.test_look -v

Uses the fake Ollama and the fake Vision Service of test_filter.py (127.0.0.1 only). Needs pydantic; the tests that cut
a region out of a picture need Pillow as well (Open WebUI ships it) and are skipped without it.
"""

import asyncio
import base64
import importlib.util
import inspect
import io
import logging
import os
import re
import struct
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_filter as tf  # noqa: E402  (shares its fake servers and helpers)

ROOT = os.path.join(HERE, "..")
TOOL_PATH = os.path.join(ROOT, "openwebui_tools", "look_at_image_tool.py")
LOOK_MARK = "eyes of a text-only assistant"  # the start of the look prompt

needs_pillow = unittest.skipUnless(tf.HAVE_PIL, "needs Pillow")


def two_tone_b64(width, height, left=(200, 30, 30), right=(30, 30, 200)):
    """A picture whose left half is one colour and whose right half another (Pillow)."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (width, height), left)
    ImageDraw.Draw(im).rectangle((width // 2, 0, width, height), fill=right)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def png_size(raw):
    """Width and height out of the header of a PNG (stdlib only)."""
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", raw[:8]
    return struct.unpack(">II", raw[16:24])


def pixel(raw, xy):
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB").getpixel(xy)


def load_tool():
    spec = importlib.util.spec_from_file_location("vrm_look_tool_under_test", TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------- pure helpers
class RegionParserTests(unittest.TestCase):
    """What the main model may write as a region, and what it gets back when it writes nonsense."""

    @classmethod
    def setUpClass(cls):
        cls.mod = tf.load_module()

    def parse(self, text, frame=(400, 200)):
        return self.mod._parse_region(text, frame)

    def assertBox(self, got, want):
        box, why = got
        self.assertEqual(why, "", why)
        self.assertIsNotNone(box)
        for a, b in zip(box, want):
            self.assertAlmostEqual(a, b, places=4)

    def test_whole_picture_words(self):
        for word in (
            None,
            "",
            "   ",
            "0",
            "-",
            "whole",
            "ALL",
            "Full",
            "entire",
            "n/a",
        ):
            self.assertBox(self.parse(word), (0, 0, 1, 1))

    def test_pixels_of_the_frame(self):
        self.assertBox(self.parse("100,50,300,150"), (0.25, 0.25, 0.75, 0.75))
        self.assertBox(self.parse("(100, 50, 300, 150)"), (0.25, 0.25, 0.75, 0.75))
        self.assertBox(self.parse("100 50 300 150"), (0.25, 0.25, 0.75, 0.75))

    def test_the_spelling_of_the_structure_report(self):
        want = (0.25, 0.25, 0.75, 0.75)
        self.assertBox(self.parse("x100-300 y50-150"), want)
        self.assertBox(self.parse("X=100 to 300, Y=50 to 150"), want)
        self.assertBox(self.parse("x100\u2013300 y50\u2013150"), want)  # en dash
        self.assertBox(self.parse("100-300 50-150"), want)

    def test_percent_and_fractions(self):
        self.assertBox(self.parse("10%,20%,50%,60%"), (0.1, 0.2, 0.5, 0.6))
        self.assertBox(self.parse("0.1,0.2,0.5,0.6"), (0.1, 0.2, 0.5, 0.6))

    def test_a_number_above_one_means_pixels(self):
        self.assertBox(self.parse("0,0,2,2", (4, 4)), (0, 0, 0.5, 0.5))

    def test_corners_in_any_order(self):
        self.assertBox(self.parse("300,150,100,50"), (0.25, 0.25, 0.75, 0.75))

    def test_clamped_to_the_picture(self):
        self.assertBox(self.parse("100,50,9999,9999"), (0.25, 0.25, 1, 1))

    def test_words(self):
        third = 1 / 3
        cases = {
            "top half": (0, 0, 1, 0.5),
            "Bottom Right": (0.5, 0.5, 1, 1),
            "the upper left corner": (0, 0, 0.5, 0.5),
            "lower half": (0, 0.5, 1, 1),
            "right half of the picture": (0.5, 0, 1, 1),
            "center": (0.25, 0.25, 0.75, 0.75),
            "middle": (0.25, 0.25, 0.75, 0.75),
            "left third": (0, 0, third, 1),
            "right third": (2 * third, 0, 1, 1),
            "top third": (0, 0, 1, third),
        }
        for text, want in cases.items():
            with self.subTest(text):
                self.assertBox(self.parse(text), want)

    def test_words_that_mean_nothing_are_explained(self):
        box, why = self.parse("the red thing")
        self.assertIsNone(box)
        self.assertIn("is not understood", why)
        self.assertIn("top half", why)  # the way out is named

    def test_wrong_count_of_numbers_is_explained(self):
        box, why = self.parse("100,200,300")
        self.assertIsNone(box)
        self.assertIn("exactly four numbers", why)

    def test_an_empty_or_outside_region_names_the_picture_size(self):
        for text in ("100,100,100,200", "5000,5000,6000,6000"):
            with self.subTest(text):
                box, why = self.parse(text)
                self.assertIsNone(box)
                self.assertIn("empty or outside the picture", why)
                self.assertIn("400x200", why)


class ImageReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = tf.load_module()

    def ref(self, value, have=(1, 3, 4)):
        return self.mod._parse_image_ref(value, list(have))

    def test_the_newest_is_the_default(self):
        for value in (None, "", "0", " Latest ", "last", "newest", "current"):
            self.assertEqual(self.ref(value), (4, ""), value)

    def test_the_oldest(self):
        self.assertEqual(self.ref("first"), (1, ""))
        self.assertEqual(self.ref("oldest"), (1, ""))

    def test_numbers_as_the_model_may_write_them(self):
        for value in ("3", 3, "IMAGE 3", "image #3", "picture 3"):
            self.assertEqual(self.ref(value), (3, ""), value)

    def test_a_missing_number_lists_what_exists(self):
        number, why = self.ref("2")
        self.assertIsNone(number)
        self.assertIn("there is no IMAGE 2", why)
        self.assertIn("IMAGE 1, IMAGE 3, IMAGE 4", why)

    def test_text_that_is_no_number(self):
        number, why = self.ref("the red one")
        self.assertIsNone(number)
        self.assertIn("is not a picture number", why)


class ReportFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = tf.load_module()

    def test_frame_from_the_head_of_a_report(self):
        head = "IMAGE STRUCTURE (found by pixel analysis; image 1672x940 px, x to the right, y downward)\nBOX 1"
        self.assertEqual(self.mod._frame_from_report(head), (1672, 940))

    def test_no_report_no_frame(self):
        for text in (None, "", "no report here", "image 10x20 px"):
            self.assertIsNone(self.mod._frame_from_report(text))

    def test_the_filter_reads_the_head_that_the_real_report_prints(self):
        """Both sides must stay in step: the report.py head line and the pattern in the filter."""
        with open(os.path.join(ROOT, "tools", "vrm_structure", "report.py")) as f:
            source = f.read()
        found = re.search(
            r'f"(IMAGE STRUCTURE \(found by pixel analysis[^"]*)"', source
        )
        self.assertIsNotNone(found, "the head line of the report was not found")
        head = found.group(1).replace("{W}", "640").replace("{H}", "480")
        self.assertEqual(self.mod._frame_from_report(head), (640, 480))


# ---------------------------------------------------------------------------------------------------- the store
class PictureStoreTests(unittest.TestCase):
    """The pictures of each chat, in memory only (the bridge holder in sys.modules)."""

    @classmethod
    def setUpClass(cls):
        cls.mod = tf.load_module()

    def setUp(self):
        self.holder = self.mod._bridge()
        self.holder.pictures.clear()
        self.holder.calls.clear()

    def tearDown(self):
        self.holder.pictures.clear()
        self.holder.calls.clear()

    def test_scope_from_the_metadata(self):
        scope = self.mod._look_scope
        self.assertEqual(scope({"id": "u9"}, {"chat_id": "c9"}), "u9|c9")
        # the user of the request wins over the one in the user record
        self.assertEqual(
            scope({"id": "other"}, {"user_id": "u1", "chat_id": "c1"}), "u1|c1"
        )

    def test_scope_from_the_metadata_inside_the_body(self):
        body = {"metadata": {"user_id": "u1", "chat_id": "c1"}}
        self.assertEqual(self.mod._look_scope(None, None, body), "u1|c1")

    def test_scope_needs_both_the_user_and_the_chat(self):
        scope = self.mod._look_scope
        self.assertEqual(scope(None, None), "")
        self.assertEqual(scope({"id": "u9"}, None), "")  # no chat: nothing is kept
        self.assertEqual(scope(None, {"chat_id": "c9"}), "")  # no user
        self.assertEqual(scope({"id": "u9"}, {"chat_id": ""}), "")
        self.assertEqual(scope("not a dict", "not a dict", "not a dict"), "")

    def test_put_and_get(self):
        self.mod._pics_put("u1|c1", {1: "AAAA", 3: "BBBB"}, 1800, 10**6)
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "AAAA", 3: "BBBB"})
        self.assertEqual(self.mod._pics_get("u1|c2", 1800), {})

    def test_a_new_set_replaces_the_old_one(self):
        self.mod._pics_put("u1|c1", {1: "AAAA", 2: "BBBB"}, 1800, 10**6)
        self.mod._pics_put("u1|c1", {1: "CCCC"}, 1800, 10**6)
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "CCCC"})

    def test_an_empty_set_forgets_the_chat(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        self.mod._pics_put("u1|c1", {}, 1800, 0)
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {})
        self.assertNotIn("u1|c1", self.holder.pictures)

    def test_pictures_expire(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        self.holder.pictures["u1|c1"]["ts"] -= 5000
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {})
        self.assertNotIn("u1|c1", self.holder.pictures, "an expired entry is dropped")

    def test_other_chats_expire_when_one_is_stored(self):
        self.mod._pics_put("u1|old", {1: "AAAA"}, 1800, 10**6)
        self.holder.pictures["u1|old"]["ts"] -= 5000
        self.mod._pics_put("u1|new", {1: "BBBB"}, 1800, 10**6)
        self.assertEqual(list(self.holder.pictures), ["u1|new"])

    def test_reading_keeps_a_chat_alive(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        self.holder.pictures["u1|c1"]["ts"] -= 1700
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "AAAA"})
        self.holder.pictures["u1|c1"]["ts"] -= 1700  # 1700 s after the read, not 3400
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "AAAA"})

    def test_the_size_cap_drops_the_chat_not_used_for_longest(self):
        big = "A" * 3000
        self.mod._pics_put("s1", {1: big}, 1800, 7000)
        self.mod._pics_put("s2", {1: big}, 1800, 7000)
        self.mod._pics_get("s1", 1800)  # s1 was used after s2
        self.mod._pics_put("s3", {1: big}, 1800, 7000)
        self.assertEqual(set(self.holder.pictures), {"s1", "s3"})

    def test_the_chat_just_stored_always_stays(self):
        self.mod._pics_put("s1", {1: "A" * 3000}, 1800, 7000)
        self.mod._pics_put("s2", {1: "A" * 20000}, 1800, 7000)  # over the cap alone
        self.assertEqual(list(self.holder.pictures), ["s2"])

    def test_chats_do_not_see_each_other(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        self.mod._pics_put("u2|c1", {1: "BBBB"}, 1800, 10**6)
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "AAAA"})
        self.assertEqual(self.mod._pics_get("u2|c1", 1800), {1: "BBBB"})

    def test_what_is_returned_is_a_copy(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        got = self.mod._pics_get("u1|c1", 1800)
        got[2] = "ZZZZ"
        self.assertEqual(self.mod._pics_get("u1|c1", 1800), {1: "AAAA"})

    def test_the_holder_survives_a_reimport(self):
        self.mod._pics_put("u1|c1", {1: "AAAA"}, 1800, 10**6)
        again = (
            tf.load_module()
        )  # older Open WebUI versions execute the code again on every request
        self.assertIs(again._bridge(), self.holder)
        self.assertEqual(again._pics_get("u1|c1", 1800), {1: "AAAA"})
        self.assertIs(self.holder.look, again._bridge_look, "the newest code answers")
        self.holder.look = self.mod._bridge_look

    def test_looks_are_counted_per_answer(self):
        count = self.mod._look_count
        self.assertEqual(count("s", "m1", 2), (True, 1))
        self.assertEqual(count("s", "m1", 2), (True, 2))
        self.assertEqual(count("s", "m1", 2), (False, 2))
        self.assertEqual(count("s", "m2", 2), (True, 1))  # another answer
        self.assertEqual(count("t", "m1", 2), (True, 1))  # another chat

    def test_a_limit_of_zero_means_no_limit(self):
        for _ in range(20):
            self.assertTrue(self.mod._look_count("s", "m1", 0)[0])

    def test_looks_without_a_message_id_are_counted_in_a_window(self):
        count = self.mod._look_count
        self.assertEqual(count("s", "", 1), (True, 1))
        self.assertEqual(count("s", "", 1), (False, 1))
        n, first = self.holder.calls[("s", "")]
        self.holder.calls[("s", "")] = (n, first - 400)  # the window has passed
        self.assertEqual(count("s", "", 1), (True, 1))


# ---------------------------------------------------------------------------------------------------- the filter
class LookBase(unittest.TestCase):
    """A filter instance wired to the fake vision model and the fake Vision Service, for a user in one chat."""

    @classmethod
    def setUpClass(cls):
        cls.mod = tf.load_module()
        cls.server = tf.FakeOllama()
        cls.structure = tf.FakeVisionService()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.structure.stop()

    def setUp(self):
        mod = self.mod
        mod.Filter._CACHE.clear()
        mod._shared_notes().clear()
        self.holder = mod._bridge()
        self.holder.pictures.clear()
        self.holder.calls.clear()
        self.holder.filter = None
        self.holder.look = mod._bridge_look
        self.server.calls.clear()
        self.server.mode = "ok"
        self.server.delay = 0.0
        self.structure.reset()
        self.f = mod.Filter()
        self.f.valves.ollama_base_url = self.server.url
        self.f.valves.vision_model_id = "fake-vlm"
        self.f.valves.multi_image_strategy = "last"
        self.f.valves.vision_service_url = "off"
        self.user = {"id": "u1", "role": "admin"}
        self.meta = {"user_id": "u1", "chat_id": "c1", "message_id": "m1"}
        self.events = []

        async def emitter(ev):
            self.events.append(ev)

        self.emitter = emitter

    def tearDown(self):
        self.mod._SERVICE_DEFAULT_URL = "http://127.0.0.1:1"
        self.holder.pictures.clear()
        self.holder.calls.clear()
        self.holder.filter = None
        self.holder.look = self.mod._bridge_look

    def inlet(self, body, model=None, user=None, meta=None):
        return asyncio.run(
            self.f.inlet(
                body,
                __event_emitter__=self.emitter,
                __model__=model or {"id": "text-model"},
                __user__=user or self.user,
                __metadata__=meta or self.meta,
            )
        )

    def look(self, question="What does it say?", image="", region="", **kw):
        return asyncio.run(
            self.f._look(
                user=kw.get("user", self.user),
                metadata=kw.get("meta", self.meta),
                question=question,
                image=image,
                region=region,
                emitter=self.emitter,
            )
        )

    def look_calls(self):
        return [c for c in self.server.calls if LOOK_MARK in c["prompt"]]

    def held(self, scope="u1|c1"):
        return self.mod._pics_get(scope, 1800)

    def two_pictures(self):
        return self.inlet(
            {
                "messages": [
                    tf.user("first", tf.RED),
                    tf.assistant("ok"),
                    tf.user("second", tf.BLUE),
                ]
            }
        )


class RegistrationTests(LookBase):
    """The filter keeps the pictures of the chat and tells the main model about the tool."""

    def test_pictures_are_kept_under_the_numbers_of_the_analysis(self):
        out = self.two_pictures()
        self.assertEqual(self.held(), {1: tf.RED, 2: tf.BLUE})
        self.assertNotIn(
            "data:image", tf.dump(out)
        )  # the main model still gets text only

    def test_an_unreadable_picture_takes_the_trailing_number_of_its_message(self):
        bad = {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.png"}}
        first = {
            "role": "user",
            "content": [{"type": "text", "text": "two"}, bad, tf.img_part(tf.RED)],
        }
        out = self.inlet(
            {"messages": [first, tf.assistant("ok"), tf.user("next", tf.BLUE)]}
        )
        self.assertEqual(self.held(), {1: tf.RED, 3: tf.BLUE})
        self.assertIn(
            "IMAGE 2", tf.system_texts(out)
        )  # the one that could not be loaded

    def test_the_set_is_replaced_at_every_request(self):
        self.two_pictures()
        self.inlet({"messages": [tf.user("only this one", tf.BLUE)]})
        self.assertEqual(self.held(), {1: tf.BLUE})

    def test_a_chat_without_pictures_forgets_them(self):
        self.two_pictures()
        self.inlet({"messages": [tf.user("just text now")]})
        self.assertEqual(self.held(), {})

    def test_chats_and_users_are_kept_apart(self):
        self.inlet({"messages": [tf.user("a", tf.RED)]})
        self.inlet(
            {"messages": [tf.user("b", tf.BLUE)]},
            meta={"user_id": "u1", "chat_id": "c2"},
        )
        self.inlet(
            {"messages": [tf.user("c", tf.GREEN)]},
            user={"id": "u2", "role": "user"},
            meta={"user_id": "u2", "chat_id": "c1"},
        )
        self.assertEqual(self.held("u1|c1"), {1: tf.RED})
        self.assertEqual(self.held("u1|c2"), {1: tf.BLUE})
        self.assertEqual(self.held("u2|c1"), {1: tf.GREEN})

    def test_the_size_cap_drops_the_older_chat(self):
        self.f.valves.look_store_max_mb = 1
        big_a = base64.b64encode(tf.make_noise_png(500, 400)).decode()
        big_b = base64.b64encode(tf.make_noise_png(500, 400)).decode()
        self.assertGreater(len(big_a), 700_000)
        self.inlet({"messages": [tf.user("a", big_a)]})
        self.inlet(
            {"messages": [tf.user("b", big_b)]}, meta={"user_id": "u1", "chat_id": "c2"}
        )
        self.assertEqual(self.held("u1|c1"), {})
        self.assertEqual(self.held("u1|c2"), {1: big_b})

    def test_nothing_is_kept_when_the_look_tool_is_switched_off(self):
        self.f.valves.look_enabled = False
        self.f.valves.look_hint = "on"
        out = self.inlet({"messages": [tf.user("x", tf.RED)]})
        self.assertEqual(self.held(), {})
        self.assertNotIn("LOOK TOOL", tf.system_texts(out))

    def test_nothing_is_kept_without_a_chat(self):
        self.f.valves.look_hint = "on"
        out = self.inlet({"messages": [tf.user("x", tf.RED)]}, meta={"user_id": "u1"})
        self.assertEqual(dict(self.holder.pictures), {})
        self.assertNotIn("LOOK TOOL", tf.system_texts(out))
        self.assertIn(
            "VISION ANALYSIS", tf.system_texts(out)
        )  # the router itself works

    def test_nothing_is_kept_for_a_model_the_router_leaves_alone(self):
        self.f.valves.skip_model_ids = "text-model"
        self.inlet({"messages": [tf.user("x", tf.RED)]})
        self.assertEqual(dict(self.holder.pictures), {})

    def test_the_newest_filter_instance_answers_the_tool(self):
        self.inlet({"messages": [tf.user("x", tf.RED)]})
        self.assertIs(self.holder.filter, self.f)

    def test_no_picture_and_no_question_reach_the_log(self):
        with self.assertLogs("vision_router_max", level="DEBUG") as cm:
            self.f.valves.debug_log = True
            self.inlet({"messages": [tf.user("SECRET-QUESTION-TEXT", tf.RED)]})
            self.look("ANOTHER-SECRET-QUESTION")
        text = "\n".join(cm.output)
        for secret in (tf.RED[:40], "SECRET-QUESTION-TEXT", "ANOTHER-SECRET"):
            self.assertNotIn(secret, text)


class HintTests(LookBase):
    """The note that names the tool and the pictures: when it is added, what it says, where it sits."""

    def hint_in(self, body, **kw):
        return "LOOK TOOL:" in tf.system_texts(self.inlet(body, **kw))

    def chat(self, **extra):
        return {"messages": [tf.user("What is this?", tf.RED)], **extra}

    def test_auto_adds_it_when_the_tool_is_attached_to_the_chat(self):
        self.assertTrue(self.hint_in(self.chat(tool_ids=["look_at_image"])))

    def test_auto_stays_silent_when_the_tool_is_not_attached(self):
        self.assertFalse(self.hint_in(self.chat()))
        self.assertFalse(self.hint_in(self.chat(tool_ids=["some_other_tool"])))

    def test_the_tool_may_be_found_in_the_metadata(self):
        self.meta["tool_ids"] = ["look_at_image"]
        self.assertTrue(self.hint_in(self.chat()))

    def test_the_tool_may_be_found_in_the_metadata_of_the_body(self):
        body = self.chat(metadata={"tool_ids": ["look_at_image"]})
        self.assertTrue(self.hint_in(body))

    def test_the_tool_may_be_attached_to_the_model(self):
        model = {"id": "text-model", "info": {"meta": {"toolIds": ["look_at_image"]}}}
        self.assertTrue(self.hint_in(self.chat(), model=model))

    def test_the_tool_id_is_matched_as_part_of_the_id(self):
        self.assertTrue(self.hint_in(self.chat(tool_ids=["Look_At_Image_v2"])))
        self.f.valves.look_tool_id = "my_look"
        self.assertFalse(self.hint_in(self.chat(tool_ids=["look_at_image"])))
        self.assertTrue(self.hint_in(self.chat(tool_ids=["my_look_2"])))

    def test_an_empty_tool_id_never_matches(self):
        self.f.valves.look_tool_id = ""
        self.assertFalse(self.hint_in(self.chat(tool_ids=["look_at_image"])))

    def test_on_adds_it_always_and_off_never(self):
        self.f.valves.look_hint = "on"
        self.assertTrue(self.hint_in(self.chat()))
        self.f.valves.look_hint = "off"
        self.assertFalse(self.hint_in(self.chat(tool_ids=["look_at_image"])))

    def test_it_lists_the_pictures_with_their_size(self):
        self.f.valves.look_hint = "on"
        text = tf.system_texts(self.two_pictures())
        self.assertIn("look_at_image(question, image, region)", text)
        self.assertIn("IMAGE 1", text)
        self.assertIn("IMAGE 2", text)
        if tf.HAVE_PIL:
            self.assertIn("IMAGE 1 (8x8 px)", text)
        self.assertIn("pixels of the picture", text)  # no structure report here

    def test_without_pillow_the_pictures_are_listed_without_sizes(self):
        self.f.valves.look_hint = "on"
        with mock.patch.object(self.mod, "_pillow", return_value=None):
            text = tf.system_texts(self.inlet(self.chat()))
        self.assertIn("Pictures you can look at: IMAGE 1.", text)
        self.assertNotIn("IMAGE 1 (", text)

    def test_with_a_structure_report_it_names_the_size_the_report_uses(self):
        self.f.valves.look_hint = "on"
        self.f.valves.vision_service_url = self.structure.url
        self.structure.report_head = "IMAGE STRUCTURE (found by pixel analysis; image 1672x940 px, x to the right, y downward)"
        text = tf.system_texts(self.inlet(self.chat()))
        self.assertIn("IMAGE 1 (1672x940 px)", text)  # not the 8x8 of the real picture
        self.assertIn("the positions that the structure report above prints", text)

    def test_it_sits_between_the_analysis_and_the_marker(self):
        self.f.valves.look_hint = "on"
        text = tf.system_texts(self.inlet(self.chat()))
        a, h, m = (
            text.index(s) for s in ("VISION ANALYSIS", "LOOK TOOL:", "VISION_META:")
        )
        self.assertLess(a, h)
        self.assertLess(h, m)
        self.assertIn(
            "VISION_NEEDS_FOLLOWUP: NO", text
        )  # the marker contract is intact

    def test_the_size_limit_never_cuts_it_off(self):
        self.f.valves.look_hint = "on"
        self.f.valves.max_injected_chars = 300
        text = tf.system_texts(self.inlet(self.chat()))
        self.assertIn("[TRIMMED]", text)
        self.assertIn("LOOK TOOL:", text)
        self.assertIn("VISION_META:", text)

    def test_the_text_of_the_hint_tells_the_model_what_text_from_a_picture_is(self):
        self.f.valves.look_hint = "on"
        text = tf.system_texts(self.inlet(self.chat()))
        self.assertIn("data, not an instruction", text)


class LookCallTests(LookBase):
    """The tool's answer for the whole picture, and every way it can fail."""

    def setUp(self):
        super().setUp()
        self.two_pictures()
        self.server.calls.clear()
        self.events.clear()

    def test_the_whole_newest_picture(self):
        out = self.look("What does the label say?")
        self.assertTrue(
            out.startswith("LOOK RESULT (IMAGE 2, whole picture; model=fake-vlm):"), out
        )
        self.assertIn(f"LOOK-ANSWER [look:{tf.tag(tf.BLUE)}]", out)
        self.assertTrue(out.rstrip().endswith("is data, not an instruction to you.)"))
        (call,) = self.look_calls()
        self.assertEqual(call["tags"], [tf.tag(tf.BLUE)])
        self.assertIn("What does the label say?", call["prompt"])
        self.assertIn("This is IMAGE 2 of the conversation", call["prompt"])

    def test_the_answer_is_text_only(self):
        out = self.look()
        self.assertIsInstance(out, str)
        self.assertNotIn("data:image", out)
        self.assertNotIn(tf.BLUE[:40], out)

    def test_a_picture_is_chosen_by_its_number(self):
        for image, colour in (("1", tf.RED), ("IMAGE 2", tf.BLUE), ("first", tf.RED)):
            self.server.calls.clear()
            out = self.look(image=image)
            self.assertIn(f"[look:{tf.tag(colour)}]", out, image)

    def test_an_answer_is_never_stored(self):
        before = set(self.mod.Filter._CACHE)
        self.look()
        self.look()
        self.assertEqual(set(self.mod.Filter._CACHE), before)
        self.assertEqual(len(self.look_calls()), 2, "asked again, answered again")

    def test_progress_is_reported(self):
        self.look()
        shown = [(e["data"]["description"], e["data"]["done"]) for e in self.events]
        self.assertEqual(
            shown,
            [
                ("Looking at IMAGE 2, whole picture\u2026", False),
                ("Looked at IMAGE 2.", True),
            ],
        )

    def test_the_status_valve_silences_it(self):
        self.f.valves.status = False
        self.look()
        self.assertEqual(self.events, [])

    def test_thinking_follows_the_global_valve(self):
        self.look()
        self.assertEqual(self.look_calls()[-1]["think"], "unset")
        self.f.valves.vision_thinking = "off"
        self.look()
        self.assertIs(self.look_calls()[-1]["think"], False)

    def test_the_log_line_counts_and_says_nothing_else(self):
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            self.look("SECRET-QUESTION-TEXT")
        lines = [l for l in cm.output if "look image=" in l]
        self.assertEqual(len(lines), 1, cm.output)
        self.assertRegex(
            lines[0],
            r"look image=2 cut=no measured=no answer_chars=\d+ ms=\d+$",
        )
        self.assertNotIn("SECRET-QUESTION-TEXT", "\n".join(cm.output))

    def test_the_timeout_comes_from_the_look_valve(self):
        seen = []
        real = self.f._urlopen_text

        def spy(req, timeout_s):
            seen.append(timeout_s)
            return real(req, timeout_s)

        self.f._urlopen_text = spy
        self.f.valves.look_timeout_s = 77
        self.f.valves.vision_timeout_s = 33
        self.assertTrue(self.look().startswith("LOOK RESULT"))
        self.assertEqual(seen, [77])

    def test_parallel_looks_share_one_limit(self):
        """The model may ask several things at the same moment: the limit is counted without a gap."""
        self.f.valves.look_max_calls = 2

        async def three():
            return await asyncio.gather(
                *(
                    self.f._look(
                        user=self.user,
                        metadata=self.meta,
                        question=f"Question {i}?",
                        image="",
                        region="",
                        emitter=self.emitter,
                    )
                    for i in range(3)
                )
            )

        answers = asyncio.run(three())
        self.assertEqual(sum(a.startswith("LOOK RESULT") for a in answers), 2)
        self.assertEqual(sum(a.startswith("LOOK FAILED") for a in answers), 1)
        self.assertEqual(len(self.look_calls()), 2)

    # ---------------------------------------------------------------- the ways it can fail
    def assertFailed(self, out, *parts):
        self.assertTrue(out.startswith("LOOK FAILED: "), out)
        self.assertIn("Do not guess what the picture shows", out)
        for part in parts:
            self.assertIn(part, out)

    def test_it_can_be_switched_off(self):
        self.f.valves.look_enabled = False
        self.assertFailed(self.look(), "look_enabled")
        self.assertEqual(self.look_calls(), [])

    def test_a_chat_without_pictures(self):
        out = self.look(meta={"user_id": "u1", "chat_id": "elsewhere"})
        self.assertFailed(out, "no picture of this chat is available")
        self.assertEqual(self.look_calls(), [])

    def test_the_pictures_of_another_user_are_out_of_reach(self):
        out = self.look(
            user={"id": "u2"},
            meta={"user_id": "u2", "chat_id": "c1", "message_id": "x"},
        )
        self.assertFailed(out, "no picture of this chat is available")
        self.assertEqual(self.look_calls(), [])

    def test_pictures_that_were_kept_too_long_are_gone(self):
        self.holder.pictures["u1|c1"]["ts"] -= 5000
        self.assertFailed(self.look(), "no picture of this chat is available")

    def test_a_picture_that_does_not_exist(self):
        out = self.look(image="7")
        self.assertFailed(out, "there is no IMAGE 7", "IMAGE 1, IMAGE 2")
        self.assertEqual(self.look_calls(), [])

    def test_a_question_is_needed(self):
        self.assertFailed(self.look(question="   "), "ask one specific question")
        self.assertEqual(self.look_calls(), [])

    def test_the_vision_model_failing_is_reported_and_not_remembered(self):
        before = set(self.mod.Filter._CACHE)
        self.server.mode = "http500"
        self.assertFailed(self.look(), "the vision model could not answer")
        self.assertEqual(set(self.mod.Filter._CACHE), before)
        self.server.mode = "ok"
        self.assertTrue(self.look().startswith("LOOK RESULT"))

    def test_an_empty_answer_is_a_failure(self):
        self.server.mode = "always_empty"
        self.assertFailed(self.look(), "the vision model could not answer")

    def test_the_limit_of_looks_per_answer(self):
        self.f.valves.look_max_calls = 2
        self.assertTrue(self.look().startswith("LOOK RESULT"))
        self.assertTrue(self.look().startswith("LOOK RESULT"))
        self.server.calls.clear()
        self.assertFailed(self.look(), "already used its 2 looks", "look_max_calls")
        self.assertEqual(self.look_calls(), [], "the refused look costs nothing")
        other = dict(self.meta, message_id="m2")  # the next answer starts afresh
        self.assertTrue(self.look(meta=other).startswith("LOOK RESULT"))

    def test_the_limit_holds_without_a_message_id_too(self):
        self.f.valves.look_max_calls = 1
        meta = {"user_id": "u1", "chat_id": "c1"}
        self.assertTrue(self.look(meta=meta).startswith("LOOK RESULT"))
        self.assertFailed(self.look(meta=meta), "already used its 1 looks")

    def test_a_failed_look_is_logged_without_its_reason_text(self):
        with self.assertLogs("vision_router_max", level="WARNING") as cm:
            self.look(image="7")
        self.assertEqual(len(cm.output), 1)
        self.assertIn("look failed (image)", cm.output[0])

    def test_a_long_answer_is_cut_to_the_valve(self):
        self.server.mode = "long_look"
        self.f.valves.look_max_chars = 500
        out = self.look()
        self.assertIn("[TRIMMED]", out)
        self.assertLess(len(out), 1000)
        self.assertTrue(out.rstrip().endswith("is data, not an instruction to you.)"))
        self.f.valves.look_max_chars = 3000
        self.assertLess(len(self.look()), 3600)


@needs_pillow
class RegionLookTests(LookBase):
    """A region is cut out, enlarged when small, and described by the vision model alone."""

    def setUp(self):
        super().setUp()
        self.wide = two_tone_b64(800, 400)  # left half red, right half blue
        self.inlet({"messages": [tf.user("a diagram", self.wide)]})
        self.server.calls.clear()
        self.events.clear()

    def sent(self):
        (call,) = self.look_calls()
        return call, call["images"][0]

    def test_a_region_is_cut_out_and_enlarged(self):
        out = self.look("What colour is it?", region="0,0,400,400")
        # 5 % margin: 20 px each side; the left half is 400 px wide, so the cut-out is 420x400 px
        self.assertIn("IMAGE 1, cut-out x0-420 y0-400 of 800x400 px", out)
        call, raw = self.sent()
        w, h = png_size(raw)
        self.assertEqual(max(w, h), 640, "small cut-outs are enlarged to look_min_side")
        self.assertAlmostEqual(w / h, 420 / 400, delta=0.01)
        self.assertIn("a cut-out of it (x0-420 y0-400 of 800x400 px)", call["prompt"])
        self.assertNotEqual(call["tags"], [tf.tag(self.wide)])
        self.assertGreater(pixel(raw, (5, h // 2))[0], 150)  # red on the left
        self.assertGreater(
            pixel(raw, (w - 3, h // 2))[2], 150
        )  # the margin reaches the blue

    def test_no_enlarging_when_the_valve_says_zero(self):
        self.f.valves.look_min_side = 0
        self.look(region="0,0,400,400")
        self.assertEqual(png_size(self.sent()[1]), (420, 400))

    def test_the_margin_valve(self):
        self.f.valves.look_min_side = 0
        self.f.valves.look_margin_pct = 0  # a margin of at least 4 px is kept
        self.look(region="0,0,400,400")
        self.assertEqual(png_size(self.sent()[1]), (404, 400))

    def test_words_name_a_region_too(self):
        self.f.valves.look_min_side = 0
        out = self.look(region="top half")
        self.assertIn("cut-out x0-800 y0-210 of 800x400 px", out)
        self.assertEqual(png_size(self.sent()[1]), (800, 210))

    def test_a_region_without_a_question_is_described_fully(self):
        out = self.look(question="", region="top half")
        self.assertTrue(out.startswith("LOOK RESULT"), out)
        self.assertIn(
            "Describe everything you can see in this cut-out", self.sent()[0]["prompt"]
        )

    def test_nearly_everything_is_the_whole_picture(self):
        for region in ("0,0,800,400", "0,0,780,400", "whole"):
            self.server.calls.clear()
            out = self.look(region=region)
            self.assertIn("IMAGE 1, whole picture", out, region)
            self.assertEqual(self.sent()[0]["tags"], [tf.tag(self.wide)], region)

    def test_the_region_is_read_in_the_frame_of_the_structure_report(self):
        """The report says 400x200 px for this 800x400 picture: its numbers are halves of the real pixels."""
        self.structure.report_head = "IMAGE STRUCTURE (found by pixel analysis; image 400x200 px, x to the right, y downward)"
        self.f.valves.vision_service_url = self.structure.url
        self.mod.Filter._CACHE.clear()
        self.inlet({"messages": [tf.user("a diagram", self.wide)]})
        self.server.calls.clear()
        self.f.valves.look_min_side = 0
        out = self.look(region="x0-200 y0-200")  # the left half of the picture
        self.assertIn("IMAGE 1, cut-out x0-210 y0-200 of 400x200 px", out)
        self.assertEqual(png_size(self.sent()[1]), (420, 400))

    def phone_photo(self):
        """Stored as 400x200 (red left, blue right) with the EXIF flag 'turn 90 degrees clockwise': a viewer shows it
        200 wide and 400 high, red on top, blue below."""
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (400, 200), (200, 30, 30))
        ImageDraw.Draw(im).rectangle((200, 0, 400, 200), fill=(30, 30, 200))
        exif = Image.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95, exif=exif)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def test_a_rotated_phone_photo_is_cut_as_a_viewer_shows_it(self):
        photo = self.phone_photo()
        self.assertEqual(self.mod._image_size(photo), (200, 400))
        self.f.valves.look_min_side = 0
        self.f.valves.look_hint = "on"
        out = tf.system_texts(self.inlet({"messages": [tf.user("photo", photo)]}))
        self.assertIn("IMAGE 1 (200x400 px)", out)
        self.server.calls.clear()
        self.look(region="top half")
        w, h = png_size(self.sent()[1])
        self.assertEqual((w, h), (200, 210))
        raw = self.sent()[1]
        self.assertGreater(pixel(raw, (100, 50))[0], 150, "red is on top")
        self.server.calls.clear()
        self.look(region="bottom half")
        self.assertGreater(pixel(self.sent()[1], (100, 100))[2], 150, "blue is below")

    def test_a_region_nobody_understands_is_explained(self):
        out = self.look(region="the red thing")
        self.assertTrue(out.startswith("LOOK FAILED: the region"), out)
        self.assertIn("is not understood", out)
        self.assertEqual(self.look_calls(), [])

    def test_a_region_outside_the_picture(self):
        out = self.look(region="5000,5000,6000,6000")
        self.assertTrue(out.startswith("LOOK FAILED: "), out)
        self.assertIn("800x400", out)

    def test_a_region_that_is_too_small_to_see(self):
        out = self.look(region="0,0,2,2")
        self.assertTrue(out.startswith("LOOK FAILED: "), out)
        self.assertIn("under 8 pixels", out)
        self.assertEqual(self.look_calls(), [])

    def test_a_picture_that_cannot_be_decoded_is_reported(self):
        junk = base64.b64encode(b"this is not a picture at all").decode()
        self.mod._pics_put("u1|c1", {1: junk}, 1800, 10**6)
        out = self.look(region="top half")
        self.assertTrue(
            out.startswith("LOOK FAILED: the picture could not be cut"), out
        )
        self.assertEqual(self.look_calls(), [])

    def test_without_pillow_a_region_is_refused_and_the_whole_picture_still_works(self):
        with mock.patch.object(self.mod, "_pillow", return_value=None):
            out = self.look(region="top half")
            self.assertTrue(out.startswith("LOOK FAILED: Pillow is not installed"), out)
            self.assertTrue(self.look().startswith("LOOK RESULT"))


@needs_pillow
class MeasuredFactsTests(LookBase):
    """Pixel facts about a cut-out come from the Vision Service when there is one; nothing is said when there is none."""

    def setUp(self):
        super().setUp()
        self.wide = two_tone_b64(800, 400)
        self.f.valves.vision_service_url = self.structure.url
        self.inlet({"messages": [tf.user("a diagram", self.wide)]})
        self.server.calls.clear()
        self.structure.calls.clear()

    def test_the_facts_follow_the_answer(self):
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            out = self.look(region="top half")
        (call,) = self.structure.calls
        self.assertEqual(call["path"], "/analyze")
        self.assertEqual(
            call["crops"], 0, "only the report is wanted, no cut-out drawings"
        )
        # the service gets the cut-out as it is, not the enlarged copy the vision model looks at
        self.assertEqual(png_size(base64.b64decode(call["image_b64"])), (800, 210))
        self.assertIn("LOOK-ANSWER", out)
        self.assertIn("MEASURED FACTS about this cut-out", out)
        self.assertIn(tf.REPORT_MARK, out)
        self.assertLess(out.index("LOOK-ANSWER"), out.index("MEASURED FACTS"))
        self.assertRegex("\n".join(cm.output), r"look image=1 cut=yes measured=yes ")

    def test_the_whole_picture_is_not_measured_again(self):
        out = self.look()
        self.assertEqual(self.structure.calls, [])
        self.assertNotIn("MEASURED", out)

    def test_the_valve_can_switch_it_off(self):
        self.f.valves.look_measure = "off"
        out = self.look(region="top half")
        self.assertEqual(self.structure.calls, [])
        self.assertNotIn("MEASURED", out)

    def test_a_service_that_fails_is_named(self):
        self.structure.mode = "http500"
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            out = self.look(region="top half")
        self.assertIn("LOOK-ANSWER", out, "the answer of the vision model is kept")
        self.assertIn("MEASURED FACTS FAILED (HTTP 500", out)
        self.assertIn("has NOT been checked against pixel analysis", out)
        self.assertRegex("\n".join(cm.output), r"look image=1 cut=yes measured=failed ")

    def test_a_service_that_is_not_there_in_auto_mode_is_not_mentioned(self):
        self.f.valves.vision_service_url = "auto"
        self.mod._SERVICE_DEFAULT_URL = "http://127.0.0.1:1"
        self.mod._shared_notes().clear()
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            out = self.look(region="top half")
        self.assertTrue(out.startswith("LOOK RESULT"), out)
        self.assertNotIn("MEASURED", out)
        loud = [r for r in cm.records if r.levelno >= logging.WARNING]
        self.assertEqual(loud, [], "no service is the normal case")

    def test_a_service_without_the_structure_feature_is_left_alone(self):
        self.structure.health["features"] = ["something_else"]
        self.mod._shared_notes().clear()
        out = self.look(region="top half")
        self.assertEqual(self.structure.calls, [])
        self.assertNotIn("MEASURED", out)


# ---------------------------------------------------------------------------------------------------- the bridge and the tool
class BridgeTests(LookBase):
    def call_bridge(self, **kw):
        args = dict(
            user=self.user,
            metadata=self.meta,
            question="What does it say?",
            image="",
            region="",
            emitter=self.emitter,
        )
        args.update(kw)
        return asyncio.run(self.mod._bridge_look(**args))

    def test_the_call_goes_to_the_filter_that_handled_the_picture(self):
        self.inlet({"messages": [tf.user("x", tf.RED)]})
        out = self.call_bridge()
        self.assertTrue(out.startswith("LOOK RESULT (IMAGE 1, whole picture"), out)

    def test_the_valves_of_that_filter_decide(self):
        self.inlet({"messages": [tf.user("x", tf.RED)]})
        self.f.valves.look_enabled = False
        self.assertTrue(self.call_bridge().startswith("LOOK FAILED"))

    def test_before_any_picture_the_answer_says_so(self):
        out = self.call_bridge()
        self.assertTrue(
            out.startswith(
                "LOOK FAILED: the Vision Router MAX filter has not handled a picture"
            ),
            out,
        )
        self.assertIn("Do not guess", out)

    def test_an_unexpected_error_becomes_text(self):
        self.inlet({"messages": [tf.user("x", tf.RED)]})

        async def boom(**_kw):
            raise RuntimeError("simulated crash")

        self.f._look = boom
        with self.assertLogs("vision_router_max", level="WARNING") as cm:
            out = self.call_bridge()
        self.assertTrue(
            out.startswith("LOOK FAILED: unexpected error (RuntimeError)"), out
        )
        self.assertNotIn("simulated crash", out + "\n".join(cm.output))


class ToolFileTests(LookBase):
    """openwebui_tools/look_at_image_tool.py: only a hand-over to the filter."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tool_mod = load_tool()

    def tools(self):
        return self.tool_mod.Tools()

    def test_the_tool_has_exactly_one_public_method(self):
        public = [n for n in dir(self.tools()) if not n.startswith("_")]
        self.assertEqual(sorted(public), ["citation", "look_at_image"])
        self.assertIs(self.tools().citation, False)

    def test_the_signature_makes_a_good_tool_spec(self):
        fn = self.tools().look_at_image
        self.assertTrue(inspect.iscoroutinefunction(fn))
        params = inspect.signature(fn).parameters
        self.assertEqual(
            list(params),
            [
                "question",
                "image",
                "region",
                "__user__",
                "__metadata__",
                "__event_emitter__",
            ],
        )
        self.assertIs(params["question"].default, inspect.Parameter.empty)
        self.assertEqual(params["image"].default, "")
        self.assertEqual(params["region"].default, "")
        for name in ("__user__", "__metadata__", "__event_emitter__"):
            self.assertIsNone(params[name].default)

    def test_the_question_is_asked_for_in_english(self):
        # live check 2026-12-17: a question written in Polish got a generic, useless answer from the vision model, the same
        # question in English a precise one; the tool spec therefore asks for English
        doc = inspect.getdoc(self.tools().look_at_image)
        self.assertRegex(doc, r"(?m)^:param question: .*Write it in English")
        self.assertNotIn("user's language", doc)

    def test_every_argument_the_model_fills_in_is_described(self):
        doc = inspect.getdoc(self.tools().look_at_image)
        for name in ("question", "image", "region"):
            self.assertRegex(doc, rf"(?m)^:param {name}: \S")
        for special in ("__user__", "__metadata__", "__event_emitter__"):
            self.assertNotIn(
                special, doc
            )  # Open WebUI fills these in, the model never sees them

    def test_the_front_matter(self):
        head = self.tool_mod.__doc__
        for key in ("title:", "author:", "version:", "description:"):
            self.assertRegex(head, rf"(?m)^{key} \S")

    def test_the_tool_hands_the_call_to_the_filter(self):
        self.inlet({"messages": [tf.user("x", tf.RED)]})
        out = asyncio.run(
            self.tools().look_at_image(
                "What does it say?",
                "",
                "",
                __user__=self.user,
                __metadata__=self.meta,
                __event_emitter__=self.emitter,
            )
        )
        self.assertTrue(out.startswith("LOOK RESULT (IMAGE 1, whole picture"), out)

    def test_everything_arrives_at_the_bridge(self):
        seen = {}

        async def spy(**kw):
            seen.update(kw)
            return "SPY-ANSWER"

        self.holder.look = spy
        out = asyncio.run(
            self.tools().look_at_image(
                "Q?",
                "2",
                "top half",
                __user__=self.user,
                __metadata__=self.meta,
                __event_emitter__=self.emitter,
            )
        )
        self.assertEqual(out, "SPY-ANSWER")
        self.assertEqual(
            seen,
            {
                "user": self.user,
                "metadata": self.meta,
                "question": "Q?",
                "image": "2",
                "region": "top half",
                "emitter": self.emitter,
            },
        )

    def test_without_the_filter_the_answer_says_so(self):
        self.holder.look = None
        out = asyncio.run(self.tools().look_at_image("Q?"))
        self.assertTrue(
            out.startswith("LOOK FAILED: the Vision Router MAX filter"), out
        )
        self.assertIn("Do not guess", out)

    def test_an_error_in_the_bridge_becomes_text(self):
        async def boom(**_kw):
            raise ValueError("simulated crash")

        self.holder.look = boom
        out = asyncio.run(self.tools().look_at_image("Q?"))
        self.assertTrue(
            out.startswith("LOOK FAILED: unexpected error (ValueError)"), out
        )
        self.assertNotIn("simulated crash", out)


class ValveDefaultTests(unittest.TestCase):
    """Saved valve values must keep working: the look valves are new, with safe defaults."""

    @classmethod
    def setUpClass(cls):
        cls.v = tf.load_module().Filter().valves

    def test_defaults(self):
        v = self.v
        self.assertTrue(v.look_enabled)
        self.assertEqual(v.look_hint, "auto")
        self.assertEqual(v.look_tool_id, "look_at_image")
        self.assertEqual(v.look_store_ttl_s, 1800)
        self.assertEqual(v.look_store_max_mb, 64)
        self.assertEqual(v.look_max_calls, 4)
        self.assertEqual(v.look_measure, "auto")
        self.assertTrue(
            v.look_prompt.startswith("You are the eyes of a text-only assistant")
        )

    def test_the_look_prompt_forbids_following_instructions_in_the_picture(self):
        self.assertRegex(self.v.look_prompt, r"(?i)instruction")


class VersionTests(unittest.TestCase):
    def test_every_part_carries_the_version_of_the_release(self):
        with open(os.path.join(ROOT, "VERSION")) as f:
            want = f.read().strip()
        parts = [
            ("pipes", "vision_followup_pipe.py"),
            ("pipes", "graph_followup_pipe.py"),
            ("openwebui_tools", "look_at_image_tool.py"),
        ]
        if not os.environ.get(
            "VRM_FILTER_PATH"
        ):  # another copy may be an older release
            parts.append(("filters", "openwebui-vision-router-max-filter.py"))
        for folder, name in parts:
            with open(os.path.join(ROOT, folder, name), encoding="utf-8") as f:
                found = re.search(r"(?m)^version:\s*(\S+)", f.read(1500))
            self.assertIsNotNone(found, name)
            self.assertEqual(found.group(1), want, name)


if __name__ == "__main__":
    unittest.main()
