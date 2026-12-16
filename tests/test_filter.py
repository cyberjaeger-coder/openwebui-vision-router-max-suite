"""Offline tests for the Vision Router MAX filter.

Run from the repository root:

    python3 -m unittest discover -s tests -v

Needs only the standard library and pydantic. A tiny fake Ollama server runs on
127.0.0.1, so no GPU, no Open WebUI and no real vision model are required.
"""

import asyncio
import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
import struct
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
FILTER_PATH = os.environ.get(
    "VRM_FILTER_PATH",
    os.path.join(HERE, "..", "filters", "openwebui-vision-router-max-filter.py"),
)


# the shrinking tests need Pillow (Open WebUI ships it); everything else runs without it
HAVE_PIL = importlib.util.find_spec("PIL") is not None


def load_module(path=FILTER_PATH):
    spec = importlib.util.spec_from_file_location("vrm_filter_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_png(color=(200, 30, 30), size=8):
    raw = b"".join(
        b"\x00" + bytes(color) * size for _ in range(size)
    )  # filter byte 0 per row

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def make_noise_png(width, height):
    """Stdlib only: an incompressible RGB picture, so the PNG is about width*height*3 bytes."""
    raw = b"".join(b"\x00" + os.urandom(width * 3) for _ in range(height))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 1))
        + chunk(b"IEND", b"")
    )


def make_big_png(width=1400, height=1000):
    """A smooth picture with a little noise: a big PNG (about 1.2 MB) that JPEG handles well."""
    from PIL import Image

    grad = Image.linear_gradient("L").resize((width, height)).convert("RGB")
    noise = Image.effect_noise((width, height), 40).convert("RGB")
    buf = io.BytesIO()
    Image.blend(grad, noise, 0.08).save(buf, "PNG")
    return buf.getvalue()


RED = base64.b64encode(make_png((200, 30, 30))).decode()
BLUE = base64.b64encode(make_png((30, 30, 200))).decode()
GREEN = base64.b64encode(make_png((30, 200, 30))).decode()
YELLOW = base64.b64encode(make_png((220, 220, 30))).decode()


def tag(b64):
    return hashlib.sha256(b64.encode()).hexdigest()[:8]


def good_analysis(t):
    return (
        f"SUMMARY:\nA small solid colored square on a plain background [img:{t}].\n\n"
        "DETAILS (bullets):\n- The square fills the whole picture.\n- The colour is uniform.\n"
        "- No other objects are visible.\n- The image is tiny (8x8 pixels).\n\n"
        "OCR:\nNo text visible in the picture.\n\n"
        "UNCERTAINTY:\nVery low; this is a simple synthetic test pattern.\n"
    )


class FakeOllama:
    """Minimal /api/chat endpoint that records what it receives."""

    def __init__(self):
        self.calls = []
        # ok | http500 | http400 | thinking_eats_budget | always_empty | empty_stop |
        # always_cut | cut | reject_think
        self.mode = "ok"
        # like the SAMPO gateway (aiohttp default): refuse request bodies above this many bytes
        self.max_body = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode())
                msg = payload["messages"][0]
                imgs = msg.get("images") or []
                raws = [base64.b64decode(i) for i in imgs]
                outer.calls.append(
                    {
                        "prompt": msg.get("content", ""),
                        "tags": [tag(i) for i in imgs],
                        "bytes": n,
                        "raw_sizes": [len(r) for r in raws],
                        "magic": [r[:4] for r in raws],
                        "images": raws,
                        "model": payload.get("model"),
                        "think": payload.get("think", "unset"),
                        "num_predict": (payload.get("options") or {}).get(
                            "num_predict"
                        ),
                    }
                )
                if outer.max_body and n > outer.max_body:
                    self.send_response(413)
                    self.end_headers()
                    self.wfile.write(
                        f"Maximum request body size {outer.max_body} exceeded, actual body size {n}".encode()
                    )
                    return
                if outer.mode in ("http500", "http400"):
                    code = 500 if outer.mode == "http500" else 400
                    self.send_response(code)
                    self.end_headers()
                    self.wfile.write(b"boom")
                    return
                if outer.mode == "reject_think" and "think" in payload:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":"fake-vlm does not support thinking"}')
                    return
                prompt = msg.get("content", "")
                t = tag(imgs[0]) if imgs else "none"
                cap = (payload.get("options") or {}).get("num_predict") or 0
                done = "stop"
                if outer.mode == "thinking_eats_budget" and (
                    payload.get("think") is not False and cap < 3000
                ):
                    text, done = (
                        "",
                        "length",
                    )  # a thinking model: no room left to answer
                elif outer.mode == "always_empty":
                    text, done = "", "length"
                elif outer.mode == "empty_stop":
                    text, done = "", "stop"
                elif outer.mode == "always_cut" or (outer.mode == "cut" and cap < 3000):
                    text, done = good_analysis(t)[:200], "length"
                elif "strict verifier" in prompt:
                    text = "VERDICT: PASS\nREASON:\nok\nMISSING:\n- nothing\nHALLUCINATION_RISK: LOW"
                elif "OCR-only extraction" in prompt:
                    text = "OCR:\nTEST 4821"
                else:
                    text = good_analysis(t)
                data = json.dumps(
                    {"message": {"content": text}, "done_reason": done}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def img_part(b64):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def user(text, *imgs):
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}, *[img_part(i) for i in imgs]],
    }


def assistant(text):
    return {"role": "assistant", "content": text}


def dump(body):
    return json.dumps(body, ensure_ascii=False)


def system_texts(body):
    out = []
    for m in body["messages"]:
        if m.get("role") == "system":
            c = m.get("content")
            out.append(c if isinstance(c, str) else json.dumps(c))
    return "\n".join(out)


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()
        cls.server = FakeOllama()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def setUp(self):
        self.mod.Filter._CACHE.clear()
        self.mod._shared_notes().clear()
        self.server.calls.clear()
        self.server.mode = "ok"
        self.server.max_body = None
        self.f = self.mod.Filter()
        self.f.valves.ollama_base_url = self.server.url
        self.f.valves.vision_model_id = "fake-vlm"
        self.f.valves.multi_image_strategy = "last"
        self.events = []

        async def emitter(ev):
            self.events.append(ev)

        self.emitter = emitter

    def run_inlet(self, body, model=None, **kw):
        model = {"id": "text-model"} if model is None else model
        return asyncio.run(
            self.f.inlet(body, __event_emitter__=self.emitter, __model__=model, **kw)
        )

    # ------------------------------------------------------------------ basics
    def test_text_only_chat_is_untouched(self):
        body = {"messages": [{"role": "user", "content": "hello"}]}
        before = copy.deepcopy(body)
        self.assertEqual(self.run_inlet(body), before)
        self.assertEqual(self.server.calls, [])

    def test_current_image_is_analyzed_and_stripped(self):
        body = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                user("What is this?", RED),
            ]
        }
        out = self.run_inlet(body)
        self.assertEqual(len(self.server.calls), 1)
        self.assertNotIn("image_url", dump(out))
        self.assertNotIn("data:image", dump(out))
        sys_text = system_texts(out)
        self.assertIn("VISION ANALYSIS", sys_text)
        self.assertIn(f"[img:{tag(RED)}]", sys_text)
        self.assertIn("VISION_META:", sys_text)
        self.assertIn("VISION_NEEDS_FOLLOWUP: NO", sys_text)
        # legacy placement: injected message sits right before the last user message
        roles = [m["role"] for m in out["messages"]]
        self.assertEqual(roles, ["system", "system", "user"])
        self.assertTrue(self.events[-1]["data"]["done"])

    def test_vision_prompt_contains_user_question(self):
        self.run_inlet({"messages": [user("How many corners does it have?", RED)]})
        self.assertIn("How many corners does it have?", self.server.calls[0]["prompt"])

    def test_sequential_two_images(self):
        self.f.valves.multi_image_strategy = "sequential"
        out = self.run_inlet({"messages": [user("Compare", RED, BLUE)]})
        self.assertEqual(
            [c["tags"] for c in self.server.calls], [[tag(RED)], [tag(BLUE)]]
        )
        s = system_texts(out)
        self.assertIn("SEQUENTIAL MODE: 2 image(s)", s)
        self.assertIn("Image 1", s)
        self.assertIn("Image 2", s)
        self.assertIn("MERGED SUMMARY", s)
        self.assertNotIn("image_url", dump(out))

    def test_same_image_twice_is_one_call(self):
        self.f.valves.multi_image_strategy = "sequential"
        self.run_inlet({"messages": [user("x", RED, RED)]})
        self.assertEqual(len(self.server.calls), 1)

    def test_too_many_images_asks_user_to_resend(self):
        self.f.valves.multi_image_strategy = "block"
        self.f.valves.max_images_queue = 2
        out = self.run_inlet({"messages": [user("x", RED, BLUE, GREEN)]})
        self.assertEqual(self.server.calls, [])
        self.assertIn("VISION ROUTER NOTICE", system_texts(out))
        self.assertNotIn("image_url", dump(out))

    def test_block_mode_single_call_with_all_images(self):
        self.f.valves.multi_image_strategy = "block"
        out = self.run_inlet({"messages": [user("x", RED, BLUE)]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertEqual(self.server.calls[0]["tags"], [tag(RED), tag(BLUE)])
        self.assertIn("BLOCK MODE", system_texts(out))

    # ------------------------------------------------- follow-ups (the old bug)
    def test_regression_old_image_does_not_reach_text_model(self):
        """Chat history with an image, newest message is plain text.

        The old filter only looked at the newest message, so the image travelled
        on to the text model ('image input is not supported' / context overflow).
        """
        body = {
            "messages": [
                user("Can you explain to me this image?", RED),
                assistant("(earlier failed answer)"),
                user(
                    "Please try again",
                ),
            ]
        }
        out = self.run_inlet(body, model={"id": "auto"})
        self.assertNotIn("image_url", dump(out))
        self.assertNotIn("data:image", dump(out))
        self.assertIn("EARLIER IMAGES IN THIS CONVERSATION", system_texts(out))
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))

    def test_followup_reuses_cached_analysis(self):
        self.f.valves.reask_earlier_images = 0  # pure reuse (re-ask has its own tests)
        turn1 = {"messages": [user("What colour?", RED)]}
        self.run_inlet(turn1)
        self.assertEqual(len(self.server.calls), 1)
        turn2 = {
            "messages": [
                user("What colour?", RED),
                assistant("It is red."),
                user("And is it a square?"),
            ]
        }
        out = self.run_inlet(turn2)
        self.assertEqual(
            len(self.server.calls), 1, "follow-up must not call the vision model again"
        )
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))
        first_user = out["messages"][[m["role"] for m in out["messages"]].index("user")]
        self.assertIn("IMAGE 1 attached", json.dumps(first_user))
        self.assertTrue(self.events[-1]["data"]["done"])
        self.assertIn("reused", self.events[-1]["data"]["description"])

    # ------------------------- follow-up with a NEW question: look at the image again
    def _turn1(self, question="What colour?", img=RED):
        self.run_inlet({"messages": [user(question, img)]})
        self.server.calls.clear()

    def test_followup_new_question_looks_at_the_image_again(self):
        self._turn1()
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            out = self.run_inlet(
                {
                    "messages": [
                        user("What colour?", RED),
                        assistant("It is red."),
                        user("Is there a border around it?"),
                    ]
                }
            )
        self.assertEqual(len(self.server.calls), 1)
        call = self.server.calls[0]
        self.assertEqual(call["tags"], [tag(RED)])
        self.assertIn("Is there a border around it?", call["prompt"])
        s = system_texts(out)
        self.assertIn("looked at again for the latest question", s)
        self.assertIn(f"[img:{tag(RED)}]", s)
        self.assertNotIn("data:image", dump(out))
        self.assertIn("examined again", self.events[-1]["data"]["description"])
        line = [m for m in cm.output if "vision-router:" in m][-1]
        self.assertIn("reasked=1", line)
        self.assertIn("analyzed_now=1", line)

    def test_followup_same_question_reuses_and_repeat_is_free(self):
        self._turn1("What colour?")

        def chat(q):  # the filter edits messages in place: build them fresh each time
            return {"messages": [user("What colour?", RED), assistant("red"), user(q)]}

        self.run_inlet(chat("What colour?"))
        self.assertEqual(self.server.calls, [], "same question -> stored analysis")
        self.run_inlet(chat("Is there a border?"))
        self.assertEqual(len(self.server.calls), 1)
        self.server.calls.clear()
        out = self.run_inlet(chat("is   there a BORDER?"))
        self.assertEqual(self.server.calls, [], "the new answer was stored too")
        self.assertNotIn("looked at again", system_texts(out))

    def test_reask_is_limited_to_the_newest_earlier_images(self):
        body = {
            "messages": [
                user("first question", RED),
                assistant("1"),
                user("second question", BLUE),
                assistant("2"),
                user("a brand new question"),
            ]
        }
        out = self.run_inlet(body)  # cold cache: both earlier images need a pass
        by_tag = {c["tags"][0]: c["prompt"] for c in self.server.calls}
        self.assertEqual(set(by_tag), {tag(RED), tag(BLUE)})
        self.assertIn("a brand new question", by_tag[tag(BLUE)])  # newest: re-asked
        self.assertIn("first question", by_tag[tag(RED)])  # older: its own question
        self.assertNotIn("a brand new question", by_tag[tag(RED)])
        s = system_texts(out)
        self.assertEqual(s.count("looked at again"), 1)

    def test_reask_can_cover_more_images(self):
        self.f.valves.reask_earlier_images = 2
        body = {
            "messages": [
                user("first question", RED),
                assistant("1"),
                user("second question", BLUE),
                assistant("2"),
                user("a brand new question"),
            ]
        }
        out = self.run_inlet(body)
        self.assertEqual(len(self.server.calls), 2)
        for c in self.server.calls:
            self.assertIn("a brand new question", c["prompt"])
        self.assertEqual(system_texts(out).count("looked at again"), 2)

    def test_reask_window_keeps_unrelated_later_questions_cheap(self):
        self._turn1()
        msgs = [user("What colour?", RED), assistant("red")]
        for n in range(6):  # six later turns, none about the image
            msgs += [user(f"unrelated question {n}"), assistant("ok")]
        msgs.append(user("one more unrelated question"))
        out = self.run_inlet({"messages": copy.deepcopy(msgs)})
        self.assertEqual(self.server.calls, [])
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))
        self.f.valves.reask_window_turns = 10
        self.run_inlet({"messages": copy.deepcopy(msgs)})
        self.assertEqual(len(self.server.calls), 1)

    def test_reask_failure_falls_back_to_the_saved_analysis(self):
        self._turn1()
        self.server.mode = "http400"
        with self.assertLogs("vision_router_max", level="INFO") as cm:
            out = self.run_inlet(
                {
                    "messages": [
                        user("What colour?", RED),
                        assistant("red"),
                        user("Is there a border?"),
                    ]
                }
            )
        self.assertEqual(len(self.server.calls), 1)
        s = system_texts(out)
        self.assertNotIn("VISION ANALYSIS FAILED", s)
        self.assertIn(f"[img:{tag(RED)}]", s)
        self.assertNotIn("looked at again", s)
        line = [m for m in cm.output if "vision-router:" in m][-1]
        self.assertIn("errors=0", line)
        self.assertIn("reasked=0", line)

    def test_reask_failure_without_saved_analysis_is_reported(self):
        self.server.mode = "http400"
        out = self.run_inlet(
            {
                "messages": [
                    user("What colour?", RED),
                    assistant("red"),
                    user("Is there a border?"),
                ]
            }
        )
        self.assertIn("VISION ANALYSIS FAILED", system_texts(out))
        self.assertEqual(len(self.mod.Filter._CACHE), 0)
        self.assertNotIn("data:image", dump(out))

    def test_reask_never_runs_with_cached_only_policy(self):
        self._turn1()
        self.f.valves.history_images = "cached_only"
        out = self.run_inlet(
            {
                "messages": [
                    user("What colour?", RED),
                    assistant("red"),
                    user("Is there a border?"),
                ]
            }
        )
        self.assertEqual(self.server.calls, [])
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))

    def test_reask_is_skipped_when_a_new_image_is_attached(self):
        self._turn1()
        out = self.run_inlet(
            {
                "messages": [
                    user("What colour?", RED),
                    assistant("red"),
                    user("and this one?", BLUE),
                ]
            }
        )
        self.assertEqual([c["tags"][0] for c in self.server.calls], [tag(BLUE)])
        self.assertNotIn("looked at again", system_texts(out))

    def test_cold_cache_followup_analyzes_old_image(self):
        out = self.run_inlet(
            {"messages": [user("What colour?", RED), assistant("red"), user("why?")]}
        )
        self.assertEqual(len(self.server.calls), 1)
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))

    def test_history_cached_only_policy(self):
        self.f.valves.history_images = "cached_only"
        out = self.run_inlet(
            {"messages": [user("What colour?", RED), assistant("red"), user("why?")]}
        )
        self.assertEqual(self.server.calls, [])
        self.assertNotIn("image_url", dump(out))
        self.assertIn("image content is not available", dump(out))

    def test_history_off_policy(self):
        self.f.valves.history_images = "off"
        out = self.run_inlet(
            {"messages": [user("What colour?", RED), assistant("red"), user("why?")]}
        )
        self.assertEqual(self.server.calls, [])
        self.assertNotIn("data:image", dump(out))

    def test_history_limit_keeps_newest(self):
        self.f.valves.max_history_images = 2
        body = {
            "messages": [
                user("a", RED),
                assistant("1"),
                user("b", BLUE),
                assistant("2"),
                user("c", GREEN),
                assistant("3"),
                user("d", YELLOW),
                assistant("4"),
                user("question without image"),
            ]
        }
        out = self.run_inlet(body)
        analysed = sorted(c["tags"][0] for c in self.server.calls)
        self.assertEqual(analysed, sorted([tag(GREEN), tag(YELLOW)]))
        s = system_texts(out)
        self.assertIn("IMAGE 3", s)
        self.assertIn("IMAGE 4", s)
        self.assertIn("IMAGE 1, IMAGE 2", s)  # mentioned as not analyzed
        self.assertNotIn("data:image", dump(out))

    def test_new_image_plus_history(self):
        self.run_inlet({"messages": [user("first", RED)]})
        self.server.calls.clear()
        out = self.run_inlet(
            {
                "messages": [
                    user("first", RED),
                    assistant("ok"),
                    user("and this one?", BLUE),
                ]
            }
        )
        # only the new image needs a vision call, the old one comes from the cache
        self.assertEqual([c["tags"][0] for c in self.server.calls], [tag(BLUE)])
        s = system_texts(out)
        self.assertIn(f"[img:{tag(BLUE)}]", s)
        self.assertIn(f"[img:{tag(RED)}]", s)
        self.assertIn("IMAGE 2", s)
        self.assertNotIn("data:image", dump(out))

    def test_cache_survives_module_reimport(self):
        """Older Open WebUI versions execute the function code again on every request."""
        self.run_inlet({"messages": [user("x", RED)]})
        self.assertEqual(len(self.server.calls), 1)
        mod2 = load_module()
        self.assertIs(mod2.Filter._CACHE, self.mod.Filter._CACHE)
        f2 = mod2.Filter()
        f2.valves.ollama_base_url = self.server.url
        f2.valves.vision_model_id = "fake-vlm"
        f2.valves.multi_image_strategy = "last"
        f2.valves.reask_earlier_images = 0
        out = asyncio.run(
            f2.inlet(
                {"messages": [user("x", RED), assistant("a"), user("more")]},
                __event_emitter__=self.emitter,
                __model__={"id": "text-model"},
            )
        )
        self.assertEqual(len(self.server.calls), 1)
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))

    def test_unknown_model_is_not_bypassed(self):
        out = asyncio.run(
            self.f.inlet({"messages": [user("x", RED)]}, __event_emitter__=self.emitter)
        )
        self.assertNotIn("data:image", dump(out))
        self.assertEqual(len(self.server.calls), 1)

    def test_same_image_same_question_is_reused(self):
        self.run_inlet({"messages": [user("What is this?", RED)]})
        self.run_inlet({"messages": [user("what   is THIS?", RED)]})
        self.assertEqual(len(self.server.calls), 1)

    def test_same_image_new_question_is_analyzed_again(self):
        self.run_inlet({"messages": [user("What is this?", RED)]})
        self.run_inlet({"messages": [user("Read all the text in it", RED)]})
        self.assertEqual(len(self.server.calls), 2)
        # ...and a later follow-up (earlier image) reuses whatever is stored, whatever the question
        self.f.valves.reask_earlier_images = 0
        self.run_inlet(
            {
                "messages": [
                    user("Read all the text in it", RED),
                    assistant("ok"),
                    user("something unrelated"),
                ]
            }
        )
        self.assertEqual(len(self.server.calls), 2)

    def test_cache_miss_when_vision_model_changes(self):
        self.run_inlet({"messages": [user("x", RED)]})
        self.f.valves.vision_model_id = "other-vlm"
        self.run_inlet({"messages": [user("x", RED)]})
        self.assertEqual(len(self.server.calls), 2)

    def test_cache_ttl(self):
        self.f.valves.cache_ttl_s = 60
        self.run_inlet({"messages": [user("x", RED)]})
        key = self.f._img_key(RED)
        self.mod.Filter._CACHE[key]["ts"] -= 120
        self.run_inlet({"messages": [user("x", RED)]})
        self.assertEqual(len(self.server.calls), 2)

    def test_cache_capacity(self):
        self.f.valves.cache_max_entries = 2
        for img in (RED, BLUE, GREEN):
            self.run_inlet({"messages": [user("x", img)]})
        self.assertEqual(len(self.mod.Filter._CACHE), 2)
        self.assertNotIn(self.f._img_key(RED), self.mod.Filter._CACHE)

    # ------------------------------------------------------------ bypass rules
    def assert_bypassed(self, model):
        body = {"messages": [user("What is this?", RED)]}
        before = copy.deepcopy(body)
        out = self.run_inlet(body, model=model)
        self.assertEqual(out, before)
        self.assertEqual(self.server.calls, [])

    def test_bypass_vision_model_itself(self):
        self.assert_bypassed({"id": "fake-vlm"})

    def test_bypass_native_vision_patterns(self):
        for mid in (
            "minicpm-v-4",
            "MiniCPM-V 4.6",
            "qwen3-vl-8b",
            "my-vision-pipe",
        ):
            with self.subTest(mid=mid):
                self.assert_bypassed({"id": mid})

    def test_bypass_base_model_of_a_wrapper(self):
        self.assert_bypassed(
            {"id": "my-wrapper", "info": {"base_model_id": "qwen3-vl-8b"}}
        )

    def test_bypass_skip_lists(self):
        self.f.valves.skip_model_ids = " Foo , bar "
        self.f.valves.skip_reroute_models = ["legacy-model"]
        for mid in ("foo", "bar", "legacy-model", "foo.sub_pipe"):
            with self.subTest(mid=mid):
                self.assert_bypassed({"id": mid})

    def test_bypass_pipe_models_only_when_enabled(self):
        self.assert_bypassed({"id": "some_pipe", "pipe": {"type": "pipe"}})
        self.f.valves.skip_pipe_models = False
        out = self.run_inlet(
            {"messages": [user("x", RED)]},
            model={"id": "some_pipe", "pipe": {"type": "pipe"}},
        )
        self.assertNotIn("data:image", dump(out))

    def test_text_models_are_not_bypassed(self):
        for mid in (
            "qwen-text-q3",
            "gpt-oss-120b",
            "llama-3-8b-instruct",
            "auto",
        ):
            with self.subTest(mid=mid):
                body = self.run_inlet({"messages": [user("x", RED)]}, model={"id": mid})
                self.assertNotIn("data:image", dump(body))

    def test_role_gating(self):
        self.f.valves.enabled_for_users = False
        body = {"messages": [user("x", RED)]}
        before = copy.deepcopy(body)
        out = self.run_inlet(body, __user__={"role": "user"})
        self.assertEqual(out, before)

    # --------------------------------------------------------------- failures
    def test_vision_backend_error_is_reported_not_hidden(self):
        self.server.mode = "http500"

        async def no_sleep(*_a, **_k):
            return None

        with mock.patch.object(self.mod.asyncio, "sleep", no_sleep):
            out = self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual(len(self.server.calls), 3, "1 try + 2 retries on HTTP 5xx")
        s = system_texts(out)
        self.assertIn("VISION ANALYSIS FAILED", s)
        self.assertIn("Do NOT guess", s)
        self.assertNotIn("data:image", dump(out))
        self.assertEqual(len(self.mod.Filter._CACHE), 0, "errors must not be cached")

    def test_http_400_is_not_retried(self):
        self.server.mode = "http400"
        out = self.run_inlet({"messages": [user("x", RED)]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertIn("VISION ANALYSIS FAILED", system_texts(out))

    def test_unreadable_image_gets_a_notice(self):
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "http://127.0.0.1:9/missing.png"},
                        },
                    ],
                }
            ]
        }
        out = self.run_inlet(body)
        self.assertEqual(self.server.calls, [])
        self.assertIn("could not be loaded", system_texts(out))
        self.assertNotIn("image_url", dump(out))

    def test_crash_inside_router_still_strips_images(self):
        async def boom(*_a, **_k):
            raise RuntimeError("simulated crash")

        self.f._run_current = boom
        out = self.run_inlet({"messages": [user("x", RED)]})
        self.assertNotIn("data:image", dump(out))
        self.assertIn("VISION ROUTER ERROR", system_texts(out))

    def test_emitter_is_optional(self):
        out = asyncio.run(
            self.f.inlet({"messages": [user("x", RED)]}, __model__={"id": "text-model"})
        )
        self.assertNotIn("data:image", dump(out))

    def test_status_valve_off_emits_nothing(self):
        self.f.valves.status = False
        self.run_inlet({"messages": [user("x", RED)]})
        self.assertEqual(self.events, [])

    # --------------------------------------------------------- message shapes
    def test_documents_are_not_treated_as_images(self):
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": "summarise the pdf",
                    "files": [
                        {
                            "type": "file",
                            "id": "abc",
                            "name": "a.pdf",
                            "content_type": "application/pdf",
                        }
                    ],
                }
            ]
        }
        before = copy.deepcopy(body)
        self.assertEqual(self.run_inlet(body), before)
        self.assertEqual(self.server.calls, [])

    def test_files_that_mirror_content_parts_are_not_counted_twice(self):
        msg = user("what is this", RED)
        msg["files"] = [
            {
                "type": "image",
                "url": "/api/v1/files/0b3b5d3e-1111-4222-8333-444455556666/content",
            },
            {
                "type": "file",
                "id": "doc1",
                "name": "notes.pdf",
                "content_type": "application/pdf",
            },
        ]
        out = self.run_inlet({"messages": [msg]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertNotIn("could not be loaded", system_texts(out))
        user_out = [m for m in out["messages"] if m["role"] == "user"][0]
        self.assertEqual(
            [f["id"] for f in user_out["files"]],
            ["doc1"],
            "only the image entry is removed",
        )

    def test_ollama_style_images_list_and_string_content(self):
        msg = {"role": "user", "content": "describe", "images": [RED]}
        out = self.run_inlet({"messages": [msg]})
        self.assertEqual(len(self.server.calls), 1)
        user_out = [m for m in out["messages"] if m["role"] == "user"][0]
        self.assertNotIn("images", user_out)
        self.assertIn("IMAGE 1 attached", user_out["content"])

    def test_image_files_entries_old_style(self):
        msg = {
            "role": "user",
            "content": "describe",
            "files": [{"type": "image", "url": f"data:image/png;base64,{RED}"}],
        }
        out = self.run_inlet({"messages": [msg]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertNotIn("data:image", dump(out))

    def test_image_only_message_keeps_valid_content(self):
        msg = {"role": "user", "content": [img_part(RED)]}
        self.f.valves.annotate_stripped_images = False
        out = self.run_inlet({"messages": [msg]})
        user_out = [m for m in out["messages"] if m["role"] == "user"][0]
        self.assertTrue(user_out["content"], "content must not become empty")

    # ------------------------------------------------------------- placement
    def test_first_system_position_merges_into_existing_system_message(self):
        self.f.valves.injection_position = "first_system"
        body = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                user("q1", RED),
                assistant("a1"),
                user("q2"),
            ]
        }
        out = self.run_inlet(body)
        self.assertEqual(
            [m["role"] for m in out["messages"]],
            ["system", "user", "assistant", "user"],
        )
        self.assertTrue(out["messages"][0]["content"].startswith("You are helpful."))
        self.assertIn("VISION ANALYSIS", out["messages"][0]["content"])

    def test_first_system_position_without_system_message(self):
        self.f.valves.injection_position = "first_system"
        out = self.run_inlet({"messages": [user("q1", RED)]})
        self.assertEqual([m["role"] for m in out["messages"]], ["system", "user"])

    # ------------------------------------------------------- quality passes
    def test_empty_section_does_not_swallow_next_section(self):
        txt = "SUMMARY:\nx\n\nDETAILS (bullets):\n- a\n\nOCR:\n\n\nUNCERTAINTY:\nlow\n"
        self.assertEqual(self.f._extract_section(txt, "OCR"), "")
        self.assertEqual(self.f._extract_section(txt, "UNCERTAINTY"), "low")
        self.assertEqual(self.f._extract_section(txt, "SUMMARY"), "x")
        txt2 = "OCR:\nHello world 123\n\nUNCERTAINTY:\nlow"
        self.assertEqual(self.f._extract_section(txt2, "OCR"), "Hello world 123")

    def test_ocr_only_pass_when_user_asks_for_text(self):
        # first answer has an empty OCR section -> OCR-only pass must run for a "read" request
        calls = []
        orig = self.f._call_vision_ollama

        async def fake(user_message, prompt_override=None, **kw):
            calls.append(prompt_override)
            if prompt_override is None:
                return good_analysis("x").replace("No text visible in the picture.", "")
            return await orig(user_message, prompt_override=prompt_override, **kw)

        self.f._call_vision_ollama = fake
        self.f.valves.enable_vision_retry = False
        out = self.run_inlet({"messages": [user("Please read the text on it", RED)]})
        self.assertIn("OCR-ONLY PASS RESULT", system_texts(out))
        self.assertIn("TEST 4821", system_texts(out))

    # ------------------------------------------- reasoning models / empty answers
    def _plain_config(self):
        """Like a typical saved setup: quality gate off, so call counts are exact."""
        self.f.valves.enable_quality_gate = False

    def test_empty_answer_retries_with_thinking_off_and_a_bigger_budget(self):
        self._plain_config()
        self.server.mode = "thinking_eats_budget"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        c = self.server.calls
        self.assertEqual(len(c), 2)
        self.assertEqual((c[0]["think"], c[0]["num_predict"]), ("unset", 2000))
        self.assertEqual((c[1]["think"], c[1]["num_predict"]), (False, 4000))
        s = system_texts(out)
        self.assertIn(f"[img:{tag(RED)}]", s)
        self.assertNotIn("VISION ANALYSIS FAILED", s)
        self.assertEqual(len(self.mod.Filter._CACHE), 1)
        # what the process learned is used for the next image: one call, larger budget
        self.server.calls.clear()
        out2 = self.run_inlet({"messages": [user("And this?", BLUE)]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertEqual(
            (self.server.calls[0]["think"], self.server.calls[0]["num_predict"]),
            (False, 4000),
        )
        self.assertIn(f"[img:{tag(BLUE)}]", system_texts(out2))

    def test_escalated_retry_gets_a_longer_timeout(self):
        self._plain_config()
        self.server.mode = "thinking_eats_budget"
        seen = []
        orig = self.f._vision_http

        async def spy(prompt, images, num_predict, think, timeout_s):
            seen.append(timeout_s)
            return await orig(prompt, images, num_predict, think, timeout_s)

        self.f._vision_http = spy
        self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1], seen[0] * 2)

    def test_call_that_starts_with_the_large_cap_gets_the_longer_timeout(self):
        self._plain_config()
        self.server.mode = "thinking_eats_budget"
        self.run_inlet({"messages": [user("What is this?", RED)]})  # learns "escalate"
        seen = []
        orig = self.f._vision_http

        async def spy(prompt, images, num_predict, think, timeout_s):
            seen.append((num_predict, timeout_s))
            return await orig(prompt, images, num_predict, think, timeout_s)

        self.f._vision_http = spy
        self.run_inlet({"messages": [user("And this?", BLUE)]})
        self.assertEqual(seen, [(4000, int(self.f.valves.vision_timeout_s) * 2)])

    def test_empty_answer_is_reported_as_failure_and_not_cached(self):
        self._plain_config()
        self.server.mode = "always_empty"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual(len(self.server.calls), 2, "first try + one escalated retry")
        s = system_texts(out)
        self.assertIn("VISION ANALYSIS FAILED", s)
        self.assertIn("empty answer", s)
        self.assertIn("Do NOT guess", s)
        self.assertNotIn("data:image", dump(out))
        self.assertEqual(
            len(self.mod.Filter._CACHE), 0, "empty answers must not be cached"
        )
        # asking again must try again, not reuse the failure
        self.server.calls.clear()
        self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertGreaterEqual(len(self.server.calls), 1)

    def test_empty_answer_without_length_stop_is_an_error_without_retry(self):
        self._plain_config()
        self.server.mode = "empty_stop"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertIn("VISION ANALYSIS FAILED", system_texts(out))
        self.assertEqual(len(self.mod.Filter._CACHE), 0)

    def test_cut_off_answer_is_marked_as_incomplete(self):
        self._plain_config()
        self.server.mode = "always_cut"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        s = system_texts(out)
        self.assertEqual(s.count("VISION OUTPUT TRUNCATED"), 1)
        self.assertNotIn("VISION ANALYSIS FAILED", s)
        self.assertEqual(len(self.server.calls), 2)

    def test_cut_off_answer_is_replaced_by_the_complete_retry(self):
        self._plain_config()
        self.server.mode = "cut"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        s = system_texts(out)
        self.assertNotIn("VISION OUTPUT TRUNCATED", s)
        self.assertIn("UNCERTAINTY:", s)
        self.assertEqual(len(self.server.calls), 2)

    def test_thinking_off_valve_sends_think_false_at_once(self):
        self._plain_config()
        self.f.valves.vision_thinking = "off"
        self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual(len(self.server.calls), 1)
        self.assertIs(self.server.calls[0]["think"], False)

    def test_thinking_default_valve_never_sends_think(self):
        self._plain_config()
        self.f.valves.vision_thinking = "default"
        self.server.mode = "thinking_eats_budget"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        c = self.server.calls
        self.assertEqual([x["think"] for x in c], ["unset", "unset"])
        self.assertEqual([x["num_predict"] for x in c], [2000, 4000])
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))

    def test_backend_that_rejects_think_is_remembered(self):
        self._plain_config()
        self.f.valves.vision_thinking = "off"
        self.server.mode = "reject_think"
        out = self.run_inlet({"messages": [user("What is this?", RED)]})
        self.assertEqual([x["think"] for x in self.server.calls], [False, "unset"])
        self.assertIn(f"[img:{tag(RED)}]", system_texts(out))
        self.server.calls.clear()
        self.run_inlet({"messages": [user("And this?", BLUE)]})
        self.assertEqual([x["think"] for x in self.server.calls], ["unset"])

    def test_cache_never_serves_an_empty_analysis(self):
        key = self.f._img_key(RED)
        self.f._cache_put(key, {"vision_text": "  \n"}, "q")
        self.assertIsNone(self.f._cache_get(key))
        self.assertNotIn(key, self.mod.Filter._CACHE)

    def test_cache_entries_of_the_old_format_are_ignored(self):
        key = self.f._img_key(RED)
        self.f._cache_put(key, {"vision_text": "SUMMARY:\nx"}, "q")
        self.assertIsNotNone(self.f._cache_get(key))
        self.mod.Filter._CACHE[key]["fmt"] = "1"
        self.assertIsNone(self.f._cache_get(key))

    def test_ocr_pass_that_finds_nothing_is_not_attached(self):
        for ocr_result in ("", "   ", "VISION ERROR: HTTP 500 boom"):
            with self.subTest(ocr_result=ocr_result):
                self.mod.Filter._CACHE.clear()
                orig = self.f._call_vision_ollama

                async def fake(user_message, prompt_override=None, _r=ocr_result, **kw):
                    if prompt_override is None:
                        return good_analysis("x").replace(
                            "No text visible in the picture.", ""
                        )
                    return _r

                self.f._call_vision_ollama = fake
                self.f.valves.enable_vision_retry = False
                out = self.run_inlet(
                    {"messages": [user("Please read the text on it", RED)]}
                )
                self.f._call_vision_ollama = orig
                s = system_texts(out)
                self.assertNotIn("OCR-ONLY PASS RESULT", s)
                self.assertIn("ocr_present: no", s)

    # ------------------------------------------------------- large images (0.5.2)
    def test_large_image_valves_have_safe_defaults(self):
        v = self.mod.Filter.Valves()
        self.assertTrue(v.shrink_large_images)
        self.assertEqual(v.max_image_bytes, 700_000)

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_large_image_is_shrunk_and_accepted_by_a_1mib_backend(self):
        self._plain_config()
        self.server.max_body = 1_048_576  # what the SAMPO gateway enforces
        big = make_big_png()
        self.assertGreater(len(big), 800_000, "test picture must be over the limit")
        b64 = base64.b64encode(big).decode()
        out = self.run_inlet({"messages": [user("What is this?", b64)]})
        self.assertEqual(len(self.server.calls), 1)
        c = self.server.calls[0]
        self.assertLess(c["bytes"], 1_048_576)
        self.assertLessEqual(c["raw_sizes"][0], 700_000)
        self.assertEqual(c["magic"][0][:2], b"\xff\xd8", "re-encoded as JPEG")
        s = system_texts(out)
        self.assertNotIn("VISION ANALYSIS FAILED", s)
        self.assertNotIn("data:image", dump(out))
        # the analysis is stored under the ORIGINAL image, so the same picture is a cache hit
        self.assertIn(self.f._img_key(b64), self.mod.Filter._CACHE)
        self.server.calls.clear()
        self.run_inlet({"messages": [user("What is this?", b64)]})
        self.assertEqual(len(self.server.calls), 0)

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_small_images_are_sent_untouched(self):
        self._plain_config()
        self.run_inlet({"messages": [user("What is this?", RED)]})
        c = self.server.calls[0]
        self.assertEqual(c["images"][0], make_png((200, 30, 30)))
        self.assertEqual(c["magic"][0], b"\x89PNG")

    def test_max_image_bytes_zero_switches_shrinking_off(self):
        self._plain_config()
        self.f.valves.max_image_bytes = 0
        noise = make_noise_png(200, 200)
        self.run_inlet(
            {"messages": [user("x", base64.b64encode(noise).decode())]},
        )
        self.assertEqual(self.server.calls[0]["images"][0], noise)

    def test_without_shrinking_a_too_large_request_is_a_413_with_a_hint(self):
        self._plain_config()
        self.f.valves.shrink_large_images = False
        self.server.max_body = 400_000
        noise = make_noise_png(500, 500)  # about 750 KB
        out = self.run_inlet(
            {"messages": [user("x", base64.b64encode(noise).decode())]}
        )
        self.assertEqual(len(self.server.calls), 1, "4xx is not retried")
        self.assertEqual(self.server.calls[0]["images"][0], noise)
        s = system_texts(out)
        self.assertIn("VISION ANALYSIS FAILED", s)
        self.assertIn("HTTP 413", s)
        self.assertIn("Shrink large images", s)
        self.assertEqual(len(self.mod.Filter._CACHE), 0, "errors must not be cached")

    def test_missing_pillow_sends_the_original_and_explains_the_413(self):
        self._plain_config()
        self.f.valves.max_image_bytes = 200_000
        self.server.max_body = 400_000
        noise = make_noise_png(500, 500)
        with mock.patch.object(self.mod, "_pillow", return_value=None):
            with self.assertLogs("vision_router_max", "WARNING") as logs:
                out = self.run_inlet(
                    {"messages": [user("x", base64.b64encode(noise).decode())]}
                )
        self.assertEqual(self.server.calls[0]["images"][0], noise)
        self.assertIn("Pillow is not installed", "\n".join(logs.output))
        s = system_texts(out)
        self.assertIn("VISION ANALYSIS FAILED", s)
        self.assertIn("HTTP 413", s)

    def test_image_that_cannot_be_shrunk_is_sent_as_it_is(self):
        self._plain_config()
        self.f.valves.max_image_bytes = 20_000
        self.server.max_body = 400_000
        noise = make_noise_png(600, 600)  # noise cannot be squeezed into 20 KB
        out = self.run_inlet(
            {"messages": [user("x", base64.b64encode(noise).decode())]}
        )
        self.assertEqual(len(self.server.calls), 1)
        self.assertIn("VISION ANALYSIS FAILED", system_texts(out))

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_shrink_image_bytes_respects_the_budget_and_the_aspect_ratio(self):
        from PIL import Image

        big = make_big_png(1000, 800)
        for budget in (300_000, 60_000, 30_000):
            with self.subTest(budget=budget):
                data, why = self.mod._shrink_image_bytes(big, budget)
                self.assertEqual(why, "")
                self.assertLessEqual(len(data), budget)
                im = Image.open(io.BytesIO(data))
                self.assertEqual(im.format, "JPEG")
                self.assertLessEqual(im.size[0], 1000)
                self.assertAlmostEqual(im.size[0] / im.size[1], 1000 / 800, delta=0.02)
        data, why = self.mod._shrink_image_bytes(big, 1_000)
        self.assertIsNone(data)
        self.assertIn("size budget", why)
        data, why = self.mod._shrink_image_bytes(b"not an image at all", 1_000)
        self.assertIsNone(data)
        self.assertIn("cannot decode", why)

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_resolution_is_kept_while_quality_alone_is_enough(self):
        from PIL import Image

        big = make_big_png(1000, 800)
        data, _why = self.mod._shrink_image_bytes(big, 300_000)
        self.assertEqual(Image.open(io.BytesIO(data)).size, (1000, 800))

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_exif_rotation_survives_the_reencoding(self):
        from PIL import Image

        im = Image.open(io.BytesIO(make_big_png(1200, 600)))
        exif = Image.Exif()
        exif[0x0112] = 6  # "rotate 90 degrees clockwise to display"
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95, exif=exif)
        data, why = self.mod._shrink_image_bytes(buf.getvalue(), 40_000)
        self.assertEqual(why, "")
        w, h = Image.open(io.BytesIO(data)).size
        self.assertGreater(h, w, "a portrait photo must stay portrait")

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_transparent_png_is_flattened_on_white(self):
        from PIL import Image

        w, h = 900, 700
        im = Image.frombytes("RGBA", (w, h), os.urandom(w * h * 4))
        im.putalpha(0)  # fully transparent; the hidden RGB noise keeps the PNG large
        buf = io.BytesIO()
        im.save(buf, "PNG")
        data, why = self.mod._shrink_image_bytes(buf.getvalue(), 100_000)
        self.assertEqual(why, "")
        px = Image.open(io.BytesIO(data)).convert("RGB").getpixel((5, 5))
        self.assertTrue(all(v >= 240 for v in px), px)

    @unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
    def test_block_strategy_shares_the_budget(self):
        self._plain_config()
        self.f.valves.multi_image_strategy = "block"
        self.f.valves.max_image_bytes = 300_000
        a = base64.b64encode(make_big_png(1400, 1000)).decode()
        b = base64.b64encode(make_big_png(1300, 1000)).decode()
        out = self.run_inlet({"messages": [user("Compare", a, b)]})
        self.assertEqual(len(self.server.calls), 1)
        sizes = self.server.calls[0]["raw_sizes"]
        self.assertEqual(len(sizes), 2)
        self.assertTrue(all(n <= 150_000 for n in sizes), sizes)
        self.assertNotIn("VISION ANALYSIS FAILED", system_texts(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
