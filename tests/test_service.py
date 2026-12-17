"""Offline tests for the whole-analysis endpoint of the Vision Service (POST /v1/analyze) and for the filter using it.

The vision model is the fake Ollama server of test_filter.py and the pixel analysis is replaced by a canned answer, so
neither OpenCV nor an OCR engine is needed. Needs pydantic (the engine is the filter file itself).
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import test_filter as tf  # noqa: E402  (the fake Ollama and the helpers live there)
from vrm_structure import engine, service, store  # noqa: E402

REPORT = "IMAGE STRUCTURE (found by pixel analysis)\nSERVICE-TEST-REPORT"
FACTS = '  - block arrow labelled "K", light green, points right'
CALLS = []  # what the fake pixel analysis was asked


def fake_pixels(raw, crops=3):
    CALLS.append((len(raw), crops))
    fig = {"id": "f1", "bbox": [0, 0, 8, 8], "facts": FACTS, "png_b64": tf.BLUE}
    return {"report": REPORT, "figures": [fig][:crops], "n_figures": 1, "size": [8, 8]}


class ServiceCase(unittest.TestCase):
    """A real service on a free port, a fake vision model, a fresh store file per test."""

    def setUp(self):
        CALLS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store_path = os.path.join(self.tmp.name, "analyses.sqlite3")
        engine.reset_for_tests()
        self.addCleanup(engine.reset_for_tests)
        patch = mock.patch.object(service, "analyze_bytes", fake_pixels)
        patch.start()
        self.addCleanup(patch.stop)
        old_state = service.STATE
        self.addCleanup(setattr, service, "STATE", old_state)
        self.start_service()
        self.vlm = tf.FakeOllama()
        self.addCleanup(self.vlm.stop)
        self.valves = {
            "ollama_base_url": self.vlm.url,
            "vision_model_id": "fake-vlm",
            "multi_image_strategy": "last",
        }

    def start_service(self):
        """(Re)starts the service as a fresh process would: empty memory, the same store file."""
        service.STATE = service.State()
        service.STATE.store = store.BlockStore(self.store_path)
        self.addCleanup(service.STATE.store.close)
        self.server = service.make_server("127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self._stop_server, self.server)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @staticmethod
    def _stop_server(server):
        server.shutdown()
        server.server_close()

    def restart_service(self):
        self._stop_server(self.server)
        engine.reset_for_tests()
        self.start_service()

    def stream(self, image_b64=tf.RED, question="What is it?", valves=None, raw=None):
        """POST /v1/analyze -> (the JSON lines, the status code)."""
        body = (
            raw
            or json.dumps(
                {
                    "image_b64": image_b64,
                    "question": question,
                    "valves": self.valves if valves is None else valves,
                }
            ).encode()
        )
        req = urllib.request.Request(
            self.url + "/v1/analyze",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return [
                    json.loads(l) for l in r.read().decode().splitlines() if l.strip()
                ], r.status
        except urllib.error.HTTPError as e:
            return [json.loads(e.read().decode())], e.code

    @staticmethod
    def final(lines):
        return lines[-1]

    def crop_calls(self):
        return [c for c in self.vlm.calls if "cut-out of ONE drawing" in c["prompt"]]


class CacheKeyTests(unittest.TestCase):
    """Stored analyses are keyed by, among others, the format of the pixel report: a report that reads differently
    must not be answered from analyses made with the old text."""

    def key(self):
        mod = types.SimpleNamespace(_CACHE_FORMAT="2")
        valves = types.SimpleNamespace(model_dump=lambda: {"vision_thinking": "off"})
        return service._cache_key(mod, b"picture", valves, "What is this?")

    def test_the_key_names_the_report_format(self):
        self.assertIn("|r%s|" % service.REPORT_FORMAT, self.key())

    def test_another_report_format_is_another_key(self):
        before = self.key()
        with mock.patch.object(service, "REPORT_FORMAT", service.REPORT_FORMAT + "9"):
            self.assertNotEqual(before, self.key())
        self.assertEqual(before, self.key())


class WholeAnalysisTests(ServiceCase):
    def test_progress_lines_then_the_block(self):
        lines, status = self.stream()
        self.assertEqual(status, 200)
        self.assertTrue(any("status" in l for l in lines[:-1]), lines)
        done = self.final(lines)
        self.assertFalse(done["cached"])
        b = done["block"]
        self.assertIn(f"[img:{tf.tag(tf.RED)}]", b["vision_text"])
        self.assertIn("SERVICE-TEST-REPORT", b["structure_text"])
        self.assertIn(
            f"f1: A tooth with a clasp [crop:{tf.tag(tf.BLUE)}]", b["structure_text"]
        )
        self.assertEqual(CALLS, [(len(base64.b64decode(tf.RED)), 3)])
        self.assertEqual(len(self.crop_calls()), 1)
        self.assertIn(FACTS.strip(), self.crop_calls()[0]["prompt"])
        self.assertEqual(self.final(lines).get("error"), None)

    def test_valves_from_the_filter_are_used(self):
        self.valves["structure_max_crops"] = 0
        lines, _ = self.stream()
        self.assertEqual(self.crop_calls(), [])
        self.assertEqual(CALLS[0][1], 0)
        self.assertNotIn(
            "PICTURE DESCRIPTIONS", self.final(lines)["block"]["structure_text"]
        )

    def test_secrets_and_unknown_valves_are_never_used(self):
        sent = {
            **self.valves,
            "openwebui_api_key": "SECRET-KEY-123",
            "from_a_newer_filter": 1,
        }
        seen = []
        real = service._clean_valves

        def spy(mod, valves):
            out = real(mod, valves)
            seen.append(out.model_dump())
            return out

        with mock.patch.object(service, "_clean_valves", spy):
            lines, status = self.stream(valves=sent)
        self.assertEqual(status, 200)
        self.assertIn("block", self.final(lines))
        self.assertNotEqual(seen[0]["openwebui_api_key"], "SECRET-KEY-123")
        self.assertNotIn("from_a_newer_filter", seen[0])

    def test_invalid_valves_and_bad_requests_are_named(self):
        lines, status = self.stream(valves={**self.valves, "quality_threshold": "high"})
        self.assertEqual(status, 200)
        self.assertIn("valves are not valid", self.final(lines)["error"])
        self.assertEqual(self.stream(raw=b"{broken")[1], 400)
        self.assertEqual(self.stream(raw=b'{"question": "no image"}')[1], 400)
        self.assertEqual(self.stream(image_b64="")[1], 400)  # no picture at all
        for bad, why in (
            ("=", "not valid base64"),
            ("not base64 at all !!", "not valid base64"),
            ("data:image/png;base64,", "empty"),
        ):
            lines, status = self.stream(image_b64=bad)
            self.assertEqual(status, 200, bad)
            self.assertIn(why, self.final(lines)["error"], bad)

    def test_second_request_comes_from_the_store(self):
        self.stream()
        n_vlm, n_pixel = len(self.vlm.calls), len(CALLS)
        lines, _ = self.stream()
        done = self.final(lines)
        self.assertTrue(done["cached"])
        self.assertEqual((len(self.vlm.calls), len(CALLS)), (n_vlm, n_pixel))
        self.assertTrue(any("stored analysis" in l.get("status", "") for l in lines))
        # another question is another analysis (the vision prompt depends on it)
        lines, _ = self.stream(question="Read the small print")
        self.assertFalse(self.final(lines)["cached"])
        self.assertGreater(len(self.vlm.calls), n_vlm)
        # and so is another vision model
        lines, _ = self.stream(valves={**self.valves, "vision_model_id": "another-vlm"})
        self.assertFalse(self.final(lines)["cached"])

    def test_the_store_survives_a_restart(self):
        self.stream()
        n_vlm = len(self.vlm.calls)
        self.restart_service()
        lines, _ = self.stream()
        self.assertTrue(self.final(lines)["cached"])
        self.assertEqual(len(self.vlm.calls), n_vlm)
        self.assertGreaterEqual(os.stat(self.store_path).st_mode & 0o777, 0o600)
        self.assertEqual(
            os.stat(self.store_path).st_mode & 0o077,
            0,
            "the file is for its owner only",
        )

    def test_failures_are_reported_and_never_stored(self):
        no_sleep = mock.AsyncMock()
        # the vision model is down
        self.vlm.mode = "http500"
        with mock.patch.object(asyncio, "sleep", no_sleep):
            lines, _ = self.stream()
        self.assertTrue(self.final(lines)["block"]["vision_error"])
        self.vlm.mode = "ok"
        lines, _ = self.stream()
        self.assertFalse(
            self.final(lines)["cached"], "a failure must not be served again"
        )
        self.assertNotIn("vision_error", self.final(lines)["block"])
        # the pixel analysis fails
        self.restart_service()

        def broken(raw, crops=3):
            raise RuntimeError("boom")

        with mock.patch.object(service, "analyze_bytes", broken):
            engine.reset_for_tests()
            lines, _ = self.stream(image_b64=tf.BLUE)
        b = self.final(lines)["block"]
        self.assertIn("RuntimeError", b["structure_error"])
        self.assertTrue(b["vision_text"].strip())  # the vision part is still delivered
        lines, _ = self.stream(image_b64=tf.BLUE)
        self.assertFalse(self.final(lines)["cached"])

    def test_the_log_has_counts_only(self):
        with self.assertLogs("vrm_structure", level="INFO") as cm:
            self.stream(question="A private question about my teeth")
        text = "\n".join(cm.output)
        self.assertRegex(text, r"analyzed stored=False ms=\d+ structure=yes")
        for secret in ("private question", "teeth", "SERVICE-TEST-REPORT", tf.RED[:20]):
            self.assertNotIn(secret, text)

    def test_images_wait_in_line_one_at_a_time(self):
        self.vlm.delay = 0.5
        results = {}

        def go(name, img):
            results[name] = self.stream(image_b64=img)[0]

        threads = [
            threading.Thread(target=go, args=("a", tf.RED)),
            threading.Thread(target=go, args=("b", tf.GREEN)),
        ]
        threads[0].start()
        for _ in range(
            100
        ):  # the first one has to hold the slot before the second arrives
            if service.STATE.slots.active:
                break
            threading.Event().wait(0.02)
        threads[1].start()
        for th in threads:
            th.join(60)
        self.assertIn("block", self.final(results["a"]))
        self.assertIn("block", self.final(results["b"]))
        waited = [l for l in results["b"] if "waiting in line" in l.get("status", "")]
        self.assertTrue(waited, results["b"])
        self.assertFalse(
            [l for l in results["a"] if "waiting in line" in l.get("status", "")]
        )

    def test_status_counts_what_happened(self):
        self.stream()
        self.stream()
        with urllib.request.urlopen(self.url + "/status", timeout=10) as r:
            s = json.loads(r.read().decode())
        self.assertEqual((s["counts"]["analyses"], s["counts"]["stored_hits"]), (1, 1))
        self.assertEqual(s["store"]["entries"], 1)
        self.assertTrue(s["store"]["persistent"])
        self.assertTrue(s["engine"]["available"])
        self.assertEqual(s["queue"]["waiting"], 0)

    def test_without_the_engine_file_only_the_pixel_analysis_is_offered(self):
        self.restart_service()
        with mock.patch.object(engine, "find_path", return_value=None):
            engine.reset_for_tests()
            with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
                health = json.loads(r.read().decode())
            self.assertEqual(health["features"], ["structure"])
            lines, status = self.stream()
        self.assertEqual(status, 503)
        self.assertIn("not found", self.final(lines)["error"])


class FilterAndServiceTogether(ServiceCase):
    """The real filter handing the whole analysis to the real service, over HTTP."""

    def setUp(self):
        super().setUp()
        self.mod = tf.load_module()
        self.mod.Filter._CACHE.clear()
        self.mod._shared_notes().clear()
        self.f = self.mod.Filter()
        self.f.valves.vision_service_url = self.url
        self.f.valves.ollama_base_url = self.vlm.url
        self.f.valves.vision_model_id = "fake-vlm"
        self.f.valves.multi_image_strategy = "last"
        self.events = []

        async def emitter(ev):
            self.events.append(ev)

        self.emitter = emitter

    def inlet(self, text, *imgs):
        return asyncio.run(
            self.f.inlet(
                {"messages": [tf.user(text, *imgs)]},
                __event_emitter__=self.emitter,
                __model__={"id": "text-model"},
            )
        )

    def test_a_chat_turn_goes_through_the_service(self):
        out = self.inlet("Which way do the arrows point?", tf.RED)
        s = tf.system_texts(out)
        self.assertIn(f"[img:{tf.tag(tf.RED)}]", s)
        self.assertIn("SERVICE-TEST-REPORT", s)
        self.assertIn("PICTURE DESCRIPTIONS", s)
        self.assertNotIn("data:image", tf.dump(out))
        texts = [e["data"]["description"] for e in self.events if e["type"] == "status"]
        self.assertTrue(
            any("Vision pass #1" in x for x in texts), texts
        )  # the service's progress lines arrive
        self.assertEqual(len(CALLS), 1)

    def test_after_a_restart_of_open_webui_the_store_of_the_service_answers(self):
        self.inlet("same question", tf.RED)
        n_vlm = len(self.vlm.calls)
        self.mod.Filter._CACHE.clear()  # what a restart of Open WebUI does
        out = self.inlet("same question", tf.RED)
        self.assertEqual(len(self.vlm.calls), n_vlm)
        self.assertIn("SERVICE-TEST-REPORT", tf.system_texts(out))

    def test_discovery_by_itself(self):
        self.f.valves.vision_service_url = "auto"
        self.mod._SERVICE_DEFAULT_URL = self.url
        out = self.inlet("x", tf.GREEN)
        self.assertIn("SERVICE-TEST-REPORT", tf.system_texts(out))
        self.assertEqual(len(CALLS), 1)


if __name__ == "__main__":
    unittest.main()
