"""Offline tests of tools/bench/ab_eyes.py: the scoring helpers and the whole run against fake servers."""

import contextlib
import importlib.util
import io
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(HERE), "tools", "bench", "ab_eyes.py")
spec = importlib.util.spec_from_file_location("ab_eyes", SCRIPT)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


class Fake:
    """A tiny HTTP server that records every request body and answers with ``reply(path, body)``."""

    def __init__(self, reply):
        self.seen = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, body))
                data = reply(self.path, body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Helpers(unittest.TestCase):
    def test_tokens_keep_polish_letters_and_numbers(self):
        self.assertEqual(
            ab.tokens("Ramię stabilizujące: 2 zęby!"),
            ["ramię", "stabilizujące", "2", "zęby"],
        )

    def test_recall_counts_each_occurrence_once(self):
        self.assertEqual(ab.recall_ms("a a b", "a b b"), (2, 3))
        self.assertEqual(ab.recall_ms("", "anything"), (0, 0))

    def test_parse_variant(self):
        name, overrides = ab.parse_variant(
            "gpu:vision_model_id=qwen3-vl-8b,max_output_tokens=900,flag=true"
        )
        self.assertEqual(name, "gpu")
        self.assertEqual(
            overrides,
            {"vision_model_id": "qwen3-vl-8b", "max_output_tokens": 900, "flag": True},
        )
        for bad in ("nocolon", "x:", "x:novalue"):
            with self.assertRaises(ValueError):
                ab.parse_variant(bad)

    def test_saved_valves_drop_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "w.db")
            con = sqlite3.connect(db)
            con.execute("create table function (id text, valves text)")
            con.execute(
                "insert into function values (?, ?)",
                (
                    ab.FUNCTION_ID,
                    json.dumps(
                        {
                            "vision_model_id": "m",
                            "openwebui_api_key": "S",
                            "x_token": "T",
                        }
                    ),
                ),
            )
            con.commit()
            con.close()
            self.assertEqual(ab.saved_valves(db), {"vision_model_id": "m"})


class WholeRun(unittest.TestCase):
    def test_variants_warmup_ocr_and_scores(self):
        def service_reply(path, body):
            model = body["valves"].get("vision_model_id")
            text = "Zebra zebra" if model == "good" else "nothing"
            block = {
                "vision_text": text,
                "score": 100,
                "gate_tripped": False,
                "structure_text": "zebra lines",
            }
            return (
                json.dumps({"status": "working"})
                + "\n"
                + json.dumps({"block": block, "cached": False, "ms": 5})
                + "\n"
            )

        service = Fake(service_reply)
        ollama = Fake(lambda path, body: json.dumps({"message": {"content": "OK"}}))
        ocr = Fake(
            lambda path, body: json.dumps(
                {
                    "choices": [{"message": {"content": "zebra zebra"}}],
                    "usage": {"completion_tokens": 3},
                }
            )
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db = os.path.join(tmp, "w.db")
                con = sqlite3.connect(db)
                con.execute("create table function (id text, valves text)")
                con.execute(
                    "insert into function values (?, ?)",
                    (
                        ab.FUNCTION_ID,
                        json.dumps(
                            {
                                "ollama_base_url": ollama.url,
                                "vision_model_id": "base",
                                "openwebui_api_key": "SECRET",
                            }
                        ),
                    ),
                )
                con.commit()
                con.close()
                uploads = os.path.join(tmp, "up")
                os.makedirs(uploads)
                with open(os.path.join(uploads, "x_a.png"), "wb") as f:
                    f.write(b"x" * 30)
                gt = os.path.join(tmp, "gt.json")
                with open(gt, "w", encoding="utf-8") as f:
                    json.dump({"30": "zebra zebra"}, f)
                out = os.path.join(tmp, "out")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = ab.main(
                        [
                            "--sizes",
                            "30,31",
                            "--variant",
                            "good:vision_model_id=good",
                            "--variant",
                            "bad:vision_model_id=bad,vision_thinking=off",
                            "--gt",
                            gt,
                            "--ocr-url",
                            ocr.url,
                            "--ocr-prompts",
                            "OCR:,Table Recognition:",
                            "--out",
                            out,
                            "--service",
                            service.url + "/v1/analyze",
                            "--db",
                            db,
                            "--uploads",
                            uploads,
                        ]
                    )
                text = buf.getvalue()
                self.assertEqual(code, 0)
                self.assertIn("pictures found: 1 of 2", text)
                self.assertIn("gt=2/2(100%)", text)  # the good variant read both words
                self.assertIn("gt=0/2(  0%)", text)  # the bad one none
                self.assertIn("pixel-ocr", text)
                self.assertIn("ocr[OCR]", text)
                self.assertIn("ocr[Table Recognition]", text)
                self.assertIn("== summary", text)
                self.assertNotIn("x_a.png", text)  # file names are never printed
                self.assertNotIn("SECRET", text)
                # the warm-up reached the vision model of each variant, the overrides reached the service,
                # and no secret valve was sent
                self.assertEqual([b["model"] for _, b in ollama.seen], ["good", "bad"])
                sent = [b["valves"] for _, b in service.seen]
                self.assertEqual([v["vision_model_id"] for v in sent], ["good", "bad"])
                self.assertEqual(sent[1]["vision_thinking"], "off")
                self.assertTrue(all("openwebui_api_key" not in v for v in sent))
                # the OCR call carried the picture and the prompt
                paths = [p for p, _ in ocr.seen]
                self.assertEqual(paths, ["/v1/chat/completions"] * 2)
                content = ocr.seen[0][1]["messages"][0]["content"]
                self.assertEqual(content[1]["text"], "OCR:")
                self.assertTrue(
                    content[0]["image_url"]["url"].startswith("data:image/png;base64,")
                )
                with open(os.path.join(out, "results.json")) as f:
                    results = json.load(f)
                self.assertEqual(len(results), 4)
        finally:
            service.close()
            ollama.close()
            ocr.close()


if __name__ == "__main__":
    unittest.main()
