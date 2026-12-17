"""Offline tests for the read-only status address of the Vision Service and for the command that makes its client keys.

Real sockets on 127.0.0.1 with a free port; no engine, no OCR (the service tests at the end need pydantic, as test_service.py does).
"""

import contextlib
import http.client
import io
import json
import logging
import os
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from vrm_structure import clients as cli  # noqa: E402
from vrm_structure import status_listener as sl  # noqa: E402

HEALTH = {"ok": True, "service": "vrm-vision", "protocol": 2}
STATUS = {"ok": True, "queue": {"running": 0, "waiting": 0}, "counts": {"whole": 3}}


class Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.file = os.path.join(self.dir, "status-clients")

    def text(self):
        with open(self.file, encoding="utf-8") as fh:
            return fh.read()


class ClientsFile(Tmp):
    def test_comments_and_bad_lines_are_ignored(self):
        good = sl.digest("k1")
        text = (
            "# header\n\ncockpit %s  # the cockpit\nBad-Name %s\nshort abc\nthree parts here\nmonitor2 %s\n"
            % (good, good, good)
        )
        self.assertEqual(sl.parse_clients(text), {"cockpit": good, "monitor2": good})

    def test_the_right_key_names_its_client_and_other_keys_fail(self):
        with open(self.file, "w") as fh:
            fh.write("cockpit %s\nother %s\n" % (sl.digest("alpha"), sl.digest("beta")))
        c = sl.Clients(self.file)
        self.assertEqual(c.check("alpha"), "cockpit")
        self.assertEqual(c.check("beta"), "other")
        self.assertIsNone(c.check("gamma"))
        self.assertIsNone(c.check(""))

    def test_a_missing_file_means_no_clients(self):
        c = sl.Clients(os.path.join(self.dir, "nothing-here"))
        self.assertEqual(c.table(), {})
        self.assertIsNone(c.check("anything"))

    def test_the_file_is_read_again_when_it_changes(self):
        c = sl.Clients(self.file)
        self.assertIsNone(c.check("alpha"))
        with open(self.file, "w") as fh:
            fh.write("cockpit %s\n" % sl.digest("alpha"))
        self.assertEqual(c.check("alpha"), "cockpit")
        with open(self.file, "w") as fh:
            fh.write("cockpit %s\n" % sl.digest("omega"))
        os.utime(
            self.file, ns=(time.time_ns() + 5_000_000_000,) * 2
        )  # a changed file with the same size and an unlucky timestamp
        self.assertIsNone(c.check("alpha"))
        self.assertEqual(c.check("omega"), "cockpit")

    def test_the_bearer_header(self):
        self.assertEqual(sl.bearer("Bearer abc"), "abc")
        self.assertEqual(sl.bearer("bearer   abc  "), "abc")
        for bad in (None, "", "Bearer", "Basic abc", "abc", "Bearer " + "x" * 300):
            self.assertIsNone(sl.bearer(bad))


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelno, record.getMessage()))


class ListenerCase(Tmp):
    KEY = "test-key-for-the-cockpit-0123456789"

    def setUp(self):
        super().setUp()
        with open(self.file, "w") as fh:
            fh.write("cockpit %s\n" % sl.digest(self.KEY))
        self.counts = []
        self.records = Records()
        self.logger = logging.getLogger("vrm_structure")
        self.old_level = self.logger.level
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(self.records)
        self.addCleanup(self.logger.removeHandler, self.records)
        self.addCleanup(self.logger.setLevel, self.old_level)
        self.lst = self.listener()
        self.lst.start()
        self.assertTrue(self.lst.bound.wait(5), "the listener did not bind")
        self.addCleanup(self.lst.stop)
        self.port = self.lst.address()[1]

    def listener(self, port=0):
        return sl.Listener(
            "127.0.0.1",
            port,
            sl.Clients(self.file),
            lambda: dict(HEALTH),
            lambda: dict(STATUS),
            self.counts.append,
        )

    def request(self, path="/status", key=None, method="GET", header=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        if header is not None:
            headers["Authorization"] = header
        elif key is not None:
            headers["Authorization"] = "Bearer " + key
        try:
            conn.request(method, path, headers=headers)
            r = conn.getresponse()
            body = r.read()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, body
        finally:
            conn.close()


class Access(ListenerCase):
    def test_health_and_status_need_the_key(self):
        for path, want in (("/health", HEALTH), ("/status", STATUS)):
            code, _, body = self.request(path)
            self.assertEqual(code, 401, path)
            self.assertNotIn(b"vrm-vision", body)
            self.assertEqual(self.request(path, key="wrong")[0], 401)
            code, headers, body = self.request(path, key=self.KEY)
            self.assertEqual(code, 200, path)
            self.assertEqual(json.loads(body), want)
            self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(
            self.request("/status", header="bearer " + self.KEY)[0], 200
        )  # the scheme is not case sensitive
        self.assertEqual(self.request("/status", header="Basic " + self.KEY)[0], 401)

    def test_the_refusal_says_how_to_ask(self):
        code, headers, body = self.request("/status")
        self.assertEqual(code, 401)
        self.assertEqual(headers["www-authenticate"], "Bearer")
        self.assertIn("client key", json.loads(body)["error"])

    def test_nothing_else_is_served(self):
        for path in ("/", "/v1/analyze", "/analyze", "/status/extra", "/../etc/passwd"):
            self.assertEqual(
                self.request(path)[0], 401, path
            )  # without a key even the existence of a path is not told
            self.assertEqual(self.request(path, key=self.KEY)[0], 404, path)

    def test_a_query_string_does_not_matter(self):
        self.assertEqual(self.request("/status?x=1", key=self.KEY)[0], 200)

    def test_it_is_read_only(self):
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            code, headers, _ = self.request("/v1/analyze", key=self.KEY, method=method)
            self.assertEqual(code, 405, method)
            self.assertEqual(headers["allow"], "GET")

    def test_a_client_that_is_taken_away_stops_working_at_once(self):
        self.assertEqual(self.request("/status", key=self.KEY)[0], 200)
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # the command reports what it did
            self.assertEqual(cli.main(["--file", self.file, "remove", "cockpit"]), 0)
        self.assertEqual(self.request("/status", key=self.KEY)[0], 401)
        again = ["--file", self.file, "add", "cockpit", "--sha256", sl.digest(self.KEY)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(again), 0)
        self.assertEqual(self.request("/status", key=self.KEY)[0], 200)

    def test_requests_and_refusals_are_counted(self):
        self.request("/status", key=self.KEY)
        self.request("/health", key=self.KEY)
        self.request("/status")
        self.assertEqual(self.counts.count("status_requests"), 2)
        self.assertEqual(self.counts.count("status_refused"), 1)


class Limits(ListenerCase):
    def setUp(self):
        super().setUp()
        self.now = [1_000_000.0]
        self.lst.clock = lambda: self.now[0]
        self.patch = mock.patch.object(sl, "FAIL_LIMIT", 3)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_a_client_address_that_is_refused_again_and_again_is_slowed_down(self):
        for _ in range(3):
            self.assertEqual(self.request("/status", key="wrong")[0], 401)
        code, headers, _ = self.request(
            "/status", key=self.KEY
        )  # even the right key waits for the minute to pass
        self.assertEqual(code, 429)
        self.assertEqual(headers["retry-after"], "60")
        self.now[0] += 61
        self.assertEqual(self.request("/status", key=self.KEY)[0], 200)

    def test_refusals_are_noted_once_a_minute_with_a_count_and_no_key(self):
        for _ in range(3):
            self.request("/status", key="a-wrong-key-that-must-not-be-logged")
        warnings = [m for lv, m in self.records.lines if lv >= logging.WARNING]
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("refused", warnings[0])
        self.now[0] += 61
        self.request("/status", key="another-wrong-key")
        warnings = [m for lv, m in self.records.lines if lv >= logging.WARNING]
        self.assertEqual(len(warnings), 2, warnings)
        self.assertIn(
            "3 request(s) refused since the last note", warnings[1]
        )  # two held back from the first minute, one new
        everything = "\n".join(m for _, m in self.records.lines)
        for secret in (
            "a-wrong-key-that-must-not-be-logged",
            "another-wrong-key",
            self.KEY,
        ):
            self.assertNotIn(secret, everything)

    def test_good_requests_leave_nothing_in_the_log(self):
        before = len(self.records.lines)
        for _ in range(5):
            self.assertEqual(self.request("/status", key=self.KEY)[0], 200)
        self.assertEqual(len(self.records.lines), before)


class Binding(Tmp):
    def test_an_address_that_is_busy_is_tried_again(self):
        occupant = socket.socket()
        occupant.bind(("127.0.0.1", 0))
        occupant.listen(1)
        port = occupant.getsockname()[1]
        records = Records()
        log = logging.getLogger("vrm_structure")
        old = log.level
        log.setLevel(logging.INFO)
        log.addHandler(records)
        self.addCleanup(log.removeHandler, records)
        self.addCleanup(log.setLevel, old)
        lst = sl.Listener(
            "127.0.0.1", port, sl.Clients(self.file), lambda: HEALTH, lambda: STATUS
        )
        with mock.patch.object(sl, "BIND_RETRY_S", 0.05):
            lst.start()
            self.addCleanup(lst.stop)
            time.sleep(0.4)
            self.assertFalse(lst.bound.is_set())
            warnings = [m for lv, m in records.lines if lv >= logging.WARNING]
            self.assertEqual(len(warnings), 1, warnings)  # said once, not at every try
            self.assertIn("cannot be opened", warnings[0])
            occupant.close()
            self.assertTrue(
                lst.bound.wait(5), "it never bound after the address became free"
            )
        self.assertEqual(lst.address()[1], port)

    def test_stop_ends_the_thread(self):
        lst = sl.Listener(
            "127.0.0.1", 0, sl.Clients(self.file), lambda: HEALTH, lambda: STATUS
        )
        t = lst.start()
        self.assertTrue(lst.bound.wait(5))
        lst.stop()
        t.join(5)
        self.assertFalse(t.is_alive())


class ClientsCommand(Tmp):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(["--file", self.file] + list(args))
            except (
                SystemExit
            ) as e:  # argparse's own refusal (a name that looks like an option)
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_add_prints_the_key_once_and_keeps_only_its_hash(self):
        rc, out, err = self.run_cli("add", "cockpit")
        self.assertEqual(rc, 0)
        key = out.strip()
        self.assertGreaterEqual(len(key), 30)
        self.assertEqual(len(out.strip().splitlines()), 1)
        self.assertIn("shown only now", err)
        text = self.text()
        self.assertIn("cockpit %s" % sl.digest(key), text)
        self.assertNotIn(key, text)
        self.assertEqual(os.stat(self.file).st_mode & 0o777, 0o644)
        self.assertEqual(sl.Clients(self.file).check(key), "cockpit")

    def test_a_second_client_and_the_listing(self):
        k1 = self.run_cli("add", "cockpit")[1].strip()
        k2 = self.run_cli("add", "monitor-2")[1].strip()
        self.assertNotEqual(k1, k2)
        rc, out, _ = self.run_cli("list")
        self.assertEqual(out.split(), ["cockpit", "monitor-2"])  # names, never hashes
        self.assertNotIn(sl.digest(k1), out)

    def test_a_name_is_not_taken_twice_and_the_file_stays_as_it_was(self):
        self.run_cli("add", "cockpit")
        before = self.text()
        rc, out, err = self.run_cli("add", "cockpit")
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("already", err)
        self.assertEqual(self.text(), before)

    def test_bad_names_and_bad_hashes_are_refused(self):
        for name in ("Cockpit", "a b", "", "-x", "x" * 33, "../x"):
            self.assertEqual(self.run_cli("add", name)[0], 2, name)
        self.assertEqual(self.run_cli("add", "ok", "--sha256", "abc")[0], 2)
        self.assertFalse(os.path.exists(self.file))

    def test_a_hash_from_elsewhere_prints_no_key(self):
        rc, out, err = self.run_cli(
            "add", "cockpit", "--sha256", sl.digest("made-on-the-client")
        )
        self.assertEqual(rc, 0)
        self.assertNotIn("made-on-the-client", out + err)
        self.assertEqual(sl.Clients(self.file).check("made-on-the-client"), "cockpit")

    def test_remove_keeps_everything_else(self):
        with open(self.file, "w") as fh:
            fh.write(
                "# mine\ncockpit %s\nmonitor-2 %s  # second\n"
                % (sl.digest("a"), sl.digest("b"))
            )
        rc, out, _ = self.run_cli("remove", "cockpit")
        self.assertEqual(rc, 0)
        self.assertEqual(
            self.text(), "# mine\nmonitor-2 %s  # second\n" % sl.digest("b")
        )
        self.assertEqual(self.run_cli("remove", "cockpit")[0], 1)

    def test_no_temporary_file_is_left_behind(self):
        self.run_cli("add", "cockpit")
        self.run_cli("add", "monitor-2")
        self.run_cli("remove", "cockpit")
        self.assertEqual(os.listdir(self.dir), ["status-clients"])

    def test_the_default_file_comes_from_the_environment(self):
        with mock.patch.dict(os.environ, {"VRM_STATUS_CLIENTS": self.file}):
            self.assertEqual(cli.default_path(), self.file)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VRM_STATUS_CLIENTS", None)
            self.assertEqual(cli.default_path(), sl.DEFAULT_CLIENTS)


class WithTheService(Tmp):
    """The service starts the listener from its settings and serves its own payloads through it."""

    def setUp(self):
        super().setUp()
        from vrm_structure import (
            service,
        )  # needs pydantic (the engine is the filter file)

        self.service = service

    def env(self, **kw):
        base = {
            "VRM_STATUS_HOST": "",
            "VRM_STATUS_PORT": "",
            "VRM_STATUS_CLIENTS": self.file,
        }
        base.update(kw)
        return mock.patch.dict(os.environ, base)

    def test_it_is_off_unless_asked_for(self):
        with self.env():
            self.assertIsNone(self.service.start_status_listener())

    def test_a_bad_port_leaves_it_off_and_says_so(self):
        records = Records()
        log = logging.getLogger("vrm_structure")
        log.addHandler(records)
        self.addCleanup(log.removeHandler, records)
        for bad in ("abc", "70000", "-1"):
            with self.env(VRM_STATUS_HOST="127.0.0.1", VRM_STATUS_PORT=bad):
                self.assertIsNone(self.service.start_status_listener(), bad)
        self.assertEqual(
            len([1 for lv, m in records.lines if "VRM_STATUS_PORT" in m]), 3
        )

    def test_the_service_payloads_come_through_with_a_key(self):
        key = "service-test-key-0123456789abcdef"
        records = (
            Records()
        )  # the refusal at the end is noted in the log; keep it out of the test output
        log = logging.getLogger("vrm_structure")
        log.addHandler(records)
        self.addCleanup(log.removeHandler, records)
        with open(self.file, "w") as fh:
            fh.write("cockpit %s\n" % sl.digest(key))
        with self.env(VRM_STATUS_HOST="127.0.0.1", VRM_STATUS_PORT="0"):
            lst = self.service.start_status_listener()
        self.assertIsNotNone(lst)
        self.addCleanup(lst.stop)
        self.assertTrue(lst.bound.wait(5))
        port = lst.address()[1]

        def get(path, k=key):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", path, headers={"Authorization": "Bearer " + k})
            r = conn.getresponse()
            return r.status, json.loads(r.read().decode("utf-8"))

        code, health = get("/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["service"], "vrm-vision")
        self.assertEqual(health["protocol"], self.service.PROTOCOL)
        code, status = get("/status")
        self.assertEqual(code, 200)
        self.assertIn("queue", status)
        self.assertIn("store", status)
        self.assertNotIn(
            "image", json.dumps(status).lower().replace("image_b64", "")
        )  # counts and timings, no pictures or texts
        code, status = get("/status")
        self.assertGreaterEqual(status["counts"].get("status_requests", 0), 2)
        self.assertEqual(get("/status", "not-the-key")[0], 401)


if __name__ == "__main__":
    unittest.main()
