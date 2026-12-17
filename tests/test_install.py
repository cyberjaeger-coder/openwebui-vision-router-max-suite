"""Offline tests of install.sh: the real script runs in a temporary folder with stand-ins for uv, systemctl, useradd and
the other commands that touch the system. They check what is installed where, the order of the steps, and that a failed
self-test puts everything back (fresh install and update). Nothing is downloaded and nothing outside the temp folder
changes. The tests that use the systemd path need root (they stub systemctl), the others do not. One class runs the check
"can an account without special rights run the environment's Python" with the real setpriv (root needed).
"""

import os
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INSTALL = os.path.join(REPO, "install.sh")
IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0

STUBS = {
    # uv: "venv ... DIR" makes DIR/bin/python (a stand-in that logs and answers the selftest), "pip" does nothing.
    # STUB_UV_PRIVATE=1 puts a file PRIVATE beside the Python (the setpriv stand-in then refuses it, as if the Python were
    # in a private folder); STUB_UV_PY_TARGET=FILE makes the Python a link to FILE instead (for the real setpriv).
    "uv": """#!/bin/sh
echo "uv $*" >> "$STUB_LOG"
case "$1" in
  venv)
    echo "uv-env UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-}" >> "$STUB_LOG"
    for last; do :; done
    mkdir -p "$last/bin"
    rm -f "$last/bin/python"
    if [ -n "$STUB_UV_PY_TARGET" ]; then
      ln -s "$STUB_UV_PY_TARGET" "$last/bin/python"
      exit 0
    fi
    cat > "$last/bin/python" <<'PY'
#!/bin/sh
echo "python $*" >> "$STUB_LOG"
case "$*" in
  *vrm_structure.selftest*) exit "${STUB_SELFTEST_RC:-0}" ;;
  *vrm_structure.fetch_models*) mkdir -p "$VRM_OCR_MODELS"; : > "$VRM_OCR_MODELS/stub-model"; exit 0 ;;
esac
exit 0
PY
    chmod +x "$last/bin/python"
    if [ -n "$STUB_UV_PRIVATE" ]; then : > "$last/bin/PRIVATE"; fi ;;
esac
exit 0
""",
    # systemctl: a file named "active" next to the log says whether the service runs
    "systemctl": """#!/bin/sh
echo "systemctl $*" >> "$STUB_LOG"
state="$(dirname "$STUB_LOG")/active"
case "$1" in
  is-active) [ -f "$state" ]; exit $? ;;
  start | restart) : > "$state" ;;
  stop) rm -f "$state" ;;
esac
exit 0
""",
    # setpriv --reuid=N --regid=N --clear-groups PYTHON ...: refuses a Python that has a file PRIVATE beside it
    "setpriv": """#!/bin/sh
echo "setpriv $*" >> "$STUB_LOG"
[ -e "$(dirname "$4")/PRIVATE" ] && exit 126
exit 0
""",
    "useradd": '#!/bin/sh\necho "useradd $*" >> "$STUB_LOG"\nexit 0\n',
    "userdel": '#!/bin/sh\necho "userdel $*" >> "$STUB_LOG"\nexit 0\n',
    "getent": '#!/bin/sh\necho "getent $*" >> "$STUB_LOG"\n[ -n "$STUB_NO_USER" ] && exit 2\nexit 0\n',
    "chown": '#!/bin/sh\necho "chown $*" >> "$STUB_LOG"\nexit 0\n',
    "journalctl": '#!/bin/sh\necho "the service said something"\nexit 0\n',
}


class InstallCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vrm-install-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        for name, text in STUBS.items():
            path = os.path.join(self.bin, name)
            with open(path, "w") as fh:
                fh.write(text)
            os.chmod(path, 0o755)
        self.log = os.path.join(self.tmp, "stub.log")
        open(self.log, "w").close()
        self.opt = os.path.join(self.tmp, "opt")
        self.state = os.path.join(self.tmp, "state")
        self.etc = os.path.join(self.tmp, "etc")
        self.units = os.path.join(self.tmp, "units")
        os.makedirs(self.units)
        self.unit = os.path.join(self.units, "vrm-vision.service")
        self.active = os.path.join(self.tmp, "active")

    def env(self, **extra):
        env = dict(os.environ)
        env.update(
            PATH=self.bin + os.pathsep + env.get("PATH", ""),
            HOME=os.path.join(self.tmp, "home"),
            STUB_LOG=self.log,
            VRM_ASSUME_SYSTEMD="1",
        )
        env.pop("VRM_REF", None)
        env.pop("VRM_REPO", None)
        env.update({k: v for k, v in extra.items() if v is not None})
        for name in [k for k, v in extra.items() if v is None]:
            env.pop(
                name, None
            )  # HOME=None: the variable is not set at all (a systemd unit, cron)
        return env

    def install(self, *args, script=INSTALL, **env):
        base = [
            "bash",
            script,
            "--from",
            REPO,
            "--prefix",
            self.opt,
            "--state-dir",
            self.state,
            "--etc-dir",
            self.etc,
            "--unit-dir",
            self.units,
        ]
        p = subprocess.run(
            base + list(args),
            env=self.env(**env),
            capture_output=True,
            text=True,
            timeout=120,
        )
        return p.returncode, p.stdout + p.stderr

    def calls(self):
        with open(self.log) as fh:
            return [l.rstrip("\n") for l in fh]

    def index_of(self, prefix, start=0):
        for i, line in enumerate(self.calls()):
            if i >= start and line.startswith(prefix):
                return i
        self.fail(f"no call starting with {prefix!r} in\n" + "\n".join(self.calls()))


class DryRunAndUnit(InstallCase):
    def test_syntax_is_valid(self):
        subprocess.run(["bash", "-n", INSTALL], check=True)

    def test_help_and_bad_arguments(self):
        p = subprocess.run(["bash", INSTALL, "--help"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn("--dry-run", p.stdout)
        for bad in (
            ["--nonsense"],
            ["--port", "abc"],
            ["--port", "70000"],
            ["--prefix"],
            ["--purge"],
        ):
            rc, out = self.install(*bad)
            self.assertEqual(rc, 1, bad)
            self.assertIn("install: ERROR", out)

    def test_dry_run_prints_the_plan_and_changes_nothing(self):
        rc, out = self.install("--dry-run", "--no-systemd")
        self.assertEqual(rc, 0, out)
        for word in (
            "DRY RUN",
            "venv",
            "pip install",
            "fetch_models",
            "selftest",
            "[dry-run]",
        ):
            self.assertIn(word, out)
        for path in (self.opt, self.state, self.etc):
            self.assertFalse(os.path.exists(path), f"{path} was created by a dry run")
        self.assertEqual(
            self.calls(), [], "a dry run must not run the installing commands"
        )

    def test_dry_run_with_systemd_shows_the_unit_steps(self):
        rc, out = self.install("--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertIn("daemon-reload", out)
        self.assertIn("systemctl enable vrm-vision", out)
        self.assertIn("account without special rights can run", out)
        self.assertFalse(os.path.exists(self.unit))
        rc, out = self.install("--dry-run", "--no-systemd")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("account without special rights", out)

    def test_unit_text(self):
        rc, out = self.install("--print-unit")
        self.assertEqual(rc, 0, out)
        for line in (
            "User=vrm-vision",
            f"ExecStart={self.opt}/venv/bin/python -m vrm_structure.service",
            f"Environment=PYTHONPATH={self.opt}/app",
            f"Environment=VRM_OCR_MODELS={self.opt}/models",
            f"Environment=VRM_STATE_DIR={self.state}",
            f"EnvironmentFile=-{self.etc}/vrm-vision.env",
            "Restart=on-failure",
            "NoNewPrivileges=true",
            "WantedBy=multi-user.target",
        ):
            self.assertIn(line, out.splitlines())
        # no option that needs a mount namespace: those fail in an unprivileged container
        for forbidden in (
            "PrivateTmp",
            "ProtectSystem",
            "ProtectHome",
            "PrivateDevices",
            "RestrictNamespaces",
        ):
            self.assertNotIn(forbidden, out)

    @unittest.skipUnless(
        shutil.which("systemd-analyze"), "systemd-analyze is not installed"
    )
    def test_the_unit_passes_systemd_analyze(self):
        _, text = self.install("--print-unit")
        os.makedirs(os.path.join(self.opt, "venv", "bin"))
        py = os.path.join(self.opt, "venv", "bin", "python")
        with open(py, "w") as fh:
            fh.write("#!/bin/sh\n")
        os.chmod(py, 0o755)
        with open(self.unit, "w") as fh:
            fh.write(text)
        p = subprocess.run(
            ["systemd-analyze", "verify", self.unit], capture_output=True, text=True
        )
        # a missing account is not a unit-syntax problem; anything else is
        problems = [
            l
            for l in (p.stdout + p.stderr).splitlines()
            if l.strip() and "vrm-vision" in l and "User" not in l and "user" not in l
        ]
        self.assertEqual(problems, [])


@unittest.skipUnless(
    IS_ROOT, "the systemd path stubs systemctl and needs root (id -u = 0)"
)
class SystemdInstall(InstallCase):
    def test_fresh_install(self):
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        for path in (
            "app/vrm_structure/service.py",
            "app/vrm_structure/requirements.txt",
            "app/engine/openwebui-vision-router-max-filter.py",
            "models/stub-model",
            ".vrm-vision-install",
        ):
            self.assertTrue(os.path.exists(os.path.join(self.opt, path)), path)
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app.prev")))
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app.new")))
        self.assertFalse(
            [
                d
                for d, _, _ in os.walk(os.path.join(self.opt, "app"))
                if d.endswith("__pycache__")
            ]
        )
        self.assertTrue(os.path.isfile(self.unit))
        with open(self.unit) as fh:
            self.assertIn(
                f"ExecStart={self.opt}/venv/bin/python -m vrm_structure.service",
                fh.read(),
            )
        self.assertEqual(stat.S_IMODE(os.stat(self.state).st_mode), 0o700)
        with open(os.path.join(self.etc, "vrm-vision.env")) as fh:
            env_text = fh.read()
        self.assertIn("#VRM_CACHE=off", env_text)
        self.assertNotIn("\nVRM_PORT=", env_text)  # the default port needs no line
        self.assertIn("is installed in", out)
        # the order of the steps
        order = [
            self.index_of("uv venv"),
            self.index_of("uv pip install"),
            self.index_of("python -m vrm_structure.fetch_models"),
            self.index_of("getent passwd vrm-vision"),
            self.index_of("systemctl daemon-reload"),
            self.index_of("systemctl enable vrm-vision"),
            self.index_of("systemctl restart vrm-vision"),
            self.index_of(
                "python -m vrm_structure.selftest --url http://127.0.0.1:8791"
            ),
        ]
        self.assertEqual(order, sorted(order), "\n".join(self.calls()))
        self.assertTrue(
            any(
                c.startswith("uv pip install") and "requirements.txt" in c
                for c in self.calls()
            )
        )
        self.assertTrue(os.path.exists(self.active))

    def test_failed_selftest_puts_a_fresh_install_back(self):
        rc, out = self.install(STUB_SELFTEST_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("putting everything back", out)
        self.assertIn("nothing is left running", out)
        self.assertNotIn("previous version", out)
        self.assertIn("the service said something", out)  # the log is shown
        self.assertFalse(os.path.exists(self.unit), "the unit must be removed")
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app")))
        self.assertFalse(os.path.exists(self.active), "nothing may keep running")
        self.assertTrue(
            any(c.startswith("systemctl stop vrm-vision") for c in self.calls())
        )
        self.assertTrue(
            any(c.startswith("systemctl disable vrm-vision") for c in self.calls())
        )
        # a second try is quick and works
        rc, out = self.install()
        self.assertEqual(rc, 0, out)

    def test_update_replaces_the_program_and_restarts(self):
        self.assertEqual(self.install()[0], 0)
        old_mark = os.path.join(self.opt, "app", "OLD-VERSION")
        open(old_mark, "w").close()
        mark = len(self.calls())
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertFalse(
            os.path.exists(old_mark), "the new program replaces the old one"
        )
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app.prev")))
        calls = self.calls()[mark:]
        stop = next(i for i, c in enumerate(calls) if c.startswith("systemctl stop"))
        restart = next(
            i for i, c in enumerate(calls) if c.startswith("systemctl restart")
        )
        self.assertLess(stop, restart)
        self.assertTrue(os.path.exists(self.active))
        self.assertFalse(
            any(c.startswith("useradd") for c in calls), "the account exists already"
        )

    def test_failed_update_brings_the_old_version_back_and_running(self):
        self.assertEqual(self.install()[0], 0)
        old_mark = os.path.join(self.opt, "app", "OLD-VERSION")
        open(old_mark, "w").close()
        with open(self.unit, "a") as fh:
            fh.write("# unit of the old version\n")
        with open(self.unit) as fh:
            old_unit = fh.read()
        rc, out = self.install(STUB_SELFTEST_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertTrue(os.path.exists(old_mark), "the old program must be back")
        with open(self.unit) as fh:
            self.assertEqual(fh.read(), old_unit, "the old unit must be back")
        self.assertTrue(os.path.exists(self.active), "the old service must run again")
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app.prev")))
        # the closing message tells the truth about what is running: the old version, not "nothing"
        self.assertIn("the previous version is running again", out)
        self.assertNotIn("nothing is left running", out)

    def test_port_option_is_remembered(self):
        rc, out = self.install("--port", "9123")
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.etc, "vrm-vision.env")) as fh:
            self.assertIn("\nVRM_PORT=9123\n", "\n" + fh.read())
        self.assertTrue(
            any("selftest --url http://127.0.0.1:9123" in c for c in self.calls())
        )
        mark = len(self.calls())
        self.assertEqual(
            self.install()[0], 0
        )  # no --port now: the settings file decides
        self.assertTrue(
            any(
                "selftest --url http://127.0.0.1:9123" in c for c in self.calls()[mark:]
            )
        )

    def test_an_existing_settings_file_is_never_overwritten(self):
        os.makedirs(self.etc)
        path = os.path.join(self.etc, "vrm-vision.env")
        with open(path, "w") as fh:
            fh.write("VRM_MAX_CONCURRENT=2\n")
        self.assertEqual(self.install()[0], 0)
        with open(path) as fh:
            self.assertEqual(fh.read(), "VRM_MAX_CONCURRENT=2\n")

    def test_a_busy_port_is_refused_before_anything_is_switched(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            rc, out = self.install("--port", str(port))
        self.assertEqual(rc, 1, out)
        self.assertIn("already listens", out)
        self.assertFalse(os.path.exists(self.unit))
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app")))

    def test_uninstall_keeps_the_stored_analyses_unless_purged(self):
        self.assertEqual(self.install()[0], 0)
        with open(os.path.join(self.state, "analyses.sqlite3"), "w") as fh:
            fh.write("data")
        rc, out = self.install("--uninstall")
        self.assertEqual(rc, 0, out)
        self.assertFalse(os.path.exists(self.opt))
        self.assertFalse(os.path.exists(self.unit))
        self.assertTrue(os.path.exists(os.path.join(self.state, "analyses.sqlite3")))
        self.assertTrue(os.path.isdir(self.etc))
        self.assertFalse(any(c.startswith("userdel") for c in self.calls()))
        # and again with --purge
        self.assertEqual(self.install()[0], 0)
        rc, out = self.install("--uninstall", "--purge")
        self.assertEqual(rc, 0, out)
        self.assertFalse(os.path.exists(self.state))
        self.assertFalse(os.path.exists(self.etc))
        self.assertTrue(any(c.startswith("userdel vrm-vision") for c in self.calls()))

    def test_a_missing_account_is_created(self):
        rc, out = self.install(STUB_NO_USER="1")
        self.assertEqual(rc, 0, out)
        line = next(c for c in self.calls() if c.startswith("useradd"))
        for part in ("--system", "--no-create-home", "vrm-vision"):
            self.assertIn(part, line)

    def test_a_python_that_uv_has_to_fetch_goes_into_the_programs_own_folder(self):
        # uv's own folder for Pythons is in the home of root by default; a service account cannot enter that
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertIn(f"uv-env UV_PYTHON_INSTALL_DIR={self.opt}/python", self.calls())
        # and the check ran, with the id of "nobody", on the Python of the environment
        self.assertTrue(
            any(
                c.startswith("setpriv --reuid=65534")
                and c.endswith(f"{self.opt}/venv/bin/python -c import sys")
                for c in self.calls()
            ),
            self.calls(),
        )

    def test_an_environment_whose_python_is_private_is_refused_and_later_rebuilt(self):
        # 1st run: the Python is in a private folder (1st failure seen on a real machine: exit 203/EXEC, Permission denied)
        rc, out = self.install(STUB_UV_PRIVATE="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("cannot be run by an account without special rights", out)
        self.assertIn("--python PATH", out)
        self.assertFalse(os.path.exists(self.unit), "nothing may be registered")
        self.assertFalse(
            any(c.startswith("uv pip install") for c in self.calls()),
            "the packages must not be downloaded into an environment that cannot work",
        )
        self.assertFalse(any(c.startswith("systemctl") for c in self.calls()))
        # 2nd run: the stale environment is not reused, it is built again and works
        mark = len(self.calls())
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertIn("building it again", out)
        self.assertNotIn("reusing the Python environment", out)
        self.assertTrue(any(c.startswith("uv venv") for c in self.calls()[mark:]))
        self.assertFalse(
            os.path.exists(os.path.join(self.opt, "venv", "bin", "PRIVATE"))
        )
        self.assertTrue(os.path.exists(self.active))
        # 3rd run: a good environment is reused as before (a second try is quick)
        mark = len(self.calls())
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertIn("reusing the Python environment", out)
        self.assertFalse(any(c.startswith("uv venv") for c in self.calls()[mark:]))

    def test_the_failure_message_names_the_real_python(self):
        rc, out = self.install("--python", "/usr/bin/python3", STUB_UV_PRIVATE="1")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{self.opt}/venv/bin/python", out)


def _setpriv_works():
    """True when this machine lets us run a command as the account without special rights (root and setpriv needed)."""
    if not (IS_ROOT and shutil.which("setpriv")):
        return False
    p = subprocess.run(
        ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "true"],
        capture_output=True,
    )
    return p.returncode == 0


@unittest.skipUnless(
    _setpriv_works(), "needs root and a setpriv that can switch to the id 65534"
)
class RealUnprivilegedCheck(InstallCase):
    """The same check with the real setpriv (no stand-in), as it runs on a machine: a Python in a private folder is
    refused, a Python that everybody can run is accepted, and a stale environment from a failed first try is rebuilt.
    """

    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.bin, "setpriv"))  # the real one is found instead
        os.chmod(
            self.tmp, 0o755
        )  # 'nobody' must be able to walk down to the environment ...
        self.private = os.path.join(self.tmp, "private")
        os.makedirs(self.private)
        os.chmod(self.private, 0o700)  # ... but not into this folder (like /root)
        self.target = os.path.join(self.private, "python3")
        with open(self.target, "w") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(self.target, 0o755)

    def test_a_python_everybody_can_run_is_accepted(self):
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertIn("is installed in", out)

    def test_a_python_in_a_private_folder_is_refused(self):
        rc, out = self.install(STUB_UV_PY_TARGET=self.target)
        self.assertEqual(rc, 1, out)
        self.assertIn("cannot be run by an account without special rights", out)
        self.assertIn(os.path.realpath(self.target), out)
        self.assertFalse(os.path.exists(self.unit))

    def test_the_stale_environment_of_a_failed_try_is_rebuilt(self):
        rc, out = self.install(STUB_UV_PY_TARGET=self.target)
        self.assertEqual(rc, 1, out)
        venv_python = os.path.join(self.opt, "venv", "bin", "python")
        self.assertTrue(os.path.islink(venv_python))
        rc, out = self.install()
        self.assertEqual(rc, 0, out)
        self.assertIn("building it again", out)
        self.assertFalse(os.path.islink(venv_python), "a Python of its own now")
        with open(self.target) as fh:  # nothing was written through the old link
            self.assertEqual(fh.read(), "#!/bin/sh\nexit 0\n")


class MinimalEnvironment(InstallCase):
    """A transient systemd unit or a cron job has no HOME; the installer runs with `set -u`."""

    def test_a_missing_home_does_not_stop_the_installer(self):
        rc, out = self.install("--no-systemd", HOME=None)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("unbound variable", out)
        self.assertTrue(os.path.isdir(os.path.join(self.opt, "app")))

    @unittest.skipIf(IS_ROOT, "root uses system folders and never looks at HOME")
    def test_without_home_the_default_folders_are_refused_with_the_way_out(self):
        p = subprocess.run(
            ["bash", INSTALL, "--dry-run", "--no-systemd", "--from", REPO],
            env=self.env(HOME=None),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(p.returncode, 0)
        out = p.stdout + p.stderr
        self.assertIn("HOME is not set", out)
        self.assertIn("--prefix", out)
        self.assertNotIn("unbound variable", out)


class StatusAddressOptions(InstallCase):
    """--status-host and --status-port: the read-only second address of the service, off unless asked for."""

    def env_path(self):
        return os.path.join(self.etc, "vrm-vision.env")

    def env_text(self):
        with open(self.env_path()) as fh:
            return "\n" + fh.read()

    def test_the_unit_names_the_clients_file(self):
        rc, out = self.install("--print-unit")
        self.assertEqual(rc, 0, out)
        self.assertIn(
            f"Environment=VRM_STATUS_CLIENTS={self.etc}/status-clients",
            out.splitlines(),
        )

    def test_it_is_off_unless_asked_for(self):
        rc, out = self.install("--no-systemd")
        self.assertEqual(rc, 0, out)
        text = self.env_text()
        self.assertIn("\n#VRM_STATUS_HOST=", text)
        self.assertNotIn("\nVRM_STATUS_HOST=", text)
        self.assertNotIn("status address", out)

    def test_the_host_and_the_port_are_written_down_and_the_closing_message_says_how_to_make_a_key(
        self,
    ):
        rc, out = self.install(
            "--no-systemd", "--status-host", "192.168.22.199", "--status-port", "9000"
        )
        self.assertEqual(rc, 0, out)
        text = self.env_text()
        self.assertEqual(text.count("\nVRM_STATUS_HOST=192.168.22.199\n"), 1)
        self.assertEqual(text.count("\nVRM_STATUS_PORT=9000\n"), 1)
        self.assertNotIn(
            "\n#VRM_STATUS_HOST=", text
        )  # the commented line was replaced, not copied
        self.assertIn("VRM_STATUS_HOST=192.168.22.199 VRM_STATUS_PORT=9000", out)
        self.assertIn("vrm_structure.clients", out)

    def test_an_existing_settings_file_keeps_its_lines_and_is_changed_in_place(self):
        os.makedirs(self.etc)
        with open(self.env_path(), "w") as fh:
            fh.write("VRM_MAX_CONCURRENT=2\n")
        self.assertEqual(
            self.install("--no-systemd", "--status-host", "10.0.0.5")[0], 0
        )
        self.assertEqual(
            self.env_text(), "\nVRM_MAX_CONCURRENT=2\nVRM_STATUS_HOST=10.0.0.5\n"
        )
        self.assertEqual(
            self.install(
                "--no-systemd", "--status-host", "10.0.0.6", "--status-port", "9001"
            )[0],
            0,
        )
        self.assertEqual(
            self.env_text(),
            "\nVRM_MAX_CONCURRENT=2\nVRM_STATUS_HOST=10.0.0.6\nVRM_STATUS_PORT=9001\n",
        )
        # a later run without the options changes nothing and still says where the address is
        rc, out = self.install("--no-systemd")
        self.assertEqual(rc, 0, out)
        self.assertEqual(
            self.env_text(),
            "\nVRM_MAX_CONCURRENT=2\nVRM_STATUS_HOST=10.0.0.6\nVRM_STATUS_PORT=9001\n",
        )
        self.assertIn("VRM_STATUS_HOST=10.0.0.6 VRM_STATUS_PORT=9001", out)

    def test_bad_values_are_refused_before_anything_is_done(self):
        for args in (
            ["--status-host", "a b"],
            ["--status-host", "x;y"],
            ["--status-host", "$(id)"],
            ["--status-host", "a/b"],
            ["--status-port", "abc"],
            ["--status-port", "0"],
            ["--status-port", "70000"],
        ):
            rc, out = self.install("--no-systemd", *args)
            self.assertEqual(rc, 1, (args, out))
            self.assertIn("--status-", out)
        self.assertFalse(os.path.exists(self.etc))

    def test_a_dry_run_names_the_change_and_makes_none(self):
        rc, out = self.install(
            "--dry-run",
            "--no-systemd",
            "--status-host",
            "192.168.22.199",
            "--status-port",
            "9000",
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("set VRM_STATUS_HOST=192.168.22.199", out)
        self.assertIn("set VRM_STATUS_PORT=9000", out)
        self.assertFalse(os.path.exists(self.etc))


class FolderSafety(InstallCase):
    def test_a_folder_that_is_not_ours_is_not_touched(self):
        os.makedirs(self.opt)
        keep = os.path.join(self.opt, "precious.txt")
        with open(keep, "w") as fh:
            fh.write("mine")
        for args in (["--no-systemd"], ["--uninstall", "--no-systemd"]):
            rc, out = self.install(*args)
            self.assertEqual(rc, 1, out)
            self.assertIn("was not made by this installer", out)
            self.assertTrue(os.path.exists(keep))

    def test_system_folders_are_refused(self):
        for path in ("/", "/usr", "/etc", "/var/lib"):
            p = subprocess.run(
                [
                    "bash",
                    INSTALL,
                    "--no-systemd",
                    "--from",
                    REPO,
                    "--prefix",
                    path,
                    "--state-dir",
                    self.state,
                ],
                env=self.env(),
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 1, path)
            self.assertIn("system folder", p.stdout + p.stderr)

    def test_without_systemd_nothing_is_registered_and_the_start_command_is_printed(
        self,
    ):
        rc, out = self.install("--no-systemd")
        self.assertEqual(rc, 0, out)
        self.assertFalse(any(c.startswith("systemctl") for c in self.calls()))
        self.assertFalse(any(c.startswith("useradd") for c in self.calls()))
        self.assertFalse(
            any(c.startswith("setpriv") for c in self.calls()),
            "under your own account nobody else has to run the Python",
        )
        self.assertTrue(any("selftest --spawn" in c for c in self.calls()))
        self.assertIn("not started (no systemd)", out)
        self.assertIn("vrm_structure.service", out)
        self.assertFalse(os.path.exists(self.unit))

    def test_failed_selftest_without_systemd_leaves_no_service_behind(self):
        rc, out = self.install("--no-systemd", STUB_SELFTEST_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app")))


class DownloadMode(InstallCase):
    """Run as 'curl ... | bash' would: the script is somewhere else, so the program files are downloaded."""

    def setUp(self):
        super().setUp()
        # a tar.gz like the one GitHub makes: one top folder holding the repository
        top = os.path.join(self.tmp, "make", "repo-main")
        shutil.copytree(
            REPO,
            top,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "dist", "models"),
        )
        self.tarball = os.path.join(self.tmp, "repo.tar.gz")
        with tarfile.open(self.tarball, "w:gz") as tf:
            tf.add(top, arcname="repo-main")
        with open(os.path.join(self.bin, "curl"), "w") as fh:
            fh.write(
                '#!/bin/sh\necho "curl $*" >> "$STUB_LOG"\n'
                'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\n'
                f'cp "{self.tarball}" "$out"\n'
            )
        os.chmod(os.path.join(self.bin, "curl"), 0o755)
        self.elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(self.elsewhere)
        shutil.copy(INSTALL, self.elsewhere)

    def run_downloaded(self, *args, **env):
        p = subprocess.run(
            [
                "bash",
                os.path.join(self.elsewhere, "install.sh"),
                "--no-systemd",
                "--prefix",
                self.opt,
                "--state-dir",
                self.state,
                "--etc-dir",
                self.etc,
                *args,
            ],
            env=self.env(**env),
            capture_output=True,
            text=True,
            timeout=120,
        )
        return p.returncode, p.stdout + p.stderr

    def test_the_repository_is_downloaded_and_installed(self):
        rc, out = self.run_downloaded()
        self.assertEqual(rc, 0, out)
        self.assertTrue(
            any(
                c.startswith("curl")
                and "https://codeload.github.com/cyberjaeger-coder/openwebui-vision-router-max-suite/tar.gz/main"
                in c
                for c in self.calls()
            ),
            self.calls(),
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.opt, "app", "vrm_structure", "service.py"))
        )

    def test_repo_and_ref_can_be_chosen(self):
        rc, out = self.run_downloaded("--repo", "someone/fork", "--ref", "v9.9.9")
        self.assertEqual(rc, 0, out)
        self.assertTrue(
            any(
                "https://codeload.github.com/someone/fork/tar.gz/v9.9.9" in c
                for c in self.calls()
            )
        )
        shutil.rmtree(self.opt)
        rc, out = self.run_downloaded(VRM_REPO="env/repo", VRM_REF="feature")
        self.assertEqual(rc, 0, out)
        self.assertTrue(
            any(
                "https://codeload.github.com/env/repo/tar.gz/feature" in c
                for c in self.calls()
            )
        )

    def test_a_broken_download_is_refused(self):
        with open(self.tarball, "w") as fh:
            fh.write("<html>not an archive</html>")
        rc, out = self.run_downloaded()
        self.assertEqual(rc, 1, out)
        self.assertIn("not a valid archive", out)
        self.assertFalse(os.path.exists(os.path.join(self.opt, "app")))


if __name__ == "__main__":
    unittest.main()
