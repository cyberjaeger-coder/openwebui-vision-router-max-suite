"""Offline tests of install.sh: the real script runs in a temporary folder with stand-ins for uv, systemctl, useradd and
the other commands that touch the system. They check what is installed where, the order of the steps, and that a failed
self-test puts everything back (fresh install and update). Nothing is downloaded and nothing outside the temp folder
changes. The tests that use the systemd path need root (they stub systemctl), the others do not.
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
    # uv: "venv ... DIR" makes DIR/bin/python (a stand-in that logs and answers the selftest), "pip" does nothing
    "uv": """#!/bin/sh
echo "uv $*" >> "$STUB_LOG"
case "$1" in
  venv)
    for last; do :; done
    mkdir -p "$last/bin"
    cat > "$last/bin/python" <<'PY'
#!/bin/sh
echo "python $*" >> "$STUB_LOG"
case "$*" in
  *vrm_structure.selftest*) exit "${STUB_SELFTEST_RC:-0}" ;;
  *vrm_structure.fetch_models*) mkdir -p "$VRM_OCR_MODELS"; : > "$VRM_OCR_MODELS/stub-model"; exit 0 ;;
esac
exit 0
PY
    chmod +x "$last/bin/python" ;;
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
        env.update(extra)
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
        self.assertFalse(os.path.exists(self.unit))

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
