"""Client keys for the Vision Service's read-only status address (see status_listener.py).

    python3 -m vrm_structure.clients add NAME            make a key for a client, keep its SHA-256, print the key ONCE
    python3 -m vrm_structure.clients add NAME --sha256 HEX
                                                         keep the SHA-256 of a key that was made elsewhere (prints nothing secret)
    python3 -m vrm_structure.clients list                names only
    python3 -m vrm_structure.clients remove NAME         the key stops working at once (the service reads the file again by itself)

The file is VRM_STATUS_CLIENTS or /etc/vrm-vision/status-clients (--file PATH). Only hashes are kept in it; a key cannot be read
back from it, so it is shown when it is made and not again. Keys are 24 random bytes (32 characters).
"""

import argparse
import os
import secrets
import sys
import tempfile
from typing import List, Optional

from .status_listener import DEFAULT_CLIENTS, NAME_OK, digest, parse_clients, _DIGEST

HEADER = (
    '# Clients of the read-only status address of the Vision Service: one "name sha256-of-key" per line.\n'
    "# Made and changed with: python3 -m vrm_structure.clients add|list|remove\n"
)


def default_path() -> str:
    return os.environ.get("VRM_STATUS_CLIENTS") or DEFAULT_CLIENTS


def _read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def _write(path: str, text: str) -> None:
    """Replace the file in one step (the service never sees half of it); mode 0644 unless it exists with another mode."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    try:
        mode = os.stat(path).st_mode & 0o777
    except FileNotFoundError:
        mode = 0o644
    fd, tmp = tempfile.mkstemp(prefix=".clients-", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def add(path: str, name: str, sha256: Optional[str] = None) -> Optional[str]:
    """Add a client. Returns the new key (None when only a hash was given). Raises ValueError for a bad or taken name."""
    if not NAME_OK.match(name):
        raise ValueError(
            "a name is 1 to 32 characters: lower-case letters, digits, dot, dash, underscore; it starts with a letter or digit"
        )
    text = _read(path)
    if name in parse_clients(text):
        raise ValueError(
            "there is a client called %s already; remove it first to give it a new key"
            % name
        )
    key = None
    if sha256 is None:
        key = secrets.token_urlsafe(24)
        sha256 = digest(key)
    elif not _DIGEST.match(sha256):
        raise ValueError("--sha256 needs 64 lower-case hex digits")
    if not text:
        text = HEADER
    elif not text.endswith("\n"):
        text += "\n"
    _write(path, text + "%s %s\n" % (name, sha256))
    return key


def remove(path: str, name: str) -> bool:
    """Take a client away. True when there was one."""
    text = _read(path)
    kept: List[str] = []
    found = False
    for line in text.splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) == 2 and parts[0] == name:
            found = True
            continue
        kept.append(line)
    if found:
        _write(path, "\n".join(kept) + ("\n" if kept else ""))
    return found


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m vrm_structure.clients", description=__doc__.split("\n")[0]
    )
    ap.add_argument(
        "--file",
        default=default_path(),
        help="the clients file (default %s)" % default_path(),
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_add = sub.add_parser("add", help="make a key for a client")
    p_add.add_argument("name")
    p_add.add_argument(
        "--sha256",
        help="keep this SHA-256 of a key made elsewhere instead of making one",
    )
    sub.add_parser("list", help="the names of the clients")
    p_rm = sub.add_parser("remove", help="take a client away")
    p_rm.add_argument("name")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "add":
            key = add(args.file, args.name, args.sha256)
            if key is None:
                print(
                    "client %s added (its key was made elsewhere; only the hash is kept here)"
                    % args.name
                )
            else:
                print(key)
                print(
                    "client %s added. The line above is its key: put it where the client reads it. It is not kept anywhere, so it is shown only now."
                    % args.name,
                    file=sys.stderr,
                )
        elif args.cmd == "list":
            for name in parse_clients(_read(args.file)):
                print(name)
        else:
            if not remove(args.file, args.name):
                print("there is no client called %s" % args.name, file=sys.stderr)
                return 1
            print("client %s removed; its key no longer works" % args.name)
    except (ValueError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
