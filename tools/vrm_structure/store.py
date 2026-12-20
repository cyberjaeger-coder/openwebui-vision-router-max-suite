"""A small store for finished analyses that survives restarts (SQLite), with a memory-only fallback.

The Vision Service keeps one entry per (picture, vision model, question): the analysis block the filter would
otherwise have to make again after every restart of Open WebUI. Only complete analyses are stored (the caller
decides); entries expire after a while and the oldest are dropped when there are too many.

Privacy: an entry holds the vision model's description of the picture and the text found in it. The file is
created for its owner only (mode 0600) in a private directory. VRM_CACHE=off keeps everything in memory instead.
"""

import json
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

log = logging.getLogger("vrm_structure")


class BlockStore:
    def __init__(
        self,
        path: Optional[str],
        max_entries: int = 3000,
        ttl_s: float = 30 * 86400,
    ):
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = float(ttl_s)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._mem: "OrderedDict[str, tuple]" = (
            OrderedDict()
        )  # used when there is no file
        self._db: Optional[sqlite3.Connection] = None
        self.path = path
        if path:
            try:
                self._open(path)
            except (
                Exception
            ) as e:  # unwritable directory, damaged file ...: keep working without a file
                log.warning(
                    "vrm-vision: analysis store unavailable (%s); keeping analyses in memory only",
                    type(e).__name__,
                )
                self._db = None

    def _open(self, path: str) -> None:
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        db.execute(
            "CREATE TABLE IF NOT EXISTS blocks (key TEXT PRIMARY KEY, ts REAL NOT NULL, block TEXT NOT NULL)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS blocks_ts ON blocks (ts)")
        db.commit()
        self._db = db

    @property
    def persistent(self) -> bool:
        return self._db is not None

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ts, text = None, None
            if self._db is not None:
                row = self._db.execute(
                    "SELECT ts, block FROM blocks WHERE key = ?", (key,)
                ).fetchone()
                if row:
                    ts, text = row
            elif key in self._mem:
                ts, text = self._mem[key]
            if ts is None:
                self.misses += 1
                return None
            if time.time() - float(ts) > self.ttl_s:
                self._delete(key)
                self.misses += 1
                return None
            try:
                block = json.loads(text)
            except ValueError:  # a damaged entry is a miss
                self._delete(key)
                self.misses += 1
                return None
            self.hits += 1
            return block if isinstance(block, dict) else None

    def put(self, key: str, block: Dict[str, Any]) -> None:
        text = json.dumps(block, ensure_ascii=False)
        now = time.time()
        with self._lock:
            if self._db is not None:
                self._db.execute(
                    "INSERT OR REPLACE INTO blocks (key, ts, block) VALUES (?, ?, ?)",
                    (key, now, text),
                )
                self._db.execute(
                    "DELETE FROM blocks WHERE key NOT IN (SELECT key FROM blocks ORDER BY ts DESC LIMIT ?)",
                    (self.max_entries,),
                )
                self._db.commit()
            else:
                self._mem[key] = (now, text)
                self._mem.move_to_end(key)
                while len(self._mem) > self.max_entries:
                    self._mem.popitem(last=False)

    def _delete(self, key: str) -> None:
        if self._db is not None:
            self._db.execute("DELETE FROM blocks WHERE key = ?", (key,))
            self._db.commit()
        else:
            self._mem.pop(key, None)

    def count(self) -> int:
        with self._lock:
            if self._db is not None:
                return int(
                    self._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
                )
            return len(self._mem)

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
