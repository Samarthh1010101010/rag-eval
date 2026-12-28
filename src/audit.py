"""
Append-only audit trail in SQLite. Each event stores the hash of the one before it,
so editing or removing an earlier row is detectable with verify(). It does not
detect truncation of the newest rows; that needs the last hash stored elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: str = "audit.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("""CREATE TABLE IF NOT EXISTS events(
            seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, request_id TEXT,
            kind TEXT, payload TEXT, prev_hash TEXT, hash TEXT)""")
        self.db.commit()

    @staticmethod
    def _hash(prev, ts, request_id, kind, payload) -> str:
        return hashlib.sha256(json.dumps([prev, ts, request_id, kind, payload]).encode()).hexdigest()

    def append(self, kind: str, data: dict, request_id: str | None = None) -> str:
        request_id = request_id or uuid.uuid4().hex
        payload = json.dumps(data, sort_keys=True)
        ts = datetime.now(timezone.utc).isoformat()
        with self.lock, self.db:
            row = self.db.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            prev = row[0] if row else GENESIS
            self.db.execute(
                "INSERT INTO events(ts,request_id,kind,payload,prev_hash,hash) VALUES(?,?,?,?,?,?)",
                (ts, request_id, kind, payload, prev, self._hash(prev, ts, request_id, kind, payload)))
        return request_id

    def events(self, kind: str | None = None) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT request_id,kind,payload FROM events ORDER BY seq").fetchall()
        return [{"request_id": r, "kind": k, "data": json.loads(p)}
                for r, k, p in rows if kind in (None, k)]

    def pending_reviews(self) -> list[dict]:
        done = {e["request_id"] for e in self.events("review")}
        return [e for e in self.events("answer")
                if e["data"]["status"] == "needs_review" and e["request_id"] not in done]

    def verify(self) -> bool:
        with self.lock:
            rows = self.db.execute(
                "SELECT ts,request_id,kind,payload,prev_hash,hash FROM events ORDER BY seq").fetchall()
        prev = GENESIS
        for ts, rid, kind, payload, prev_hash, digest in rows:
            if prev_hash != prev or digest != self._hash(prev, ts, rid, kind, payload):
                return False
            prev = digest
        return True
