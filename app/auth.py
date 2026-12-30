"""
Accounts, sessions and rate limits, all in one SQLite file.

Passwords are stored as salted scrypt hashes. Session tokens are random; only
their SHA-256 is stored, so a leaked database does not contain usable logins.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass

ROLES = ("user", "reviewer")
SESSION_SECONDS = 12 * 3600
DAY = 24 * 3600


@dataclass(frozen=True)
class Session:
    name: str
    role: str                        # guest | user | reviewer


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthStore:
    def __init__(self, path: str = "auth.db", clock=time.time):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.clock = clock
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS users("
                            "name TEXT PRIMARY KEY, salt BLOB, hash BLOB, role TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS sessions("
                            "token TEXT PRIMARY KEY, name TEXT, role TEXT, expires REAL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS hits(bucket TEXT, ts REAL)")
            self.db.execute("CREATE INDEX IF NOT EXISTS hits_by_bucket ON hits(bucket, ts)")

    def add_user(self, name: str, password: str, role: str = "user") -> None:
        name = name.strip().lower()
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if not name or name.startswith("guest-"):
            raise ValueError("invalid user name")
        if len(password) < 10:
            raise ValueError("use at least 10 characters for the password")
        salt = secrets.token_bytes(16)
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO users VALUES(?,?,?,?)",
                            (name, salt, _scrypt(password, salt), role))
            # a password reset or role change must end existing logins
            self.db.execute("DELETE FROM sessions WHERE name=?", (name,))

    def login(self, name: str, password: str) -> str | None:
        name = name.strip().lower()
        with self.lock:
            row = self.db.execute("SELECT salt,hash,role FROM users WHERE name=?", (name,)).fetchone()
        salt, expected, role = row or (b"\0" * 16, b"", "")
        # hash even for unknown names, so timing does not reveal which names exist
        ok = hmac.compare_digest(_scrypt(password, salt), expected)
        return self._start(name, role) if ok else None

    def guest(self) -> str:
        return self._start(f"guest-{secrets.token_hex(8)}", "guest")

    def _start(self, name: str, role: str) -> str:
        token, now = secrets.token_urlsafe(32), self.clock()
        with self.lock, self.db:
            self.db.execute("DELETE FROM sessions WHERE expires<?", (now,))
            self.db.execute("INSERT INTO sessions VALUES(?,?,?,?)",
                            (_digest(token), name, role, now + SESSION_SECONDS))
        return token

    def session(self, token: str) -> Session | None:
        with self.lock:
            row = self.db.execute("SELECT name,role FROM sessions WHERE token=? AND expires>=?",
                                  (_digest(token), self.clock())).fetchone()
        return Session(*row) if row else None

    def logout(self, token: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM sessions WHERE token=?", (_digest(token),))

    def allow(self, *limits: tuple[str, int, float]) -> bool:
        """
        Sliding-window limits, given as (bucket, max hits, window in seconds).
        A hit is recorded only when every limit has room, so a refused request
        does not use up the shared daily budget.
        """
        now = self.clock()
        with self.lock, self.db:
            self.db.execute("DELETE FROM hits WHERE ts<?", (now - DAY,))
            for bucket, most, window in limits:
                used = self.db.execute("SELECT COUNT(*) FROM hits WHERE bucket=? AND ts>?",
                                       (bucket, now - window)).fetchone()[0]
                if used >= most:
                    return False
            self.db.executemany("INSERT INTO hits VALUES(?,?)", [(b, now) for b, _, _ in limits])
        return True
