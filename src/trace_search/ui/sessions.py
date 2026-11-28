"""Server-side sessions, login throttling, and the loopback Host/Origin check.

Session ids are ``secrets.token_urlsafe(32)`` and live only in memory. They are
never written into a URL. The audit log is not opened or initialized here.
"""

from __future__ import annotations

import hmac
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trace_search.audit import AuditLog
    from trace_search.ui.users import UserStore

IDLE_TIMEOUT_SECONDS = 30 * 60
ABSOLUTE_TIMEOUT_SECONDS = 8 * 60 * 60
FAILURE_WINDOW_SECONDS = 15 * 60
BLOCK_SECONDS = 15 * 60
MAX_FAILURES = 5
SESSION_KEY_BYTES = 32
LOGIN_TOKEN_SECONDS = 10 * 60
MAX_LOGIN_TOKENS = 256

SESSION_COOKIE = "session"
_SESSION_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_SAFE_METHODS = frozenset({"GET", "HEAD"})
_HTTP_SCHEME = "http" + "://"


@dataclass(frozen=True)
class Session:
    """One authenticated operator session."""

    session_key: str
    username: str
    role: str
    csrf_token: str
    created_at: float
    last_seen: float


def is_session_key(value: str) -> bool:
    """True for a canonical ``token_urlsafe(32)`` value."""
    return _SESSION_KEY_RE.fullmatch(value) is not None


def is_state_changing(method: str) -> bool:
    """True for every method except GET and HEAD."""
    return method not in _SAFE_METHODS


def bound_host_values(port: int) -> frozenset[str]:
    """Host headers that match this process's loopback port."""
    text = str(port)
    return frozenset(
        {
            f"127.0.0.1:{text}",
            f"localhost:{text}",
            f"[::1]:{text}",
        }
    )


def bound_origin_values(port: int) -> frozenset[str]:
    """Origins that match this process's loopback port."""
    text = str(port)
    prefix = _HTTP_SCHEME
    return frozenset(
        {
            f"{prefix}127.0.0.1:{text}",
            f"{prefix}localhost:{text}",
            f"{prefix}[::1]:{text}",
        }
    )


def host_is_bound(host_header: str | None, port: int) -> bool:
    """True only for a loopback Host naming this process's port. Missing is refused."""
    return host_header in bound_host_values(port)


def request_is_allowed(host_header: str | None, origin_header: str | None, port: int) -> bool:
    """Gate for a state-changing request: loopback Host and loopback Origin.

    A missing Origin is refused, like ``null`` and any foreign origin. The
    app's own ``fetch()`` POSTs are same-origin, so a browser always sends an
    allowed Origin for them; only non-browser clients omit it.
    """
    if not host_is_bound(host_header, port):
        return False
    if origin_header is None:
        return False
    return origin_header in bound_origin_values(port)


def csrf_matches(expected: str, provided: str | None) -> bool:
    """Constant-time CSRF compare. A missing or non-text value does not match."""
    if not isinstance(provided, str) or provided == "":
        return False
    try:
        return hmac.compare_digest(expected, provided)
    except (TypeError, ValueError):
        return False


def _cookie_attributes() -> str:
    return "HttpOnly; SameSite=Strict; Path=/"


def set_session_cookie(session_key: str) -> str:
    """Session cookie. No Secure flag: Cut 01 is loopback and has no TLS."""
    return f"{SESSION_COOKIE}={session_key}; {_cookie_attributes()}"


def clear_session_cookie() -> str:
    """Drop the session cookie. The server-side row is deleted separately."""
    return f"{SESSION_COOKIE}=; {_cookie_attributes()}; Max-Age=0"


def _cookie_pairs(header: str) -> list[tuple[str, str]]:
    """Cookie pairs in header order, split on ``;`` only.

    The name match is case-sensitive. Space and tab around ``=`` are padding.
    A comma stays inside the value. Other cookies are kept so a second
    ``session`` name is visible; their values are not interpreted.
    """
    found: list[tuple[str, str]] = []
    for part in header.split(";"):
        piece = part.strip(" \t")
        if len(piece) == 0:
            continue
        cookie_name, _separator, raw = piece.partition("=")
        found.append((cookie_name.strip(" \t"), raw.strip(" \t")))
    return found


def session_id_from_cookie(header: str | None) -> str | None:
    """Return the session cookie when that name appears once and the value is canonical.

    ``session=A; session=B`` is refused. A second ``session`` written with a
    space, tab, or comma is part of one value, and that value is not
    canonical, so it is refused too. ``Session=`` is a different name.
    Quoted and escaped values are refused. Cookies set by another localhost
    app are ignored, whatever they contain. ``session =value`` is accepted:
    the space before ``=`` is padding. Query strings are ignored.
    """
    if header is None or header == "":
        return None
    chosen = [raw for cookie_name, raw in _cookie_pairs(header) if cookie_name == SESSION_COOKIE]
    if len(chosen) != 1:
        return None
    value = chosen[0]
    if not is_session_key(value):
        return None
    return value


def _idle_expired(session: Session, now: float) -> bool:
    return now - session.last_seen >= IDLE_TIMEOUT_SECONDS


def _absolute_expired(session: Session, now: float) -> bool:
    return now - session.created_at >= ABSOLUTE_TIMEOUT_SECONDS


def _expired(session: Session, now: float) -> bool:
    return _idle_expired(session, now) or _absolute_expired(session, now)


@dataclass
class AppState:
    """Stores for one running UI process. ``port`` is the bound port."""

    users: UserStore
    audit: AuditLog
    sessions: SessionStore
    limiter: LoginLimiter
    port: int


@dataclass(frozen=True)
class UiRequest:
    """One HTTP request the route table can answer."""

    method: str
    path: str
    static_root: Path
    body: bytes = b""
    header_map: Mapping[str, str] = field(default_factory=dict)
    app: AppState | None = None
    bound_port: int | None = None


class SessionStore:
    """In-memory sessions and pre-session login tokens. Nothing is written to disk.

    Login tokens and session CSRF tokens live in separate maps, so neither is
    ever accepted in place of the other.
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = time.time if clock is None else clock
        self._sessions: dict[str, Session] = {}
        self._login_tokens: dict[str, float] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _now(self) -> float:
        return float(self._clock())

    def create(self, username: str, role: str) -> Session:
        """Open a new session. The id is not derived from any request value."""
        with self._lock:
            now = self._now()
            session_key = secrets.token_urlsafe(SESSION_KEY_BYTES)
            csrf_token = secrets.token_urlsafe(SESSION_KEY_BYTES)
            session = Session(
                session_key=session_key,
                username=username,
                role=role,
                csrf_token=csrf_token,
                created_at=now,
                last_seen=now,
            )
            self._sessions[session_key] = session
            return session

    def resolve(self, session_key: str | None, *, touch: bool) -> Session | None:
        """Return a live session. Expired rows are deleted."""
        if session_key is None or not is_session_key(session_key):
            return None
        with self._lock:
            session = self._sessions.get(session_key)
            if session is None:
                return None
            now = self._now()
            if _expired(session, now):
                del self._sessions[session_key]
                return None
            if not touch:
                return session
            refreshed = replace(session, last_seen=now)
            self._sessions[session_key] = refreshed
            return refreshed

    def touch(self, session_key: str) -> None:
        """Slide the idle window for a session that is still live."""
        self.resolve(session_key, touch=True)

    def invalidate(self, session_key: str | None) -> None:
        """Forget a session. A second call is a no-op."""
        if session_key is None:
            return
        with self._lock:
            self._sessions.pop(session_key, None)

    def _drop_stale_login_tokens(self, now: float) -> None:
        stale = [
            token
            for token, issued in self._login_tokens.items()
            if now - issued >= LOGIN_TOKEN_SECONDS
        ]
        for token in stale:
            del self._login_tokens[token]

    def issue_login_token(self) -> str:
        """Mint a single-use login token for ``GET /login``. The oldest is evicted at the cap."""
        with self._lock:
            now = self._now()
            self._drop_stale_login_tokens(now)
            while len(self._login_tokens) >= MAX_LOGIN_TOKENS:
                del self._login_tokens[next(iter(self._login_tokens))]
            token = secrets.token_urlsafe(SESSION_KEY_BYTES)
            self._login_tokens[token] = now
            return token

    def consume_login_token(self, provided: str | None) -> bool:
        """Spend a live login token. Every value is compared with ``csrf_matches``."""
        if not isinstance(provided, str) or provided == "":
            return False
        with self._lock:
            self._drop_stale_login_tokens(self._now())
            for token in list(self._login_tokens):
                if csrf_matches(token, provided):
                    del self._login_tokens[token]
                    return True
        return False


class LoginLimiter:
    """Five failures per username per 15 minutes, then a 15-minute block."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = time.time if clock is None else clock
        self._failures: dict[str, list[float]] = {}
        self._blocked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def _now(self) -> float:
        return float(self._clock())

    def decide(self, username: str, authenticated: bool) -> str:
        """Return ``ok``, ``invalid``, or ``blocked``.

        A successful password does not clear an active block. When there is
        no block, a success drops the remembered failures for that username.
        """
        with self._lock:
            now = self._now()
            if self._is_blocked(username, now):
                return "blocked"
            if not authenticated:
                self._record_failure(username, now)
                return "invalid"
            self._failures.pop(username, None)
            return "ok"

    def _is_blocked(self, username: str, now: float) -> bool:
        until = self._blocked_until.get(username)
        if until is None:
            return False
        if now < until:
            return True
        self._blocked_until.pop(username, None)
        return False

    def _record_failure(self, username: str, now: float) -> None:
        window = FAILURE_WINDOW_SECONDS
        kept = [stamp for stamp in self._failures.get(username, []) if now - stamp < window]
        kept.append(now)
        self._failures[username] = kept
        if len(kept) >= MAX_FAILURES:
            self._blocked_until[username] = now + BLOCK_SECONDS
