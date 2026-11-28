"""AC-15: logged-out 401 on every protected route, role checks, and the B-114 gates.

The sweeps iterate ``ROUTES`` rather than a hand-written list, so a new route is
covered the moment it is added. The B-114 tests run over a live loopback server
and pin three gates: a loopback ``Host`` on every request, a loopback
``Origin`` on every state-changing request, and a single-use login CSRF token.
"""

from __future__ import annotations

import http.client
import json
import re
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.ui.test_sessions import EPOCH, World
from trace_search.ui.routes import ROUTES, Route, UiRequest, UiResponse, dispatch
from trace_search.ui.server import STATIC_DIR, make_server
from trace_search.ui.users import UserStore

pytest_plugins = ["tests.ui.test_sessions"]

_PASSWORD = "access-secret-value"
_WRONG = "access-wrong-value"
_ALLOWED_PUBLIC = frozenset({("GET", "/login"), ("POST", "/login"), ("GET", "/static/*")})
_FORBIDDEN_WORDS = ("share", "token", "public")
_TOKEN_RE = re.compile(rb'<main data-csrf="([A-Za-z0-9_-]{43})">')
_SECURITY = {
    "content-security-policy": "default-src 'self'",
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}
_FORBIDDEN_BODY = {"error": "forbidden"}


# --- helpers ---------------------------------------------------------------


def _protected() -> list[Route]:
    return [route for route in ROUTES if route.auth != "public"]


def _concrete_path(route: Route) -> str:
    return "/static/app.css" if route.path_pattern == "/static/*" else route.path_pattern


def _public_violations(routes: tuple[Route, ...]) -> list[tuple[str, str]]:
    return [
        (route.method, route.path_pattern)
        for route in routes
        if route.auth == "public" and (route.method, route.path_pattern) not in _ALLOWED_PUBLIC
    ]


def _loopback(world: World) -> str:
    return f"127.0.0.1:{world.app.port}"


def _origin(world: World) -> str:
    return "http" + f"://127.0.0.1:{world.app.port}"


def _call(
    world: World,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> UiResponse:
    return dispatch(UiRequest(method, path, STATIC_DIR, body, headers or {}, world.app))


def _page_token(response: UiResponse) -> str:
    found = _TOKEN_RE.search(response.body)
    assert found is not None, "GET /login did not issue a login token"
    return found.group(1).decode("ascii")


def _fresh_token(world: World) -> str:
    page = _call(world, "GET", "/login", {"host": _loopback(world)})
    assert page.status == 200
    return _page_token(page)


def _login_body(username: str, password: str) -> bytes:
    return json.dumps({"username": username, "password": password}).encode("utf-8")


def _post_login(
    world: World,
    username: str,
    password: str,
    *,
    token: str | None,
    origin: str | None = "",
) -> UiResponse:
    headers = {"host": _loopback(world)}
    if origin == "":
        headers["origin"] = _origin(world)
    elif origin is not None:
        headers["origin"] = origin
    if token is not None:
        headers["x-csrf-token"] = token
    return _call(world, "POST", "/login", headers, _login_body(username, password))


def _set_cookie(response: UiResponse) -> str | None:
    found = [value for key, value in response.header_pairs if key == "Set-Cookie"]
    return found[0] if found else None


def _session_of(response: UiResponse) -> tuple[str, str]:
    header = _set_cookie(response)
    assert header is not None
    key = header.split(";", 1)[0].split("=", 1)[1]
    csrf = json.loads(response.body)["csrf_token"]
    return key, csrf


def _signed_in(world: World, username: str) -> tuple[str, str]:
    response = _post_login(world, username, _PASSWORD, token=_fresh_token(world))
    assert response.status == 200
    return _session_of(response)


def _assert_refused_quietly(world: World, response: UiResponse, audit_before: int) -> None:
    assert response.status == 403
    assert json.loads(response.body) == _FORBIDDEN_BODY
    assert _set_cookie(response) is None
    assert len(world.log.read_all()) == audit_before
    assert len(world.app.sessions) == 0
    assert world.app.limiter._failures == {}


@contextmanager
def _serving(world: World) -> Iterator[int]:
    httpd = make_server(0, app_state=world.app)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(httpd.server_address[1])
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _http(
    port: int,
    method: str,
    path: str,
    *,
    host: str | None,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, http.client.HTTPMessage, bytes]:
    """One request. ``host=None`` sends no Host header at all."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    if host is not None:
        conn.putheader("Host", host)
    for key, value in (headers or {}).items():
        conn.putheader(key, value)
    if body is not None:
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders()
    if body:
        conn.send(body)
    response = conn.getresponse()
    payload = response.read()
    status = response.status
    reply_headers = response.headers
    conn.close()
    return status, reply_headers, payload


def _assert_security_headers(headers: http.client.HTTPMessage) -> None:
    for key, value in _SECURITY.items():
        assert headers.get(key) == value


# --- AC-15: route table and logged-out sweep -------------------------------


def test_only_the_three_public_routes_exist() -> None:
    assert _public_violations(ROUTES) == []
    public = {(route.method, route.path_pattern) for route in ROUTES if route.auth == "public"}
    assert public == _ALLOWED_PUBLIC


def test_planted_public_data_route_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    def _leak(_request: UiRequest) -> UiResponse:
        return UiResponse(200, b'{"tracks":[1]}', "application/json", True)

    planted = (*ROUTES, Route("GET", "/api/tracks", _leak, "public"))
    assert _public_violations(planted) == [("GET", "/api/tracks")]
    monkeypatch.setattr("trace_search.ui.routes.ROUTES", planted)
    leaked = dispatch(UiRequest("GET", "/api/tracks", STATIC_DIR))
    assert leaked.status == 200  # the planted route really does leak; the guard above catches it


def test_no_route_path_names_share_token_or_public() -> None:
    for route in ROUTES:
        lowered = route.path_pattern.lower()
        for word in _FORBIDDEN_WORDS:
            assert word not in lowered, route.path_pattern


def test_protected_set_covers_search_route_clip_export_and_both_methods() -> None:
    paths = {route.path_pattern for route in _protected()}
    assert {"/search", "/route", "/clip", "/export"} <= paths
    methods = {route.method for route in _protected()}
    assert {"GET", "POST"} <= methods


def test_every_protected_route_is_401_logged_out_over_http(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-15 sweep from ``ROUTES``; writes and prints the JSON report for the PR body."""
    statuses: dict[str, int] = {}
    with _serving(world) as port:
        host = f"127.0.0.1:{port}"
        origin = "http" + f"://{host}"
        for route in _protected():
            path = _concrete_path(route)
            extra = {} if route.method in {"GET", "HEAD"} else {"Origin": origin}
            status, headers, body = _http(port, route.method, path, host=host, headers=extra)
            statuses[f"{route.method} {path}"] = status
            assert status == 401, (route.method, path)
            assert json.loads(body) == {"error": "unauthorized"}
            assert headers.get("cache-control") == "no-store"
            _assert_security_headers(headers)
            other = "POST" if route.method == "GET" else "GET"
            extra = {"Origin": origin} if other == "POST" else {}
            other_status, _h, other_body = _http(port, other, path, host=host, headers=extra)
            assert other_status in {401, 404}, (other, path)
            assert json.loads(other_body)["error"] in {"unauthorized", "not_found"}
    report = {
        "criterion": "AC-15",
        "routes": [
            {"method": route.method, "path": route.path_pattern, "auth": route.auth}
            for route in ROUTES
        ],
        "status_logged_out": statuses,
    }
    out = tmp_path / "ac15_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    with capsys.disabled():
        print("\nAC-15 report:\n" + out.read_text(encoding="utf-8"))
    assert all(status == 401 for status in report["status_logged_out"].values())
    assert len(statuses) == len(_protected())


def test_forged_and_malformed_cookies_get_401_on_every_protected_route(world: World) -> None:
    forged = secrets.token_urlsafe(32)
    cookies = (f"session={forged}", "session=", "session", "session=not-a-key", "theme=dark")
    for route in _protected():
        for cookie in cookies:
            headers = {"host": _loopback(world), "origin": _origin(world), "cookie": cookie}
            headers["x-csrf-token"] = forged
            response = _call(world, route.method, route.path_pattern, headers)
            assert response.status == 401, (route.method, route.path_pattern, cookie)
            assert json.loads(response.body) == {"error": "unauthorized"}


@pytest.mark.parametrize("advance", [30 * 60, 8 * 60 * 60])
def test_expired_cookie_gets_401(world: World, advance: int) -> None:
    world.add("ada", "operator", _PASSWORD)
    key, csrf = _signed_in(world, "ada")
    base = {"host": _loopback(world), "origin": _origin(world), "cookie": f"session={key}"}
    assert _call(world, "GET", "/search", base).status == 501
    world.clock.current = EPOCH + advance
    for route in _protected():
        headers = {**base, "x-csrf-token": csrf}
        response = _call(world, route.method, route.path_pattern, headers)
        assert response.status == 401, (route.method, route.path_pattern)


def test_operator_on_admin_route_gets_403_and_admin_passes(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    world.add("bea", "admin", _PASSWORD)
    op_key, op_csrf = _signed_in(world, "ada")
    ad_key, ad_csrf = _signed_in(world, "bea")
    admin_routes = [route for route in ROUTES if route.auth == "admin"]
    assert admin_routes
    for route in admin_routes:
        common = {"host": _loopback(world), "origin": _origin(world)}
        operator = _call(
            world,
            route.method,
            route.path_pattern,
            {**common, "cookie": f"session={op_key}", "x-csrf-token": op_csrf},
        )
        assert operator.status == 403
        assert json.loads(operator.body) == _FORBIDDEN_BODY
        admin = _call(
            world,
            route.method,
            route.path_pattern,
            {**common, "cookie": f"session={ad_key}", "x-csrf-token": ad_csrf},
        )
        assert admin.status == 501


# --- B-114 (a): loopback Host on every request -----------------------------


_FOREIGN_HOSTS = ("evil.example:{port}", "127.0.0.1", "127.0.0.1:1", "localhost.:{port}")


@pytest.mark.parametrize("host", [*_FOREIGN_HOSTS, None])
def test_foreign_or_missing_host_gets_403_on_every_method(world: World, host: str | None) -> None:
    world.add("ada", "operator", _PASSWORD)
    with _serving(world) as port:
        sent = None if host is None else host.format(port=port)
        cases = (
            ("GET", "/login", None),
            ("GET", "/static/app.css", None),
            ("GET", "/static/app.js", None),
            ("HEAD", "/login", None),
            ("HEAD", "/static/app.css", None),
            ("GET", "/no-such", None),
            ("OPTIONS", "/login", None),
            ("POST", "/login", _login_body("ada", _PASSWORD)),
        )
        for method, path, body in cases:
            extra = {"Origin": "http" + f"://127.0.0.1:{port}"} if method == "POST" else {}
            status, headers, payload = _http(
                port, method, path, host=sent, headers=extra, body=body
            )
            assert status == 403, (method, path, sent)
            _assert_security_headers(headers)
            assert headers.get("set-cookie") is None
            assert b"<form" not in payload
            assert b"font-family" not in payload
            assert b"use strict" not in payload
            if method == "HEAD":
                assert payload == b""
            else:
                assert json.loads(payload) == _FORBIDDEN_BODY
    assert world.app.sessions._login_tokens == {}
    assert world.log.read_all() == []


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "[::1]:{port}"])
def test_loopback_host_still_gets_the_page_and_static_files(world: World, host: str) -> None:
    with _serving(world) as port:
        sent = host.format(port=port)
        page, page_headers, page_body = _http(port, "GET", "/login", host=sent)
        css, _css_headers, css_body = _http(port, "GET", "/static/app.css", host=sent)
    assert page == 200
    assert b"<form" in page_body
    _assert_security_headers(page_headers)
    assert css == 200
    assert b"font-family" in css_body


def test_host_check_runs_before_routing_at_dispatch(world: World) -> None:
    for method in ("GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
        for path in ("/login", "/static/app.css", "/no-such"):
            refused = _call(world, method, path, {"host": "evil.example:9"})
            assert refused.status == 403, (method, path)
            assert json.loads(refused.body) == _FORBIDDEN_BODY
            missing = _call(world, method, path, {})
            assert missing.status == 403, (method, path)


def test_host_check_uses_the_bound_port_without_app_state() -> None:
    """A skeleton server with no stores still refuses a foreign Host."""
    httpd = make_server(0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(httpd.server_address[1])
        bad, _bh, bad_body = _http(port, "GET", "/login", host="evil.example")
        good, _gh, good_body = _http(port, "GET", "/login", host=f"127.0.0.1:{port}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert bad == 403
    assert b"<form" not in bad_body
    assert good == 200
    assert b"<form" in good_body


# --- B-114 (b): Origin required on state-changing requests -----------------


@pytest.mark.parametrize("origin", [None, "null", ""])
@pytest.mark.parametrize("password", [_PASSWORD, _WRONG])
def test_login_without_a_loopback_origin_is_refused_quietly(
    world: World, monkeypatch: pytest.MonkeyPatch, origin: str | None, password: str
) -> None:
    world.add("ada", "operator", _PASSWORD)
    token = _fresh_token(world)
    calls = {"count": 0}
    real = UserStore.authenticate

    def _counting(self: UserStore, username: str, secret: str) -> bool:
        calls["count"] += 1
        return real(self, username, secret)

    monkeypatch.setattr(UserStore, "authenticate", _counting)
    headers = {"host": _loopback(world), "x-csrf-token": token}
    if origin is not None:
        headers["origin"] = origin
    response = _call(world, "POST", "/login", headers, _login_body("ada", password))
    _assert_refused_quietly(world, response, 0)
    assert calls["count"] == 0


def test_login_without_origin_over_http_gets_403_and_no_cookie(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    with _serving(world) as port:
        host = f"127.0.0.1:{port}"
        _s, _h, page = _http(port, "GET", "/login", host=host)
        token = _TOKEN_RE.search(page)
        assert token is not None
        status, headers, body = _http(
            port,
            "POST",
            "/login",
            host=host,
            headers={"X-CSRF-Token": token.group(1).decode("ascii")},
            body=_login_body("ada", _PASSWORD),
        )
    assert status == 403
    assert headers.get("set-cookie") is None
    assert json.loads(body) == _FORBIDDEN_BODY
    assert world.log.read_all() == []
    assert len(world.app.sessions) == 0
    assert world.app.limiter._failures == {}


def test_logout_without_origin_is_refused_and_the_session_survives(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    key, csrf = _signed_in(world, "ada")
    base = {"host": _loopback(world), "cookie": f"session={key}", "x-csrf-token": csrf}
    for origin in (None, "null", "http://evil.example"):
        headers = dict(base)
        if origin is not None:
            headers["origin"] = origin
        refused = _call(world, "POST", "/logout", headers)
        assert refused.status == 403
        assert _set_cookie(refused) is None
        assert world.app.sessions.resolve(key, touch=False) is not None
    allowed = _call(world, "POST", "/logout", {**base, "origin": _origin(world)})
    assert allowed.status == 200
    assert world.app.sessions.resolve(key, touch=False) is None


def test_every_state_changing_route_needs_origin(world: World) -> None:
    world.add("bea", "admin", _PASSWORD)
    key, csrf = _signed_in(world, "bea")
    for route in ROUTES:
        if route.method in {"GET", "HEAD"}:
            continue
        headers = {"host": _loopback(world), "cookie": f"session={key}", "x-csrf-token": csrf}
        response = _call(world, route.method, route.path_pattern, headers)
        assert response.status == 403, route.path_pattern
        assert json.loads(response.body) == _FORBIDDEN_BODY
    assert world.app.sessions.resolve(key, touch=False) is not None


# --- B-114 (c): single-use login CSRF token --------------------------------


def test_login_page_carries_a_token_without_inline_script(world: World) -> None:
    page = _call(world, "GET", "/login", {"host": _loopback(world)})
    assert page.status == 200
    assert page.api is True  # the page holds a token, so it is never cached
    token = _page_token(page)
    assert len(token) == 43
    assert page.body.count(b"<script") == 1
    assert b'<script src="/static/app.js"></script>' in page.body
    second = _page_token(_call(world, "GET", "/login", {"host": _loopback(world)}))
    assert second != token


@pytest.mark.parametrize("html", [b"<main></main>", b'<main data-csrf=""><p data-csrf=""></p>'])
def test_login_page_without_exactly_one_token_slot_is_not_served(
    world: World, tmp_path: Path, html: bytes
) -> None:
    root = tmp_path / "static"
    root.mkdir()
    (root / "login.html").write_bytes(html)
    request = UiRequest("GET", "/login", root, b"", {"host": _loopback(world)}, world.app)
    response = dispatch(request)
    assert response.status == 404
    assert world.app.sessions._login_tokens == {}


def test_skeleton_login_page_has_an_empty_slot_and_no_token() -> None:
    page = dispatch(UiRequest("GET", "/login", STATIC_DIR))
    assert page.status == 200
    assert b'<main data-csrf="">' in page.body
    assert page.api is False


@pytest.mark.parametrize("token", [None, "", "wrong", "x" * 43])
def test_login_without_a_valid_token_is_refused_before_parsing(
    world: World, monkeypatch: pytest.MonkeyPatch, token: str | None
) -> None:
    world.add("ada", "operator", _PASSWORD)
    _fresh_token(world)

    def _boom(_body: bytes) -> None:
        raise AssertionError("parse_login_body reached")

    monkeypatch.setattr("trace_search.ui.pages.login.parse_login_body", _boom)
    response = _post_login(world, "ada", _PASSWORD, token=token)
    _assert_refused_quietly(world, response, 0)


def test_fresh_token_signs_in_once_and_reuse_is_refused(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    token = _fresh_token(world)
    first = _post_login(world, "ada", _PASSWORD, token=token)
    assert first.status == 200
    assert _set_cookie(first) is not None
    audit_after_first = len(world.log.read_all())
    assert audit_after_first == 1
    reused = _post_login(world, "ada", _PASSWORD, token=token)
    assert reused.status == 403
    assert _set_cookie(reused) is None
    assert len(world.log.read_all()) == audit_after_first
    assert len(world.app.sessions) == 1


def test_token_is_spent_by_a_failed_attempt(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    token = _fresh_token(world)
    assert _post_login(world, "ada", _WRONG, token=token).status == 401
    assert _post_login(world, "ada", _PASSWORD, token=token).status == 403
    assert len(world.app.sessions) == 0


def test_login_and_session_tokens_are_not_interchangeable(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    key, session_csrf = _signed_in(world, "ada")
    as_login = _post_login(world, "ada", _PASSWORD, token=session_csrf)
    assert as_login.status == 403
    login_token = _fresh_token(world)
    as_session = _call(
        world,
        "POST",
        "/logout",
        {
            "host": _loopback(world),
            "origin": _origin(world),
            "cookie": f"session={key}",
            "x-csrf-token": login_token,
        },
    )
    assert as_session.status == 403
    assert world.app.sessions.resolve(key, touch=False) is not None
    assert _post_login(world, "ada", _PASSWORD, token=login_token).status == 200


def test_login_token_expires(world: World) -> None:
    from trace_search.ui.sessions import LOGIN_TOKEN_SECONDS

    assert LOGIN_TOKEN_SECONDS == 10 * 60
    world.add("ada", "operator", _PASSWORD)
    stale = _fresh_token(world)
    world.clock.current = EPOCH + LOGIN_TOKEN_SECONDS
    assert _post_login(world, "ada", _PASSWORD, token=stale).status == 403
    edge = _fresh_token(world)
    world.clock.current += LOGIN_TOKEN_SECONDS - 1
    assert _post_login(world, "ada", _PASSWORD, token=edge).status == 200


def test_login_tokens_are_capped_oldest_first(world: World) -> None:
    from trace_search.ui.sessions import MAX_LOGIN_TOKENS

    assert MAX_LOGIN_TOKENS == 256
    world.add("ada", "operator", _PASSWORD)
    oldest = _fresh_token(world)
    survivor = _fresh_token(world)
    for _ in range(MAX_LOGIN_TOKENS - 1):
        _fresh_token(world)
    assert len(world.app.sessions._login_tokens) == MAX_LOGIN_TOKENS
    assert _post_login(world, "ada", _PASSWORD, token=oldest).status == 403
    assert _post_login(world, "ada", _PASSWORD, token=survivor).status == 200


# --- B1: a cross-site GET /login must not mint or evict login tokens -------


def _login_with(world: World, fetch_site: str | None) -> UiResponse:
    headers = {"host": _loopback(world)}
    if fetch_site is not None:
        headers["sec-fetch-site"] = fetch_site
    return _call(world, "GET", "/login", headers)


@pytest.mark.parametrize("fetch_site", ["cross-site", "same-site", "", "bogus", "Same-Origin"])
def test_cross_site_login_page_is_403_and_mints_no_token(world: World, fetch_site: str) -> None:
    kept = _fresh_token(world)
    before = dict(world.app.sessions._login_tokens)
    response = _login_with(world, fetch_site)
    assert response.status == 403
    assert b"data-csrf" not in response.body
    assert world.app.sessions._login_tokens == before
    assert kept in world.app.sessions._login_tokens


@pytest.mark.parametrize("fetch_site", ["same-origin", "none", None])
def test_same_origin_navigation_and_clients_without_the_header_still_get_a_token(
    world: World, fetch_site: str | None
) -> None:
    response = _login_with(world, fetch_site)
    assert response.status == 200
    assert _page_token(response) in world.app.sessions._login_tokens
    assert len(world.app.sessions._login_tokens) == 1


def test_live_token_survives_256_cross_site_gets(world: World) -> None:
    from trace_search.ui.sessions import MAX_LOGIN_TOKENS

    world.add("ada", "operator", _PASSWORD)
    victim = _fresh_token(world)
    for _ in range(MAX_LOGIN_TOKENS):
        assert _login_with(world, "cross-site").status == 403
    assert list(world.app.sessions._login_tokens) == [victim]
    assert _post_login(world, "ada", _PASSWORD, token=victim).status == 200


def test_cross_site_flood_over_http_cannot_flush_a_login_token(world: World) -> None:
    from trace_search.ui.sessions import MAX_LOGIN_TOKENS

    world.add("ada", "operator", _PASSWORD)
    with _serving(world) as port:
        host = f"127.0.0.1:{port}"
        origin = "http" + f"://{host}"
        _s, _h, page = _http(port, "GET", "/login", host=host)
        victim = _TOKEN_RE.search(page)
        assert victim is not None
        for _ in range(MAX_LOGIN_TOKENS):
            status, _h, body = _http(
                port, "GET", "/login", host=host, headers={"Sec-Fetch-Site": "cross-site"}
            )
            assert status == 403
            assert b"data-csrf" not in body
        assert len(world.app.sessions._login_tokens) == 1
        signed_in, _h, _b = _http(
            port,
            "POST",
            "/login",
            host=host,
            headers={
                "Origin": origin,
                "Content-Type": "application/json",
                "X-CSRF-Token": victim.group(1).decode("ascii"),
            },
            body=_login_body("ada", _PASSWORD),
        )
        assert signed_in == 200


def test_duplicate_fetch_site_headers_over_http_fail_closed(world: World) -> None:
    with _serving(world) as port:
        host = f"127.0.0.1:{port}"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/login", skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host)
        conn.putheader("Sec-Fetch-Site", "same-origin")
        conn.putheader("Sec-Fetch-Site", "same-origin")
        conn.endheaders()
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.status == 403
    assert world.app.sessions._login_tokens == {}


@pytest.mark.parametrize(
    "mangle",
    [
        lambda t: "x" + t,
        lambda t: t + "x",
        lambda t: t[1:],
        lambda t: t[:-1],
        lambda t: t[: len(t) // 2],
        lambda t: t + t,
    ],
    ids=["prefix", "suffix", "drop-first", "truncated", "half", "doubled"],
)
def test_prefixed_truncated_or_suffixed_login_token_is_refused_and_not_spent(
    world: World, mangle: Callable[[str], str]
) -> None:
    world.add("ada", "operator", _PASSWORD)
    token = _fresh_token(world)
    refused = _post_login(world, "ada", _PASSWORD, token=mangle(token))
    assert refused.status == 403
    assert _set_cookie(refused) is None
    assert len(world.app.sessions) == 0
    assert world.app.sessions.consume_login_token(mangle(token)) is False
    assert token in world.app.sessions._login_tokens
    assert _post_login(world, "ada", _PASSWORD, token=token).status == 200


def test_browser_flow_over_http_uses_the_page_token(world: World) -> None:
    world.add("ada", "operator", _PASSWORD)
    with _serving(world) as port:
        host = f"127.0.0.1:{port}"
        origin = "http" + f"://{host}"
        _s, page_headers, page = _http(port, "GET", "/login", host=host)
        assert page_headers.get("cache-control") == "no-store"
        found = _TOKEN_RE.search(page)
        assert found is not None
        token = found.group(1).decode("ascii")
        missing, _mh, _mb = _http(
            port,
            "POST",
            "/login",
            host=host,
            headers={"Origin": origin},
            body=_login_body("ada", _PASSWORD),
        )
        assert missing == 403
        ok, ok_headers, _ob = _http(
            port,
            "POST",
            "/login",
            host=host,
            headers={"Origin": origin, "X-CSRF-Token": token},
            body=_login_body("ada", _PASSWORD),
        )
        assert ok == 200
        assert ok_headers.get("set-cookie") is not None
        again, _ah, _ab = _http(
            port,
            "POST",
            "/login",
            host=host,
            headers={"Origin": origin, "X-CSRF-Token": token},
            body=_login_body("ada", _PASSWORD),
        )
        assert again == 403


def test_app_js_sends_the_page_token_on_sign_in() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    sign_in = script[script.index("function sendSignIn") : script.index("function sendSignOut")]
    assert '"X-CSRF-Token"' in sign_in
    assert 'getAttribute("data-csrf")' in script
    assert 'fetch("/login"' in script


def _js_function(script: str, func: str, until: str) -> str:
    start = script.index(f"function {func}(")
    return script[start : script.index(until, start)]


def test_app_js_refreshes_the_login_token_after_a_refused_sign_in() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    sign_in = _js_function(script, "sendSignIn", "function sendSignOut")
    success, refused, failed = sign_in.partition("}).catch(function () {")
    assert failed != ""
    # Success keeps the session token and does not fetch a login token.
    assert "refreshLoginToken();" not in success[: success.index("return;")]
    # The refused branch (after the "sign-in refused" status) refreshes ...
    after_refusal = success[success.index('status.textContent = "sign-in refused"') :]
    assert after_refusal.count("refreshLoginToken();") == 1
    # ... and so does a network failure.
    assert 'status.textContent = "sign-in refused"' in failed
    assert failed.count("refreshLoginToken();") == 1
    assert refused == "}).catch(function () {"


def test_app_js_refreshes_the_login_token_only_after_a_successful_sign_out() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    sign_out = script[script.index("function sendSignOut") :]
    assert sign_out.count("refreshLoginToken();") == 1
    guarded = sign_out[sign_out.index("if (response.ok) {") :]
    assert guarded.index("refreshLoginToken();") < guarded.index("}")


def test_app_js_refresh_reads_a_fresh_token_from_the_sign_in_page() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    refresh = _js_function(script, "refreshLoginToken", "function sendSignIn")
    assert 'fetch("/login", { credentials: "same-origin" })' in refresh
    assert 'parseFromString(html, "text/html")' in refresh
    assert 'fresh.getAttribute("data-csrf")' in refresh
    assert 'setPageToken("")' in refresh
    assert script.count("refreshLoginToken();") == 3
