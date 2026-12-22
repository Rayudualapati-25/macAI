"""Decides which requests reach the API.

Any website open in a browser can send requests to this Mac, so the API answers only to its own
host names (which stops DNS rebinding) and only with the token from the terminal (which stops
forged requests). The token travels in a header, which other websites cannot set.
"""
from __future__ import annotations

import secrets
import time
from collections import deque
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.envelope import failure

TOKEN_HEADER = "x-personal-ai-token"
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
MAX_BODY_BYTES = 64_000
REQUESTS_PER_MINUTE = 600
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


class RateLimiter:
    def __init__(self, per_minute: int = REQUESTS_PER_MINUTE):
        self._per_minute = per_minute
        self._times: deque[float] = deque()

    def allow(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        while self._times and now - self._times[0] >= 60:
            self._times.popleft()
        if len(self._times) >= self._per_minute:
            return False
        self._times.append(now)
        return True


def _host_name(headers: Headers) -> str | None:
    try:
        return urlsplit(f"//{headers.get('host', '')}").hostname
    except ValueError:
        return None


def _sender(headers: Headers, authorized: bool) -> str:
    """Browsers add Sec-Fetch-Site themselves, so a website cannot pretend to be the dashboard."""
    if authorized:
        return "token"
    return "website" if headers.get("sec-fetch-site") in ("cross-site", "same-site") else "page"


def _body_is_small(headers: Headers) -> bool:
    length = headers.get("content-length", "")
    return length.isascii() and length.isdigit() and int(length) <= MAX_BODY_BYTES


class Guard:
    def __init__(self, app: ASGIApp, *, token: str):
        self._app = app
        self._token = token.encode()
        # Separate limits, so that other websites cannot use up the allowance of the real page.
        self._limiters = {sender: RateLimiter(REQUESTS_PER_MINUTE) for sender in ("token", "page", "website")}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            raise RuntimeError("Only HTTP is supported.")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(SECURITY_HEADERS)
            await send(message)

        await (self._refusal(scope) or self._app)(scope, receive, send_with_headers)

    def _refusal(self, scope: Scope) -> Response | None:
        headers = Headers(scope=scope)
        if _host_name(headers) not in ALLOWED_HOSTS:
            return failure(400, "Unknown host name.")
        authorized = secrets.compare_digest(headers.get(TOKEN_HEADER, "").encode("utf-8", "replace"), self._token)
        if not self._limiters[_sender(headers, authorized)].allow():
            return failure(429, "Too many requests. Wait a minute.")
        if scope["path"].startswith("/api") and not authorized:
            return failure(401, "Open the dashboard with the link printed in the terminal.")
        if scope["method"] not in ("GET", "HEAD") and not _body_is_small(headers):
            return failure(413, "The request is too large.")
        return None
