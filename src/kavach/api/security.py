"""HTTP hardening for the gateway itself: headers, body limits, rate limits, auth.

A security product must not be the weakest link, so the API applies:
strict security headers (CSP, nosniff, frame-deny, no-referrer), request-body
size limits, a per-client sliding-window rate limit, and constant-time API-key
comparison. All of it is pure ASGI / stdlib - no extra dependencies.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Header, HTTPException, Request, status
from pydantic import SecretStr
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Swagger UI assets for /docs. The CSP below allows this one CDN folder, not the whole host.
SWAGGER_UI_CDN = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/"


def content_security_policy(*, script_src: str = "'self'", style_src: str = "'self'") -> str:
    """The gateway's CSP. Only the script and style sources may be widened, per route."""
    return (
        f"default-src 'self'; script-src {script_src}; style-src {style_src}; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'self'; object-src 'none'"
    )


def swagger_ui_csp(html: str) -> str:
    """CSP for the Swagger UI page: its CDN assets plus its own inline scripts, by hash.

    Hashing the exact inline bootstrap script (instead of ``'unsafe-inline'``)
    means no other inline script could run on the page, even if one got in.
    """
    hashes = " ".join(
        f"'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}'"
        for script in (chunk.partition("</script>")[0] for chunk in html.split("<script>")[1:])
    )
    return content_security_policy(
        script_src=f"'self' {SWAGGER_UI_CDN} {hashes}", style_src=f"'self' {SWAGGER_UI_CDN}"
    )


SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"content-security-policy", content_security_policy().encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=()"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"strict-transport-security", b"max-age=31536000; includeSubDomains"),
)


class SecurityHeadersMiddleware:
    """Adds security headers to every HTTP response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers.extend(h for h in SECURITY_HEADERS if h[0] not in present)
                if scope["path"].startswith("/v1/"):
                    headers.append((b"cache-control", b"no-store"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodySizeLimitMiddleware:
    """Rejects request bodies larger than ``max_bytes`` (declared or streamed)."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name == b"content-length" and value.isdigit() and int(value) > self.max_bytes:
                await _reject(send, status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "request too large")
                return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "request too large"
                    )
            return message

        await self.app(scope, limited_receive, send)


async def _reject(send: Send, code: int, detail: str) -> None:
    body = ('{"detail":"' + detail + '"}').encode()
    await send(
        {
            "type": "http.response.start",
            "status": code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class RateLimiter:
    """Thread-safe sliding-window limiter keyed by client identity."""

    def __init__(self, per_minute: int, time_fn: Callable[[], float] = time.monotonic) -> None:
        self.per_minute = per_minute
        self._now = time_fn
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """Record a hit for ``key``; return ``False`` if the limit is exceeded."""
        now = self._now()
        with self._lock:
            window = self._hits.setdefault(key, deque())
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) >= self.per_minute:
                return False
            window.append(now)
            if len(self._hits) > 10_000:  # bound memory under key-spraying attacks
                self._evict(now)
            return True

    def _evict(self, now: float) -> None:
        stale = [k for k, w in self._hits.items() if not w or now - w[-1] >= 60.0]
        for key in stale:
            del self._hits[key]


def client_key(request: Request, api_key: str | None) -> str:
    """Identify a client by (hashed) API key, else by its network address."""
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
    host = request.client.host if request.client else "unknown"
    return "ip:" + host


def make_auth_dependency(keys: list[SecretStr]) -> Callable[[str | None], None]:
    """Build a FastAPI dependency enforcing ``X-API-Key`` when keys are configured."""
    secrets_ = [k.get_secret_value().encode() for k in keys]

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not secrets_:
            return
        supplied = (x_api_key or "").encode()
        if not any(hmac.compare_digest(supplied, s) for s in secrets_):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    return require_api_key
