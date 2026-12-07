"""FastAPI application: the Kavach gateway HTTP API.

Run locally::

    uvicorn kavach.api.app:create_app --factory --port 8080

Every decision is logged as one structured JSON line (shown in the hosting
platform's log stream). Logs never contain the raw text - only a
SHA-256 prefix, length, action, risk and rule ids - so the audit trail itself
cannot leak user data.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, Response

from kavach import __version__
from kavach.api.schemas import (
    HARD_MAX_CHARS,
    ContextItemOut,
    ContextRequest,
    HardenRequest,
    HardenResponse,
    Health,
    QuotaOut,
    ScanInputRequest,
    ScanOutputRequest,
    VerdictOut,
)
from kavach.api.security import (
    SWAGGER_UI_CDN,
    BodySizeLimitMiddleware,
    RateLimiter,
    SecurityHeadersMiddleware,
    client_key,
    make_auth_dependency,
    swagger_ui_csp,
)
from kavach.config import Settings, get_settings
from kavach.output.guards import new_canary
from kavach.pipeline import Firewall, InputTooLargeError
from kavach.prompt import harden_system_prompt
from kavach.quota import QuotaBudget, limits_from_catalog
from kavach.regex import ENGINE
from kavach.types import Direction, Verdict
from kavach.wiring import build_judge

audit_log = logging.getLogger("kavach.audit")


def _audit(kind: str, text: str, verdict: Verdict) -> None:
    audit_log.info(
        json.dumps(
            {
                "event": "kavach.decision",
                "kind": kind,
                "sha256_prefix": hashlib.sha256(text.encode()).hexdigest()[:16],
                "chars": len(text),
                "action": verdict.action.value,
                "risk": verdict.risk_score,
                "rules": sorted({s.rule_id for s in verdict.signals}),
                "owasp": list(verdict.owasp),
                "latency_ms": verdict.latency_ms,
            }
        )
    )


def create_app(
    settings: Settings | None = None,
    firewall: Firewall | None = None,
    quota: QuotaBudget | None = None,
) -> FastAPI:
    """Application factory (dependencies are injectable for tests)."""
    settings = settings or get_settings()
    if quota is None:
        quota = QuotaBudget(
            limits_from_catalog(settings.load_models()), state_file=settings.quota_state_file
        )
    if firewall is None:
        judge = build_judge(settings, quota)  # None unless live LLM calls are configured
        firewall = Firewall(settings, escalators=[judge] if judge else ())
    limiter = RateLimiter(settings.rate_limit_per_minute)
    require_api_key = make_auth_dependency(settings.api_keys)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not settings.api_keys:
            audit_log.warning("KAVACH_API_KEYS is empty: /v1 endpoints are unauthenticated")
        yield
        quota.flush()

    app = FastAPI(
        title="Kavach LLM Firewall",
        version=__version__,
        description="Protects LLM apps from prompt injection, jailbreaks and data leaks.",
        lifespan=lifespan,
        docs_url=None,  # served below with a page-specific CSP
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=HARD_MAX_CHARS * 4 + 4096)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type", "x-api-key"],
        )

    def rate_limit(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
        if not limiter.allow(client_key(request, x_api_key)):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")

    guarded = [Depends(rate_limit), Depends(require_api_key)]

    @app.exception_handler(InputTooLargeError)
    async def _too_large(_: Request, exc: InputTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    # The strict default CSP blocks Swagger UI (CDN assets + an inline bootstrap
    # script), so /docs sets its own CSP; the middleware keeps a route's own CSP.
    docs_html = bytes(
        get_swagger_ui_html(
            openapi_url="/openapi.json",
            title=f"{app.title} - Swagger UI",
            swagger_js_url=f"{SWAGGER_UI_CDN}swagger-ui-bundle.js",
            swagger_css_url=f"{SWAGGER_UI_CDN}swagger-ui.css",
            swagger_favicon_url="data:,",  # no third-party favicon request
        ).body
    ).decode()
    docs_headers = {"content-security-policy": swagger_ui_csp(docs_html)}

    @app.get("/docs", include_in_schema=False)
    async def docs() -> HTMLResponse:
        return HTMLResponse(docs_html, headers=docs_headers)

    # Hosting platforms (e.g. SnapDeploy) may health-check "/", so it must answer 2xx.
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {"service": "kavach", "docs": "/docs", "health": "/healthz"}

    # Browsers request /favicon.ico on every visit; answer "no icon" instead of 404.
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204, headers={"cache-control": "public, max-age=86400"})

    @app.get("/healthz", response_model=Health)
    async def health() -> Health:
        return Health(
            status="ok", version=__version__, regex_engine=ENGINE, live_llm=settings.live_llm
        )

    @app.post("/v1/scan/input", response_model=VerdictOut, dependencies=guarded)
    async def scan_input(body: ScanInputRequest) -> VerdictOut:
        verdict = await firewall.inspect_input(body.text, Direction(body.direction))
        _audit(body.direction, body.text, verdict)
        return VerdictOut.of(verdict)

    @app.post("/v1/scan/output", response_model=VerdictOut, dependencies=guarded)
    async def scan_output(body: ScanOutputRequest) -> VerdictOut:
        verdict = firewall.inspect_output(
            body.text, system_prompt=body.system_prompt, canary=body.canary
        )
        _audit("output", body.text, verdict)
        return VerdictOut.of(verdict)

    @app.post("/v1/context", response_model=list[ContextItemOut], dependencies=guarded)
    async def scan_context(body: ContextRequest) -> list[ContextItemOut]:
        docs = [(d.source, d.text) for d in body.documents]
        results = await firewall.inspect_context(docs)
        out = []
        for (source, text), result in zip(docs, results, strict=True):
            _audit("context", text, result.verdict)
            out.append(
                ContextItemOut(
                    source=source,
                    verdict=VerdictOut.of(result.verdict),
                    spotlighted=result.spotlighted,
                )
            )
        return out

    @app.post("/v1/prompt/harden", response_model=HardenResponse, dependencies=guarded)
    async def harden(body: HardenRequest) -> HardenResponse:
        hardened = harden_system_prompt(body.system_prompt, new_canary())
        return HardenResponse(hardened_prompt=hardened.text, canary=hardened.canary)

    @app.get("/v1/quota", response_model=list[QuotaOut], dependencies=guarded)
    async def quota_status() -> list[QuotaOut]:
        return [QuotaOut.of(q) for q in quota.snapshot()]

    return app
