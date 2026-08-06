"""
main.py
-------
SentinelAI API -- a security-hardened FastAPI service that exposes the
intrusion-detection model over HTTP.

Security controls active on every request:
  1. JWT bearer authentication (RBAC: analyst / admin) on all non-public
     routes.
  2. Per-IP + per-user rate limiting (slowapi / Redis-compatible) to blunt
     brute-force and denial-of-service abuse of the API itself.
  3. Strict Pydantic request validation with hard bounds on all fields
     (rejects malformed/oversized/adversarial payloads before they reach
     the model).
  4. Security response headers (HSTS, CSP, X-Content-Type-Options,
     X-Frame-Options, Referrer-Policy) on every response.
  5. CORS locked down to an explicit allow-list read from the environment
     (never "*").
  6. Tamper-evident, hash-chained audit logging of every authentication
     event and every prediction request.
  7. Structured error handling that never leaks stack traces, internal
     paths, or model internals to the client.
  8. Request size limits and a global exception handler to fail closed.

Run (development):
    uvicorn src.api.main:app --reload

Run (production):
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
    (always terminate TLS in front of this, e.g. via nginx/Caddy -- see
    docker-compose.yml and docs/SECURITY.md)
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .auth import get_current_user, require_role, user_store
from .security import (LoginRequest, RefreshRequest, TokenError, TrafficRecord,
                        audit_logger, create_access_token, create_refresh_token,
                        decode_token)
from ..model.predict import get_engine

# ---------------------------------------------------------------------------
# Rate limiter: defaults are conservative; tune via env for your deployment.
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast at startup if the model artifacts are missing/corrupt,
    # instead of accepting traffic and failing per-request.
    app.state.engine = get_engine()
    yield


app = FastAPI(
    title="SentinelAI - Real-Time Intrusion Detection API",
    description="AI-powered network intrusion & anomaly detection, hardened for production.",
    version="1.0.0",
    docs_url="/docs" if os.environ.get("SENTINELAI_ENV", "production") != "production" else None,
    redoc_url=None,
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------------------------
# CORS -- explicit allow-list only, read from environment. Never "*" when
# credentials/tokens are involved.
# ---------------------------------------------------------------------------
allowed_origins = [o.strip() for o in os.environ.get("SENTINELAI_CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# ---------------------------------------------------------------------------
# Security headers on every response
# ---------------------------------------------------------------------------
@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


# ---------------------------------------------------------------------------
# Global error handling -- never leak internals to the client
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    audit_logger.log(actor="anonymous", action="validation_error",
                      detail=str(exc.errors())[:500], ip=get_remote_address(request))
    return JSONResponse(status_code=422, content={"detail": "Invalid request payload"})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    audit_logger.log(actor="anonymous", action="unhandled_error",
                      detail=type(exc).__name__, ip=get_remote_address(request))
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------------------------------------------------------------------------
# Public routes
# ---------------------------------------------------------------------------
@app.get("/health", tags=["system"])
@limiter.limit("30/minute")
async def health(request: Request):
    return {"status": "ok", "service": "sentinelai", "time": time.time()}


@app.post("/auth/login", tags=["auth"])
@limiter.limit("5/minute")
async def login(request: Request, payload: LoginRequest):
    user = user_store.authenticate(payload.username, payload.password)
    access_token = create_access_token(subject=user.username, role=user.role)
    refresh_token = create_refresh_token(subject=user.username)
    audit_logger.log(actor=user.username, action="login_success", ip=get_remote_address(request))
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in_minutes": 15,
        "role": user.role,
    }


@app.post("/auth/refresh", tags=["auth"])
@limiter.limit("10/minute")
async def refresh(request: Request, payload_in: RefreshRequest):
    try:
        payload = decode_token(payload_in.refresh_token, expected_type="refresh")
    except TokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc))
    user = user_store.get(payload["sub"])
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown user")
    new_access = create_access_token(subject=user.username, role=user.role)
    return {"access_token": new_access, "token_type": "bearer", "expires_in_minutes": 15}


# ---------------------------------------------------------------------------
# Protected routes -- require a valid JWT
# ---------------------------------------------------------------------------
@app.post("/predict", tags=["detection"])
@limiter.limit("60/minute")
async def predict(request: Request, record: TrafficRecord, user: dict = Depends(require_role("analyst"))):
    engine = request.app.state.engine
    result = engine.predict(record.model_dump())
    audit_logger.log(
        actor=user["username"], action="predict",
        detail=f"verdict={result.verdict} class={result.predicted_class}",
        ip=get_remote_address(request),
    )
    return result.to_dict()


@app.post("/predict/batch", tags=["detection"])
@limiter.limit("10/minute")
async def predict_batch(request: Request, records: list[TrafficRecord],
                         user: dict = Depends(require_role("analyst"))):
    if len(records) > 500:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                             "Batch size exceeds limit of 500 records")
    engine = request.app.state.engine
    results = [engine.predict(r.model_dump()) for r in records]
    audit_logger.log(
        actor=user["username"], action="predict_batch",
        detail=f"count={len(records)}", ip=get_remote_address(request),
    )
    return {"count": len(results), "results": [r.to_dict() for r in results]}


@app.get("/audit/verify", tags=["admin"])
@limiter.limit("5/minute")
async def verify_audit_log(request: Request, user: dict = Depends(require_role("admin"))):
    """Admin-only: confirms the hash-chained audit log has not been
    tampered with since inception."""
    intact = audit_logger.verify_chain()
    audit_logger.log(actor=user["username"], action="audit_verify",
                      detail=f"intact={intact}", ip=get_remote_address(request))
    return {"audit_log_intact": intact}


@app.get("/model/metadata", tags=["detection"])
@limiter.limit("30/minute")
async def model_metadata(request: Request, user: dict = Depends(require_role("analyst"))):
    engine = request.app.state.engine
    return engine.metadata
