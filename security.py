"""
security.py
------------
Centralizes every security control for the API so there is exactly one
place to audit:

  - Password hashing (bcrypt via passlib, never plaintext, never reversible)
  - JWT issuance/verification (short-lived access tokens + refresh tokens,
    HS256 signed with a secret that MUST come from the environment)
  - Strict Pydantic input validation with hard bounds on every numeric
    field (defense against malformed/adversarial payloads and injection)
  - API-key hashing for service-to-service auth
  - Structured, tamper-evident audit logging (hash-chained log lines)

Design principles applied throughout:
  - Fail closed: any missing/invalid config raises at startup, not at
    request time.
  - No secrets in source control: everything sensitive is read from env
    vars, see .env.example.
  - Least privilege: role-based access (analyst vs admin) enforced on
    every protected route, not just at the UI layer.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from passlib.context import CryptContext
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Configuration (read from environment; see .env.example)
# ---------------------------------------------------------------------------
JWT_SECRET = os.environ.get("SENTINELAI_JWT_SECRET")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("SENTINELAI_ACCESS_TOKEN_MINUTES", "15"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.environ.get("SENTINELAI_REFRESH_TOKEN_DAYS", "7"))

if not JWT_SECRET:
    # Fail closed. Never fall back to a hardcoded default secret in code --
    # that is one of the most common real-world API breach root causes.
    raise RuntimeError(
        "SENTINELAI_JWT_SECRET is not set. Generate one with: "
        "python -c \"import secrets; print(secrets.token_urlsafe(64))\" "
        "and put it in your .env file (see .env.example). Refusing to start."
    )

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ---------------------------------------------------------------------------
# Password / API key hashing
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def hash_api_key(api_key: str) -> str:
    """API keys are hashed with SHA-256 for fast lookup (they are already
    high-entropy random tokens, so a slow KDF like bcrypt is unnecessary
    and would hurt legitimate request latency)."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def generate_api_key() -> str:
    return f"sk_{secrets.token_urlsafe(32)}"


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
def create_access_token(subject: str, role: str, extra_claims: dict | None = None) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
        "type": "access",
        "jti": secrets.token_hex(8),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token(subject: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
        "type": "refresh",
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


class TokenError(Exception):
    pass


def decode_token(token: str, expected_type: str = "access") -> dict:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise TokenError("Token has expired")
    except jwt.InvalidTokenError:
        raise TokenError("Invalid token")
    if payload.get("type") != expected_type:
        raise TokenError(f"Expected a {expected_type} token")
    return payload


# ---------------------------------------------------------------------------
# Strict input validation for prediction requests
# ---------------------------------------------------------------------------
class TrafficRecord(BaseModel):
    """Every bound below is a deliberate security control, not just a type
    hint: it prevents oversized/negative/out-of-range values from ever
    reaching the ML pipeline or being logged verbatim (defense in depth
    against injection, resource-exhaustion, and adversarial-input attacks).
    """
    model_config = {"extra": "forbid"}  # reject unknown fields outright

    duration: float = Field(ge=0, le=1_000_000)
    src_bytes: float = Field(ge=0, le=1_000_000_000)
    dst_bytes: float = Field(ge=0, le=1_000_000_000)
    wrong_fragment: float = Field(ge=0, le=100)
    urgent: float = Field(ge=0, le=100)
    hot: float = Field(ge=0, le=100)
    num_failed_logins: float = Field(ge=0, le=100)
    logged_in: int = Field(ge=0, le=1)
    num_compromised: float = Field(ge=0, le=1000)
    count: float = Field(ge=0, le=100_000)
    srv_count: float = Field(ge=0, le=100_000)
    serror_rate: float = Field(ge=0, le=1)
    srv_serror_rate: float = Field(ge=0, le=1)
    rerror_rate: float = Field(ge=0, le=1)
    srv_rerror_rate: float = Field(ge=0, le=1)
    same_srv_rate: float = Field(ge=0, le=1)
    diff_srv_rate: float = Field(ge=0, le=1)
    dst_host_count: float = Field(ge=0, le=100_000)
    dst_host_srv_count: float = Field(ge=0, le=100_000)
    dst_host_same_srv_rate: float = Field(ge=0, le=1)
    dst_host_diff_srv_rate: float = Field(ge=0, le=1)
    dst_host_serror_rate: float = Field(ge=0, le=1)
    protocol_type: str
    service: str
    flag: str

    @field_validator("protocol_type")
    @classmethod
    def _valid_protocol(cls, v: str) -> str:
        allowed = {"tcp", "udp", "icmp"}
        if v not in allowed:
            raise ValueError(f"protocol_type must be one of {allowed}")
        return v

    @field_validator("flag")
    @classmethod
    def _valid_flag(cls, v: str) -> str:
        allowed = {"SF", "S0", "REJ", "RSTR", "SH"}
        if v not in allowed:
            raise ValueError(f"flag must be one of {allowed}")
        return v

    @field_validator("service")
    @classmethod
    def _valid_service(cls, v: str) -> str:
        allowed = {"http", "ftp", "smtp", "ssh", "dns", "https", "telnet", "other"}
        if v not in allowed:
            raise ValueError(f"service must be one of {allowed}")
        return v


class LoginRequest(BaseModel):
    model_config = {"extra": "forbid"}
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=256)


class RefreshRequest(BaseModel):
    model_config = {"extra": "forbid"}
    refresh_token: str = Field(min_length=10, max_length=2048)


# ---------------------------------------------------------------------------
# Tamper-evident audit logging (hash-chained: each line embeds the hash of
# the previous line, so retroactively editing/deleting an entry breaks the
# chain and is detectable -- similar in spirit to an append-only ledger).
# ---------------------------------------------------------------------------
class AuditLogger:
    def __init__(self, log_path: str = "logs/audit.log"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if not os.path.exists(log_path):
            with open(log_path, "w") as f:
                f.write("")

    def _last_hash(self) -> str:
        try:
            with open(self.log_path, "rb") as f:
                lines = f.readlines()
            if not lines:
                return "0" * 64
            last_line = lines[-1].decode().strip()
            return last_line.split("|")[-1]
        except FileNotFoundError:
            return "0" * 64

    def log(self, actor: str, action: str, detail: str = "", ip: str = "unknown") -> None:
        prev_hash = self._last_hash()
        timestamp = datetime.now(timezone.utc).isoformat()
        body = f"{timestamp}|{actor}|{ip}|{action}|{detail}|{prev_hash}"
        entry_hash = hashlib.sha256(body.encode()).hexdigest()
        with open(self.log_path, "a") as f:
            f.write(f"{body}|{entry_hash}\n")

    def verify_chain(self) -> bool:
        """Walks the log and confirms no entry has been tampered with."""
        prev_hash = "0" * 64
        try:
            with open(self.log_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    *body_parts, stored_hash = line.split("|")
                    body = "|".join(body_parts)
                    if body.split("|")[-1] != prev_hash:
                        return False
                    if hashlib.sha256(body.encode()).hexdigest() != stored_hash:
                        return False
                    prev_hash = stored_hash
        except FileNotFoundError:
            return True
        return True


audit_logger = AuditLogger()
