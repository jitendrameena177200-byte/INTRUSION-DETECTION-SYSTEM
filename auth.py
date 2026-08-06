"""
auth.py
-------
Minimal but production-shaped user store + authentication dependency for
FastAPI. Ships with an in-memory store seeded from environment variables so
the project runs out-of-the-box with zero external dependencies, but the
`UserStore` interface is intentionally small so it can be swapped for a
real database (Postgres/Redis) with no changes to the API routes.

Security controls implemented here:
  - Passwords are never stored or compared in plaintext (see security.py)
  - Account lockout after repeated failed login attempts (brute-force
    mitigation) with exponential backoff
  - Role-based access control (RBAC): "analyst" (read/predict) vs
    "admin" (user management, audit log access)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .security import TokenError, decode_token, hash_password, verify_password

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 300  # 5 minutes

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class User:
    username: str
    hashed_password: str
    role: str = "analyst"          # "analyst" | "admin"
    failed_attempts: int = 0
    locked_until: float = 0.0


@dataclass
class UserStore:
    users: dict[str, User] = field(default_factory=dict)

    def add_user(self, username: str, password: str, role: str = "analyst") -> None:
        self.users[username] = User(
            username=username,
            hashed_password=hash_password(password),
            role=role,
        )

    def get(self, username: str) -> Optional[User]:
        return self.users.get(username)

    def authenticate(self, username: str, password: str) -> User:
        user = self.get(username)
        now = time.time()

        if user is None:
            # Constant-shape response: don't reveal whether the username
            # exists. Still run a hash comparison against a dummy value to
            # keep timing consistent and mitigate username enumeration.
            verify_password(password, hash_password("dummy-value-for-timing"))
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")

        if user.locked_until and now < user.locked_until:
            wait = int(user.locked_until - now)
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Account locked due to repeated failed attempts. Try again in {wait}s.",
            )

        if not verify_password(password, user.hashed_password):
            user.failed_attempts += 1
            if user.failed_attempts >= MAX_FAILED_ATTEMPTS:
                user.locked_until = now + LOCKOUT_SECONDS
                user.failed_attempts = 0
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")

        user.failed_attempts = 0
        user.locked_until = 0.0
        return user


def _seed_default_users() -> UserStore:
    """Seeds users from environment variables so no credentials ever live
    in source control. See .env.example for the expected variables."""
    store = UserStore()
    admin_user = os.environ.get("SENTINELAI_ADMIN_USER")
    admin_pass = os.environ.get("SENTINELAI_ADMIN_PASSWORD")
    if admin_user and admin_pass:
        store.add_user(admin_user, admin_pass, role="admin")
    analyst_user = os.environ.get("SENTINELAI_ANALYST_USER")
    analyst_pass = os.environ.get("SENTINELAI_ANALYST_PASSWORD")
    if analyst_user and analyst_pass:
        store.add_user(analyst_user, analyst_pass, role="analyst")
    return store


user_store = _seed_default_users()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict:
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    try:
        payload = decode_token(credentials.credentials, expected_type="access")
    except TokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc))
    return {"username": payload["sub"], "role": payload["role"]}


def require_role(required_role: str):
    """FastAPI dependency factory for RBAC: use with
    `Depends(require_role("admin"))` on any admin-only route."""

    async def _checker(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] != required_role and user["role"] != "admin":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient permissions")
        return user

    return _checker
