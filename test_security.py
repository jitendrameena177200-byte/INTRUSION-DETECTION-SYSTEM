"""
Requires: pip install -r requirements.txt (passlib, pydantic, PyJWT)
Run: pytest tests/test_security.py -v
"""
import tempfile
import time

import pytest
from pydantic import ValidationError

from src.api.security import (AuditLogger, TokenError, TrafficRecord,
                                create_access_token, create_refresh_token,
                                decode_token, hash_password, verify_password)


def test_password_hash_is_not_plaintext():
    hashed = hash_password("SuperSecret123!")
    assert hashed != "SuperSecret123!"
    assert verify_password("SuperSecret123!", hashed)
    assert not verify_password("WrongPassword", hashed)


def test_same_password_produces_different_hashes():
    # bcrypt uses a random salt per hash -- this defends against rainbow
    # table attacks even if two users pick the same password.
    h1 = hash_password("password123")
    h2 = hash_password("password123")
    assert h1 != h2


def test_access_token_round_trip():
    token = create_access_token(subject="alice", role="analyst")
    payload = decode_token(token, expected_type="access")
    assert payload["sub"] == "alice"
    assert payload["role"] == "analyst"


def test_refresh_token_rejected_as_access_token():
    refresh = create_refresh_token(subject="alice")
    with pytest.raises(TokenError):
        decode_token(refresh, expected_type="access")


def test_tampered_token_is_rejected():
    token = create_access_token(subject="alice", role="analyst")
    tampered = token[:-3] + "xyz"
    with pytest.raises(TokenError):
        decode_token(tampered, expected_type="access")


def test_traffic_record_rejects_unknown_fields():
    base = dict(
        duration=1, src_bytes=1, dst_bytes=1, wrong_fragment=0, urgent=0, hot=0,
        num_failed_logins=0, logged_in=1, num_compromised=0, count=1, srv_count=1,
        serror_rate=0, srv_serror_rate=0, rerror_rate=0, srv_rerror_rate=0,
        same_srv_rate=1, diff_srv_rate=0, dst_host_count=1, dst_host_srv_count=1,
        dst_host_same_srv_rate=1, dst_host_diff_srv_rate=0, dst_host_serror_rate=0,
        protocol_type="tcp", service="http", flag="SF",
    )
    TrafficRecord(**base)  # should not raise
    with pytest.raises(ValidationError):
        TrafficRecord(**{**base, "malicious_injected_field": "'; DROP TABLE users;--"})


def test_traffic_record_rejects_out_of_range_values():
    base = dict(
        duration=1, src_bytes=1, dst_bytes=1, wrong_fragment=0, urgent=0, hot=0,
        num_failed_logins=0, logged_in=1, num_compromised=0, count=1, srv_count=1,
        serror_rate=0, srv_serror_rate=0, rerror_rate=0, srv_rerror_rate=0,
        same_srv_rate=1, diff_srv_rate=0, dst_host_count=1, dst_host_srv_count=1,
        dst_host_same_srv_rate=1, dst_host_diff_srv_rate=0, dst_host_serror_rate=0,
        protocol_type="tcp", service="http", flag="SF",
    )
    with pytest.raises(ValidationError):
        TrafficRecord(**{**base, "serror_rate": 5.0})  # out of [0,1]
    with pytest.raises(ValidationError):
        TrafficRecord(**{**base, "protocol_type": "not-a-real-protocol"})


def test_audit_log_chain_detects_tampering():
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as f:
        path = f.name
    logger = AuditLogger(log_path=path)
    logger.log(actor="alice", action="login_success", ip="127.0.0.1")
    logger.log(actor="alice", action="predict", detail="verdict=normal", ip="127.0.0.1")
    assert logger.verify_chain() is True

    # Tamper with the log file directly, bypassing the logger
    with open(path) as fh:
        lines = fh.readlines()
    lines[0] = lines[0].replace("login_success", "login_success_TAMPERED")
    with open(path, "w") as fh:
        fh.writelines(lines)

    assert logger.verify_chain() is False
