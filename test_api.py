"""
Requires: pip install -r requirements.txt (fastapi, httpx, slowapi, ...)
Run: pytest tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)

VALID_RECORD = {
    "duration": 1.2, "src_bytes": 250, "dst_bytes": 400, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
    "num_compromised": 0, "count": 5, "srv_count": 5, "serror_rate": 0.0,
    "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "dst_host_count": 10,
    "dst_host_srv_count": 10, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0, "dst_host_serror_rate": 0.0,
    "protocol_type": "tcp", "service": "http", "flag": "SF",
}


def test_health_is_public():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_requires_auth():
    resp = client.post("/predict", json=VALID_RECORD)
    assert resp.status_code == 401


def test_login_with_bad_credentials_fails():
    resp = client.post("/auth/login", json={"username": "nobody", "password": "wrongpassword"})
    assert resp.status_code == 401


def test_login_and_predict_flow():
    login_resp = client.post("/auth/login", json={
        "username": "test_analyst", "password": "Another-Str0ng-Pass!",
    })
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    predict_resp = client.post(
        "/predict", json=VALID_RECORD,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert predict_resp.status_code == 200
    body = predict_resp.json()
    assert body["verdict"] in {"normal", "attack", "anomaly"}
    assert body["latency_ms"] < 1000


def test_analyst_cannot_access_admin_route():
    login_resp = client.post("/auth/login", json={
        "username": "test_analyst", "password": "Another-Str0ng-Pass!",
    })
    token = login_resp.json()["access_token"]
    resp = client.get("/audit/verify", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 403


def test_admin_can_access_audit_log():
    login_resp = client.post("/auth/login", json={
        "username": "test_admin", "password": "Str0ng-Test-Password!",
    })
    token = login_resp.json()["access_token"]
    resp = client.get("/audit/verify", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert "audit_log_intact" in resp.json()


def test_predict_rejects_malformed_payload():
    login_resp = client.post("/auth/login", json={
        "username": "test_analyst", "password": "Another-Str0ng-Pass!",
    })
    token = login_resp.json()["access_token"]
    bad_record = dict(VALID_RECORD)
    bad_record["serror_rate"] = 999.0  # out of valid [0,1] range
    resp = client.post(
        "/predict", json=bad_record,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 422


def test_security_headers_present():
    resp = client.get("/health")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert "strict-transport-security" in resp.headers
