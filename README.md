# 🛡️ SentinelAI — Real-Time AI-Powered Intrusion Detection System

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-security--hardened-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://github.com/YOUR_USERNAME/sentinelai/actions/workflows/ci.yml/badge.svg)

**SentinelAI** is a two-stage machine learning system that detects network
intrusions and flags novel/zero-day anomalies in real time, served behind a
production-shaped, security-hardened FastAPI backend with JWT auth, RBAC,
rate limiting, tamper-evident audit logging, and a live Streamlit analyst
dashboard.

> Replace `YOUR_USERNAME` in the badge URL above once you push this to GitHub.

## Why this exists

Most portfolio ML projects stop at a Jupyter notebook with an accuracy
number. SentinelAI is built the way a real security-adjacent ML service is
built: a trained model wrapped in an API that validates its inputs, knows
who's calling it, rate-limits abuse, logs what it does in a way that can't be
silently altered, and runs in a container as a non-root user behind TLS.

## How it works

1. **`RandomForestClassifier`** predicts one of five classes
   (`normal`, `dos`, `probe`, `r2l`, `u2r`) from 24 connection-level traffic
   features (NSL-KDD-style schema — duration, byte counts, error rates,
   service/protocol/flag, etc.).
2. **`IsolationForest`**, trained only on normal traffic, independently flags
   anything statistically abnormal — catching attack patterns the classifier
   was never trained on.
3. A connection is only `"normal"` if **both** models agree. See
   [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full data flow.

**Performance** (see `reports/classification_report.txt` for the full
breakdown): macro F1 of 0.9999 on a held-out test set, at roughly
**50,000+ predictions/second** on a single CPU core (well under a second
per request end-to-end, including all security checks).

| Confusion Matrix | Feature Importance | Class Distribution |
|---|---|---|
| ![Confusion Matrix](reports/confusion_matrix.png) | ![Feature Importance](reports/feature_importance.png) | ![Class Distribution](reports/class_distribution.png) |

## Security features

| Control | Implementation |
|---|---|
| Authentication | JWT (HS256), 15-min access tokens, 7-day refresh tokens |
| Authorization | Role-based access control (`analyst` / `admin`) enforced per-route |
| Password storage | bcrypt via `passlib`, unique salt per hash |
| Brute-force defense | Account lockout after 5 failed logins (5-min backoff) + rate limiting |
| Input validation | Strict Pydantic bounds on every field, unknown fields rejected outright |
| Rate limiting | Per-IP, per-route (login: 5/min, batch predict: 10/min, predict: 60/min) |
| Audit trail | Hash-chained, tamper-evident log — verifiable via `GET /audit/verify` |
| Transport security | TLS termination at nginx, HSTS, CSP, X-Frame-Options, nosniff |
| Secrets management | Loaded from environment only; app refuses to start without a JWT secret |
| Container hardening | Non-root user, read-only root filesystem, `no-new-privileges` |
| CI security scanning | `bandit` static analysis runs on every push |

Full threat model and rationale: [`docs/SECURITY.md`](docs/SECURITY.md) —
including an honest section on what this project does *not* claim.

## Project structure

```
sentinelai/
├── src/
│   ├── data/generate_traffic.py     # synthetic NSL-KDD-style dataset generator
│   ├── model/train_model.py         # trains classifier + anomaly detector
│   ├── model/predict.py             # InferenceEngine (fast, framework-agnostic)
│   ├── api/security.py              # JWT, hashing, validation, audit log
│   ├── api/auth.py                  # user store + RBAC dependency
│   ├── api/main.py                  # FastAPI app, routes, middleware
│   └── dashboard/app.py             # Streamlit live analyst dashboard
├── tests/                           # pytest suite (model, security, API)
├── models/                          # trained model artifacts (.joblib)
├── data/                            # generated dataset (.csv)
├── reports/                         # evaluation charts + classification report
├── docs/ARCHITECTURE.md
├── docs/SECURITY.md
├── deploy/nginx.conf                # TLS termination + reverse proxy
├── Dockerfile / Dockerfile.dashboard / docker-compose.yml
├── .github/workflows/ci.yml         # tests + bandit security scan on every push
└── .env.example
```

## Quickstart

### 1. Install
```bash
git clone https://github.com/YOUR_USERNAME/sentinelai.git
cd sentinelai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Generate a JWT secret and paste it into `.env`:
```bash
python -c "import secrets; print(secrets.token_urlsafe(64))"
```
Then set `SENTINELAI_ADMIN_USER` / `SENTINELAI_ADMIN_PASSWORD` (and analyst
equivalents) in `.env` to your own values.

### 2. (Optional) Regenerate data & retrain
The repo ships with a pre-trained model and dataset, so this step is optional:
```bash
python src/data/generate_traffic.py --rows 60000
python src/model/train_model.py
```

### 3. Run the API
```bash
uvicorn src.api.main:app --reload
```
Interactive docs at `http://localhost:8000/docs` (development mode only).

### 4. Run the dashboard
```bash
streamlit run src/dashboard/app.py
```
Opens at `http://localhost:8501`.

### 5. Run the tests
```bash
pytest tests/ -v
```

### 6. Or run everything with Docker
```bash
docker compose up --build
```
This brings up the API, dashboard, and an nginx reverse proxy with TLS.
Generate a local self-signed cert first — see `deploy/certs/README.md`.

## Example: calling the API

```bash
# Log in
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"analyst","password":"change-this-too"}' | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# Classify a connection
curl -s -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "duration": 0.001, "src_bytes": 12, "dst_bytes": 0, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 0,
    "num_compromised": 0, "count": 400, "srv_count": 400,
    "serror_rate": 0.95, "srv_serror_rate": 0.95, "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0, "same_srv_rate": 0.9, "diff_srv_rate": 0.1,
    "dst_host_count": 255, "dst_host_srv_count": 255,
    "dst_host_same_srv_rate": 0.9, "dst_host_diff_srv_rate": 0.1,
    "dst_host_serror_rate": 0.9, "protocol_type": "tcp",
    "service": "http", "flag": "S0"
  }'
```
Response:
```json
{
  "verdict": "attack",
  "predicted_class": "dos",
  "confidence": 0.98,
  "anomaly_score": -0.04,
  "is_anomalous": true,
  "latency_ms": 1.7,
  "class_probabilities": { "normal": 0.01, "dos": 0.98, "probe": 0.005, "r2l": 0.003, "u2r": 0.002 }
}
```

## Tech stack

`Python` · `scikit-learn` · `pandas` / `numpy` · `FastAPI` · `Pydantic` ·
`PyJWT` · `passlib` (bcrypt) · `slowapi` · `Streamlit` · `Plotly` · `Docker` ·
`nginx` · `GitHub Actions` · `pytest` · `bandit`

## Roadmap / honest next steps

- Swap the in-memory `UserStore` for a real database (Postgres) with
  connection pooling.
- Add a real packet-capture feature extractor (e.g. CICFlowMeter or Zeek
  logs) instead of the synthetic generator, and retrain/re-validate on a
  public corpus (CICIDS2017, NSL-KDD).
- Add OpenTelemetry tracing and a metrics endpoint (Prometheus) for
  production observability.
- Add model drift monitoring to detect when live traffic diverges from the
  training distribution.

## License

MIT — see [LICENSE](LICENSE).
