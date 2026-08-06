# Architecture

```
                        ┌─────────────────────────┐
                        │   nginx (TLS, headers)  │
                        │  deploy/nginx.conf       │
                        └───────────┬─────────────┘
                     ┌──────────────┴──────────────┐
                     ▼                              ▼
        ┌─────────────────────────┐   ┌─────────────────────────┐
        │   FastAPI (src/api)     │   │  Streamlit (src/dashboard)│
        │  - auth.py (RBAC)       │   │  - live traffic simulator │
        │  - security.py (JWT,    │   │  - verdict visualizations │
        │    validation, audit)   │   └────────────┬──────────────┘
        │  - main.py (routes,     │                │
        │    rate limiting)       │                │
        └────────────┬─────────────┘                │
                     │  shares                       │  shares
                     ▼                              ▼
              ┌───────────────────────────────────────┐
              │      InferenceEngine (src/model)       │
              │  - classifier_pipeline.joblib          │
              │    (StandardScaler + OneHotEncoder     │
              │     + RandomForestClassifier)          │
              │  - anomaly_detector.joblib              │
              │    (IsolationForest, normal-only)       │
              │  - metadata.json                        │
              └───────────────────┬─────────────────────┘
                                  │  trained by
                                  ▼
                    ┌───────────────────────────┐
                    │  src/model/train_model.py │
                    │  src/data/generate_traffic│
                    └────────────────────────────┘
```

## Why a two-stage detector?

A single supervised classifier only recognizes attack patterns it was trained
on. Real intrusion detection has to account for **novel/zero-day attacks** the
model has never seen. SentinelAI addresses this with two cooperating models:

1. **RandomForestClassifier** — trained on all five labeled classes
   (normal/dos/probe/r2l/u2r). Fast, interpretable (feature importances),
   and strong on known attack signatures.
2. **IsolationForest** — trained *only* on normal traffic. It doesn't care
   what an attack "looks like"; it flags anything statistically unlike normal
   behavior. This is the safety net for attacks the classifier misses.

A connection is only called `"normal"` if **both** stages agree. If the
classifier says an attack class, the verdict is `"attack"`. If the classifier
says normal but the isolation forest disagrees, the verdict is `"anomaly"` —
a signal for a human analyst to review, not an automatic block.

## Why this shape of API?

- `src/api/security.py` centralizes every security-relevant primitive
  (hashing, JWT, validation schemas, audit log) so a reviewer — or an
  interviewer — can audit the entire security surface in one file.
- `src/api/auth.py` keeps the user store behind a small interface
  (`UserStore`) specifically so it's a one-file swap to a real database.
- `src/model/predict.py` has zero FastAPI/security imports — it's a pure
  ML component that can be reused by the API, the dashboard, a CLI, or a
  batch job without dragging in web-framework dependencies.

## Data flow for one prediction

1. Client sends a `POST /predict` with a bearer token + JSON traffic record.
2. `security_headers_middleware` stamps a request ID and starts a timer.
3. FastAPI/Pydantic validates the payload against `TrafficRecord` — anything
   out-of-bounds or with unexpected fields is rejected with `422` before it
   ever reaches the model.
4. `require_role("analyst")` decodes and verifies the JWT, checks role.
5. `InferenceEngine.predict()` runs both models (typically single-digit
   milliseconds) and returns a structured verdict.
6. The audit logger appends a hash-chained entry recording who asked what
   and what the system decided.
7. Response is returned with security headers attached.
