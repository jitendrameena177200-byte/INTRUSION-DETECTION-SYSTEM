"""
predict.py
----------
InferenceEngine: loads the trained classifier + anomaly detector once at
startup and serves predictions in well under a second (typically single-digit
milliseconds), combining both signals into one verdict:

    - "attack"  : classifier confidently predicts a known attack type
    - "anomaly" : classifier says "normal" but the isolation forest flags
                  the connection as statistically abnormal (possible
                  zero-day / novel attack pattern)
    - "normal"  : both stages agree traffic is benign

This dual-stage design is what lets the system catch attacks it was never
explicitly trained on, not just replay the training distribution.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"


@dataclass
class PredictionResult:
    verdict: str                  # "normal" | "attack" | "anomaly"
    predicted_class: str          # normal/dos/probe/r2l/u2r
    confidence: float
    anomaly_score: float
    is_anomalous: bool
    latency_ms: float
    class_probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "anomaly_score": round(self.anomaly_score, 4),
            "is_anomalous": self.is_anomalous,
            "latency_ms": round(self.latency_ms, 3),
            "class_probabilities": {k: round(v, 4) for k, v in self.class_probabilities.items()},
        }


class InferenceEngine:
    """Thread-safe (read-only after load) wrapper around both models."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        clf_path = model_dir / "classifier_pipeline.joblib"
        iso_path = model_dir / "anomaly_detector.joblib"
        meta_path = model_dir / "metadata.json"

        for p in (clf_path, iso_path, meta_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing model artifact: {p}. Run `python src/model/train_model.py` first."
                )

        self.classifier = joblib.load(clf_path)
        self.anomaly_detector = joblib.load(iso_path)
        self.metadata = json.loads(meta_path.read_text())
        self.feature_order = self.metadata["features"]
        self.class_labels = self.metadata["class_labels"]

    def _to_frame(self, record: dict) -> pd.DataFrame:
        # Enforce exact schema/order; missing keys raise -- fail closed,
        # never silently impute security-relevant fields.
        missing = [f for f in self.feature_order if f not in record]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing}")
        row = {f: record[f] for f in self.feature_order}
        return pd.DataFrame([row])

    def predict(self, record: dict) -> PredictionResult:
        t0 = time.perf_counter()
        X = self._to_frame(record)

        proba = self.classifier.predict_proba(X)[0]
        class_probs = dict(zip(self.classifier.classes_, proba))
        predicted_class = max(class_probs, key=class_probs.get)
        confidence = class_probs[predicted_class]

        preprocess = self.classifier.named_steps["preprocess"]
        X_transformed = preprocess.transform(X)
        anomaly_raw = self.anomaly_detector.decision_function(X_transformed)[0]
        is_anomalous = bool(self.anomaly_detector.predict(X_transformed)[0] == -1)

        if predicted_class != "normal":
            verdict = "attack"
        elif is_anomalous:
            verdict = "anomaly"
        else:
            verdict = "normal"

        latency_ms = (time.perf_counter() - t0) * 1000
        return PredictionResult(
            verdict=verdict,
            predicted_class=predicted_class,
            confidence=float(confidence),
            anomaly_score=float(anomaly_raw),
            is_anomalous=is_anomalous,
            latency_ms=latency_ms,
            class_probabilities=class_probs,
        )

    def predict_batch(self, records: list[dict]) -> list[PredictionResult]:
        return [self.predict(r) for r in records]


_engine_singleton: InferenceEngine | None = None


def get_engine() -> InferenceEngine:
    """Lazily instantiate a single shared engine (loaded once per process)."""
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = InferenceEngine()
    return _engine_singleton


if __name__ == "__main__":
    engine = get_engine()
    sample = pd.read_csv(ROOT / "data" / "network_traffic.csv").sample(5, random_state=1)
    for _, row in sample.iterrows():
        record = row[engine.feature_order].to_dict()
        result = engine.predict(record)
        print(f"true={row['label']:8s} -> {result.to_dict()}")
