"""
train_model.py
---------------
Trains SentinelAI's two-stage detection engine:

  Stage 1 - Supervised classifier (RandomForest, class-balanced) predicts
            one of {normal, dos, probe, r2l, u2r}.
  Stage 2 - Unsupervised anomaly detector (IsolationForest) trained only on
            'normal' traffic, used as a safety net to flag novel/zero-day
            attack patterns the classifier has never seen.

Both stages are combined in src/model/predict.py's InferenceEngine, and the
final artifacts (model weights + preprocessing pipeline + metadata) are
serialized with joblib into models/ so the API can load them in <50ms.

Run:
    python src/model/train_model.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                              confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "network_traffic.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_serror_rate",
]
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def train():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    print(f"Loading dataset from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    X = df[ALL_FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- Stage 1: supervised multi-class classifier ----
    clf_pipeline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )),
    ])
    print("Training RandomForest classifier ...")
    clf_pipeline.fit(X_train, y_train)

    # ---- Stage 2: anomaly detector trained only on normal traffic ----
    normal_mask_train = y_train == "normal"
    preprocess_only = clf_pipeline.named_steps["preprocess"]
    X_train_normal_transformed = preprocess_only.transform(X_train[normal_mask_train])

    iso_forest = IsolationForest(
        n_estimators=250,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    print("Training IsolationForest anomaly detector on normal traffic only ...")
    iso_forest.fit(X_train_normal_transformed)

    # ---- Evaluate ----
    print("Evaluating ...")
    t0 = time.perf_counter()
    y_pred = clf_pipeline.predict(X_test)
    elapsed = time.perf_counter() - t0
    per_sample_ms = (elapsed / len(X_test)) * 1000

    report = classification_report(y_test, y_pred, digits=4)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(report)
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Inference throughput: {per_sample_ms:.4f} ms/sample "
          f"({1000/per_sample_ms:,.0f} samples/sec)")

    # Confusion matrix chart
    labels_order = ["normal", "dos", "probe", "r2l", "u2r"]
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels_order).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("SentinelAI Classifier - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Feature importance chart
    ohe = clf_pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names
    importances = clf_pipeline.named_steps["clf"].feature_importances_
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_names[i] for i in top_idx], importances[top_idx], color="#2563eb")
    ax.set_title("Top 15 Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Class distribution chart
    fig, ax = plt.subplots(figsize=(7, 5))
    df["label"].value_counts().reindex(labels_order).plot(kind="bar", ax=ax, color="#0f766e")
    ax.set_title("Training Data Class Distribution")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # ---- Persist artifacts ----
    joblib.dump(clf_pipeline, MODEL_DIR / "classifier_pipeline.joblib")
    joblib.dump(iso_forest, MODEL_DIR / "anomaly_detector.joblib")

    metadata = {
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_labels": labels_order,
        "macro_f1": round(macro_f1, 4),
        "inference_ms_per_sample": round(per_sample_ms, 4),
        "samples_per_second": round(1000 / per_sample_ms, 1),
        "trained_rows": len(X_train),
        "test_rows": len(X_test),
        "sklearn_random_forest_params": {
            "n_estimators": 200, "max_depth": 12,
            "class_weight": "balanced_subsample",
        },
        "isolation_forest_params": {"n_estimators": 250, "contamination": 0.02},
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    with open(REPORT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    print(f"\nArtifacts saved to {MODEL_DIR} and {REPORT_DIR}")
    return metadata


if __name__ == "__main__":
    train()
