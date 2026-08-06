import time

import pandas as pd
import pytest

from src.model.predict import InferenceEngine, get_engine

NORMAL_RECORD = {
    "duration": 1.2, "src_bytes": 250, "dst_bytes": 400, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
    "num_compromised": 0, "count": 5, "srv_count": 5, "serror_rate": 0.0,
    "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "dst_host_count": 10,
    "dst_host_srv_count": 10, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0, "dst_host_serror_rate": 0.0,
    "protocol_type": "tcp", "service": "http", "flag": "SF",
}

DOS_RECORD = {
    **NORMAL_RECORD,
    "duration": 0.001, "count": 400, "srv_count": 400,
    "serror_rate": 0.95, "srv_serror_rate": 0.95, "flag": "S0", "logged_in": 0,
}


@pytest.fixture(scope="module")
def engine() -> InferenceEngine:
    return get_engine()


def test_engine_loads(engine):
    assert engine.classifier is not None
    assert engine.anomaly_detector is not None
    assert set(engine.class_labels) == {"normal", "dos", "probe", "r2l", "u2r"}


def test_predict_returns_valid_shape(engine):
    result = engine.predict(NORMAL_RECORD)
    d = result.to_dict()
    assert d["verdict"] in {"normal", "attack", "anomaly"}
    assert d["predicted_class"] in engine.class_labels
    assert 0.0 <= d["confidence"] <= 1.0
    assert abs(sum(d["class_probabilities"].values()) - 1.0) < 1e-6


def test_predict_flags_obvious_dos_pattern(engine):
    result = engine.predict(DOS_RECORD)
    assert result.verdict == "attack"
    assert result.predicted_class == "dos"


def test_predict_missing_feature_raises(engine):
    bad_record = dict(NORMAL_RECORD)
    del bad_record["duration"]
    with pytest.raises(ValueError):
        engine.predict(bad_record)


def test_inference_latency_is_fast(engine):
    """Hard performance requirement: single prediction must complete in
    well under one second (the project's core 'fast output' guarantee)."""
    start = time.perf_counter()
    engine.predict(NORMAL_RECORD)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0


def test_batch_prediction_matches_single(engine):
    batch_results = engine.predict_batch([NORMAL_RECORD, DOS_RECORD])
    assert len(batch_results) == 2
    assert batch_results[1].predicted_class == "dos"


def test_metadata_reports_high_throughput(engine):
    assert engine.metadata["samples_per_second"] > 1000
