"""
dashboard/app.py
-----------------
SentinelAI Analyst Dashboard (Streamlit).

Simulates a live feed of network connections, runs each one through the
InferenceEngine directly (no network hop, so it also works fully offline
for demos), and visualizes verdicts, class breakdown, and latency in
real time. This is the "looks great, easy to use" front-end for the
detection engine defined in src/model/predict.py.

Run:
    streamlit run src/dashboard/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.model.predict import get_engine  # noqa: E402

st.set_page_config(
    page_title="SentinelAI | Intrusion Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .metric-card {
        background: #0f172a; border-radius: 12px; padding: 1.1rem 1.3rem;
        border: 1px solid #1e293b;
    }
    div[data-testid="stMetricValue"] { color: #38bdf8; }
    .verdict-attack { color: #f87171; font-weight: 700; }
    .verdict-anomaly { color: #fbbf24; font-weight: 700; }
    .verdict-normal { color: #34d399; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ SentinelAI — Real-Time Intrusion Detection")
st.caption("AI-powered, two-stage detection engine · RandomForest classifier + Isolation Forest anomaly detector")

if "engine" not in st.session_state:
    with st.spinner("Loading models..."):
        st.session_state.engine = get_engine()
        st.session_state.history = pd.DataFrame()
        st.session_state.sample_pool = pd.read_csv(ROOT / "data" / "network_traffic.csv")

engine = st.session_state.engine

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.header("Live Traffic Simulator")
batch_size = st.sidebar.slider("Connections per tick", 1, 50, 10)
attack_bias = st.sidebar.select_slider(
    "Traffic mix", options=["Mostly normal", "Balanced", "Mostly attacks"], value="Balanced"
)
run = st.sidebar.button("▶ Simulate next batch", use_container_width=True)
clear = st.sidebar.button("🗑 Clear history", use_container_width=True)

if clear:
    st.session_state.history = pd.DataFrame()

bias_map = {
    "Mostly normal": {"normal": 0.85, "dos": 0.05, "probe": 0.05, "r2l": 0.03, "u2r": 0.02},
    "Balanced": {"normal": 0.5, "dos": 0.2, "probe": 0.15, "r2l": 0.1, "u2r": 0.05},
    "Mostly attacks": {"normal": 0.15, "dos": 0.35, "probe": 0.3, "r2l": 0.15, "u2r": 0.05},
}

if run:
    pool = st.session_state.sample_pool
    weights = pool["label"].map(bias_map[attack_bias]).fillna(0.01)
    sample = pool.sample(n=batch_size, weights=weights, replace=True)
    rows = []
    for _, row in sample.iterrows():
        record = row[engine.feature_order].to_dict()
        result = engine.predict(record)
        rows.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "true_label": row["label"],
            **result.to_dict(),
        })
    new_df = pd.DataFrame(rows)
    st.session_state.history = pd.concat([st.session_state.history, new_df], ignore_index=True).tail(500)

history = st.session_state.history

# ---------------------------------------------------------------------------
# Top metrics
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
total = len(history)
attacks = int((history["verdict"] == "attack").sum()) if total else 0
anomalies = int((history["verdict"] == "anomaly").sum()) if total else 0
avg_latency = history["latency_ms"].mean() if total else 0.0

col1.metric("Connections Analyzed", f"{total:,}")
col2.metric("Attacks Detected", f"{attacks:,}")
col3.metric("Anomalies Flagged", f"{anomalies:,}")
col4.metric("Avg Inference Latency", f"{avg_latency:.2f} ms")

st.divider()

if total == 0:
    st.info("Click **Simulate next batch** in the sidebar to start streaming traffic through the detector.")
else:
    left, right = st.columns([2, 1])

    with left:
        st.subheader("Verdict Timeline")
        timeline = history.reset_index().rename(columns={"index": "seq"})
        fig = px.scatter(
            timeline, x="seq", y="confidence", color="verdict",
            symbol="predicted_class", hover_data=["true_label", "latency_ms"],
            color_discrete_map={"normal": "#34d399", "attack": "#f87171", "anomaly": "#fbbf24"},
        )
        fig.update_layout(height=380, template="plotly_dark",
                           xaxis_title="Connection #", yaxis_title="Model confidence")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Verdict Breakdown")
        counts = history["verdict"].value_counts().reset_index()
        counts.columns = ["verdict", "count"]
        fig2 = px.pie(counts, names="verdict", values="count", hole=0.5,
                       color="verdict",
                       color_discrete_map={"normal": "#34d399", "attack": "#f87171", "anomaly": "#fbbf24"})
        fig2.update_layout(height=380, template="plotly_dark", showlegend=True)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Recent Detections")
    display_cols = ["timestamp", "true_label", "predicted_class", "verdict", "confidence", "latency_ms"]
    st.dataframe(
        history[display_cols].tail(25).iloc[::-1],
        use_container_width=True, hide_index=True,
    )

st.divider()
with st.expander("ℹ️ About this system"):
    st.markdown(f"""
    - **Classifier**: RandomForest ({engine.metadata['sklearn_random_forest_params']['n_estimators']} trees) trained on labeled connection-level features
    - **Anomaly detector**: IsolationForest trained only on normal traffic — catches novel attack patterns the classifier has never seen
    - **Macro F1**: {engine.metadata['macro_f1']}
    - **Throughput**: ~{engine.metadata['samples_per_second']:,.0f} predictions/second on CPU
    - **Security**: the production API (`src/api/main.py`) requires JWT auth, rate limits every route, validates all input with strict bounds, and writes a tamper-evident audit log
    """)
