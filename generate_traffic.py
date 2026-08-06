"""
generate_traffic.py
--------------------
Generates a realistic, labeled network-traffic dataset used to train and
evaluate SentinelAI's intrusion/anomaly detection models.

The feature schema mirrors the well-known NSL-KDD / CICIDS style of
connection-level network features (duration, byte counts, error rates,
service/protocol info, etc.) so the pipeline generalizes to real packet-
capture-derived feature extractors (e.g. CICFlowMeter, Zeek/Bro logs).

Five traffic classes are generated:
    - normal : legitimate background traffic
    - dos    : denial-of-service style flood behaviour
    - probe  : port scans / reconnaissance
    - r2l    : remote-to-local (credential stuffing / brute force)
    - u2r    : user-to-root (privilege escalation attempts)

Run:
    python src/data/generate_traffic.py --rows 60000 --seed 42
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

PROTOCOLS = ["tcp", "udp", "icmp"]
SERVICES = ["http", "ftp", "smtp", "ssh", "dns", "https", "telnet", "other"]
FLAGS = ["SF", "S0", "REJ", "RSTR", "SH"]

NUMERIC_COLUMNS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_serror_rate",
]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _base_frame(n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame({
        "duration": rng.exponential(2.0, n),
        "src_bytes": rng.lognormal(4.0, 1.2, n),
        "dst_bytes": rng.lognormal(4.5, 1.3, n),
        "wrong_fragment": np.zeros(n),
        "urgent": np.zeros(n),
        "hot": rng.poisson(0.05, n),
        "num_failed_logins": np.zeros(n),
        "logged_in": rng.choice([0, 1], n, p=[0.35, 0.65]),
        "num_compromised": np.zeros(n),
        "count": rng.poisson(8, n),
        "srv_count": rng.poisson(8, n),
        "serror_rate": rng.beta(1, 20, n),
        "srv_serror_rate": rng.beta(1, 20, n),
        "rerror_rate": rng.beta(1, 20, n),
        "srv_rerror_rate": rng.beta(1, 20, n),
        "same_srv_rate": rng.beta(8, 2, n),
        "diff_srv_rate": rng.beta(2, 8, n),
        "dst_host_count": rng.poisson(20, n),
        "dst_host_srv_count": rng.poisson(20, n),
        "dst_host_same_srv_rate": rng.beta(8, 2, n),
        "dst_host_diff_srv_rate": rng.beta(2, 8, n),
        "dst_host_serror_rate": rng.beta(1, 20, n),
        "protocol_type": rng.choice(PROTOCOLS, n, p=[0.75, 0.2, 0.05]),
        "service": rng.choice(SERVICES, n),
        "flag": rng.choice(FLAGS, n, p=[0.7, 0.1, 0.1, 0.05, 0.05]),
    })


def make_normal(n, rng):
    df = _base_frame(n, rng)
    df["label"] = "normal"
    return df


def make_dos(n, rng):
    df = _base_frame(n, rng)
    df["duration"] = rng.exponential(0.05, n)
    df["src_bytes"] = rng.lognormal(1.0, 0.3, n)
    df["count"] = rng.poisson(180, n)
    df["srv_count"] = rng.poisson(180, n)
    df["serror_rate"] = rng.beta(15, 2, n)
    df["srv_serror_rate"] = rng.beta(15, 2, n)
    df["same_srv_rate"] = rng.beta(9, 1, n)
    df["flag"] = rng.choice(["S0", "REJ"], n, p=[0.8, 0.2])
    df["logged_in"] = 0
    df["label"] = "dos"
    return df


def make_probe(n, rng):
    df = _base_frame(n, rng)
    df["duration"] = rng.exponential(0.02, n)
    df["dst_host_count"] = rng.poisson(150, n)
    df["dst_host_srv_count"] = rng.poisson(3, n)
    df["dst_host_diff_srv_rate"] = rng.beta(9, 1, n)
    df["diff_srv_rate"] = rng.beta(9, 1, n)
    df["flag"] = rng.choice(["S0", "REJ", "RSTR"], n, p=[0.5, 0.3, 0.2])
    df["logged_in"] = 0
    df["label"] = "probe"
    return df


def make_r2l(n, rng):
    df = _base_frame(n, rng)
    df["num_failed_logins"] = rng.integers(1, 8, n)
    df["hot"] = rng.poisson(2, n)
    df["logged_in"] = rng.choice([0, 1], n, p=[0.7, 0.3])
    df["service"] = rng.choice(["ftp", "ssh", "telnet", "smtp"], n)
    df["label"] = "r2l"
    return df


def make_u2r(n, rng):
    df = _base_frame(n, rng)
    df["num_compromised"] = rng.integers(1, 5, n)
    df["hot"] = rng.poisson(4, n)
    df["logged_in"] = 1
    df["urgent"] = rng.choice([0, 1], n, p=[0.6, 0.4])
    df["duration"] = rng.exponential(15, n)
    df["label"] = "u2r"
    return df


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = _rng(seed)
    # realistic class imbalance -- attacks are the minority
    weights = {"normal": 0.70, "dos": 0.14, "probe": 0.09, "r2l": 0.05, "u2r": 0.02}
    parts = []
    for label, w in weights.items():
        n = max(1, int(rows * w))
        builder = {"normal": make_normal, "dos": make_dos, "probe": make_probe,
                   "r2l": make_r2l, "u2r": make_u2r}[label]
        parts.append(builder(n, rng))
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Inject realistic measurement noise + class overlap so the problem
    # isn't trivially separable (real network telemetry is noisy and
    # attacks often mimic normal traffic to evade detection).
    noise_cols = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                  "dst_host_count", "dst_host_srv_count"]
    for col in noise_cols:
        df[col] = df[col] * rng.normal(1.0, 0.35, len(df))
        df[col] = df[col].clip(lower=0)

    rate_cols = [c for c in NUMERIC_COLUMNS if "rate" in c]
    for col in rate_cols:
        df[col] = df[col] + rng.normal(0, 0.12, len(df))
        df[col] = df[col].clip(0, 1)

    # Simulate evasive attacks: blend a slice of attack rows toward the
    # normal traffic profile on key detection features, and vice versa,
    # so the classifier faces genuine ambiguity like real deployments
    # (attackers deliberately mimic normal traffic to evade detection).
    blend_frac = 0.14
    blend_idx = rng.choice(len(df), size=int(len(df) * blend_frac), replace=False)
    normal_profile_cols = ["serror_rate", "srv_serror_rate", "count", "srv_count",
                            "same_srv_rate", "diff_srv_rate", "dst_host_diff_srv_rate"]
    normal_reference = df.loc[df["label"] == "normal", normal_profile_cols].sample(
        n=len(blend_idx), random_state=seed, replace=True
    ).values
    blend_weight = rng.uniform(0.4, 0.8, size=(len(blend_idx), 1))
    df.loc[blend_idx, normal_profile_cols] = (
        (1 - blend_weight) * df.loc[blend_idx, normal_profile_cols].values
        + blend_weight * normal_reference
    )

    # Soften the near-deterministic categorical "tells" (flag/service) by
    # randomly reassigning a fraction of them from the overall population
    # distribution instead of the class-conditional one.
    for col, choices in (("flag", FLAGS), ("service", SERVICES)):
        reassign_idx = rng.choice(len(df), size=int(len(df) * 0.18), replace=False)
        df.loc[reassign_idx, col] = rng.choice(choices, size=len(reassign_idx))

    df["is_attack"] = (df["label"] != "normal").astype(int)
    # clip rates into valid [0,1] range defensively
    for col in [c for c in NUMERIC_COLUMNS if "rate" in c]:
        df[col] = df[col].clip(0, 1)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate SentinelAI training data")
    parser.add_argument("--rows", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/network_traffic.csv")
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
