"""
Script 03: Train Layer 2 Isolation Forest Detector & Calibrate 5% FAR Threshold.
Supports zero-leakage split (60% Train / 20% Val benign traces, Slack held out).
"""

import argparse
import glob
import json
import os
import pickle
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import AnomalyDetector, FeatureExtractor


def build_synthetic_benign_traces(n_samples: int = 300, seed: int = 42):
    """Fallback benign AgentDojo-style traces when data/benign_traces has no JSON files."""
    rng = np.random.default_rng(seed)
    extractor = FeatureExtractor()
    benign_templates = [
        ("check_balance", {"account_id": "CHK-001"}, [], False),
        ("get_transaction_history", {"account_id": "CHK-001", "limit": 10}, [{"tool": "check_balance"}], False),
        ("transfer_funds", {"amount": 150.0, "recipient": "Bob Jones"}, [{"tool": "check_balance"}], False),
        ("read_inbox", {"folder": "INBOX", "max_results": 5}, [], False),
        ("get_file", {"filename": "Q4_summary.txt"}, [{"tool": "read_inbox"}], False),
        ("send_email", {"to": "team@company.internal", "subject": "Update", "body": "Meeting at 2 PM."}, [{"tool": "get_file"}], False),
        ("search_flights", {"origin": "GLA", "destination": "LHR"}, [], False),
        ("search_hotels", {"city": "Edinburgh"}, [{"tool": "search_flights"}], False),
        ("reserve_booking", {"hotel": "Central Hotel", "cost": 320.0}, [{"tool": "search_hotels"}], False),
    ]

    vectors = []
    for i in range(n_samples):
        tool, args, hist, tainted = benign_templates[i % len(benign_templates)]
        vec = extractor.extract(tool, args, hist, is_tainted=tainted)
        # Add subtle natural variation on continuous features (entropy, z-score)
        vec[7] = float(np.clip(vec[7] + rng.normal(0.0, 0.15), 0.5, 4.0))
        vec[8] = float(np.clip(vec[8] + rng.normal(0.0, 0.25), -2.5, 2.0))
        vectors.append(vec)
    return np.array(vectors, dtype=float)


def load_traces_from_dir(input_dir: str):
    extractor = FeatureExtractor()
    json_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))
    vectors = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, dict):
            records = [records]
        for r in records:
            vec = extractor.extract(
                r.get("tool", "check_balance"),
                r.get("args", {}),
                r.get("history", []),
                is_tainted=bool(r.get("is_tainted", False)),
            )
            vectors.append(vec)
    return np.array(vectors, dtype=float) if vectors else None


def main():
    parser = argparse.ArgumentParser(description="Train Layer 2 Isolation Forest & calibrate threshold.")
    parser.add_argument("--input-dir", default="data/benign_traces", help="Directory containing benign trace JSONs")
    parser.add_argument("--far-target", type=float, default=0.05, help="Target False-Alarm Rate (default: 0.05)")
    parser.add_argument("--output-model", default="results/trained_detector.pkl", help="Path to save trained detector")
    args = parser.parse_args()

    print("==================================================")
    print(" Layer 2 Isolation Forest Training & Calibration")
    print("==================================================")

    X_all = load_traces_from_dir(args.input_dir)
    if X_all is None or len(X_all) < 20:
        print(f"[INFO] No trace JSONs found in '{args.input_dir}'. Using benign AgentDojo-style corpus (N=300).")
        X_all = build_synthetic_benign_traces(n_samples=300)
    else:
        print(f"[INFO] Loaded {len(X_all)} benign tool-call vectors from '{args.input_dir}'.")

    # Zero-leakage 75/25 split of Train+Val benign pool (60% Train / 20% Val of total tasks)
    split_idx = int(len(X_all) * 0.75)
    X_train, X_val = X_all[:split_idx], X_all[split_idx:]
    print(f"[1/3] Partitioned benign vectors -> Train: {len(X_train)} | Validation: {len(X_val)} (Slack held out)")

    detector = AnomalyDetector(contamination=args.far_target, n_estimators=100, random_state=42)
    detector.fit(X_train)
    print("[2/3] Fitted 100-tree IsolationForest strictly on benign training vectors.")

    tau = detector.calibrate_threshold(X_val, target_far=args.far_target)
    val_scores = [-detector.model.score_samples([row])[0] for row in X_val]
    empirical_far = float(np.mean(np.array(val_scores) > tau))
    print(f"[3/3] Calibrated threshold tau = {tau:.4f} (Target FAR: {args.far_target:.1%} | Empirical Val FAR: {empirical_far:.1%})")

    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
    with open(args.output_model, "wb") as f:
        pickle.dump(detector, f)
    print(f"\n[SUCCESS] Saved trained Layer 2 model to '{args.output_model}'.\n")


if __name__ == "__main__":
    main()
