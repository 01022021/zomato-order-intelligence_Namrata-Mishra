import sys
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_squared_error, average_precision_score
from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if condition:
        print(f"PASS: {message}")
    else:
        print(f"FAIL: {message}")
    return bool(condition)


def main():
    results = []

    print("\nZOMATO MLOPS RELEASE GATES")
    print("=" * 50)

    # 1. DATA QUALITY
    print("\n1. DATA QUALITY")

    train = pd.read_csv(ROOT / "data/train.csv")
    cancel_train = pd.read_csv(ROOT / "data/cancel_train.csv")

    results.append(check(len(train) > 0, "ETA training data is not empty"))

    freq_counts = train["restaurant_id"].value_counts()
    engineered = build_features(train.copy(), freq_counts)

    results.append(check(
        engineered.shape[1] == 21,
        f"Expected 21 ETA features; found {engineered.shape[1]}"
    ))

    results.append(check(
        not engineered.columns.duplicated().any(),
        "No duplicate feature names"
    ))

    results.append(check(
        "cancelled" in cancel_train.columns
        and set(cancel_train["cancelled"].dropna().unique()).issubset({0, 1}),
        "Cancellation target is binary"
    ))

    minority_share = cancel_train["cancelled"].mean()

    results.append(check(
        minority_share >= 0.05,
        f"Cancellation minority share >= 5% (actual {minority_share:.2%})"
    ))

    constant_columns = [
        col for col in engineered.columns
        if engineered[col].nunique(dropna=False) <= 1
    ]

    results.append(check(
        len(constant_columns) == 0,
        f"No constant features (found {constant_columns})"
    ))

    # 2. ETA MODEL
    print("\n2. ETA MODEL")

    eta_test = pd.read_csv(ROOT / "data/test.csv")
    eta_model = joblib.load(ROOT / "models/eta_pipeline.joblib")

    eta_freq = train["restaurant_id"].value_counts()
    X_eta = build_features(eta_test.copy(), eta_freq)

    eta_predictions = eta_model.predict(X_eta)
    y_eta = eta_test["delivery_time_min"]

    eta_rmse = np.sqrt(mean_squared_error(y_eta, eta_predictions))
    baseline_rmse = 14.11
    improvement = (baseline_rmse - eta_rmse) / baseline_rmse

    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    print(f"Model RMSE: {eta_rmse:.4f}")
    print(f"Improvement: {improvement:.2%}")

    results.append(check(
        improvement >= 0.30,
        "ETA RMSE improvement is at least 30%"
    ))

    results.append(check(
        np.isfinite(eta_predictions).all() and (eta_predictions > 0).all(),
        "ETA predictions are finite and positive"
    ))

    # 3. CANCELLATION MODEL
    print("\n3. CANCELLATION MODEL")

    cancel_test = pd.read_csv(ROOT / "data/cancel_test.csv")
    cancel_model = joblib.load(ROOT / "models/cancel_pipeline.joblib")

    cancel_freq = cancel_train["restaurant_id"].value_counts()
    X_cancel = build_features(cancel_test.drop(columns=["cancelled"]).copy(), cancel_freq)
    y_cancel = cancel_test["cancelled"]

    probabilities = cancel_model.predict_proba(X_cancel)[:, 1]

    pr_auc = average_precision_score(y_cancel, probabilities)
    positive_rate = y_cancel.mean()

    print(f"Positive rate: {positive_rate:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"PR-AUC / positive rate: {pr_auc / positive_rate:.2f}x")

    results.append(check(
        pr_auc >= 2 * positive_rate,
        "PR-AUC is at least twice the positive-class rate"
    ))

    results.append(check(
        np.isfinite(probabilities).all(),
        "Cancellation probabilities are finite"
    ))

    with open(ROOT / "models/cancel_threshold.json", "r", encoding="utf-8") as f:
        threshold_data = json.load(f)

    threshold = float(threshold_data["threshold"])
    labels = (probabilities >= threshold).astype(int)

    results.append(check(
        set(np.unique(labels)).issubset({0, 1}),
        "Cancellation labels contain only 0 and 1"
    ))

    # 4. FINAL RESULT
    print("\n" + "=" * 50)

    passed = sum(results)
    total = len(results)

    print(f"RELEASE GATES: {passed}/{total} PASSED")

    if passed == total:
        print("RELEASE STATUS: PASSED")
        return 0

    print("RELEASE STATUS: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())

