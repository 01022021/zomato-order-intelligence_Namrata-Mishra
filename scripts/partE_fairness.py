import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix
from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]

# Load data
train = pd.read_csv(ROOT / "data" / "cancel_train.csv")
test = pd.read_csv(ROOT / "data" / "cancel_test.csv")

# Load model and threshold
model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json", encoding="utf-8") as f:
    threshold = json.load(f)["threshold"]

# Recreate training-set restaurant frequency features
freq_counts = train["restaurant_id"].value_counts()

# Engineer test features using the same function as training
X_test = build_features(
    test.drop(columns=["cancelled"]).copy(),
    freq_counts
)

y_true = test["cancelled"].astype(int).to_numpy()
probabilities = model.predict_proba(X_test)[:, 1]
y_pred = (probabilities >= threshold).astype(int)

# Calculate fairness metrics city by city
results = []

for city in sorted(test["city"].dropna().unique()):
    mask = test["city"].to_numpy() == city

    actual = y_true[mask]
    predicted = y_pred[mask]

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    total = len(actual)

    selection_rate = (tp + fp) / total if total else np.nan
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan

    results.append({
        "city": city,
        "total_orders": total,
        "actual_cancellations": int(actual.sum()),
        "flagged_orders": int(predicted.sum()),
        "selection_rate": selection_rate,
        "TPR": tpr,
        "FPR": fpr,
        "precision": precision,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    })

df = pd.DataFrame(results)

# Group fairness comparisons
valid_selection = df["selection_rate"].dropna()
valid_tpr = df["TPR"].dropna()

dp_difference = (
    valid_selection.max() - valid_selection.min()
    if len(valid_selection) else np.nan
)

eo_difference = (
    valid_tpr.max() - valid_tpr.min()
    if len(valid_tpr) else np.nan
)

selection_ratio = (
    valid_selection.min() / valid_selection.max()
    if len(valid_selection) and valid_selection.max() > 0
    else np.nan
)

df["selection_ratio_min_max"] = selection_ratio
df["selection_ratio_flag"] = (
    "FLAG: below 0.80"
    if pd.notna(selection_ratio) and selection_ratio < 0.80
    else "No 0.80 threshold flag"
)

# Save detailed results
report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

csv_path = report_dir / "partE_fairness_by_city.csv"
df.to_csv(csv_path, index=False)

# Save written report
report_path = report_dir / "partE_fairness_report.md"

lines = [
    "# Part E - Responsible AI Fairness Analysis",
    "",
    f"Cancellation threshold: {threshold}",
    f"Test records: {len(test)}",
    f"Actual cancellations: {int(y_true.sum())}",
    "",
    "## Fairness metrics by city",
    "",
    df.to_string(index=False),
    "",
    "## Group fairness measures",
    "",
    f"- Demographic parity difference: {dp_difference:.4f}",
    f"- Equal opportunity difference: {eo_difference:.4f}",
    f"- Selection ratio (minimum / maximum): {selection_ratio:.4f}",
    f"- Selection ratio below 0.80: "
    f"{'Yes' if pd.notna(selection_ratio) and selection_ratio < 0.80 else 'No'}",
    "",
    "## Interpretation and limitations",
    "",
    "Demographic parity difference measures the gap between the highest "
    "and lowest city selection rates.",
    "",
    "Equal opportunity difference measures the gap between the highest "
    "and lowest city true-positive rates.",
    "",
    "A selection ratio below 0.80 is a warning signal for further review, "
    "not proof of discrimination.",
    "",
    "City-level cancellation counts are relatively small, so TPR and "
    "precision can vary substantially. Results should be interpreted "
    "with sample sizes and uncertainty in mind.",
    "",
    "Mitigation should begin with checking data quality, feature behavior "
    "and operational differences across cities. Any threshold adjustment "
    "must be validated for its effect on false positives, missed "
    "cancellations and customer experience. Human review should remain "
    "available for consequential decisions.",
    "",
    "The model should not automatically deny refunds or penalize customers "
    "based solely on a cancellation-risk prediction."
]

report_path.write_text("\n".join(lines), encoding="utf-8")

print("\nZOMATO RESPONSIBLE AI - FAIRNESS ANALYSIS")
print("=" * 65)
print(f"Threshold: {threshold}")
print("\nFAIRNESS METRICS BY CITY")
print(df.to_string(index=False))
print("\nGROUP FAIRNESS MEASURES")
print(f"Demographic parity difference: {dp_difference:.4f}")
print(f"Equal opportunity difference: {eo_difference:.4f}")
print(f"Selection ratio (min/max): {selection_ratio:.4f}")
print("\nSaved:")
print(csv_path)
print(report_path)
print("\nFAIRNESS ANALYSIS COMPLETED")
