import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def clean_weather(series):
    return (
        series.fillna("missing")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"nan": "missing", "na": "missing", "": "missing"})
    )


def drift_status(psi):
    if psi < 0.10:
        return "No drift"
    elif psi <= 0.20:
        return "Monitor"
    return "Significant drift"


def calculate_psi(expected, actual):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Small smoothing value prevents division by zero.
    expected = expected + 1e-4
    actual = actual + 1e-4

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(reference, current, feature):
    ref = pd.to_numeric(reference[feature], errors="coerce").dropna()
    cur = pd.to_numeric(current[feature], errors="coerce").dropna()

    if len(ref) == 0 or len(cur) == 0:
        return {
            "feature": feature,
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "psi": np.nan,
            "bins": 0,
            "status": "Insufficient data",
        }

    ks = ks_2samp(ref, cur)

    # Assignment specifies one bin for promo_used.
    if feature == "promo_used":
        psi = 0.0
        bins = 1
    else:
        quantiles = np.linspace(0, 1, 11)
        edges = np.unique(ref.quantile(quantiles).to_numpy())

        if len(edges) < 2:
            psi = 0.0
            bins = 1
        else:
            # Use reference quantile edges, with open-ended outer bins.
            edges[0] = -np.inf
            edges[-1] = np.inf

            ref_bins = pd.cut(ref, bins=edges, include_lowest=True)
            cur_bins = pd.cut(cur, bins=edges, include_lowest=True)

            expected_counts = (
                ref_bins.value_counts(sort=False).to_numpy(dtype=float)
            )
            actual_counts = (
                cur_bins.value_counts(sort=False).to_numpy(dtype=float)
            )

            psi = calculate_psi(expected_counts, actual_counts)
            bins = len(expected_counts)

    return {
        "feature": feature,
        "ks_statistic": round(float(ks.statistic), 6),
        "ks_p_value": round(float(ks.pvalue), 6),
        "psi": round(psi, 6),
        "bins": bins,
        "status": drift_status(psi),
    }


def categorical_drift(reference, current, feature):
    ref = clean_weather(reference[feature])
    cur = clean_weather(current[feature])

    expected_counts = (
        ref.value_counts().reindex(WEATHER_CATEGORIES, fill_value=0).to_numpy()
    )
    actual_counts = (
        cur.value_counts().reindex(WEATHER_CATEGORIES, fill_value=0).to_numpy()
    )

    psi = calculate_psi(expected_counts, actual_counts)

    return {
        "feature": feature,
        "psi": round(psi, 6),
        "categories": len(WEATHER_CATEGORIES),
        "status": drift_status(psi),
    }


def run_comparison(reference, current, label):
    results = []

    for feature in NUMERIC_FEATURES:
        results.append(numeric_drift(reference, current, feature))

    weather_result = categorical_drift(reference, current, "weather")

    numeric_df = pd.DataFrame(results)
    weather_df = pd.DataFrame([weather_result])

    numeric_df.to_csv(
        REPORTS / f"drift_numeric_{label}.csv", index=False
    )
    weather_df.to_csv(
        REPORTS / f"drift_weather_{label}.csv", index=False
    )

    print(f"\n{'=' * 65}")
    print(f"DRIFT RESULTS: {label.upper()}")
    print("=" * 65)
    print("\nNUMERIC FEATURES")
    print(numeric_df.to_string(index=False))
    print("\nWEATHER")
    print(weather_df.to_string(index=False))

    return numeric_df, weather_df


def main():
    print("ZOMATO DRIFT MONITORING")

    reference = pd.read_csv(DATA / "train.csv")
    original_test = pd.read_csv(DATA / "test.csv")
    cancellation_test = pd.read_csv(DATA / "cancel_test.csv")

    required = NUMERIC_FEATURES + ["weather"]

    for name, frame in [
        ("train", reference),
        ("test", original_test),
        ("cancel_test", cancellation_test),
    ]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")

    print(f"Reference training rows: {len(reference)}")
    print(f"Original test rows: {len(original_test)}")
    print(f"Cancellation test rows: {len(cancellation_test)}")

    # Comparison 1: original test data.
    run_comparison(reference, original_test, "original_test")

    # Create a separate shifted copy; never overwrite source data.
    shifted = cancellation_test.copy()

    shifted["distance_km"] = (
        pd.to_numeric(shifted["distance_km"], errors="coerce") + 4
    )

    # Set exactly 25% of the 2,392 rows to heavy_rain.
    target_heavy = int(round(len(shifted) * 0.25))
    rng = np.random.default_rng(42)

    all_indices = np.arange(len(shifted))
    selected = rng.choice(all_indices, size=target_heavy, replace=False)

    shifted["weather"] = clean_weather(shifted["weather"])
    shifted.loc[:, "weather"] = shifted["weather"].replace(
        "heavy_rain", "clear"
    )
    shifted.loc[selected, "weather"] = "heavy_rain"

    shifted.to_csv(DATA / "cancel_test_shifted.csv", index=False)

    actual_heavy = int((shifted["weather"] == "heavy_rain").sum())

    print("\nSHIFTED DATA CREATED")
    print(f"Rows: {len(shifted)}")
    print(f"Distance shift: +4 km")
    print(f"Heavy-rain rows: {actual_heavy}")
    print(f"Heavy-rain share: {actual_heavy / len(shifted):.2%}")

    assert actual_heavy == target_heavy
    assert len(shifted) == len(cancellation_test)

    # Comparison 2: deliberately shifted cancellation holdout.
    run_comparison(reference, shifted, "shifted_test")

    report = """# Part E - Data Drift Monitoring

## Method

The reference dataset is data/train.csv. The original comparison uses
data/test.csv. A separate shifted dataset is created from
data/cancel_test.csv and saved as data/cancel_test_shifted.csv.

Numeric drift is evaluated using the two-sample Kolmogorov-Smirnov test
and Population Stability Index (PSI). PSI uses up to 10 reference
quantile bins, removes duplicate quantile edges, and applies 1e-4
smoothing to avoid zero proportions. promo_used is treated as one bin,
as specified in the assignment.

Weather drift is evaluated using categorical PSI for clear, rain,
heavy_rain, and missing.

## PSI interpretation

- PSI below 0.10: No drift.
- PSI from 0.10 to 0.20: Monitor.
- PSI above 0.20: Significant drift.

## Deliberate shift

The shifted dataset adds 4 km to distance_km and sets exactly 25% of
weather values to heavy_rain using random seed 42. The original files
are preserved.

See drift_numeric_original_test.csv, drift_weather_original_test.csv,
drift_numeric_shifted_test.csv, and drift_weather_shifted_test.csv
for the measured results.

## Retraining rule

Investigate features with PSI above 0.10 and monitor whether the shift
persists. Consider retraining only when significant drift is sustained
and confirmed to affect model performance on newly labelled data;
validate the replacement model before deployment.
"""
    (REPORTS / "partE_drift_report.md").write_text(report, encoding="utf-8")

    print("\nSaved drift reports in reports/")
    print("Saved shifted data: data/cancel_test_shifted.csv")
    print("DRIFT MONITORING COMPLETED")


if __name__ == "__main__":
    main()
