
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import joblib

from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from app.main import app
from src.features import build_features


print("=" * 60)
print("ZOMATO API - OFFLINE PREDICTION COMPARISON")
print("=" * 60)


# ---------------------------------------------------------
# 1. LOAD TRAINED MODELS
# ---------------------------------------------------------

eta_model = joblib.load(
    ROOT / "models" / "eta_pipeline.joblib"
)

cancel_model = joblib.load(
    ROOT / "models" / "cancel_pipeline.joblib"
)


# ---------------------------------------------------------
# 2. RECREATE ETA TRAINING FREQUENCY MAP
# ---------------------------------------------------------

eta_train = pd.read_csv(
    ROOT / "data" / "train.csv"
)

eta_train["delivery_time_min"] = pd.to_numeric(
    eta_train["delivery_time_min"],
    errors="coerce"
)

eta_train = eta_train.dropna(
    subset=["delivery_time_min"]
)

eta_X = eta_train.drop(
    columns=["delivery_time_min"],
    errors="ignore"
)

eta_X_train, _, _, _ = train_test_split(
    eta_X,
    eta_train["delivery_time_min"],
    test_size=0.20,
    random_state=42
)

eta_freq = (
    eta_X_train["restaurant_id"]
    .value_counts()
)


# ---------------------------------------------------------
# 3. RECREATE CANCELLATION FREQUENCY MAP
# ---------------------------------------------------------

cancel_train = pd.read_csv(
    ROOT / "data" / "cancel_train.csv"
)

cancel_freq = (
    cancel_train["restaurant_id"]
    .value_counts()
)


# ---------------------------------------------------------
# 4. LOAD TEST DATA
# ---------------------------------------------------------

test_data = pd.read_csv(
    ROOT / "data" / "test.csv"
)

required_columns = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used"
]

# Ensure all required columns exist
missing_columns = [
    col for col in required_columns
    if col not in test_data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in test.csv: {missing_columns}"
    )


# ---------------------------------------------------------
# 5. CLEAN REQUIRED TEST INPUTS
# ---------------------------------------------------------

numeric_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used"
]

for col in numeric_columns:

    test_data[col] = pd.to_numeric(
        test_data[col],
        errors="coerce"
    )

test_data["order_ts"] = pd.to_datetime(
    test_data["order_ts"],
    errors="coerce"
)

test_data = test_data.dropna(
    subset=required_columns
)

test_data = test_data[
    test_data["weather"].isin(
        ["clear", "rain", "heavy_rain"]
    )
]

test_data = test_data[
    (test_data["items"] >= 1)
    & (test_data["order_value_inr"] > 0)
    & (test_data["distance_km"] > 0)
    & (test_data["promo_used"].isin([0, 1]))
]

samples = test_data.head(5).copy()

if len(samples) != 5:
    raise ValueError(
        f"Only {len(samples)} valid test rows found; "
        "five rows are required."
    )

print("\nValid test records selected:", len(samples))


# ---------------------------------------------------------
# 6. GENERATE OFFLINE PREDICTIONS
# ---------------------------------------------------------

eta_features = build_features(
    samples,
    eta_freq
)

cancel_features = build_features(
    samples,
    cancel_freq
)

offline_eta = eta_model.predict(
    eta_features
)

offline_cancel = cancel_model.predict_proba(
    cancel_features
)[:, 1]


# ---------------------------------------------------------
# 7. COMPARE WITH API PREDICTIONS
# ---------------------------------------------------------

all_eta_match = True
all_cancel_match = True

with TestClient(app) as client:

    for i, (_, row) in enumerate(
        samples.iterrows()
    ):

        payload = {
            "restaurant_id": str(row["restaurant_id"]),
            "order_ts": row["order_ts"].strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "city": str(row["city"]),
            "items": int(row["items"]),
            "order_value_inr": float(
                row["order_value_inr"]
            ),
            "distance_km": float(
                row["distance_km"]
            ),
            "weather": str(row["weather"]),
            "payment_mode": str(
                row["payment_mode"]
            ),
            "promo_used": int(row["promo_used"])
        }

        # API ETA
        eta_response = client.post(
            "/predict/eta",
            json=payload
        )

        if eta_response.status_code != 200:
            raise RuntimeError(
                f"ETA API failed: {eta_response.text}"
            )

        api_eta = float(
            eta_response.json()["eta_minutes"]
        )

        # API cancellation
        cancel_response = client.post(
            "/predict/cancel-risk",
            json=payload
        )

        if cancel_response.status_code != 200:
            raise RuntimeError(
                f"Cancellation API failed: "
                f"{cancel_response.text}"
            )

        api_cancel = float(
            cancel_response.json()[
                "cancel_probability"
            ]
        )

        # Compare with tolerance
        eta_match = abs(
            api_eta - float(offline_eta[i])
        ) < 1e-9

        cancel_match = abs(
            api_cancel - float(offline_cancel[i])
        ) < 1e-9

        if not eta_match:
            all_eta_match = False

        if not cancel_match:
            all_cancel_match = False

        print(f"\nTest row {i + 1}")
        print(
            f"Offline ETA: {offline_eta[i]:.10f}"
        )
        print(
            f"API ETA:     {api_eta:.10f}"
        )
        print(
            "ETA result:",
            "PASS" if eta_match else "FAIL"
        )

        print(
            f"Offline cancellation: "
            f"{offline_cancel[i]:.10f}"
        )
        print(
            f"API cancellation:     "
            f"{api_cancel:.10f}"
        )
        print(
            "Cancellation result:",
            "PASS" if cancel_match else "FAIL"
        )


# ---------------------------------------------------------
# 8. FINAL VERIFICATION
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL COMPARISON RESULTS")
print("=" * 60)

print(
    "ETA offline/API match:",
    "PASS" if all_eta_match else "FAIL"
)

print(
    "Cancellation offline/API match:",
    "PASS" if all_cancel_match else "FAIL"
)

if all_eta_match and all_cancel_match:

    print(
        "\nALL FIVE OFFLINE/API COMPARISONS PASSED"
    )

else:

    raise AssertionError(
        "Offline and API predictions do not match."
    )
