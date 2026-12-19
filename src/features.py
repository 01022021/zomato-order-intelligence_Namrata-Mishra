
import pandas as pd
import numpy as np
from pathlib import Path


def build_features(df, freq_counts):
    """Build features available when a customer places an order."""

    data = df.copy()

    data["restaurant_id"] = data["restaurant_id"].astype(str)

    project_root = Path(__file__).resolve().parents[1]
    restaurant_path = project_root / "data" / "restaurants.csv"

    if not restaurant_path.exists():
        raise FileNotFoundError(
            f"Restaurant file not found: {restaurant_path}"
        )

    restaurants = pd.read_csv(restaurant_path)
    restaurants["restaurant_id"] = (
        restaurants["restaurant_id"].astype(str)
    )

    data = data.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "rating",
        "avg_prep_min"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data["order_ts"] = pd.to_datetime(
        data["order_ts"], errors="coerce"
    )

    data["order_hour"] = data["order_ts"].dt.hour
    data["order_day"] = data["order_ts"].dt.dayofweek
    data["order_month"] = data["order_ts"].dt.month

    data["is_weekend"] = (
        data["order_day"].isin([5, 6]).astype(int)
    )

    data["is_peak_hour"] = (
        data["order_hour"].between(19, 21).astype(int)
    )

    data["hour_sin"] = np.sin(
        2 * np.pi * data["order_hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["order_hour"] / 24
    )

    frequency_map = {
        str(key): value
        for key, value in freq_counts.items()
    }

    data["restaurant_frequency"] = (
        data["restaurant_id"]
        .map(frequency_map)
        .fillna(0)
    )

    rain_indicator = (
        data["weather"]
        .astype(str)
        .str.lower()
        .str.contains("rain", na=False)
        .astype(int)
    )

    data["distance_x_rain"] = (
        data["distance_km"] * rain_indicator
    )

    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-float("inf"), 2, 5, 10, float("inf")],
        labels=["short", "medium", "long", "very_long"]
    )

    # Only information available at order placement
    feature_columns = [
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "weather",
        "payment_mode",
        "promo_used",
        "order_hour",
        "order_day",
        "order_month",
        "is_weekend",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_frequency",
        "distance_x_rain",
        "distance_band",
        "cuisine",
        "rating",
        "avg_prep_min",
        "price_tier"
    ]

    return data[feature_columns].copy()
