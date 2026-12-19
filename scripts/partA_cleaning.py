
import pandas as pd

from src.cleaning import clean_orders


# Step 1: Load original orders dataset
orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Original dataset rows:", len(orders))


# Step 2: Clean the dataset
cleaned_orders = clean_orders(orders)


# Step 3: Display cleaning results
print("\nDATA CLEANING RESULTS")
print("---------------------")

print("Original rows:", len(orders))
print("Cleaned rows:", len(cleaned_orders))
print("Rows removed:", len(orders) - len(cleaned_orders))


# Step 4: Verify expected row count
assert len(cleaned_orders) == 11960, (
    f"Expected 11960 rows, but got {len(cleaned_orders)}"
)

print("\nSUCCESS: Expected 11,960 rows verified!")


# Step 5: Data validation checks
print("\nDATA VALIDATION")
print("---------------------")

# Check 1: No duplicate rows
assert cleaned_orders.duplicated().sum() == 0
print("PASS: No duplicate rows")


# Check 2: Exactly five expected cities
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

actual_cities = set(cleaned_orders["city"].unique())

assert actual_cities == expected_cities, (
    f"Unexpected city names: {actual_cities}"
)

print("PASS: Exactly five expected cities")


# Check 3: Every order must have at least one item
assert (cleaned_orders["items"] >= 1).all()
print("PASS: All orders have at least one item")


# Check 4: All available distances must be positive
valid_distances = cleaned_orders["distance_km"].dropna()

assert (valid_distances > 0).all()
print("PASS: All available distances are positive")


# Check 5: All timestamps must be valid
assert pd.api.types.is_datetime64_any_dtype(
    cleaned_orders["order_ts"]
)

assert cleaned_orders["order_ts"].notna().all()
print("PASS: All timestamps are valid")


# Check 6: All timestamps must be within expected date range
start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")

assert cleaned_orders["order_ts"].between(
    start_date,
    end_date
).all()

print("PASS: Timestamps are within expected date range")


# Check 7: Order values must be numeric
assert pd.api.types.is_numeric_dtype(
    cleaned_orders["order_value_inr"]
)

assert cleaned_orders["order_value_inr"].notna().all()

print("PASS: Order values are numeric")


print("\nSUCCESS: All data validation checks passed!")
