
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read original orders dataset
input_file = PROJECT_ROOT / "data" / "orders.csv"
orders = pd.read_csv(input_file, keep_default_na=False, na_values=[""])

print("Original rows:", len(orders))

# Keep only completed orders with valid delivery times
orders["delivery_time_min"] = pd.to_numeric(
    orders["delivery_time_min"], errors="coerce"
)

orders = orders[
    (orders["cancelled"] == 0) &
    (orders["delivery_time_min"].notna()) &
    (orders["delivery_time_min"] > 0)
].copy()

print("Eligible completed orders:", len(orders))

# Split data into training (80%) and testing (20%)
train_data, test_data = train_test_split(
    orders,
    test_size=0.20,
    random_state=42
)

# Save the datasets
train_file = PROJECT_ROOT / "data" / "train.csv"
test_file = PROJECT_ROOT / "data" / "test.csv"

train_data.to_csv(train_file, index=False)
test_data.to_csv(test_file, index=False)

print("\nDATA SPLIT SUCCESSFUL")
print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))
print("Training file:", train_file)
print("Testing file:", test_file)
