
import pandas as pd
from pathlib import Path

# Locate project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load training dataset
train_file = PROJECT_ROOT / "data" / "train.csv"
df = pd.read_csv(train_file)

print("\nTRAINING DATASET OVERVIEW")
print("------------------------")

print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDELIVERY TIME SUMMARY")
print(df["delivery_time_min"].describe())

print("\nFIRST 5 ROWS")
print(df.head())
