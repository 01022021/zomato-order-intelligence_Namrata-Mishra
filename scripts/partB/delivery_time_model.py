
# ============================================================
# PART B - STAGE 1: DELIVERY TIME REGRESSION
# Complete simplified version
# ============================================================

from pathlib import Path
import sys

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = PROJECT_ROOT / "data"
MODEL_FOLDER = PROJECT_ROOT / "models"
REPORT_FOLDER = PROJECT_ROOT / "reports"

MODEL_FOLDER.mkdir(exist_ok=True)
REPORT_FOLDER.mkdir(exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features

print("=" * 55)
print("PART B - STAGE 1: DELIVERY TIME REGRESSION")
print("=" * 55)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

train_data = pd.read_csv(DATA_FOLDER / "train.csv")
test_data = pd.read_csv(DATA_FOLDER / "test.csv")

print("\nTraining data:", train_data.shape)
print("Test data:", test_data.shape)

target = "delivery_time_min"

train_data[target] = pd.to_numeric(
    train_data[target], errors="coerce"
)

test_data[target] = pd.to_numeric(
    test_data[target], errors="coerce"
)

train_data = train_data.dropna(subset=[target])
test_data = test_data.dropna(subset=[target])

X = train_data.drop(columns=[target])
y = train_data[target]

X_test = test_data.drop(columns=[target])
y_test = test_data[target]

# ------------------------------------------------------------
# 3. TRAIN / VALIDATION SPLIT
# ------------------------------------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))

# ------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ------------------------------------------------------------

restaurant_counts = X_train["restaurant_id"].value_counts()

def feature_function(data):
    return build_features(data, restaurant_counts)

train_features = feature_function(X_train)
val_features = feature_function(X_val)

numeric_columns = train_features.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = train_features.select_dtypes(
    exclude=["number"]
).columns.tolist()

# ------------------------------------------------------------
# 5. PREPROCESSING
# ------------------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        drop="first"
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# ------------------------------------------------------------
# 6. BASELINE MODEL
# ------------------------------------------------------------

baseline_prediction = np.full(
    len(y_val), y_train.mean()
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_val, baseline_prediction)
)

baseline_mae = mean_absolute_error(
    y_val, baseline_prediction
)

print("\nBASELINE MODEL")
print("RMSE:", round(baseline_rmse, 2))
print("MAE:", round(baseline_mae, 2))

# ------------------------------------------------------------
# 7. LINEAR REGRESSION
# ------------------------------------------------------------

linear_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(train_features, y_train)

linear_prediction = linear_model.predict(val_features)

linear_rmse = np.sqrt(
    mean_squared_error(y_val, linear_prediction)
)

linear_mae = mean_absolute_error(
    y_val, linear_prediction
)

linear_r2 = r2_score(y_val, linear_prediction)

print("\nLINEAR REGRESSION")
print("RMSE:", round(linear_rmse, 2))
print("MAE:", round(linear_mae, 2))
print("R2:", round(linear_r2, 4))

# ------------------------------------------------------------
# 8. ELASTICNET MODEL TUNING
# ------------------------------------------------------------

elastic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", ElasticNet(max_iter=50000))
])

parameter_grid = {
    "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    "model__l1_ratio": [0.1, 0.5, 0.9]
}

cv = KFold(
    n_splits=5, shuffle=True, random_state=42
)

elastic_search = GridSearchCV(
    elastic_pipeline,
    parameter_grid,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

print("\nTraining ElasticNet model...")

elastic_search.fit(train_features, y_train)

best_model = elastic_search.best_estimator_

elastic_prediction = best_model.predict(val_features)

elastic_rmse = np.sqrt(
    mean_squared_error(y_val, elastic_prediction)
)

elastic_mae = mean_absolute_error(
    y_val, elastic_prediction
)

elastic_r2 = r2_score(y_val, elastic_prediction)

print("\nELASTICNET VALIDATION RESULTS")
print("Best parameters:", elastic_search.best_params_)
print("RMSE:", round(elastic_rmse, 2))
print("MAE:", round(elastic_mae, 2))
print("R2:", round(elastic_r2, 4))

# ------------------------------------------------------------
# 9. MODEL COMPARISON
# ------------------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Baseline",
        "RMSE": baseline_rmse,
        "MAE": baseline_mae,
        "R2": np.nan
    },
    {
        "Model": "Linear Regression",
        "RMSE": linear_rmse,
        "MAE": linear_mae,
        "R2": linear_r2
    },
    {
        "Model": "ElasticNet",
        "RMSE": elastic_rmse,
        "MAE": elastic_mae,
        "R2": elastic_r2
    }
])

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

# ------------------------------------------------------------
# 10. FINAL MODEL TRAINING ON ALL TRAINING DATA
# ------------------------------------------------------------

print("\nTraining final model on complete training dataset...")

full_train_features = feature_function(X)

# Rebuild preprocessing for the complete training dataset
full_numeric = full_train_features.select_dtypes(
    include=["number"]
).columns.tolist()

full_categorical = full_train_features.select_dtypes(
    exclude=["number"]
).columns.tolist()

full_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), full_numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ))
    ]), full_categorical)
])

final_model = Pipeline([
    ("preprocessor", full_preprocessor),
    ("model", ElasticNet(
        alpha=elastic_search.best_params_["model__alpha"],
        l1_ratio=elastic_search.best_params_["model__l1_ratio"],
        max_iter=50000
    ))
])

final_model.fit(full_train_features, y)

# ------------------------------------------------------------
# 11. TEST EVALUATION
# ------------------------------------------------------------

test_features = feature_function(X_test)

test_prediction = final_model.predict(test_features)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_prediction)
)

test_mae = mean_absolute_error(
    y_test, test_prediction
)

test_r2 = r2_score(y_test, test_prediction)

test_baseline_prediction = np.full(
    len(y_test), y.mean()
)

test_baseline_rmse = np.sqrt(
    mean_squared_error(y_test, test_baseline_prediction)
)

test_improvement = (
    (test_baseline_rmse - test_rmse)
    / test_baseline_rmse
) * 100

print("\nFINAL TEST RESULTS")
print("------------------")
print("Test rows:", len(y_test))
print("Baseline RMSE:", round(test_baseline_rmse, 2))
print("Model RMSE:", round(test_rmse, 2))
print("Model MAE:", round(test_mae, 2))
print("Model R2:", round(test_r2, 4))
print("Improvement:", round(test_improvement, 2), "%")

# ------------------------------------------------------------
# 12. SEGMENTED ERROR ANALYSIS
# ------------------------------------------------------------

error_data = test_features[
    ["city", "weather", "distance_band"]
].copy()

error_data["Absolute_Error"] = np.abs(
    y_test.to_numpy() - test_prediction
)

def segment_analysis(column):
    return error_data.groupby(
        column, dropna=False
    )["Absolute_Error"].agg(
        ["count", "mean"]
    ).reset_index()

city_errors = segment_analysis("city")
weather_errors = segment_analysis("weather")
distance_errors = segment_analysis("distance_band")

print("\nERROR BY CITY")
print(city_errors.to_string(index=False))

print("\nERROR BY WEATHER")
print(weather_errors.to_string(index=False))

print("\nERROR BY DISTANCE")
print(distance_errors.to_string(index=False))

# ------------------------------------------------------------
# 13. SAVE FINAL MODEL
# ------------------------------------------------------------

model_path = MODEL_FOLDER / "eta_pipeline.joblib"

joblib.dump(final_model, model_path)

print("\nFinal model saved:", model_path)

# ------------------------------------------------------------
# 14. SAVE EXPERIMENT LOG
# ------------------------------------------------------------

experiment_log = comparison.copy()

experiment_log.to_csv(
    REPORT_FOLDER / "partB_eta_experiment_log.csv",
    index=False
)

# ------------------------------------------------------------
# 15. SAVE FINAL REPORT
# ------------------------------------------------------------

report_path = REPORT_FOLDER / "partB_eta_model.md"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("# Part B - Stage 1: Delivery Time Regression\n\n")

    report.write("## Dataset\n\n")
    report.write(f"- Training rows: {len(X)}\n")
    report.write(f"- Test rows: {len(X_test)}\n")
    report.write("- Target: delivery_time_min\n")

    report.write("\n## Validation Results\n\n")
    report.write(comparison.to_markdown(index=False))

    report.write("\n\n## Best ElasticNet Parameters\n\n")
    report.write(str(elastic_search.best_params_))

    report.write("\n\n## Final Test Results\n\n")
    report.write(f"- Baseline RMSE: {test_baseline_rmse:.4f}\n")
    report.write(f"- Model RMSE: {test_rmse:.4f}\n")
    report.write(f"- Model MAE: {test_mae:.4f}\n")
    report.write(f"- Model R2: {test_r2:.4f}\n")
    report.write(f"- Improvement: {test_improvement:.2f}%\n")

    report.write("\n## Error Analysis by City\n\n")
    report.write(city_errors.to_markdown(index=False))

    report.write("\n\n## Error Analysis by Weather\n\n")
    report.write(weather_errors.to_markdown(index=False))

    report.write("\n\n## Error Analysis by Distance Band\n\n")
    report.write(distance_errors.to_markdown(index=False))

    report.write("\n\n## Leakage Register\n\n")
    report.write(
        "| Column | Decision | Reason |\n"
        "|---|---|---|\n"
        "| order_id | Excluded | Identifier |\n"
        "| customer_id | Excluded | Identifier |\n"
        "| cancelled | Excluded | Outcome information |\n"
        "| refund_issued | Excluded | Outcome information |\n"
        "| delivery_time_min | Target | Prediction target |\n"
        "| prep_time_min | Excluded | Not available at order placement |\n"
        "| rider_load | Excluded | Not reliably available at order placement |\n"
        "| avg_prep_min | Included | Historical restaurant information |\n"
    )

    report.write("\n\n## Saved Model\n\n")
    report.write("- `models/eta_pipeline.joblib`\n")

print("\nReport saved:", report_path)

print("\n" + "=" * 55)
print("PART B STAGE 1 COMPLETED")
print("=" * 55)
