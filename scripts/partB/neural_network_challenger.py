from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features import build_features

DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TARGET = "delivery_time_min"


def to_dense(data):
    if hasattr(data, "toarray"):
        return data.toarray()
    return data


def make_preprocessor(numeric_columns, categorical_columns):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ))
    ])

    return ColumnTransformer([
        ("num", numeric, numeric_columns),
        ("cat", categorical, categorical_columns)
    ])


def evaluate(name, actual, predicted):
    return {
        "Model": name,
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted))
    }


def main():
    print("=" * 60)
    print("PART B - STAGE 3: NEURAL NETWORK CHALLENGER")
    print("=" * 60)

    train = pd.read_csv(DATA / "train.csv")
    train[TARGET] = pd.to_numeric(train[TARGET], errors="coerce")
    train = train.dropna(subset=[TARGET])

    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    restaurant_counts = X_train["restaurant_id"].value_counts()

    train_features = build_features(X_train, restaurant_counts)
    val_features = build_features(X_val, restaurant_counts)

    numeric_columns = train_features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = train_features.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Reuse the tuned ElasticNet hyperparameters from the saved model.
    saved_model = joblib.load(MODELS / "eta_pipeline.joblib")
    elastic_params = saved_model.named_steps["model"].get_params()

    alpha = elastic_params["alpha"]
    l1_ratio = elastic_params["l1_ratio"]

    print("\nElasticNet parameters:", {
        "alpha": alpha,
        "l1_ratio": l1_ratio
    })

    # ElasticNet challenger baseline, trained only on this split's training data.
    elastic_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(
            numeric_columns, categorical_columns
        )),
        ("model", ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=50000
        ))
    ])

    elastic_pipeline.fit(train_features, y_train)
    elastic_predictions = elastic_pipeline.predict(val_features)

    # Neural-network model.
    mlp_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(
            numeric_columns, categorical_columns
        )),
        ("dense", FunctionTransformer(
            to_dense, accept_sparse=True
        )),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42
        ))
    ])

    print("\nTraining neural-network challenger...")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mlp_pipeline.fit(train_features, y_train)

    mlp_predictions = mlp_pipeline.predict(val_features)

    baseline_predictions = np.full(len(y_val), y_train.mean())

    results = pd.DataFrame([
        evaluate("Mean Baseline", y_val, baseline_predictions),
        evaluate("ElasticNet", y_val, elastic_predictions),
        evaluate("MLP Neural Network", y_val, mlp_predictions)
    ])

    print("\nVALIDATION COMPARISON")
    print(results.to_string(index=False))

    print("\nNeural network iterations:",
          mlp_pipeline.named_steps["model"].n_iter_)

    if caught:
        print("Training warnings:")
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                print(str(warning.message))

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    model_path = MODELS / "eta_mlp_challenger.joblib"
    joblib.dump(mlp_pipeline, model_path)

    results.to_csv(
        REPORTS / "partB_neural_network_comparison.csv",
        index=False
    )

    best_row = results.loc[results["RMSE"].idxmin()]

    report_path = REPORTS / "partB_neural_network_challenger.md"

    with open(report_path, "w", encoding="utf-8") as report:
        report.write("# Part B - Stage 3: Neural Network Challenger\n\n")
        report.write("## Method\n\n")
        report.write(
            "- Model: sklearn MLPRegressor\n"
            "- Hidden layers: (64, 32)\n"
            "- Activation: ReLU\n"
            "- Optimizer: Adam\n"
            "- Early stopping: enabled\n"
            "- Random state: 42\n"
            "- Validation split: 20%, random state 42\n"
            "- Preprocessing: median imputation, standard scaling "
            "and one-hot encoding\n\n"
        )
        report.write("## Validation results\n\n")
        report.write(results.to_markdown(index=False))
        report.write("\n\n## Best validation model\n\n")
        report.write(
            f"- Model: {best_row['Model']}\n"
            f"- RMSE: {best_row['RMSE']:.4f}\n"
            f"- MAE: {best_row['MAE']:.4f}\n"
            f"- R2: {best_row['R2']:.4f}\n"
        )
        report.write(
            "\n## Interpretation\n\n"
            "The neural network is evaluated as a challenger. "
            "It does not automatically replace ElasticNet. "
            "The final model choice should be based on validation "
            "performance and reproducibility.\n"
        )

    print("\nSaved model:", model_path)
    print("Saved comparison:", REPORTS / "partB_neural_network_comparison.csv")
    print("Saved report:", report_path)
    print("\nNEURAL NETWORK CHALLENGER COMPLETED")


if __name__ == "__main__":
    main()
