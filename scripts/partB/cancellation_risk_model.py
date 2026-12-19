
from pathlib import Path
import sys
import json
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features

DATA = PROJECT_ROOT / "data"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"

REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42
FN_COST = 120
FP_COST = 15

print("=" * 60)
print("PART B - STAGE 2: CANCELLATION RISK")
print("=" * 60)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA / "cancel_train.csv")
test_df = pd.read_csv(DATA / "cancel_test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

print("\nTRAIN CLASS COUNTS")
print(y_train.value_counts())

print("\nTEST CLASS COUNTS")
print(y_test.value_counts())

dummy_accuracy = y_test.value_counts(normalize=True).max()
no_skill_pr_auc = y_test.mean()

print("\nDUMMY ACCURACY:", round(dummy_accuracy, 4))
print("NO-SKILL PR-AUC:", round(no_skill_pr_auc, 4))

# --------------------------------------------------
# 2. LEAKAGE DEMONSTRATION
# --------------------------------------------------

leak_features = ["refund_issued", "delivery_time_min"]

leak_model = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("model", LogisticRegression(max_iter=1000))
])

leak_model.fit(train_df[leak_features], y_train)

leak_prob = leak_model.predict_proba(
    test_df[leak_features]
)[:, 1]

leak_auc = roc_auc_score(y_test, leak_prob)

print("\nLEAKAGE DEMONSTRATION ROC-AUC:", round(leak_auc, 4))

# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

freq_counts = train_df["restaurant_id"].value_counts()

X_train = build_features(train_df, freq_counts)
X_test = build_features(test_df, freq_counts)

numeric_cols = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_cols = [
    col for col in X_train.columns
    if col not in numeric_cols
]

def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

# --------------------------------------------------
# 4. FIVE CLASSIFICATION APPROACHES
# --------------------------------------------------

negatives = int((y_train == 0).sum())
positives = int((y_train == 1).sum())

models = {
    "Logistic Regression": Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Logistic Class Weight": Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ]),

    "Logistic SMOTE": ImbPipeline([
        ("prep", make_preprocessor()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Random Forest": Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("prep", make_preprocessor()),
        ("model", XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=negatives / positives,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}

cv_results = []

print("\nFIVE-FOLD CROSS VALIDATION")
print("-" * 60)

for name, model in models.items():
    print("\nTraining:", name)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    result = {"Model": name}

    for metric in scoring:
        result[metric.upper()] = scores[
            "test_" + metric
        ].mean()

        result[metric.upper() + "_STD"] = scores[
            "test_" + metric
        ].std()

    cv_results.append(result)

    print(
        "PR-AUC:", round(result["PR_AUC"], 4),
        "| Recall:", round(result["RECALL"], 4),
        "| F1:", round(result["F1"], 4)
    )

cv_table = pd.DataFrame(cv_results)

cv_table.to_csv(
    REPORTS / "partB_cancel_cv.csv",
    index=False
)

print("\nCROSS VALIDATION COMPARISON")
print(cv_table.round(4).to_string(index=False))

# --------------------------------------------------
# 5. SELECT AND FIT FINAL MODEL
# --------------------------------------------------

best_name = cv_table.sort_values(
    "PR_AUC", ascending=False
).iloc[0]["Model"]

best_model = models[best_name]
best_model.fit(X_train, y_train)

print("\nSELECTED MODEL:", best_name)

test_prob = best_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 6. METRICS AND MANUAL CONFUSION MATRIX CHECK
# --------------------------------------------------

def calculate_metrics(actual, predicted, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    manual_precision = tp / (tp + fp) if tp + fp else 0
    manual_recall = tp / (tp + fn) if tp + fn else 0

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if manual_precision + manual_recall else 0
    )

    assert np.isclose(precision, manual_precision)
    assert np.isclose(recall, manual_recall)
    assert np.isclose(f1, manual_f1)

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc_score(actual, probabilities),
        "PR-AUC": average_precision_score(actual, probabilities)
    }

default_pred = (test_prob >= 0.50).astype(int)

default_metrics = calculate_metrics(
    y_test, default_pred, test_prob
)

print("\nDEFAULT THRESHOLD METRICS")
print(default_metrics)

print("\nFIVE SAMPLE PREDICTIONS")
print(pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Probability": test_prob[:5],
    "Prediction": default_pred[:5]
}).to_string(index=False))

# --------------------------------------------------
# 7. OUT-OF-FOLD PROBABILITIES FOR THRESHOLD TUNING
# --------------------------------------------------

oof_prob = np.zeros(len(y_train))

for fold_train, fold_valid in cv.split(X_train, y_train):

    fold_model = clone(best_model)

    fold_model.fit(
        X_train.iloc[fold_train],
        y_train.iloc[fold_train]
    )

    oof_prob[fold_valid] = fold_model.predict_proba(
        X_train.iloc[fold_valid]
    )[:, 1]

threshold_results = []

for threshold in np.arange(0.05, 0.951, 0.01):

    predictions = (oof_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train, predictions, labels=[0, 1]
    ).ravel()

    cost = (
        FN_COST * fn + FP_COST * fp
    ) / len(y_train) * 1000

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "cost_per_1000": float(cost),
        "FN": int(fn),
        "FP": int(fp)
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    REPORTS / "partB_threshold_sweep.csv",
    index=False
)

best_threshold_row = threshold_df.loc[
    threshold_df["cost_per_1000"].idxmin()
]

best_threshold = float(best_threshold_row["threshold"])

print("\nBEST THRESHOLD:", best_threshold)

with open(MODELS / "cancel_threshold.json", "w") as file:
    json.dump({
        "threshold": best_threshold,
        "false_negative_cost": FN_COST,
        "false_positive_cost": FP_COST
    }, file, indent=4)

# --------------------------------------------------
# 8. TEST COST AT TUNED THRESHOLD
# --------------------------------------------------

tuned_pred = (test_prob >= best_threshold).astype(int)

tuned_metrics = calculate_metrics(
    y_test, tuned_pred, test_prob
)

tn, fp, fn, tp = confusion_matrix(
    y_test, tuned_pred, labels=[0, 1]
).ravel()

test_cost = (
    FN_COST * fn + FP_COST * fp
) / len(y_test) * 1000

print("\nTUNED TEST METRICS")
print(tuned_metrics)

print("TEST COST PER 1000:", round(test_cost, 2))

# --------------------------------------------------
# 9. DECISION TREE: UNPRUNED AND PRUNED
# --------------------------------------------------

tree_preprocessor = make_preprocessor()

X_train_transformed = tree_preprocessor.fit_transform(X_train)
X_test_transformed = tree_preprocessor.transform(X_test)

unpruned_tree = DecisionTreeClassifier(
    criterion="gini",
    class_weight=None,
    random_state=RANDOM_STATE
)

pruned_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    class_weight=None,
    random_state=RANDOM_STATE
)

unpruned_tree.fit(X_train_transformed, y_train)
pruned_tree.fit(X_train_transformed, y_train)

unpruned_train_prob = unpruned_tree.predict_proba(
    X_train_transformed
)[:, 1]

unpruned_test_prob = unpruned_tree.predict_proba(
    X_test_transformed
)[:, 1]

pruned_train_prob = pruned_tree.predict_proba(
    X_train_transformed
)[:, 1]

pruned_test_prob = pruned_tree.predict_proba(
    X_test_transformed
)[:, 1]

tree_results = {
    "Unpruned Train PR-AUC": average_precision_score(
        y_train, unpruned_train_prob
    ),
    "Unpruned Test PR-AUC": average_precision_score(
        y_test, unpruned_test_prob
    ),
    "Pruned Train PR-AUC": average_precision_score(
        y_train, pruned_train_prob
    ),
    "Pruned Test PR-AUC": average_precision_score(
        y_test, pruned_test_prob
    )
}

print("\nDECISION TREE COMPARISON")

for name, value in tree_results.items():
    print(name, ":", round(value, 4))

# Root Gini assertion
class_proportions = y_train.value_counts(normalize=True)

manual_gini = 1 - np.sum(class_proportions ** 2)

root_gini = pruned_tree.tree_.impurity[0]

print("\nROOT GINI CHECK")
print("Manual Gini:", manual_gini)
print("Tree Root Gini:", root_gini)

assert abs(root_gini - manual_gini) < 1e-9

print("Gini assertion passed!")

feature_names = tree_preprocessor.get_feature_names_out()

tree_rules = export_text(
    pruned_tree,
    feature_names=list(feature_names),
    max_depth=4
)

# --------------------------------------------------
# 10. SHAP EXPLANATIONS
# --------------------------------------------------

shap_text = "SHAP explanation not available."

try:
    import shap

    xgb_pipeline = models["XGBoost"]
    xgb_pipeline.fit(X_train, y_train)

    xgb_preprocessor = xgb_pipeline.named_steps["prep"]
    xgb_model = xgb_pipeline.named_steps["model"]

    transformed_test = xgb_preprocessor.transform(X_test)

    explainer = shap.TreeExplainer(xgb_model)

    sample_indices = [
        int(np.argmax(test_prob)),
        int(np.argsort(test_prob)[len(test_prob) // 2]),
        int(np.argmin(test_prob))
    ]

    sample = transformed_test[sample_indices]

    shap_values = explainer.shap_values(sample)

    base_value = float(np.array(explainer.expected_value).reshape(-1)[0])

    shap_text = f"SHAP base value: {base_value:.6f}\n"

    shap_feature_names = xgb_preprocessor.get_feature_names_out()

    for i, original_index in enumerate(sample_indices):

        contributions = np.array(shap_values[i]).flatten()

        top_indices = np.argsort(
            np.abs(contributions)
        )[::-1][:3]

        shap_text += f"\nTest order index: {original_index}\n"
        shap_text += f"Risk probability: {test_prob[original_index]:.4f}\n"

        for feature_index in top_indices:
            shap_text += (
                f"{shap_feature_names[feature_index]}: "
                f"{contributions[feature_index]:+.5f}\n"
            )

    print("\nSHAP EXPLANATIONS")
    print(shap_text)

except Exception as error:
    shap_text = f"SHAP calculation error: {error}"
    print("\nSHAP WARNING:", error)

# --------------------------------------------------
# 11. SAVE FINAL PIPELINE
# --------------------------------------------------

joblib.dump(
    best_model,
    MODELS / "cancel_pipeline.joblib"
)

model_size_mb = (
    MODELS / "cancel_pipeline.joblib"
).stat().st_size / (1024 * 1024)

print("\nMODEL SIZE:", round(model_size_mb, 2), "MB")

# --------------------------------------------------
# 12. GENERATE REPORT
# --------------------------------------------------

report = f"""
# Part B - Stage 2: Cancellation Risk Classification

## 1. Dataset

Training orders: {len(train_df)}
Test orders: {len(test_df)}

Training completed: {(y_train == 0).sum()}
Training cancelled: {(y_train == 1).sum()}

Test completed: {(y_test == 0).sum()}
Test cancelled: {(y_test == 1).sum()}

Dummy accuracy: {dummy_accuracy:.4f}
No-skill PR-AUC: {no_skill_pr_auc:.4f}

Accuracy is not a useful headline metric for this imbalanced dataset.
ROC-AUC measures ranking across thresholds, while PR-AUC focuses
on the rare positive cancellation class.

## 2. Leakage demonstration

Leakage ROC-AUC: {leak_auc:.4f}

refund_issued and delivery_time_min are unavailable at order time.
They are excluded from the actual prediction model.

## 3. Five-fold cross-validation

Selected model: {best_name}

{cv_table.to_markdown(index=False)}

## 4. Default threshold metrics

{json.dumps(default_metrics, indent=4)}

## 5. Threshold tuning

Selected threshold: {best_threshold:.2f}

Training out-of-fold cost per 1000:
INR {best_threshold_row['cost_per_1000']:.2f}

Test cost per 1000:
INR {test_cost:.2f}

{json.dumps(tuned_metrics, indent=4)}

## 6. Decision tree comparison

{json.dumps(tree_results, indent=4)}

Manual root Gini: {manual_gini:.6f}
Tree root Gini: {root_gini:.6f}

Pruned tree rules:

{tree_rules}

## 7. SHAP explanations

{shap_text}

## 8. Business interpretation

False negatives cost INR 120 each.
False positives cost INR 15 each.

The threshold was selected using training out-of-fold probabilities
and then evaluated on the held-out test dataset.

## 9. Final model

Selected model: {best_name}
Model size: {model_size_mb:.2f} MB

Saved to: models/cancel_pipeline.joblib
"""

with open(
    REPORTS / "partB_cancel_risk.md",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\n" + "=" * 60)
print("STAGE 2 SCRIPT FINISHED")
print("Report: reports/partB_cancel_risk.md")
print("CV: reports/partB_cancel_cv.csv")
print("Threshold sweep: reports/partB_threshold_sweep.csv")
print("Pipeline: models/cancel_pipeline.joblib")
print("Threshold: models/cancel_threshold.json")
print("=" * 60)
