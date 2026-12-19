
# Part B - Stage 2: Cancellation Risk Classification

## 1. Dataset

Training orders: 9568
Test orders: 2392

Training completed: 8942
Training cancelled: 626

Test completed: 2235
Test cancelled: 157

Dummy accuracy: 0.9344
No-skill PR-AUC: 0.0656

Accuracy is not a useful headline metric for this imbalanced dataset.
ROC-AUC measures ranking across thresholds, while PR-AUC focuses
on the rare positive cancellation class.

## 2. Leakage demonstration

Leakage ROC-AUC: 0.9975

refund_issued and delivery_time_min are unavailable at order time.
They are excluded from the actual prediction model.

## 3. Five-fold cross-validation

Selected model: Logistic Regression

| Model                 |   PRECISION |   PRECISION_STD |    RECALL |   RECALL_STD |        F1 |     F1_STD |   ROC_AUC |   ROC_AUC_STD |   PR_AUC |   PR_AUC_STD |
|:----------------------|------------:|----------------:|----------:|-------------:|----------:|-----------:|----------:|--------------:|---------:|-------------:|
| Logistic Regression   |    0.307143 |      0.0340068  | 0.0143746 |   0.00318768 | 0.0274357 | 0.00596682 |  0.741558 |    0.0158825  | 0.202507 |    0.0185568 |
| Logistic Class Weight |    0.134414 |      0.00858955 | 0.645359  |   0.0549125  | 0.222398  | 0.0144499  |  0.740346 |    0.0145891  | 0.197592 |    0.017924  |
| Logistic SMOTE        |    0.13418  |      0.00695705 | 0.635848  |   0.0541358  | 0.221505  | 0.0122748  |  0.738421 |    0.0154646  | 0.195992 |    0.0130682 |
| Random Forest         |    0.327656 |      0.0895388  | 0.0559111 |   0.0133877  | 0.0954242 | 0.0231443  |  0.716321 |    0.00678769 | 0.188653 |    0.0137054 |
| XGBoost               |    0.1544   |      0.00823159 | 0.573435  |   0.0214735  | 0.243136  | 0.0106199  |  0.735792 |    0.00809523 | 0.200123 |    0.0161675 |

## 4. Default threshold metrics

{
    "TN": 2231,
    "FP": 4,
    "FN": 150,
    "TP": 7,
    "Precision": 0.6363636363636364,
    "Recall": 0.044585987261146494,
    "F1": 0.08333333333333333,
    "ROC-AUC": 0.7598882856695023,
    "PR-AUC": 0.24357724239614442
}

## 5. Threshold tuning

Selected threshold: 0.11

Training out-of-fold cost per 1000:
INR 6231.71

Test cost per 1000:
INR 5750.42

{
    "TN": 1942,
    "FP": 293,
    "FN": 78,
    "TP": 79,
    "Precision": 0.21236559139784947,
    "Recall": 0.5031847133757962,
    "F1": 0.29867674858223064,
    "ROC-AUC": 0.7598882856695023,
    "PR-AUC": 0.24357724239614442
}

## 6. Decision tree comparison

{
    "Unpruned Train PR-AUC": 1.0,
    "Unpruned Test PR-AUC": 0.07696038362822559,
    "Pruned Train PR-AUC": 0.20682080632953767,
    "Pruned Test PR-AUC": 0.17662945118029427
}

Manual root Gini: 0.122292
Tree root Gini: 0.122292

Pruned tree rules:

|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__distance_km <= 0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  0.27
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= 0.05
|   |   |   |--- num__avg_prep_min <= -2.23
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  -2.23
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.05
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 1
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- cat__weather_heavy_rain <= 0.50
|   |   |--- num__order_value_inr <= -0.15
|   |   |   |--- num__order_day <= 0.24
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_day >  0.24
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.15
|   |   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__weather_heavy_rain >  0.50
|   |   |--- num__rating <= -0.90
|   |   |   |--- class: 0
|   |   |--- num__rating >  -0.90
|   |   |   |--- cat__cuisine_Desserts <= 0.50
|   |   |   |   |--- class: 1
|   |   |   |--- cat__cuisine_Desserts >  0.50
|   |   |   |   |--- class: 0


## 7. SHAP explanations

SHAP base value: -0.000070

Test order index: 373
Risk probability: 0.7606
num__distance_km: +1.11534
cat__weather_heavy_rain: +0.52403
cat__payment_mode_cod: +0.50169

Test order index: 43
Risk probability: 0.0419
num__distance_km: -0.49642
num__order_value_inr: +0.38860
cat__payment_mode_cod: -0.35774

Test order index: 892
Risk probability: 0.0001
num__items: -0.98769
num__promo_used: -0.80894
num__distance_km: -0.42452


## 8. Business interpretation

False negatives cost INR 120 each.
False positives cost INR 15 each.

The threshold was selected using training out-of-fold probabilities
and then evaluated on the held-out test dataset.

## 9. Final model

Selected model: Logistic Regression
Model size: 0.01 MB

Saved to: models/cancel_pipeline.joblib
