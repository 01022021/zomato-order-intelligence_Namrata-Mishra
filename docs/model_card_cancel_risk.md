# Model Card: Cancellation Risk Prediction

## 1. Model overview
- Project: Zomato Order Intelligence Platform
- Task: Binary classification
- Target: cancelled
- Selected model: Logistic Regression
- Artifact: models/cancel_pipeline.joblib
- Decision threshold: 0.11

## 2. Intended use
Estimate the probability that an order will be cancelled.
The score may help support teams identify orders that could benefit
from proactive confirmation or assistance.

The prediction must not automatically deny refunds, cancel orders,
or penalise customers, restaurants or delivery partners.

## 3. Training data
- Training records: 9,568
- Test records: 2,392
- Training cancellations: 626
- Test cancellations: 157
- Training cancellation rate: approximately 6.54%
- Test cancellation rate: approximately 6.56%

## 4. Features and leakage controls
The model uses order-time features, including distance, order value,
items, weather, payment mode, promotion usage, time features and
historical restaurant information.

Excluded:
- order_id and customer_id: identifiers.
- refund_issued: unavailable at order time.
- delivery_time_min: unavailable at order time.
- prep_time_min and rider_load: excluded from the prediction feature set.

A separate leakage demonstration produced ROC-AUC 0.9975 using
post-outcome information. Those leakage features are not used by
the final model.

## 5. Model selection
Five-fold cross-validation compared Logistic Regression,
class-weighted Logistic Regression, SMOTE Logistic Regression,
Random Forest and XGBoost.

Selected model: Logistic Regression.
Its mean cross-validation PR-AUC was 0.2025.
The top model results were close: XGBoost achieved 0.2001 and
class-weighted Logistic Regression achieved 0.1976.
Selection was based on PR-AUC, not accuracy.

## 6. Test performance

| Metric | Default threshold 0.50 | Selected threshold 0.11 |
|---|---:|---:|
| Precision | 0.6364 | 0.2124 |
| Recall | 0.0446 | 0.5032 |
| F1 | 0.0833 | 0.2987 |
| ROC-AUC | 0.7599 | 0.7599 |
| PR-AUC | 0.2436 | 0.2436 |

At threshold 0.11:
- True positives: 79
- False positives: 293
- True negatives: 1,942
- False negatives: 78

## 7. Business costs
- False-negative cost assumption: INR 120.
- False-positive cost assumption: INR 15.
- Training out-of-fold cost per 1,000 orders: INR 6,231.71.
- Test cost per 1,000 orders: INR 5,750.42.

These costs are project assumptions and should be validated against
real operational costs before production decisions.

## 8. Explainability
SHAP analysis identified distance, heavy-rain weather and
cash-on-delivery payment as important contributors in an example
high-risk prediction.
SHAP explanations describe model behavior; they do not establish
causation.

## 9. Fairness evaluation
Test-set city comparison at threshold 0.11:
- Demographic parity difference: 0.0965.
- Equal opportunity difference: 0.3260.
- Selection ratio, minimum/maximum: 0.5631.
- The selection ratio is below the 0.80 review threshold.

City-level TPR and selection rates differ. These findings require
investigation, not an automatic conclusion of discrimination.
Small city-level cancellation counts make estimates uncertain.

## 10. Limitations
- Cancellation is a relatively rare outcome.
- Threshold changes trade precision against recall.
- False-positive alerts may create unnecessary support workload.
- False negatives may miss orders needing intervention.
- Weather, restaurant operations and delivery conditions can change.
- Performance and fairness may change over time.

## 11. Human oversight
Use the score to prioritise support, not to make punitive decisions.
Review uncertain or high-impact cases through a human support process.
Monitor performance, drift, city-level fairness and false-positive
workload regularly.

## 12. Versioning
Model artifact: models/cancel_pipeline.joblib
Threshold artifact: models/cancel_threshold.json
Selected threshold: 0.11
