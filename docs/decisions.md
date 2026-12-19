# Model Decisions, Risk Register and Human Oversight

## 1. Decision records

### DR-001: Select ElasticNet for ETA prediction

**Context:** ETA regression was evaluated using Linear Regression and ElasticNet.

**Decision:** Select ElasticNet with alpha=0.01 and l1_ratio=0.9.

**Evidence:** Test RMSE was 6.1336 minutes, compared with baseline RMSE of 14.1144. This represents a 56.54% improvement.

**Consequence:** The model provides a useful ETA estimate with a simpler, regularised regression approach. Errors remain higher for very long-distance orders.

### DR-002: Select Logistic Regression for cancellation risk

**Context:** Five candidate classifiers were evaluated using five-fold cross-validation on an imbalanced dataset.

**Decision:** Select Logistic Regression because it achieved the highest mean cross-validation PR-AUC of 0.2025.

**Consequence:** The selected model offers competitive rare-event ranking performance. XGBoost and class-weighted Logistic Regression were close alternatives, so performance should be re-evaluated periodically.

### DR-003: Use a cancellation threshold of 0.11

**Context:** The default threshold of 0.50 produced very low recall of 4.46%.

**Decision:** Select threshold 0.11 using training out-of-fold probabilities and the assumed costs of INR 120 per false negative and INR 15 per false positive.

**Evidence:** Test recall increased to 50.32%, with precision of 21.24%. Test cost was INR 5,750.42 per 1,000 orders.

**Consequence:** More potentially cancelled orders are identified, but false-positive support workload increases. The threshold must be monitored and recalibrated when operational costs change.

### DR-004: Exclude leakage and unavailable features

**Context:** Post-outcome features such as refund_issued and delivery_time_min can make evaluation unrealistically optimistic. prep_time_min and rider_load are not reliably available at order placement.

**Decision:** Exclude these features from the actual order-time cancellation model.

**Consequence:** The model uses information available at the intended prediction time and avoids misleading leakage-driven performance.

### DR-005: Monitor city fairness and distribution drift

**Context:** City fairness analysis showed a selection ratio of 0.5631. Drift testing detected significant changes in deliberately shifted distance and weather distributions.

**Decision:** Monitor city-level selection rates, TPR, FPR, precision and input drift. Investigate differences before changing thresholds.

**Consequence:** Additional review and operational monitoring are required. Small city-level cancellation samples limit certainty.

## 2. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Data drift | Medium | High | Monitor PSI and KS; investigate significant drift |
| ETA prediction errors | Medium | Medium | Track errors by distance, weather and city |
| Cancellation false negatives | Medium | High | Human support review and threshold monitoring |
| Cancellation false positives | High | Medium | Monitor alert workload and avoid punitive action |
| City-level fairness differences | Medium | High | Regular fairness evaluation and investigation |
| Data privacy exposure | Medium | High | Pseudonymisation, access control and text redaction |
| Feature leakage | Low | High | Maintain leakage register and prediction-time checks |
| Model degradation | Medium | High | Release gates, periodic evaluation and rollback plan |

## 3. Human oversight policy

The following bands are proposed operational policies, not validated production thresholds.

| Risk probability | Suggested action | Human oversight |
|---|---|---|
| Below 0.05 | No proactive action | Normal support remains available |
| 0.05 to below 0.11 | Proactive confirmation | Offer customer confirmation; no punitive action |
| 0.11 and above | Human support review | Support agent reviews the order and may contact the customer |

The selected classification threshold is 0.11. These operational bands are proposals and must be evaluated using held-out predictions before deployment.

### Cost implications

The test-set cost assumptions are INR 120 per false negative and INR 15 per false positive. At threshold 0.11, the test evaluation produced 78 false negatives and 293 false positives, with estimated cost of INR 5,750.42 per 1,000 orders.

The dataset's test predictions should be used to measure the actual number of orders in each proposed band before estimating expected operational volumes. Do not interpret the proposed bands as measured volumes.

## 4. Oversight principles

1. A cancellation-risk score must not automatically cancel an order.
2. Do not automatically deny a refund based on model predictions.
3. Customers must retain access to normal support.
4. Human agents must be able to override model suggestions.
5. Investigate repeated false alerts and missed cancellations.
6. Monitor fairness and drift before approving model updates.
7. Keep a record of model versions and threshold changes.

## 5. Review schedule

- Monitor API errors and latency continuously.
- Review drift and prediction distributions weekly.
- Review fairness and segment performance monthly.
- Re-evaluate models before any production release.
- Retrain only after data quality, fairness and performance checks.
