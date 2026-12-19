# Model Card: Delivery Time Prediction (ETA)

## 1. Model overview
- Project: Zomato Order Intelligence Platform
- Task: Regression
- Target: delivery_time_min
- Selected model: ElasticNet regression
- Artifact: models/eta_pipeline.joblib

## 2. Intended use
Estimate the expected delivery duration at order placement.
The estimate may support customer-facing ETA communication and
operational planning. It should not be treated as a guaranteed arrival time.

## 3. Training data
- Training records: 9,267
- Test records: 2,317
- Source: cleaned order dataset
- Target: delivery_time_min
- Training/test split: 80/20
- Random state: 42

## 4. Features
The model uses order-time information, including city, items,
order value, distance, weather, payment mode, promotion usage,
time features, restaurant frequency, restaurant cuisine, rating,
historical average preparation time and price tier.

Leakage controls:
- order_id and customer_id excluded.
- cancelled and refund_issued excluded.
- delivery_time_min is the target.
- prep_time_min excluded because it is not reliably available at order placement.
- rider_load excluded because it is not reliably available at order placement.
- Historical restaurant avg_prep_min retained.

## 5. Model selection
ElasticNet selected after comparison with Linear Regression.

Best validation parameters:
- alpha: 0.01
- l1_ratio: 0.9

## 6. Performance

| Metric | Baseline | ElasticNet |
|---|---:|---:|
| Test RMSE | 14.1144 | 6.1336 |
| Test MAE | - | 4.7804 |
| Test R2 | - | 0.8111 |

RMSE improvement over baseline: 56.54%.

Validation results:
- Linear Regression RMSE: 6.39728
- ElasticNet RMSE: 6.38958

## 7. Segment observations
Reported mean absolute errors:
- Clear weather: 4.75655 minutes
- Rain: 4.89345 minutes
- Heavy rain: 4.46904 minutes
- Short distance: 4.20083 minutes
- Medium distance: 4.56638 minutes
- Long distance: 4.81544 minutes
- Very long distance: 6.09773 minutes

Missing distance-band observations had higher reported error.
City-level analysis should be repeated after standardising city names.

## 8. Limitations
- Delivery conditions can change after order placement.
- Unexpected traffic, rider availability and restaurant delays may affect actual delivery time.
- Very long-distance orders show higher reported error.
- Missing or unfamiliar feature categories may reduce prediction reliability.
- Historical restaurant averages may not reflect current operating conditions.

## 9. Ethical considerations
ETA estimates should be communicated as estimates, not promises.
Avoid using predictions to penalise riders or restaurants without
additional evidence and human review.
Monitor errors across cities, weather conditions and distance bands.

## 10. Human oversight
Operational teams should investigate persistent ETA errors and
allow manual correction when exceptional circumstances arise.

## 11. Versioning
Model artifact: models/eta_pipeline.joblib
Model family: ElasticNet
