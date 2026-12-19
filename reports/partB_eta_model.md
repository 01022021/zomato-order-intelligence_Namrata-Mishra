# Part B - Stage 1: Delivery Time Regression

## Dataset

- Training rows: 9267
- Test rows: 2317
- Target: delivery_time_min

## Validation Results

| Model             |     RMSE |      MAE |         R2 |
|:------------------|---------:|---------:|-----------:|
| Baseline          | 14.172   | 11.2473  | nan        |
| Linear Regression |  6.39728 |  4.91237 |   0.796129 |
| ElasticNet        |  6.38958 |  4.90403 |   0.79662  |

## Best ElasticNet Parameters

{'model__alpha': 0.01, 'model__l1_ratio': 0.9}

## Final Test Results

- Baseline RMSE: 14.1144
- Model RMSE: 6.1336
- Model MAE: 4.7804
- Model R2: 0.8111
- Improvement: 56.54%

## Error Analysis by City

| city      |   count |    mean |
|:----------|--------:|--------:|
| Bengaluru |      14 | 5.13591 |
| Delhi     |      10 | 3.78032 |
| Hyderabad |      15 | 3.77328 |
| Mumbai    |      16 | 5.28366 |
| Pune      |      18 | 5.36158 |
| BENGALURU |      16 | 5.78186 |
| Bangalore |      14 | 3.86565 |
| Bengaluru |     416 | 4.6302  |
| DELHI     |      21 | 6.06184 |
| Delhi     |     402 | 4.86812 |
| HYDERABAD |      13 | 3.20512 |
| Hyderabad |     396 | 4.88887 |
| MUMBAI    |      17 | 5.47528 |
| Mumbai    |     462 | 4.62757 |
| PUNE      |      14 | 7.04358 |
| Pune      |     394 | 4.7704  |
| bengaluru |      15 | 5.6337  |
| delhi     |      20 | 4.94133 |
| hyderabad |      14 | 4.16805 |
| mumbai    |      16 | 5.49265 |
| pune      |      14 | 3.95627 |

## Error Analysis by Weather

| weather    |   count |    mean |
|:-----------|--------:|--------:|
| clear      |    1603 | 4.75655 |
| heavy_rain |     183 | 4.46904 |
| rain       |     490 | 4.89345 |
| nan        |      41 | 5.75205 |

## Error Analysis by Distance Band

| distance_band   |   count |    mean |
|:----------------|--------:|--------:|
| short           |     518 | 4.20083 |
| medium          |    1024 | 4.56638 |
| long            |     613 | 4.81544 |
| very_long       |      59 | 6.09773 |
| nan             |     103 | 8.8599  |

## Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Identifier |
| customer_id | Excluded | Identifier |
| cancelled | Excluded | Outcome information |
| refund_issued | Excluded | Outcome information |
| delivery_time_min | Target | Prediction target |
| prep_time_min | Excluded | Not available at order placement |
| rider_load | Excluded | Not reliably available at order placement |
| avg_prep_min | Included | Historical restaurant information |


## Saved Model

- `models/eta_pipeline.joblib`
