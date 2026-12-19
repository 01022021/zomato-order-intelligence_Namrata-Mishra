# Part B - Stage 1: Delivery-Time Regression

## 1. Validation Model Comparison

| Model                 |   Validation RMSE |   Validation MAE |   Validation R2 |
|:----------------------|------------------:|-----------------:|----------------:|
| ElasticNet Regression |           6.38907 |          4.90355 |     0.796652    |
| Lasso Regression      |           6.38941 |          4.90528 |     0.796631    |
| Ridge Regression      |           6.39068 |          4.90569 |     0.796549    |
| Linear Regression     |           6.39691 |          4.91216 |     0.796153    |
| XGBoost               |           6.44118 |          4.94178 |     0.793321    |
| Random Forest         |           6.6548  |          5.08371 |     0.779386    |
| KNN (K=13)            |           8.22791 |          6.39759 |     0.662757    |
| Baseline              |          14.172   |         11.2473  |    -0.000525403 |

## 2. Baseline Improvement

Linear Regression improvement over baseline: 54.86%

## 3. KNN Cross-Validation Results

|   K |   Mean CV RMSE |
|----:|---------------:|
|   3 |        8.74168 |
|   5 |        8.32618 |
|   7 |        8.17139 |
|   9 |        8.09337 |
|  11 |        8.04298 |
|  13 |        8.0426  |
|  15 |        8.0554  |
|  17 |        8.06616 |
|  19 |        8.10614 |
|  21 |        8.12531 |
|  23 |        8.16542 |
|  25 |        8.19925 |
|  27 |        8.22513 |
|  29 |        8.25436 |
|  31 |        8.27637 |

Best K: 13

## 4. Regularized Model Parameters

Ridge: {'regressor__alpha': np.float64(4.641588833612772)}

Lasso: {'regressor__alpha': np.float64(0.01)}

ElasticNet: {'regressor__alpha': np.float64(0.01), 'regressor__l1_ratio': 0.9}

Lasso zero coefficients: 19

## 5. Linear Regression Top Coefficients

| Feature                 |   Coefficient |   Absolute Coefficient |
|:------------------------|--------------:|-----------------------:|
| cat__weather_heavy_rain |      13.6141  |               13.6141  |
| num__distance_km        |      11.0998  |               11.0998  |
| cat__weather_rain       |       5.80881 |                5.80881 |

## 6. Random Forest Parameters and OOB Score

Best parameters: {'regressor__n_estimators': 200, 'regressor__min_samples_split': 2, 'regressor__min_samples_leaf': 2, 'regressor__max_features': 0.8, 'regressor__max_depth': 15}

OOB R2: 0.8049

## 7. Random Forest Impurity Importance

| Feature                      |   Impurity Importance |
|:-----------------------------|----------------------:|
| num__distance_km             |             0.565163  |
| num__avg_prep_min            |             0.131543  |
| num__distance_x_rain         |             0.0697935 |
| cat__distance_band_short     |             0.044366  |
| cat__distance_band_very_long |             0.0267113 |

## 8. Permutation Importance

| Feature       |   Permutation Importance |
|:--------------|-------------------------:|
| distance_km   |               9.94271    |
| restaurant_id |               2.86259    |
| weather       |               1.81408    |
| order_ts      |               0.56662    |
| items         |               0.00791568 |

## 9. XGBoost

Validation RMSE: 6.44

Validation R2: 0.7933

Best iteration: 143

## 10. Error Analysis

Best model: ElasticNet Regression

Mean absolute error: 4.90

Median absolute error: 3.90

Maximum absolute error: 45.88

## 11. Feature Matrix Rank

Matrix rank: 50

Columns including intercept: 50

