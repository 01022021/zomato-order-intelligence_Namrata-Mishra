# Part C - Customer Intelligence

## 1. Customer Segmentation

- Customers analysed: 1800
- Features standardised: monthly_orders, avg_order_value_inr, promo_share, late_night_share
- KMeans configuration: K=2 to 7, n_init=10, random_state=42.

### K comparison: WCSS and Dunn Index

|      K |      WCSS |   Dunn_index |
|-------:|----------:|-------------:|
| 2.0000 | 3587.0425 |       0.1740 |
| 3.0000 |  900.6426 |       0.3342 |
| 4.0000 |  811.7905 |       0.0108 |
| 5.0000 |  741.7513 |       0.0138 |
| 6.0000 |  702.1487 |       0.0282 |
| 7.0000 |  667.2131 |       0.0282 |

Chosen K: **3**. The Dunn index evaluates separation between clusters relative to within-cluster spread. WCSS is also reviewed to inspect diminishing improvements as K increases.

### Segment profiles

|   segment | segment_name         |   customer_count |   mean_monthly_orders |   mean_avg_order_value_inr |   mean_promo_share |   mean_late_night_share |
|----------:|:---------------------|-----------------:|----------------------:|---------------------------:|-------------------:|------------------------:|
|         0 | Growing Customers    |              338 |                5.0760 |                   647.2679 |             0.1501 |                  0.4016 |
|         1 | Occasional Customers |              842 |                3.0630 |                   280.6185 |             0.1008 |                  0.0545 |
|         2 | Regular Customers    |              620 |                9.0079 |                   421.3138 |             0.4508 |                  0.0974 |

### Business actions

- **Occasional Customers:** Use a low-cost reactivation offer and personalised reminders.
- **Growing Customers:** Promote late-night availability and maintain delivery capacity during late hours.
- **Regular Customers:** Test targeted bundles and limited-time offers while monitoring discount dependence.

### PCA analysis

| component   |   explained_variance_ratio |   cumulative_variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                     0.5341 |                0.5341 |
| PC2         |                     0.4046 |                0.9387 |
| PC3         |                     0.0337 |                0.9724 |
| PC4         |                     0.0276 |                1.0000 |

Components needed for 95% variance: **3**.

### PCA cluster centroid coordinates

|   segment | segment_name         |     PC1 |     PC2 |
|----------:|:---------------------|--------:|--------:|
|         0 | Growing Customers    |  1.4340 |  2.2305 |
|         1 | Occasional Customers | -1.5106 |  0.0398 |
|         2 | Regular Customers    |  1.2697 | -1.2700 |

PCA is a linear projection and may not represent nonlinear customer behaviour accurately. The first two components may also hide information contained in later components.

## 2. Anomaly Detection

- Cleaned orders analysed: 11960
- Ground-truth anomalies: 120
- Order value skewness: 10.4566

### Method comparison

| method                 |   flagged_count |   true_positives |   precision |   recall |     f1 |
|:-----------------------|----------------:|-----------------:|------------:|---------:|-------:|
| Z-score |z| > 3        |             120 |              120 |      1.0000 |   1.0000 | 1.0000 |
| IQR 1.5x rule          |             156 |              120 |      0.7692 |   1.0000 | 0.8696 |
| Isolation Forest 0.010 |             120 |              117 |      0.9750 |   0.9750 | 0.9750 |

### Isolation Forest sensitivity

| method                 |   flagged_count |   true_positives |   precision |   recall |     f1 |
|:-----------------------|----------------:|-----------------:|------------:|---------:|-------:|
| Isolation Forest 0.005 |              60 |               60 |      1.0000 |   0.5000 | 0.6667 |
| Isolation Forest 0.010 |             120 |              117 |      0.9750 |   0.9750 | 0.9750 |
| Isolation Forest 0.020 |             240 |              120 |      0.5000 |   1.0000 | 0.6667 |

Best F1 method: **Z-score |z| > 3** (F1=1.0000). Z-score can fail when data is strongly skewed or when many extreme observations inflate the mean and standard deviation, masking other outliers. The observed skewness and precision/recall results should be considered before deployment.

## 3. Item-Based Restaurant Recommendation

- Total ratings: 19694
- Unique users: 2996
- Unique restaurants: 80
- Matrix sparsity: 91.7832%

- Evaluation used a random 80/20 split with random_state=42.
- Item similarities and user means were calculated using training ratings only.
- The model uses up to 10 positively similar restaurants and falls back to the user mean when no positive neighbour exists.
- An unseen user receives the global training mean.

| Model | Test RMSE |
|---|---:|
| Global mean baseline | 1.1751 |
| Item-based recommendation | 1.0055 |

The item-based model improves on the global mean baseline by using restaurant similarities and individual user preferences.

### Top-5 recommendations

|   user_id |   rank |   restaurant_id |   predicted_rating | cuisine   |   rating |   avg_prep_min |   price_tier |
|----------:|-------:|----------------:|-------------------:|:----------|---------:|---------------:|-------------:|
|         1 |      1 |              71 |             2.4691 | Chinese   |   3.8000 |        14.5000 |            2 |
|         1 |      2 |              58 |             2.3439 | Chinese   |   4.2000 |        15.3000 |            1 |
|         1 |      3 |              56 |             2.2886 | Biryani   |   3.7000 |        14.1000 |            2 |
|         1 |      4 |              46 |             2.2824 | Biryani   |   4.3000 |        19.0000 |            2 |
|         1 |      5 |               6 |             2.2787 | Chinese   |   4.5000 |        19.2000 |            3 |
|         2 |      1 |              42 |             4.7815 | Biryani   |   4.4000 |        21.0000 |            3 |
|         2 |      2 |              68 |             4.7236 | Biryani   |   4.6000 |        14.6000 |            2 |
|         2 |      3 |              10 |             4.6988 | Chinese   |   3.8000 |        14.3000 |            1 |
|         2 |      4 |               8 |             4.6801 | Chinese   |   4.5000 |        28.1000 |            2 |
|         2 |      5 |              59 |             4.6446 | Biryani   |   4.3000 |        17.5000 |            1 |
|         3 |      1 |               1 |             4.0000 | Desserts  |   3.9000 |        21.8000 |            2 |
|         3 |      2 |              11 |             4.0000 | Pizza     |   4.5000 |        19.3000 |            2 |
|         3 |      3 |              12 |             4.0000 | Pizza     |   4.4000 |        23.2000 |            3 |
|         3 |      4 |              13 |             4.0000 | Pizza     |   4.7000 |        15.0000 |            1 |
|         3 |      5 |              14 |             4.0000 | Desserts  |   4.2000 |        15.0000 |            1 |

Recommendations were generated after refitting on all ratings. Previously rated restaurants are excluded. Predictions are sorted by six-decimal rounded rating, with smaller restaurant IDs used to break ties.

## 4. Generated Output Files

- reports/partC_customer_intelligence.md
- reports/partC_segmentation_k_comparison.csv
- reports/partC_segment_profiles.csv
- reports/partC_anomaly_comparison.csv
- reports/partC_iforest_sensitivity.csv
- reports/partC_recommendations_users_1_2_3.csv