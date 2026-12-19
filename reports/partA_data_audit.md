
# Part A – Zomato Dataset Data Audit Report

## 1. Project Overview

This report documents the data-cleaning and validation process for the Zomato Order Intelligence Platform.

The objective was to prepare reliable order data for exploratory data analysis and machine-learning tasks.

## 2. Dataset Summary

| Metric | Count |
|---|---:|
| Original rows | 12,400 |
| Duplicate rows removed | 400 |
| Invalid orders removed | 40 |
| Final cleaned rows | 11,960 |

## 3. Data Cleaning Steps

1. Removed exact duplicate rows.
2. Removed leading and trailing whitespace from city names.
3. Standardised city names.
4. Replaced Bangalore with Bengaluru.
5. Converted the literal `NA` weather value to missing.
6. Converted order values into numeric format.
7. Converted order timestamps into datetime format.
8. Removed orders with zero items.
9. Removed orders with negative delivery distances.

## 4. Data Validation Results

| Validation | Result |
|---|---|
| Duplicate rows | PASS |
| Expected five cities | PASS |
| Items greater than or equal to 1 | PASS |
| Available distances positive | PASS |
| Valid timestamps | PASS |
| Timestamps within expected date range | PASS |
| Numeric order values | PASS |

## 5. Final Dataset

The final cleaned dataset contains **11,960 rows**.

All seven data validation checks passed successfully.

## 6. Conclusion

The Zomato orders dataset has been cleaned and validated successfully. It is ready for the next stages of exploratory data analysis and machine-learning development.

## 7. Missing Value Analysis

Missing values were checked after cleaning the dataset.

| Column | Missing Values |
|---|---:|
| distance_km | 479 |
| prep_time_min | 360 |
| rider_load | 359 |
| weather | 239 |
| **Total** | **1,437** |

These missing values will be considered during exploratory data analysis and model development. Appropriate imputation or handling strategies will be selected depending on the requirements of each task.
## 8. Cleaning Stage Audit Log

Row counts and missing values recorded after each cleaning stage.

| Cleaning Stage               |   Rows |   distance_km |   prep_time_min |   rider_load |   weather |
|:-----------------------------|-------:|--------------:|----------------:|-------------:|----------:|
| Before cleaning              |  12400 |           493 |             376 |          376 |       246 |
| After duplicate removal      |  12000 |           480 |             360 |          360 |       240 |
| After string standardisation |  12000 |           480 |             360 |          360 |       240 |
| After data type conversion   |  12000 |           480 |             360 |          360 |       240 |
| After invalid order removal  |  11960 |           479 |             360 |          359 |       239 |

## 9. Exploratory Data Analysis Findings

Exploratory data analysis was performed on the cleaned dataset containing 11,960 orders.

Key findings:

- Average order value: Rs. 1,019.23
- Average delivery time: 53.89 minutes
- Cancellation rate: 6.55%
- Orders above Rs. 5,000: 120
- Mumbai recorded the highest city-wise cancellation rate at 7.41%.
- Most orders (8,093) were delivered within 30 to 60 minutes.

These findings provide an initial understanding of customer orders, delivery performance, and cancellation patterns.

## 10. Outlier Detection Using IQR

The Interquartile Range (IQR) method was used to identify potential outliers.

### Order Value

| Metric | Value |
|---|---:|
| Q1 | Rs. 405 |
| Q3 | Rs. 1,064 |
| IQR | Rs. 659 |
| Lower limit | Rs. -583.50 |
| Upper limit | Rs. 2,052.50 |
| Potential outliers | 156 |

### Delivery Time

| Metric | Value |
|---|---:|
| Q1 | 43.7 minutes |
| Q3 | 62.3 minutes |
| IQR | 18.6 minutes |
| Lower limit | 15.8 minutes |
| Upper limit | 90.2 minutes |
| Potential outliers | 240 |

### Conclusion

Potential outliers were identified in order values and delivery times.

These records will be retained for further investigation rather than automatically removed, because they may represent genuine customer orders or delivery delays.
## 11. Correlation Analysis

Correlation analysis was performed to understand the relationship between numerical variables and delivery time.

### Correlation with Delivery Time

| Factor | Correlation |
|---|---:|
| Distance | 0.800 |
| Preparation time | 0.371 |
| Rider load | 0.190 |
| Order value | 0.017 |

### Key Findings

1. Distance has a strong positive correlation (0.800) with delivery time.
2. Preparation time has a moderate positive correlation (0.371).
3. Rider load has a weak positive correlation (0.190).
4. Order value has almost no linear correlation (0.017).

### Conclusion

Distance appears to be the strongest numerical factor associated with delivery time in this dataset. Preparation time also shows a meaningful positive relationship.

These findings will help guide feature selection during delivery-time prediction model development.

Correlation indicates association and does not establish causation.
## 12. Missing Value Treatment Strategy

Missing-value analysis showed that four columns contain missing values, ranging from 2% to 4.01%.

The following strategies are proposed:

| Column | Missing % | Proposed Treatment |
|---|---:|---|
| distance_km | 4.01% | Median imputation |
| prep_time_min | 3.01% | Median imputation |
| rider_load | 3.00% | Median imputation |
| weather | 2.00% | Mode imputation |

### Conclusion

Median imputation is proposed for numerical columns because it is less sensitive to extreme values. Mode imputation is proposed for the categorical weather column.

Imputation will be performed within the machine-learning pipelines using training data only to prevent data leakage.






