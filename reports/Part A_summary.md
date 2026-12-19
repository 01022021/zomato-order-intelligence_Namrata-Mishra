# Part A – Zomato Dataset Data Audit Summary

## 1. Project Overview

The objective of Part A was to clean, validate and analyse the Zomato order dataset to prepare reliable data for machine-learning development.

The work included data cleaning, data validation, exploratory data analysis (EDA), missing-value analysis, outlier detection and correlation analysis.

## 2. Dataset Cleaning

The original dataset contained 12,400 records.

| Metric | Result |
|---|---:|
| Original records | 12,400 |
| Duplicate rows removed | 400 |
| Invalid orders removed | 40 |
| Final cleaned records | 11,960 |
| Validation checks passed | 7 out of 7 |

The following cleaning operations were performed:

1. Removed duplicate records.
2. Standardised city names.
3. Replaced Bangalore with Bengaluru.
4. Converted literal NA weather values into missing values.
5. Converted order values into numeric format.
6. Converted timestamps into datetime format.
7. Removed orders with zero items.
8. Removed orders with negative delivery distances.

All seven data validation checks passed successfully.

## 3. Exploratory Data Analysis (EDA)

EDA was performed on the final cleaned dataset containing 11,960 orders.

| Metric | Result |
|---|---:|
| Total orders | 11,960 |
| Unique customers | 1,799 |
| Restaurants | 240 |
| Cities | 5 |
| Average order value | Rs. 1,019.23 |
| Average delivery time | 53.89 minutes |
| Cancellation rate | 6.55% |
| Orders above Rs. 5,000 | 120 |

### Delivery-Time Distribution

| Delivery Time | Number of Orders |
|---|---:|
| Below 30 minutes | 275 |
| 30–60 minutes | 8,093 |
| 60 minutes or more | 3,592 |

Mumbai recorded the highest city-wise cancellation rate at 7.41%.

## 4. Missing Value Analysis

A total of 1,437 missing values were identified across four columns.

| Column | Missing Values | Missing Percentage |
|---|---:|---:|
| distance_km | 479 | 4.01% |
| prep_time_min | 360 | 3.01% |
| rider_load | 359 | 3.00% |
| weather | 239 | 2.00% |
| **Total** | **1,437** | |

### Proposed Missing Value Treatment

- Numerical columns: Median imputation.
- Categorical column (weather): Mode imputation.

Imputation will be performed within machine-learning pipelines using training data only to prevent data leakage.

## 5. Outlier Detection Using IQR

The Interquartile Range (IQR) method was used to identify potential outliers.

| Column | Potential Outliers |
|---|---:|
| Order value | 156 |
| Delivery time | 240 |

Potential outliers were retained for further investigation rather than automatically removed because they may represent genuine high-value orders or delivery delays.

## 6. Correlation Analysis

Correlation analysis was performed to understand the relationship between numerical variables and delivery time.

| Factor | Correlation with Delivery Time |
|---|---:|
| Distance | 0.800 |
| Preparation time | 0.371 |
| Rider load | 0.190 |
| Order value | 0.017 |

### Key Findings

1. Distance has a strong positive correlation with delivery time.
2. Preparation time has a moderate positive correlation.
3. Rider load has a weak positive correlation.
4. Order value has almost no linear correlation with delivery time.

Distance appears to be the strongest numerical factor associated with delivery time in this dataset. Correlation indicates association and does not establish causation.

## 7. Technical Implementation

The following project files were created:

| File | Purpose |
|---|---|
| `data/orders.csv` | Original order dataset |
| `src/cleaning.py` | Data-cleaning functions |
| `scripts/partA_cleaning.py` | Cleaning and validation script |
| `scripts/partA_eda.py` | Exploratory data analysis script |
| `reports/partA_data_audit.md` | Part A audit report |

### Tools and Libraries Used

- Python 3.12
- Pandas
- NumPy
- VS Code
- PowerShell
- Scikit-learn (planned for model development)

## 8. Skills and Concepts Learned

During Part A, the following concepts were implemented and practised:

1. Python functions and modules.
2. CSV data loading using Pandas.
3. Duplicate detection and removal.
4. Missing-value analysis.
5. Data type conversion.
6. Data validation using assertions.
7. Descriptive statistics.
8. Exploratory data analysis.
9. IQR-based outlier detection.
10. Correlation analysis.
11. Data-quality reporting.

## 9. Conclusion

Part A successfully established the data foundation for the Zomato Order Intelligence Platform.

The original dataset of 12,400 records was cleaned to 11,960 records. All seven validation checks passed. EDA, missing-value analysis, outlier detection and correlation analysis were completed.

The analysis identified distance as the strongest numerical factor associated with delivery time.

The cleaned dataset is ready for further machine-learning development, with missing-value treatment to be implemented within the model pipelines.


**Part A Status: Completed**