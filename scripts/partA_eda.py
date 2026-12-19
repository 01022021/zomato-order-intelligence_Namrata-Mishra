
import pandas as pd

from src.cleaning import clean_orders


# Load original dataset
orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Clean dataset
df = clean_orders(orders)


print("\n========== ZOMATO EXPLORATORY DATA ANALYSIS ==========")


# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("-------------------")

print("Total orders:", len(df))
print("Total customers:", df["customer_id"].nunique())
print("Total restaurants:", df["restaurant_id"].nunique())
print("Total cities:", df["city"].nunique())


# 2. Order value statistics
print("\n2. ORDER VALUE STATISTICS")
print("-------------------------")

print(df["order_value_inr"].describe().round(2))


# 3. Delivery time statistics
print("\n3. DELIVERY TIME STATISTICS")
print("---------------------------")

print(df["delivery_time_min"].describe().round(2))


# 4. Missing value analysis
print("\n4. MISSING VALUE ANALYSIS")
print("-------------------------")

missing_values = df.isna().sum()
print(missing_values[missing_values > 0].to_string())


# 5. Delivery time distribution
print("\n5. DELIVERY TIME DISTRIBUTION")
print("-----------------------------")

print("Below 30 minutes:", (df["delivery_time_min"] < 30).sum())

print(
    "30 to 60 minutes:",
    (
        (df["delivery_time_min"] >= 30) &
        (df["delivery_time_min"] < 60)
    ).sum()
)

print("60 minutes or more:", (df["delivery_time_min"] >= 60).sum())


# 6. High-value order analysis
print("\n6. HIGH-VALUE ORDER ANALYSIS")
print("----------------------------")

high_value_orders = df[df["order_value_inr"] > 5000]

print("Orders above Rs. 5,000:", len(high_value_orders))
print("Highest order value:", df["order_value_inr"].max())


# 7. City-wise cancellation rate
print("\n7. CITY-WISE CANCELLATION RATE")
print("------------------------------")

city_cancellation = (
    df.groupby("city")["cancelled"]
    .mean()
    .mul(100)
    .round(2)
)

print(city_cancellation.to_string())


# 8. IQR OUTLIER DETECTION
print("\n8. IQR OUTLIER DETECTION")
print("-----------------------")


def detect_outliers(data, column):
    """
    Identify potential outliers using the IQR method.
    """

    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - (1.5 * iqr)
    upper_limit = q3 + (1.5 * iqr)

    outliers = data[
        (data[column] < lower_limit) |
        (data[column] > upper_limit)
    ]

    print("\nColumn:", column)
    print("Q1:", round(q1, 2))
    print("Q3:", round(q3, 2))
    print("IQR:", round(iqr, 2))
    print("Lower limit:", round(lower_limit, 2))
    print("Upper limit:", round(upper_limit, 2))
    print("Potential outliers:", len(outliers))

    return outliers


# Detect outliers in order value
order_value_outliers = detect_outliers(
    df,
    "order_value_inr"
)


# Detect outliers in delivery time
delivery_time_outliers = detect_outliers(
    df,
    "delivery_time_min"
)


print("\n========== EDA AND OUTLIER ANALYSIS COMPLETED ==========")
# 9. CORRELATION ANALYSIS
print("\n9. CORRELATION ANALYSIS")
print("-----------------------")

correlation_columns = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

correlation_matrix = df[correlation_columns].corr()

print("\nCorrelation with delivery time:")
print(
    correlation_matrix["delivery_time_min"]
    .sort_values(ascending=False)
    .round(3)
    .to_string()
)

print("\nFull correlation matrix:")
print(correlation_matrix.round(3).to_string())
# 10. MISSING VALUE PERCENTAGE ANALYSIS
print("\n10. MISSING VALUE PERCENTAGE ANALYSIS")
print("-------------------------------------")

missing_count = df.isna().sum()

missing_percentage = (
    df.isna().mean() * 100
).round(2)

missing_report = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing Percentage": missing_percentage
})

missing_report = missing_report[
    missing_report["Missing Count"] > 0
]

print(missing_report.to_string())