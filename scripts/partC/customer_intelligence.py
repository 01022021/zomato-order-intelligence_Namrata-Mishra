
"""
PART C - CUSTOMER INTELLIGENCE
Zomato Order Intelligence Platform

Run from project root:
python scripts/partC/customer_intelligence.py
"""

from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist, cdist
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

# FIX: Add project root to Python path.
# This allows Python to find the src folder.
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)


def read_csv(filename):
    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def markdown_table(df):
    return df.to_markdown(index=False, floatfmt=".4f")


# =========================================================
# 2. DUNN INDEX
# =========================================================

def dunn_index(X, labels):

    clusters = [
        X[labels == cluster]
        for cluster in np.unique(labels)
    ]

    max_intra_distance = 0.0

    for cluster in clusters:

        if len(cluster) > 1:
            distance = pdist(cluster).max()
            max_intra_distance = max(
                max_intra_distance,
                float(distance)
            )

    min_inter_distance = np.inf

    for i in range(len(clusters)):

        for j in range(i + 1, len(clusters)):

            distance = cdist(
                clusters[i],
                clusters[j]
            ).min()

            min_inter_distance = min(
                min_inter_distance,
                float(distance)
            )

    if max_intra_distance == 0:
        return 0.0

    return min_inter_distance / max_intra_distance


# =========================================================
# 3. ANOMALY METRICS
# =========================================================

def score_flags(y_true, y_pred, method):

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "method": method,
        "flagged_count": int(y_pred.sum()),
        "true_positives": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# =========================================================
# PART C - STAGE 1: CUSTOMER SEGMENTATION
# =========================================================

print("\nPART C - CUSTOMER SEGMENTATION")

customers = read_csv("customers.csv")

seg_features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X_raw = customers[seg_features].apply(
    pd.to_numeric,
    errors="coerce"
)

X_raw = X_raw.fillna(X_raw.median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

comparison = []
models = {}

# KMeans for K = 2 to 7

for k in range(2, 8):

    print(f"Training KMeans for K={k}")

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    models[k] = (model, labels)

    comparison.append({
        "K": k,
        "WCSS": model.inertia_,
        "Dunn_index": dunn_index(X_scaled, labels)
    })

k_table = pd.DataFrame(comparison)

# Choose K using highest Dunn index.
# WCSS values are also reported for elbow inspection.

chosen_k = int(
    k_table.loc[
        k_table["Dunn_index"].idxmax(),
        "K"
    ]
)

best_model, best_labels = models[chosen_k]

customers["segment"] = best_labels

# Name segments according to average monthly orders.

segment_order = (
    customers.groupby("segment")["monthly_orders"]
    .mean()
    .sort_values()
    .index.tolist()
)

name_options = [
    "Occasional Customers",
    "Growing Customers",
    "Regular Customers",
    "High-Frequency Loyalists",
    "Power Customers",
    "Super Users"
]

segment_names = {
    segment: name_options[min(i, len(name_options) - 1)]
    for i, segment in enumerate(segment_order)
}

customers["segment_name"] = customers["segment"].map(
    segment_names
)

# Segment profiles: customer count and mean of each feature.

profiles = customers.groupby(
    ["segment", "segment_name"]
).agg(
    customer_count=("customer_id", "count"),
    mean_monthly_orders=("monthly_orders", "mean"),
    mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
    mean_promo_share=("promo_share", "mean"),
    mean_late_night_share=("late_night_share", "mean")
).reset_index()

k_table.to_csv(
    REPORTS / "partC_segmentation_k_comparison.csv",
    index=False
)

profiles.to_csv(
    REPORTS / "partC_segment_profiles.csv",
    index=False
)


# =========================================================
# 4. PCA ANALYSIS
# =========================================================

pca = PCA()
pca.fit(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

n95 = int(np.argmax(cumulative >= 0.95) + 1)

centroids_2d = pca.transform(
    best_model.cluster_centers_
)[:, :2]

centroid_table = pd.DataFrame({
    "segment": range(chosen_k),
    "segment_name": [
        segment_names[s] for s in range(chosen_k)
    ],
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1]
})


# =========================================================
# PART C - STAGE 2: ANOMALY DETECTION
# =========================================================

print("\nPART C - ANOMALY DETECTION")

orders = read_csv("orders.csv")
truth_df = read_csv("anomaly_truth.csv")

# Import the Part A cleaning function.
# ROOT has already been added to sys.path above.

from src.cleaning import clean_orders

orders_clean = clean_orders(
    orders.copy()
).reset_index(drop=True)

# Match actual anomaly labels using order_id.

truth_ids = set(
    truth_df["order_id"].dropna().astype(str)
)

y_anomaly = (
    orders_clean["order_id"]
    .astype(str)
    .isin(truth_ids)
    .astype(int)
    .to_numpy()
)

print("Cleaned orders:", len(orders_clean))
print("Ground-truth anomalies:", int(y_anomaly.sum()))


# ---------------------------------------------------------
# METHOD 1: Z-SCORE
# ---------------------------------------------------------

value = pd.to_numeric(
    orders_clean["order_value_inr"],
    errors="coerce"
)

z_score = (
    value - value.mean()
) / value.std(ddof=0)

z_flags = (
    z_score.abs() > 3
).fillna(False).astype(int).to_numpy()


# ---------------------------------------------------------
# METHOD 2: IQR
# ---------------------------------------------------------

q1 = value.quantile(0.25)
q3 = value.quantile(0.75)

iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

iqr_flags = (
    (value < lower_limit) |
    (value > upper_limit)
).fillna(False).astype(int).to_numpy()


# ---------------------------------------------------------
# METHOD 3: ISOLATION FOREST
# ---------------------------------------------------------

anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

anomaly_X = orders_clean[
    anomaly_features
].apply(
    pd.to_numeric,
    errors="coerce"
)

imputer = SimpleImputer(strategy="median")
anomaly_X = imputer.fit_transform(anomaly_X)

anomaly_rows = [
    score_flags(
        y_anomaly,
        z_flags,
        "Z-score |z| > 3"
    ),
    score_flags(
        y_anomaly,
        iqr_flags,
        "IQR 1.5x rule"
    )
]

sensitivity_rows = []

for contamination in [0.005, 0.01, 0.02]:

    print(
        f"Training Isolation Forest: {contamination}"
    )

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )

    predictions = (
        model.fit_predict(anomaly_X) == -1
    ).astype(int)

    result = score_flags(
        y_anomaly,
        predictions,
        f"Isolation Forest {contamination:.3f}"
    )

    sensitivity_rows.append(result)

    if contamination == 0.01:
        anomaly_rows.append(result)

anomaly_table = pd.DataFrame(anomaly_rows)
sensitivity_table = pd.DataFrame(sensitivity_rows)

anomaly_table.to_csv(
    REPORTS / "partC_anomaly_comparison.csv",
    index=False
)

sensitivity_table.to_csv(
    REPORTS / "partC_iforest_sensitivity.csv",
    index=False
)

order_skew = float(value.skew())


# =========================================================
# PART C - STAGE 3: ITEM-BASED RECOMMENDATION
# =========================================================

print("\nPART C - RESTAURANT RECOMMENDATIONS")

interactions = read_csv("interactions.csv")

interactions = interactions[
    ["user_id", "restaurant_id", "rating"]
].dropna().copy()

interactions["rating"] = pd.to_numeric(
    interactions["rating"],
    errors="coerce"
)

interactions = interactions.dropna(
    subset=["rating"]
).reset_index(drop=True)


# ---------------------------------------------------------
# MATRIX SPARSITY
# ---------------------------------------------------------

n_users = interactions["user_id"].nunique()
n_restaurants = interactions["restaurant_id"].nunique()

total_cells = n_users * n_restaurants

sparsity = (
    1 - len(interactions) / total_cells
    if total_cells else 0
)


# ---------------------------------------------------------
# TRAIN-TEST SPLIT
# ---------------------------------------------------------

train_ratings, test_ratings = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)


# ---------------------------------------------------------
# FIT ITEM-BASED MODEL
# ---------------------------------------------------------

def fit_item_model(ratings):

    user_means = ratings.groupby(
        "user_id"
    )["rating"].mean()

    global_mean = float(
        ratings["rating"].mean()
    )

    users = sorted(ratings["user_id"].unique())
    items = sorted(ratings["restaurant_id"].unique())

    matrix = ratings.pivot_table(
        index="user_id",
        columns="restaurant_id",
        values="rating",
        aggfunc="mean"
    ).reindex(
        index=users,
        columns=items
    )

    means = matrix.mean(axis=1)

    centered = matrix.sub(
        means,
        axis=0
    ).fillna(0.0)

    similarities = pd.DataFrame(
        cosine_similarity(centered.T),
        index=items,
        columns=items
    )

    user_rated = {}

    for user in users:

        user_data = ratings[
            ratings["user_id"] == user
        ]

        user_rated[user] = (
            user_data.set_index("restaurant_id")["rating"]
            .to_dict()
        )

    return (
        user_means,
        global_mean,
        similarities,
        user_rated,
        items
    )


# ---------------------------------------------------------
# PREDICT RATING
# ---------------------------------------------------------

def predict_one(user, item, fitted):

    (
        user_means,
        global_mean,
        similarities,
        user_rated,
        items
    ) = fitted

    # Unseen user: global training mean.

    if user not in user_means.index:
        return global_mean

    user_mean = float(user_means.loc[user])

    rated_items = user_rated.get(user, {})

    if item not in similarities.index or not rated_items:
        return user_mean

    neighbours = []

    for rated_item, rating in rated_items.items():

        if (
            rated_item in similarities.columns
            and rated_item != item
        ):

            similarity = float(
                similarities.loc[item, rated_item]
            )

            if similarity > 0:

                centered_rating = (
                    float(rating) - user_mean
                )

                neighbours.append((
                    rated_item,
                    similarity,
                    centered_rating
                ))

    # Sort by descending similarity.
    # Break ties using smaller restaurant ID.

    neighbours.sort(
        key=lambda x: (-x[1], x[0])
    )

    neighbours = neighbours[:10]

    if not neighbours:
        return user_mean

    denominator = sum(
        abs(x[1]) for x in neighbours
    )

    if denominator == 0:
        return user_mean

    numerator = sum(
        similarity * centered_rating
        for _, similarity, centered_rating in neighbours
    )

    return float(
        user_mean + numerator / denominator
    )


# ---------------------------------------------------------
# EVALUATE RECOMMENDATION MODEL
# ---------------------------------------------------------

train_fit = fit_item_model(train_ratings)

global_mean_train = train_fit[1]

global_predictions = np.full(
    len(test_ratings),
    global_mean_train
)

item_predictions = np.array([
    predict_one(
        row.user_id,
        row.restaurant_id,
        train_fit
    )
    for row in test_ratings.itertuples(index=False)
])

actual_ratings = test_ratings["rating"].to_numpy()

global_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        global_predictions
    )
)

item_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        item_predictions
    )
)


# ---------------------------------------------------------
# FINAL TOP-5 RECOMMENDATIONS
# ---------------------------------------------------------

# Refit using all available ratings.

full_fit = fit_item_model(interactions)

restaurant_info = read_csv("restaurants.csv")

recommendation_rows = []

for user in [1, 2, 3]:

    # Exclude all restaurants rated by this user.

    already_rated = set(
        interactions.loc[
            interactions["user_id"] == user,
            "restaurant_id"
        ]
    )

    all_items = full_fit[4]

    candidates = [
        item for item in all_items
        if item not in already_rated
    ]

    ranked = [
        (
            item,
            predict_one(user, item, full_fit)
        )
        for item in candidates
    ]

    ranked.sort(
        key=lambda x: (
            -round(x[1], 6),
            x[0]
        )
    )

    for rank, (item, prediction) in enumerate(
        ranked[:5],
        start=1
    ):

        recommendation_rows.append({
            "user_id": user,
            "rank": rank,
            "restaurant_id": item,
            "predicted_rating": round(prediction, 6)
        })

recommendations = pd.DataFrame(
    recommendation_rows
)

recommendations = recommendations.merge(
    restaurant_info,
    on="restaurant_id",
    how="left"
)

recommendations.to_csv(
    REPORTS / "partC_recommendations_users_1_2_3.csv",
    index=False
)


# =========================================================
# PART C - FINAL REPORT
# =========================================================

print("\nGenerating Part C report...")

lines = []

lines.append("# Part C - Customer Intelligence\n")


# ---------------------------------------------------------
# SEGMENTATION RESULTS
# ---------------------------------------------------------

lines.append("## 1. Customer Segmentation\n")

lines.append(
    f"- Customers analysed: {len(customers)}"
)

lines.append(
    f"- Features standardised: {', '.join(seg_features)}"
)

lines.append(
    "- KMeans configuration: K=2 to 7, n_init=10, "
    "random_state=42.\n"
)

lines.append("### K comparison: WCSS and Dunn Index\n")

lines.append(markdown_table(k_table))

lines.append(
    f"\nChosen K: **{chosen_k}**. "
    "The Dunn index evaluates separation between clusters "
    "relative to within-cluster spread. WCSS is also reviewed "
    "to inspect diminishing improvements as K increases.\n"
)

lines.append("### Segment profiles\n")

lines.append(markdown_table(profiles))

lines.append("\n### Business actions\n")

for segment in segment_order:

    row = profiles[
        profiles["segment"] == segment
    ].iloc[0]

    name = row["segment_name"]
    monthly = row["mean_monthly_orders"]
    promo = row["mean_promo_share"]
    late = row["mean_late_night_share"]

    if monthly <= customers["monthly_orders"].median():

        action = (
            "Use a low-cost reactivation offer and "
            "personalised reminders."
        )

    elif promo >= customers["promo_share"].median():

        action = (
            "Test targeted bundles and limited-time offers "
            "while monitoring discount dependence."
        )

    elif late >= customers["late_night_share"].median():

        action = (
            "Promote late-night availability and maintain "
            "delivery capacity during late hours."
        )

    else:

        action = (
            "Prioritise loyalty rewards and personalised "
            "recommendations to retain frequent customers."
        )

    lines.append(f"- **{name}:** {action}")


# ---------------------------------------------------------
# PCA RESULTS
# ---------------------------------------------------------

lines.append("\n### PCA analysis\n")

pca_table = pd.DataFrame({
    "component": [
        f"PC{i+1}" for i in range(len(explained))
    ],
    "explained_variance_ratio": explained,
    "cumulative_variance": cumulative
})

lines.append(markdown_table(pca_table))

lines.append(
    f"\nComponents needed for 95% variance: **{n95}**.\n"
)

lines.append("### PCA cluster centroid coordinates\n")

lines.append(markdown_table(centroid_table))

lines.append(
    "\nPCA is a linear projection and may not represent "
    "nonlinear customer behaviour accurately. The first "
    "two components may also hide information contained "
    "in later components.\n"
)


# ---------------------------------------------------------
# ANOMALY RESULTS
# ---------------------------------------------------------

lines.append("## 2. Anomaly Detection\n")

lines.append(
    f"- Cleaned orders analysed: {len(orders_clean)}"
)

lines.append(
    f"- Ground-truth anomalies: {int(y_anomaly.sum())}"
)

lines.append(
    f"- Order value skewness: {order_skew:.4f}\n"
)

lines.append("### Method comparison\n")

lines.append(markdown_table(anomaly_table))

lines.append("\n### Isolation Forest sensitivity\n")

lines.append(markdown_table(sensitivity_table))

best_anomaly = anomaly_table.sort_values(
    ["f1", "precision"],
    ascending=False
).iloc[0]

lines.append(
    f"\nBest F1 method: **{best_anomaly['method']}** "
    f"(F1={best_anomaly['f1']:.4f}). "
    "Z-score can fail when data is strongly skewed or when "
    "many extreme observations inflate the mean and standard "
    "deviation, masking other outliers. The observed skewness "
    "and precision/recall results should be considered before "
    "deployment.\n"
)


# ---------------------------------------------------------
# RECOMMENDATION RESULTS
# ---------------------------------------------------------

lines.append(
    "## 3. Item-Based Restaurant Recommendation\n"
)

lines.append(f"- Total ratings: {len(interactions)}")
lines.append(f"- Unique users: {n_users}")
lines.append(f"- Unique restaurants: {n_restaurants}")
lines.append(f"- Matrix sparsity: {sparsity:.4%}\n")

lines.append(
    "- Evaluation used a random 80/20 split with "
    "random_state=42."
)

lines.append(
    "- Item similarities and user means were calculated "
    "using training ratings only."
)

lines.append(
    "- The model uses up to 10 positively similar "
    "restaurants and falls back to the user mean when "
    "no positive neighbour exists."
)

lines.append(
    "- An unseen user receives the global training mean.\n"
)

lines.append("| Model | Test RMSE |")
lines.append("|---|---:|")

lines.append(
    f"| Global mean baseline | {global_rmse:.4f} |"
)

lines.append(
    f"| Item-based recommendation | {item_rmse:.4f} |"
)

if item_rmse < global_rmse:

    lines.append(
        "\nThe item-based model improves on the global "
        "mean baseline by using restaurant similarities "
        "and individual user preferences.\n"
    )

else:

    lines.append(
        "\nThe global mean performs better in this split. "
        "A sparse rating matrix can limit the reliability "
        "of item similarities.\n"
    )

lines.append("### Top-5 recommendations\n")

lines.append(markdown_table(recommendations))

lines.append(
    "\nRecommendations were generated after refitting on "
    "all ratings. Previously rated restaurants are excluded. "
    "Predictions are sorted by six-decimal rounded rating, "
    "with smaller restaurant IDs used to break ties.\n"
)


# ---------------------------------------------------------
# SAVE REPORT
# ---------------------------------------------------------

lines.append("## 4. Generated Output Files\n")

output_files = [
    "partC_customer_intelligence.md",
    "partC_segmentation_k_comparison.csv",
    "partC_segment_profiles.csv",
    "partC_anomaly_comparison.csv",
    "partC_iforest_sensitivity.csv",
    "partC_recommendations_users_1_2_3.csv"
]

for filename in output_files:
    lines.append(f"- reports/{filename}")

report_path = REPORTS / "partC_customer_intelligence.md"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# =========================================================
# FINAL OUTPUT
# =========================================================

print("\n========== PART C COMPLETED ==========")

print("\nChosen K:", chosen_k)

print("\nKMeans comparison:")
print(k_table.to_string(index=False))

print("\nSegment profiles:")
print(profiles.to_string(index=False))

print("\nAnomaly detection results:")
print(anomaly_table.to_string(index=False))

print("\nIsolation Forest sensitivity:")
print(sensitivity_table.to_string(index=False))

print("\nRecommendation evaluation:")
print(f"Global mean RMSE: {global_rmse:.4f}")
print(f"Item-based RMSE: {item_rmse:.4f}")

print("\nTop recommendations:")
print(recommendations.to_string(index=False))

print("\nReport saved:", report_path)

print("\nAll Part C CSV files saved in:", REPORTS)

print("\n======================================")
