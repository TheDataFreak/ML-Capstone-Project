# ============================================================
# ML Capstone Project: Egyptian Used-Car Price Analysis
# Tasks: Regression, Classification, K-Means Clustering
# Dataset: Hatla2ee scraped used-car listings
# ============================================================

from pathlib import Path
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
BASE_DIR = Path.cwd()
DATA_PATH = BASE_DIR / "data" / "hatla2ee_scraped_data.csv"
if not DATA_PATH.exists():
    # Convenient fallback for running the script beside the CSV in Colab/local Jupyter.
    DATA_PATH = BASE_DIR / "hatla2ee_scraped_data.csv"

RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

print("scikit-learn version:", sklearn.__version__)
print("Reading:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# ------------------------------------------------------------
# 1. Data loading and initial inspection
# ------------------------------------------------------------
print("\nOriginal dataset shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nExact duplicate rows:", df.duplicated().sum())
print("\nFirst five rows:\n", df.head())

# ------------------------------------------------------------
# 2. Data cleaning and feature engineering
# ------------------------------------------------------------
clean = df.drop_duplicates().copy()

clean["price_num"] = pd.to_numeric(
    clean["Price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
    errors="coerce",
)
clean["mileage_num"] = pd.to_numeric(
    clean["Mileage"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
    errors="coerce",
)
clean["year"] = pd.to_numeric(
    clean["Name"].astype(str).str.extract(r"\b(19\d{2}|20\d{2})\b")[0],
    errors="coerce",
)
clean["listing_date"] = pd.to_datetime(clean["Date Displayed"], errors="coerce")
clean["listing_year"] = clean["listing_date"].dt.year

# Inspect outliers before applying the project's documented filters.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].boxplot(clean["price_num"].dropna())
axes[0].set_title("Price (EGP) Before Filtering")
axes[0].set_ylabel("Price (EGP)")
axes[1].boxplot(clean["mileage_num"].dropna())
axes[1].set_title("Mileage (KM) Before Filtering")
axes[1].set_ylabel("Mileage (KM)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "outliers_before_filtering.png", dpi=200)
plt.show()

rows_before_filters = len(clean)
clean = clean.dropna(subset=["price_num", "mileage_num", "year", "listing_year"]).copy()
clean = clean[
    clean["year"].between(1990, 2026)
    & clean["price_num"].between(50_000, 15_000_000)
    & clean["mileage_num"].between(0, 800_000)
].copy()

# Binary equipment features.
yes_no_cols = [
    "Automatic Transmission",
    "Air Conditioner",
    "Power Steering",
    "Remote Control",
]
for col in yes_no_cols:
    clean[col + "_bin"] = (
        clean[col].astype(str).str.strip().str.lower().eq("yes").astype(int)
    )

# Use the listing year rather than the current year to calculate vehicle age.
clean["car_age"] = clean["listing_year"] - clean["year"]
clean = clean[clean["car_age"].between(0, 60)].copy()

print("\nRows after exact duplicate removal:", rows_before_filters)
print("Rows after required-field and range filters:", len(clean))
print("Median price in cleaned data (descriptive only):", clean["price_num"].median())
print("Date range:", clean["listing_date"].min(), "to", clean["listing_date"].max())

# Save cleaned data for reproducibility. Original text columns are retained.
clean.to_csv(DATA_DIR / "cleaned_cars_data.csv", index=False)

# ------------------------------------------------------------
# 3. Train/test split (before learning category groups or target threshold)
# ------------------------------------------------------------
num_cols = ["year", "car_age", "mileage_num"] + [c + "_bin" for c in yes_no_cols]
cat_cols = ["Make_grp", "Model_grp"]

X_raw = clean[["year", "car_age", "mileage_num", "Make", "Model"] + [c + "_bin" for c in yes_no_cols]].copy()
y_reg = clean["price_num"].copy()

X_train_raw, X_test_raw, y_reg_train, y_reg_test = train_test_split(
    X_raw, y_reg, test_size=0.20, random_state=RANDOM_STATE
)

# Learn frequent categories ONLY from the training data to avoid leakage.
top_makes = X_train_raw["Make"].value_counts().head(25).index
top_models = X_train_raw["Model"].value_counts().head(50).index


def group_categories(frame):
    result = frame.copy()
    result["Make_grp"] = np.where(result["Make"].isin(top_makes), result["Make"], "Other")
    result["Model_grp"] = np.where(result["Model"].isin(top_models), result["Model"], "Other")
    return result[num_cols + cat_cols]

X_train = group_categories(X_train_raw)
X_test = group_categories(X_test_raw)

# Define the binary classification threshold using TRAINING prices only.
price_threshold = float(y_reg_train.median())
y_clf_train = (y_reg_train > price_threshold).astype(int)
y_clf_test = (y_reg_test > price_threshold).astype(int)
print("\nTraining-only high-price threshold (EGP):", price_threshold)
print("Training class counts:\n", y_clf_train.value_counts().sort_index())
print("Testing class counts:\n", y_clf_test.value_counts().sort_index())

# Dense One-Hot output supports both linear/tree ensembles and Gradient Boosting.
try:
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:  # Compatibility with older scikit-learn versions.
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", one_hot),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_cols),
    ("cat", categorical_pipeline, cat_cols),
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
print("\nTraining rows:", X_train.shape[0], "| Testing rows:", X_test.shape[0])
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

# ------------------------------------------------------------
# 4. Regression: predict continuous car price
# ------------------------------------------------------------
reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=100, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting Regressor": GradientBoostingRegressor(
        n_estimators=100, max_depth=3, random_state=RANDOM_STATE
    ),
}
regression_rows = []
regression_predictions = {}

for name, model in reg_models.items():
    model.fit(X_train_processed, y_reg_train)
    predictions = model.predict(X_test_processed)
    regression_predictions[name] = predictions
    mse = mean_squared_error(y_reg_test, predictions)
    regression_rows.append({
        "Model": name,
        "MAE_EGP": mean_absolute_error(y_reg_test, predictions),
        "MSE": mse,
        "RMSE_EGP": np.sqrt(mse),
        "R2": r2_score(y_reg_test, predictions),
    })

regression_results = pd.DataFrame(regression_rows).sort_values("RMSE_EGP")
regression_results.to_csv(RESULTS_DIR / "regression_results.csv", index=False)
print("\n=== Regression Results (lower MAE/RMSE is better; higher R2 is better) ===")
print(regression_results.to_string(index=False))
best_regression_name = regression_results.iloc[0]["Model"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(regression_results["Model"], regression_results["RMSE_EGP"])
ax.set_title("Regression Model Comparison - RMSE")
ax.set_ylabel("RMSE (EGP)")
ax.tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "regression_model_comparison.png", dpi=200)
plt.show()

# Actual vs predicted plot for the best model.
best_reg_predictions = regression_predictions[best_regression_name]
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_reg_test, best_reg_predictions, alpha=0.35, s=14)
lims = [min(y_reg_test.min(), best_reg_predictions.min()), max(y_reg_test.max(), best_reg_predictions.max())]
ax.plot(lims, lims, "--")
ax.set_xlabel("Actual Price (EGP)")
ax.set_ylabel("Predicted Price (EGP)")
ax.set_title(f"Actual vs Predicted - {best_regression_name}")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "best_regression_actual_vs_predicted.png", dpi=200)
plt.show()

# ------------------------------------------------------------
# 5. Classification: classify listings as above/below training median
# ------------------------------------------------------------
clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=100, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting Classifier": GradientBoostingClassifier(
        n_estimators=100, max_depth=3, random_state=RANDOM_STATE
    ),
}
classification_rows = []
classification_predictions = {}

for name, model in clf_models.items():
    model.fit(X_train_processed, y_clf_train)
    predictions = model.predict(X_test_processed)
    classification_predictions[name] = predictions
    classification_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_clf_test, predictions),
        "Precision": precision_score(y_clf_test, predictions, zero_division=0),
        "Recall": recall_score(y_clf_test, predictions, zero_division=0),
        "F1": f1_score(y_clf_test, predictions, zero_division=0),
    })

classification_results = pd.DataFrame(classification_rows).sort_values(
    ["F1", "Accuracy"], ascending=False
)
classification_results.to_csv(RESULTS_DIR / "classification_results.csv", index=False)
print("\n=== Classification Results (positive class = above training median) ===")
print(classification_results.to_string(index=False))
best_classification_name = classification_results.iloc[0]["Model"]
best_clf_predictions = classification_predictions[best_classification_name]

cm = confusion_matrix(y_clf_test, best_clf_predictions, labels=[0, 1])
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["At/below threshold (0)", "Above threshold (1)"],
).plot(ax=ax, colorbar=False, values_format="d")
ax.set_title(f"Confusion Matrix - {best_classification_name}")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "best_classification_confusion_matrix.png", dpi=200)
plt.show()

# ------------------------------------------------------------
# 6. K-Means clustering (no classification/regression labels used)
# ------------------------------------------------------------
cluster_features = clean[["year", "mileage_num", "price_num"]].copy()
cluster_scaler = StandardScaler()
X_cluster_scaled = cluster_scaler.fit_transform(cluster_features)

k_values = list(range(2, 9))
inertias = []
silhouette_scores = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_cluster_scaled)
    inertias.append(km.inertia_)
    silhouette_scores.append(
        silhouette_score(X_cluster_scaled, labels, sample_size=min(2000, len(labels)), random_state=RANDOM_STATE)
    )

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(k_values, inertias, marker="o")
ax.set_title("Elbow Method for Optimal K")
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.set_xticks(k_values)
ax.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "elbow_method.png", dpi=200)
plt.show()

silhouette_table = pd.DataFrame({"K": k_values, "Silhouette_Score": silhouette_scores})
silhouette_table.to_csv(RESULTS_DIR / "silhouette_scores_by_k.csv", index=False)
print("\n=== Silhouette scores by K (use with the Elbow Plot) ===")
print(silhouette_table.to_string(index=False))

# K=3 is retained as the initial project choice; confirm it against the elbow plot.
# If the elbow indicates another K, change this value and rerun this section.
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
clusters = kmeans.fit_predict(X_cluster_scaled)
final_silhouette = silhouette_score(
    X_cluster_scaled, clusters,
    sample_size=min(2000, len(clusters)), random_state=RANDOM_STATE
)
clean["Cluster"] = clusters
print(f"\nFinal K={optimal_k} | Silhouette Score={final_silhouette:.4f}")

cluster_summary = clean.groupby("Cluster").agg(
    Cars_Count=("price_num", "size"),
    Average_Price_EGP=("price_num", "mean"),
    Median_Price_EGP=("price_num", "median"),
    Average_Mileage_KM=("mileage_num", "mean"),
    Average_Year=("year", "mean"),
).round(2)
cluster_summary.to_csv(RESULTS_DIR / "cluster_summary.csv")
print("\n=== Cluster Profiles ===")
print(cluster_summary)

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(
    clean["mileage_num"], clean["price_num"], c=clusters,
    cmap="viridis", alpha=0.35, s=12
)
ax.set_title(f"K-Means Clusters (K={optimal_k}): Mileage vs Price")
ax.set_xlabel("Mileage (KM)")
ax.set_ylabel("Price (EGP)")
fig.colorbar(scatter, ax=ax, label="Cluster")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "kmeans_clusters.png", dpi=200)
plt.show()

# Save final clean data including cluster assignments.
clean.to_csv(DATA_DIR / "cleaned_cars_data_with_clusters.csv", index=False)

# ------------------------------------------------------------
# 7. Save a compact machine-readable summary
# ------------------------------------------------------------
summary = {
    "original_rows": int(len(df)),
    "original_columns": int(df.shape[1]),
    "exact_duplicates_removed": int(df.duplicated().sum()),
    "cleaned_rows": int(len(clean)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "classification_price_threshold_egp": price_threshold,
    "best_regression_model_by_rmse": str(best_regression_name),
    "best_classification_model_by_f1": str(best_classification_name),
    "kmeans_k": int(optimal_k),
    "kmeans_silhouette_score": float(final_silhouette),
    "note": "K=3 is an initial choice; confirm against the saved Elbow Plot before final reporting."
}
with open(RESULTS_DIR / "project_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("\nProject run completed.")
print("Clean data saved in:", DATA_DIR)
print("Metrics and figures saved in:", RESULTS_DIR)
print("Best regression model by RMSE:", best_regression_name)
print("Best classification model by F1:", best_classification_name)
