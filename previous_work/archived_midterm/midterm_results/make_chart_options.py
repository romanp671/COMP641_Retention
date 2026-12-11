
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
choices = [ROOT / "data" / "E Commerce Dataset.xlsx", ROOT / "E Commerce Dataset.xlsx"]
source = next((p for p in choices if p.exists()), None)
if source is None:
    raise FileNotFoundError("Place E Commerce Dataset.xlsx in data/ or beside this script.")
output = ROOT / "results" / "figures"
output.mkdir(parents=True, exist_ok=True)

BLUE, RUST, SLATE = "#47718A", "#B57B63", "#66757D"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})

def save(name):
    plt.tight_layout()
    plt.savefig(output / name, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved:", name)

raw = pd.read_excel(source, sheet_name="E Comm")
raw.columns = raw.columns.str.strip()
raw["Churn"] = pd.to_numeric(raw["Churn"], errors="coerce")
raw = raw.loc[raw["Churn"].isin([0, 1])].copy()
for col in ["Tenure", "CashbackAmount", "OrderCount", "SatisfactionScore"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")
# Match the cleaning choice used for the final modeling figures.
df = raw.drop_duplicates(subset=[c for c in raw if c != "CustomerID"])
print(f"Loaded {len(raw):,} original records; {len(df):,} cleaned records")

# Option 1: Tenure histogram (alternative to tenure dot plot).
fig, ax = plt.subplots(figsize=(9, 5))
for churn, label, color in [(0, "Stayed", BLUE), (1, "Left", RUST)]:
    values = df.loc[df.Churn.eq(churn), "Tenure"].dropna().to_numpy()
    ax.hist(values, bins=np.arange(-0.5, 62, 3),
            weights=np.full(len(values), 100 / len(values)),
            alpha=0.55, label=label, color=color, edgecolor="white")
ax.set(title="Tenure distribution by churn", xlabel="Tenure (dataset units)",
       ylabel="Customers within group (%)")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
save("16_tenure_histogram.png")

# Option 2: Cashback boxplot (shows median, range, and outliers).
data = [df.loc[df.Churn.eq(c), "CashbackAmount"].dropna() for c in (0, 1)]
fig, ax = plt.subplots(figsize=(8, 5))
plot = ax.boxplot(data, tick_labels=["Stayed", "Left"], patch_artist=True,
                  medianprops={"color": "black", "linewidth": 2})
for patch, color in zip(plot["boxes"], [BLUE, RUST]):
    patch.set_facecolor(color)
    patch.set_alpha(0.65)
ax.set(title="Cashback amounts by churn", ylabel="Cashback amount")
ax.grid(axis="y", alpha=0.2)
save("17_cashback_boxplot.png")

# Option 3: Scatterplot; use a reproducible sample for readability.
fig, ax = plt.subplots(figsize=(9, 5.5))
for churn, label, color in [(0, "Stayed", BLUE), (1, "Left", RUST)]:
    group = df.loc[df.Churn.eq(churn), ["Tenure", "CashbackAmount"]].dropna()
    sample = group.sample(n=min(500, len(group)), random_state=42)
    ax.scatter(sample.Tenure, sample.CashbackAmount,
               s=18, alpha=0.35, label=label, color=color, edgecolors="none")
ax.set(title="Tenure and cashback among customers", xlabel="Tenure (dataset units)",
       ylabel="Cashback amount")
ax.legend(frameon=False)
ax.grid(alpha=0.15)
save("18_tenure_cashback_scatter.png")

# Option 4: Customer order-category differences.
category = (df.groupby("PreferedOrderCat")["Churn"]
              .agg(rate="mean", customers="size")
              .sort_values("rate"))
fig, ax = plt.subplots(figsize=(9.5, 5.4))
ax.barh(category.index, category.rate * 100, color=BLUE)
for i, item in enumerate(category.itertuples()):
    ax.text(item.rate * 100 + 0.4, i, f"{item.rate*100:.1f}% (n={item.customers:,})",
            va="center", fontsize=9)
ax.set(title="Churn rate by preferred order category", xlabel="Observed churn rate (%)")
ax.set_xlim(0, max(category.rate * 100) * 1.4)
ax.grid(axis="x", alpha=0.2)
save("19_order_category_churn.png")

# Option 5: Satisfaction score compared with churn (descriptive, not causal).
satisfaction = df.groupby("SatisfactionScore")["Churn"].agg(rate="mean", n="size")
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(satisfaction.index, satisfaction.rate * 100,
        color=BLUE, marker="o", linewidth=2, markersize=7)
for row in satisfaction.itertuples():
    ax.annotate(f"{row.rate*100:.1f}%", (row.Index, row.rate*100),
                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
ax.set(title="Observed churn by satisfaction score", xlabel="Satisfaction score",
       ylabel="Observed churn rate (%)", xticks=sorted(satisfaction.index))
ax.set_ylim(0, max(satisfaction.rate * 100) + 9)
ax.grid(alpha=0.2)
save("20_satisfaction_churn.png")

# Option 6: Another way to display model performance (same scores as results table).
metrics = ROOT / "results" / "tables" / "presentation_metrics.csv"
if metrics.exists():
    model_data = pd.read_csv(metrics)
    model_data = model_data[model_data.Model.isin(
        ["Logistic regression", "KNN (k=15)", "Random forest"])].copy()
    y = np.arange(len(model_data))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hlines(y, model_data.Precision * 100, model_data.Recall * 100,
              linewidth=3, color="#c5cdd2", zorder=1)
    ax.scatter(model_data.Precision * 100, y, s=100, color=BLUE,
               label="Precision", zorder=2)
    ax.scatter(model_data.Recall * 100, y, s=100, color=RUST,
               label="Recall", zorder=2)
    ax.set(yticks=y, yticklabels=model_data.Model,
           xlabel="Percent (%)", title="Precision and recall by model", xlim=(0, 105))
    ax.invert_yaxis()
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    save("21_precision_recall_comparison.png")
else:
    print("Skipping model chart: run make_final_charts.py first to create the metrics CSV.")

# Option 7: Three-fold cross-validation (additional check beyond the holdout split).
# This takes longer than making the other charts because it trains six models.
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

numeric = ["Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
           "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
           "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
           "DaySinceLastOrder", "CashbackAmount"]
categorical = ["PreferredLoginDevice", "PreferredPaymentMode", "PreferedOrderCat"]
X = df[numeric + categorical].copy()
for column in numeric:
    X[column] = pd.to_numeric(X[column], errors="coerce")
y_true = df["Churn"].astype(int)

cv_rows = []
for model_name, estimator in [
    ("Logistic regression", LogisticRegression(max_iter=3000, random_state=42)),
    ("Random forest", RandomForestClassifier(n_estimators=300,
        min_samples_leaf=2, random_state=42, n_jobs=-1))
]:
    transformer = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                         ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    model_pipeline = Pipeline([("prep", transformer), ("model", estimator)])
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    tested = cross_validate(model_pipeline, X, y_true, cv=folds, n_jobs=1,
        scoring={"accuracy": "accuracy", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"})
    for fold in range(3):
        cv_rows.append({"Model": model_name, "Fold": fold + 1,
                        "Accuracy": tested["test_accuracy"][fold],
                        "Recall": tested["test_recall"][fold],
                        "F1": tested["test_f1"][fold],
                        "ROC AUC": tested["test_roc_auc"][fold]})
cv_scores = pd.DataFrame(cv_rows)
table_dir = ROOT / "results" / "tables"
table_dir.mkdir(parents=True, exist_ok=True)
cv_scores.to_csv(table_dir / "cross_validation_results.csv", index=False)
fig, ax = plt.subplots(figsize=(8.5, 4.7))
for i, name in enumerate(["Logistic regression", "Random forest"]):
    values = cv_scores.loc[cv_scores.Model.eq(name), "Recall"].to_numpy() * 100
    ax.scatter(values, np.full(3, i) + np.array([-.10, 0, .10]),
               s=65, alpha=.75, color=[BLUE, RUST][i], label="Each fold" if i == 0 else None)
    ax.scatter([values.mean()], [i], marker="D", color="black", s=78, zorder=4)
    ax.text(values.mean() + 2, i, f"Mean {values.mean():.1f}%", va="center")
ax.set(yticks=[0, 1], yticklabels=["Logistic regression", "Random forest"],
       xlim=(0, 100), xlabel="Churn recall (%)", title="Recall across three validation folds")
ax.invert_yaxis()
ax.grid(axis="x", alpha=.2)
save("22_cross_validation_recall.png")

print("Done. Optional charts saved to results/figures.")
