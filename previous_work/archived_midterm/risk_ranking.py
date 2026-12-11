
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

# 1. Find and load the downloaded dataset
folder = Path(__file__).resolve().parent
files = list(folder.rglob("Baza customer Telecom v2.csv"))

if not files:
    raise FileNotFoundError("Bulgarian Telecom CSV not found")

try:
    df = pd.read_csv(files[0], sep=None, engine="python",
                     encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(files[0], sep=None, engine="python",
                     encoding="cp1251")

df.columns = df.columns.str.strip()

def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

lookup = {normalize(col): col for col in df.columns}

# 2. Identify the target
churn_col = lookup.get("churn")
if churn_col is None:
    raise ValueError(f"Churn column not found: {df.columns.tolist()}")

labels = df[churn_col].astype(str).str.strip().str.lower()
y = labels.map({
    "yes": 1, "no": 0,
    "1": 1, "0": 0,
    "true": 1, "false": 0
})

# Keep only records with recognizable outcomes
valid = y.notna()
df = df.loc[valid].copy()
y = y.loc[valid].astype(int)

if y.nunique() != 2:
    raise ValueError(f"Check churn labels: {labels.unique()}")

# 3. Select numeric business features
wanted = [
    "Active subscribers",
    "Not Active subscribers",
    "Suspended subscribers",
    "Total Subscribers",
    "Average Mobile Revenue",
    "Average Fix Revenue",
    "Total Revenue",
    "ARPU"
]

selected = [
    lookup[normalize(name)]
    for name in wanted
    if normalize(name) in lookup
]

if len(selected) < 2:
    raise ValueError(f"Check feature names: {df.columns.tolist()}")

X = df[selected].copy()

for col in selected:
    X[col] = pd.to_numeric(
        X[col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

print("Features:", selected)
print("Customers analyzed:", len(X))

# 4. Separate training and testing records
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = make_pipeline(
    SimpleImputer(strategy="median", add_indicator=False),
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

model.fit(X_train, y_train)

# 5. Estimate churn probabilities
prob = model.predict_proba(X_test)[:, 1]

print("\nROC AUC:", round(roc_auc_score(y_test, prob), 3))
print("Average Precision:",
      round(average_precision_score(y_test, prob), 3))

# 6. Rank customers by predicted risk
ranked = pd.DataFrame({
    "PredictedRisk": prob,
    "ActualChurn": y_test.to_numpy()
}).sort_values("PredictedRisk", ascending=False)

total_churn = ranked["ActualChurn"].sum()
top_count = max(1, int(np.ceil(len(ranked) * 0.20)))

top_group = ranked.head(top_count)

capture = top_group["ActualChurn"].sum() / total_churn * 100

print(f"\nChurn cases captured in top 20%: {capture:.1f}%")

# 7. Create a cumulative gains chart
percent_customers = np.arange(1, len(ranked) + 1) / len(ranked) * 100
percent_churn = ranked["ActualChurn"].cumsum() / total_churn * 100

plt.figure(figsize=(8, 5))
plt.plot(percent_customers, percent_churn,
         label="Logistic Regression", linewidth=2)
plt.plot([0, 100], [0, 100], "--", label="Random Selection")
plt.axvline(20, linestyle=":", label="Top 20% of Customers")

plt.xlabel("Percentage of Customers Prioritized")
plt.ylabel("Percentage of Actual Churn Cases Captured")
plt.title("How Effectively Can We Prioritize At-Risk Customers?")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(folder / "customer_risk_ranking.png", dpi=160)
plt.close()

print("\nSaved: customer_risk_ranking.png")
