
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re

folder = Path(__file__).resolve().parent
files = list(folder.rglob("Baza customer Telecom v2.csv"))

if not files:
    raise FileNotFoundError("Cannot find Baza customer Telecom v2.csv")

file = files[0]

try:
    df = pd.read_csv(file, sep=None, engine="python")
except UnicodeDecodeError:
    df = pd.read_csv(
        file, sep=None, engine="python", encoding="cp1251"
    )

print("Dataset loaded successfully!")
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))
print("\nAvailable columns:")
print(df.columns.tolist())

def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

columns = {normalize(c): c for c in df.columns}

def find_column(*names):
    for name in names:
        key = normalize(name)
        if key in columns:
            return columns[key]
    raise ValueError(f"Could not find column: {names}")

churn_col = find_column("Churn")
segment_col = find_column(
    "CRM_PID_Value_Segment", "EffectiveSegment"
)
revenue_col = find_column("TotalRevenue")
suspended_col = find_column("Suspended_subscribers")

labels = df[churn_col].astype(str).str.strip().str.lower()

churn_mapping = {
    "yes": 1, "no": 0,
    "1": 1, "0": 0,
    "true": 1, "false": 0
}

df["ChurnFlag"] = labels.map(churn_mapping)

if df["ChurnFlag"].notna().sum() == 0:
    raise ValueError(
        f"Unexpected churn labels: {labels.unique().tolist()}"
    )

print("\nChurn distribution:")
print(df["ChurnFlag"].value_counts())

segment_rates = (
    df.groupby(segment_col)["ChurnFlag"]
    .mean().mul(100).sort_values()
)

plt.figure(figsize=(9, 5))
segment_rates.plot(kind="barh")
plt.title("Customer Churn by Business Segment")
plt.xlabel("Churn Rate (%)")
plt.tight_layout()
plt.savefig(folder / "chart1_segments.png", dpi=150)
plt.close()

df["RevenueNumeric"] = pd.to_numeric(
    df[revenue_col], errors="coerce"
)

revenue = df.groupby("ChurnFlag")["RevenueNumeric"].mean()
revenue.index = revenue.index.map({0: "Stayed", 1: "Left"})

plt.figure(figsize=(7, 5))
revenue.plot(kind="bar")
plt.title("Average Revenue: Stayed vs Left")
plt.ylabel("Average Recorded Revenue")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(folder / "chart2_revenue.png", dpi=150)
plt.close()

suspended = pd.to_numeric(
    df[suspended_col], errors="coerce"
)

df["SuspensionStatus"] = "Missing / Unknown"
df.loc[suspended == 0, "SuspensionStatus"] = "None"
df.loc[suspended > 0, "SuspensionStatus"] = "One or More"

suspension_rates = (
    df.groupby("SuspensionStatus")["ChurnFlag"]
    .mean().mul(100)
)

plt.figure(figsize=(7, 5))
suspension_rates.plot(kind="bar")
plt.title("Churn Rate by Subscription Suspension")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(folder / "chart3_suspensions.png", dpi=150)
plt.close()

print("\nCompleted! Three charts saved to your project folder.")