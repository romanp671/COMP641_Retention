
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save PNGs even without an interactive window.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "results" / "figures"
TABLE = ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TABLE.mkdir(parents=True, exist_ok=True)
DATAFILE = ROOT / "data" / "E Commerce Dataset.xlsx"

# Colors from our presentation. Change them to customize the graphs.
PAGE = "#E7E9EB"
PANEL = "#F4F5F6"
DARK = "#26333B"
MUTED = "#62707B"
SLATE = "#536E7E"
SAGE = "#7B9089"
BRONZE = "#AE8D70"
GRID = "#CBD1D5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "figure.facecolor": PANEL, "axes.facecolor": PANEL,
    "axes.edgecolor": GRID, "text.color": DARK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})

NUMERIC = [
    "Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
    "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
    "DaySinceLastOrder", "CashbackAmount",
]
CATEGORICAL = ["PreferredLoginDevice", "PreferredPaymentMode", "PreferedOrderCat"]
FEATURES = NUMERIC + CATEGORICAL
CLUSTER_COLS = [
    "Tenure", "OrderCount", "DaySinceLastOrder", "CashbackAmount",
    "HourSpendOnApp", "SatisfactionScore", "Complain",
]


def save(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("Chart:", path.relative_to(ROOT))


def load_and_clean():
    if not DATAFILE.exists():
        raise FileNotFoundError(
            f"Excel file not found: {DATAFILE}\n"
            "Put E Commerce Dataset.xlsx inside the data folder."
        )
    raw = pd.read_excel(DATAFILE, sheet_name="E Comm")
    raw.columns = raw.columns.astype(str).str.strip()
    missing_cols = sorted(set(FEATURES + ["CustomerID", "Churn"]) - set(raw.columns))
    if missing_cols:
        raise ValueError(f"Missing expected dataset columns: {missing_cols}")
    raw["Churn"] = pd.to_numeric(raw["Churn"], errors="coerce")
    raw = raw.loc[raw["Churn"].isin([0, 1])].copy()
    raw["Churn"] = raw["Churn"].astype(int)
    for col in NUMERIC:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    # Same analysis convention as the final deck: remove records identical on
    # all columns except the unique CustomerID. These MAY represent different
    # real customers; treat this as a sensitivity choice, not proven duplicates.
    profile_cols = [c for c in raw.columns if c != "CustomerID"]
    repeated = int(raw.duplicated(subset=profile_cols).sum())
    cleaned = raw.drop_duplicates(subset=profile_cols).reset_index(drop=True)
    audit = pd.DataFrame({"column": raw.columns, "missing_raw": raw.isna().sum().values})
    audit.to_csv(TABLE / "missing_values_audit.csv", index=False)
    cleaned.to_csv(TABLE / "cleaned_customer_data.csv", index=False)
    print(f"Original rows: {len(raw):,}; identical profile/outcome rows removed: {repeated:,}")
    print(f"Modeling rows: {len(cleaned):,}; fields: {len(cleaned.columns)}")
    return raw, cleaned, repeated


def preprocessing():
    # Median imputation, scaling and one-hot encoding are FIT on training data
    # inside each pipeline, avoiding leakage from the held-out test set.
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def eda_charts(raw, df):
    # Figure 01 - class distribution in original data.
    counts = raw["Churn"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    ax.pie(counts.values, startangle=90, counterclock=False,
           colors=[SLATE, BRONZE],
           wedgeprops={"width": 0.34, "edgecolor": PANEL, "linewidth": 4})
    ax.text(0, 0.12, f"{len(raw):,}", ha="center", va="center",
            fontsize=29, fontweight="bold", color=DARK)
    ax.text(0, -0.19, "customer records", ha="center", fontsize=11, color=MUTED)
    ax.axis("equal")
    save(fig, "01_churn_distribution.png")

    # Figure 02 - missing entries by input column.
    miss = raw.isna().sum().sort_values()
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(miss.index, miss.values, color=SLATE, height=0.62)
    ax.set(xlabel="Missing values", title="Missing data in the original dataset")
    ax.grid(axis="x", alpha=0.40, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "02_missing_data.png")

    # Figure 03 - tenure distribution: our first required EDA chart.
    stay = df.loc[df.Churn == 0, "Tenure"].dropna()
    left = df.loc[df.Churn == 1, "Tenure"].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    boxes = ax.boxplot([stay, left], patch_artist=True, widths=.55, showfliers=False,
                       medianprops={"color": DARK, "linewidth": 2})
    for b, c in zip(boxes["boxes"], [SLATE, BRONZE]):
        b.set_facecolor(c)
    ax.set_xticks([1, 2], ["Stayed", "Left"])
    ax.set(ylabel="Customer tenure (dataset units)", title="Tenure by retention outcome")
    ax.grid(axis="y", alpha=.38, color=GRID)
    fig.tight_layout()
    save(fig, "03_eda_tenure_boxplot.png")

    # Figure 04 - churn among customers with and without complaints.
    rates = df.groupby("Complain")["Churn"].agg(["mean", "count"])
    labels = ["No complaint", "Complaint"]
    vals = [rates.loc[0, "mean"] * 100, rates.loc[1, "mean"] * 100]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=[SLATE, BRONZE], width=.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.6, f"{v:.1f}%",
                ha="center", fontweight="bold", color=DARK, fontsize=14)
    ax.set(ylabel="Churn rate (%)", ylim=(0, max(vals)+8),
           title="Customer complaints and churn")
    ax.grid(axis="y", alpha=.4, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "04_eda_complaints.png")

    # Figure 05 - correlations between selected numeric features.
    cols = ["Churn", "Tenure", "Complain", "SatisfactionScore",
            "OrderCount", "DaySinceLastOrder", "CashbackAmount"]
    names = ["Churn", "Tenure", "Complaint", "Satisfaction", "Orders",
             "Days since order", "Cashback"]
    corr = df[cols].corr()
    cmap = LinearSegmentedColormap.from_list(
        "balancedgray", ["#B6A18E", "#F2F3F3", "#536D7C"])
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.iloc[i,j]) > .65 else DARK,
                    fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    ax.set_title("Selected feature correlations")
    fig.tight_layout()
    save(fig, "05_eda_correlations.png")
    return vals


def models_and_charts(df):
    X = df[FEATURES].copy()
    y = df["Churn"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y
    )
    models = {
        "Always stay": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": Pipeline([
            ("prepare", preprocessing()),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]),
        "KNN (k=15)": Pipeline([
            ("prepare", preprocessing()),
            ("model", KNeighborsClassifier(n_neighbors=15)),
        ]),
        "Random forest": Pipeline([
            ("prepare", preprocessing()),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                random_state=42, n_jobs=-1
            )),
        ]),
    }
    records = []
    probas = {}
    fitted = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        prob = clf.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        order = np.argsort(-prob)
        top_n = math.ceil(len(y_test) * .20)
        capture = y_test.to_numpy()[order][:top_n].sum() / y_test.sum() * 100
        records.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "average_precision": average_precision_score(y_test, prob),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "top20capture": capture,
        })
        probas[name] = prob
        fitted[name] = clf
    metrics = pd.DataFrame(records)
    metrics.to_csv(TABLE / "model_metrics.csv", index=False)
    print("\nModel metrics:")
    print(metrics[["model", "accuracy", "recall", "f1"]].to_string(index=False))

    # Figure 06 - compare models in the final slides.
    compare = metrics.iloc[1:]
    xx = np.arange(len(compare))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for delta, key, color, label in [
        (-.25, "accuracy", SLATE, "Accuracy"),
        (0, "recall", SAGE, "Recall"),
        (.25, "f1", BRONZE, "F1")
    ]:
        bars = ax.bar(xx + delta, compare[key]*100, .25, color=color, label=label)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                    f"{b.get_height():.0f}", ha="center", fontsize=9)
    ax.set_xticks(xx, ["Logistic\nRegression", "KNN\n(k=15)", "Random\nForest"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Comparison of churn prediction models")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", color=GRID, alpha=.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "06_model_comparison.png")

    # Figure 07 - confusion matrix: Random Forest.
    random_forest = fitted["Random forest"]
    cm = confusion_matrix(y_test, random_forest.predict(X_test))
    fig, ax = plt.subplots(figsize=(7.4, 5.5))
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list(
        "graycm", ["#F2F3F4", "#698594"]), vmin=0, vmax=1059)
    ax.set_xticks([0,1], ["Predict stay", "Predict leave"])
    ax.set_yticks([0,1], ["Actual stay", "Actual leave"])
    for i in range(2):
        for j in range(2):
            label = ["Correct stay", "False alarm", "Missed churn", "Found churn"][i*2+j]
            ax.text(j, i, f"{cm[i,j]:,}\n{label}", ha="center", va="center",
                    color="white" if cm[i,j] > 600 else DARK, fontsize=12)
    ax.set_title("Random Forest confusion matrix")
    fig.tight_layout()
    save(fig, "07_confusion_matrix.png")

    # Figure 08 - K-Means segmentation. Churn is NOT used for clustering.
    prepared = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]).fit_transform(df[CLUSTER_COLS])
    groups = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(prepared)+1
    cluster_summary = (df.assign(Cluster=groups).groupby("Cluster")["Churn"]
                       .agg(["count", "sum", "mean"]).reset_index())
    cluster_summary.to_csv(TABLE / "cluster_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.7, 5))
    bars = ax.barh(range(len(cluster_summary)), cluster_summary["mean"]*100,
                   color=[SLATE, SAGE, BRONZE])
    for b, r in zip(bars, cluster_summary.itertuples()):
        ax.text(b.get_width()+.6, b.get_y()+b.get_height()/2,
                f"{r.mean*100:.1f}%", va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(cluster_summary)),
                  [f"Group {int(r.Cluster)} (n={int(r.count):,})" for r in cluster_summary.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(0, max(cluster_summary["mean"])*100 + 10)
    ax.set_xlabel("Observed churn rate (%)")
    ax.set_title("Customer groups have different churn rates")
    ax.grid(axis="x", color=GRID, alpha=.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "08_customer_clusters.png")

    # Figure 09 - Logistic Regression permutation feature importance.
    logistic = fitted["Logistic regression"]
    importance = permutation_importance(
        logistic, X_test, y_test, n_repeats=4, random_state=42,
        scoring="average_precision", n_jobs=1
    )
    imp = pd.DataFrame({
        "feature": FEATURES, "importance": importance.importances_mean
    }).sort_values("importance", ascending=False)
    imp.to_csv(TABLE / "feature_importance.csv", index=False)
    plot_data = imp.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.barh(plot_data.feature, plot_data.importance, color=SLATE)
    ax.set_xlabel("Drop in average precision when feature is shuffled")
    ax.set_title("Variables most important to Logistic Regression")
    ax.grid(axis="x", color=GRID, alpha=.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "09_feature_importance.png")

    # Figure 10 - gains from selecting high-risk customers first.
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    actual = y_test.to_numpy()
    for name, col in [("Logistic regression", SAGE), ("Random forest", SLATE)]:
        p = probas[name]
        inds = np.argsort(-p)
        x = np.r_[0, np.arange(1, len(p)+1)/len(p)*100]
        gains = np.r_[0, actual[inds].cumsum()/actual.sum()*100]
        ax.plot(x, gains, lw=2.6, color=col, label=name)
    ax.plot([0,100], [0,100], "--", color=BRONZE, label="Random selection")
    ax.axvline(20, color=MUTED, ls=":", linewidth=1.4)
    ax.set(xlim=(0,100), ylim=(0,105),
           xlabel="Customers contacted (highest predicted risk first), %",
           ylabel="Actual churn captured (%)", title="Churn risk ranking on held-out test data")
    ax.legend(frameon=False)
    ax.grid(color=GRID, alpha=.4)
    fig.tight_layout()
    save(fig, "10_customer_priority_gains.png")
    # Figure 12 - ROC curves (how detection changes as threshold varies).
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    for name, color in [("Logistic regression", SAGE), ("KNN (k=15)", BRONZE),
                        ("Random forest", SLATE)]:
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        auc = float(metrics.loc[metrics.model.eq(name), "roc_auc"].iloc[0])
        ax.plot(fpr, tpr, lw=2.4, label=f"{name} (AUC {auc:.3f})", color=color)
    ax.plot([0, 1], [0, 1], "--", lw=1.4, color=MUTED, label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves on held-out test data", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(color=GRID, alpha=.5)
    fig.tight_layout()
    save(fig, "12_roc_curves.png")

    # Figure 13 - precision-recall curves are useful for imbalanced churn labels.
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    for name, color in [("Logistic regression", SAGE), ("KNN (k=15)", BRONZE),
                        ("Random forest", SLATE)]:
        precision, recall, _ = precision_recall_curve(y_test, probas[name])
        ap = float(metrics.loc[metrics.model.eq(name), "average_precision"].iloc[0])
        ax.plot(recall, precision, lw=2.4, label=f"{name} (AP {ap:.3f})", color=color)
    baseline_churn = float(y_test.mean())
    ax.axhline(baseline_churn, ls="--", color=MUTED,
               label=f"Churn prevalence ({baseline_churn:.1%})")
    ax.set(xlabel="Recall for customers who left", ylabel="Precision",
           title="Precision-recall curves on held-out test data", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(color=GRID, alpha=.5)
    fig.tight_layout()
    save(fig, "13_precision_recall_curves.png")
    return metrics, cluster_summary, int(len(y_test)), int(y_test.sum())


def main():
    raw, cleaned, removed = load_and_clean()
    rate_no_yes = eda_charts(raw, cleaned)
    metrics, clusters, test_size, churn_in_test = models_and_charts(cleaned)
    rf = metrics.loc[metrics.model == "Random forest"].iloc[0]
    lines = [
        "COMP 641 — Customer Retention in E-Commerce",
        "", f"Raw customers: {len(raw):,}",
        f"Repeated identical profiles excluding CustomerID: {removed:,}",
        f"Rows after that sensitivity cleaning: {len(cleaned):,}",
        f"Raw churn rate: {raw.Churn.mean()*100:.2f}%",
        f"Test customers: {test_size:,} (churned: {churn_in_test:,})",
        f"Churn with no complaint: {rate_no_yes[0]:.1f}%",
        f"Churn with complaint: {rate_no_yes[1]:.1f}%",
        "", "Random Forest model:",
        f"Accuracy: {rf.accuracy*100:.1f}%",
        f"Precision: {rf.precision*100:.1f}%",
        f"Recall: {rf.recall*100:.1f}%",
        f"F1-score: {rf.f1*100:.1f}%",
        f"ROC AUC: {rf.roc_auc:.3f}",
        f"Top 20% gain: {rf.top20capture:.1f}% of churn cases",
        "", "Notes:",
        "- Same 25% stratified holdout split (random_state=42) for every model.",
        "- Median/mode imputation and scaling/encoding performed inside model pipelines.",
        "- K-Means is unsupervised; Churn used only after assigning groups.",
        "- Matching profiles may be distinct customers: removal is a sensitivity choice.",
        "- This is not validation on a later time period or new business.",
        "- Association does not show that complaints or tenure cause churn.",
    ]
    (ROOT / "results" / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nFinished. Open results/figures to view all PNG charts.")


if __name__ == "__main__":
    main()
