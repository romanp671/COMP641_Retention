from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, precision_score, recall_score, roc_auc_score,
    silhouette_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ecommerce_midterm_results'
OUT.mkdir(parents=True, exist_ok=True)

# Restrained, high-contrast gray palette suited to PowerPoint.
PAGE = '#E1E5E8'
PANEL = '#F0F2F4'
TEXT = '#27333D'
SUBTEXT = '#58636D'
GRID = '#C9D0D6'
SLATE = '#526B7C'
SAGE = '#738D86'
BRONZE = '#AA8565'

def set_design():
    plt.rcParams.update({
        'figure.facecolor': PAGE, 'axes.facecolor': PANEL,
        'savefig.facecolor': PAGE, 'font.family': 'DejaVu Sans',
        'font.size': 11, 'text.color': TEXT,
        'axes.labelcolor': SUBTEXT, 'axes.titlecolor': TEXT,
        'xtick.color': SUBTEXT, 'ytick.color': SUBTEXT,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': GRID, 'grid.color': GRID,
        'grid.alpha': 0.65, 'axes.axisbelow': True,
        'figure.dpi': 120, 'savefig.dpi': 180,
    })

def new_fig():
    fig, ax = plt.subplots(figsize=(12.4, 6.95))
    fig.subplots_adjust(left=.12, right=.95, top=.82, bottom=.15)
    return fig, ax

def title(fig, heading, subtitle):
    fig.text(.075, .95, heading, fontsize=21, color=TEXT, weight='bold', va='top')
    fig.text(.076, .882, subtitle, fontsize=10.5, color=SUBTEXT, va='top')
    fig.text(.075, .045, 'COMP 641  /  PREDICTING CUSTOMER RETENTION',
             color=SUBTEXT, fontsize=8.2, va='bottom')

def save(fig, filename):
    path = OUT / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print('Saved:', path.name)

def load_data():
    # Preferred exact workbook name; support case-insensitive stem variants.
    candidates = sorted(ROOT.rglob('*.xlsx'))
    candidates = [p for p in candidates if not p.name.startswith('~$')]
    matches = [p for p in candidates if p.stem.lower().replace(' ', '') == 'ecommercedataset']
    if not matches:
        matches = [p for p in candidates if 'commerce' in p.name.lower()]
    if not matches:
        raise FileNotFoundError(
            'Put "E Commerce Dataset.xlsx" in this folder or a subfolder: ' + str(ROOT)
        )
    src = matches[0]
    print('Loading:', src)
    df = pd.read_excel(src, sheet_name='E Comm')
    df.columns = df.columns.astype(str).str.strip()
    return df, src

set_design()
df, source = load_data()
assert {'CustomerID', 'Churn', 'Complain', 'SatisfactionScore'}.issubset(df.columns), \
    f'Unexpected columns: {df.columns.tolist()}'

# Retain outcome only when documented as 0/1.
df['Churn'] = pd.to_numeric(df['Churn'], errors='coerce')
df = df[df['Churn'].isin([0, 1])].copy()
df['Churn'] = df['Churn'].astype(int)
if df['Churn'].nunique() != 2:
    raise ValueError('Need both retained and churned customers.')

# Exclude unique customer IDs and demographic characteristics from the
# predictive model; emphasize actionable service, behavioral and transaction data.
NUMERIC = [
    'Tenure', 'CityTier', 'WarehouseToHome', 'HourSpendOnApp',
    'NumberOfDeviceRegistered', 'SatisfactionScore', 'NumberOfAddress',
    'Complain', 'OrderAmountHikeFromlastYear', 'CouponUsed', 'OrderCount',
    'DaySinceLastOrder', 'CashbackAmount'
]
CATEGORICAL = [
    'PreferredLoginDevice', 'PreferredPaymentMode', 'PreferedOrderCat'
]
required = NUMERIC + CATEGORICAL
missing_columns = sorted(set(required) - set(df.columns))
if missing_columns:
    raise ValueError('Missing expected Excel columns: ' + str(missing_columns))
X = df[required].copy()
for col in NUMERIC:
    X[col] = pd.to_numeric(X[col], errors='coerce')
for col in CATEGORICAL:
    X[col] = X[col].astype('string').fillna('Unknown').astype(str)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, random_state=42, stratify=y
)

preprocess = ColumnTransformer([
    ('number', Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ]), NUMERIC),
    ('category', Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('one_hot', OneHotEncoder(handle_unknown='ignore'))
    ]), CATEGORICAL)
])
model = Pipeline([
    ('prepare', preprocess),
    ('classifier', LogisticRegression(max_iter=3000, random_state=42))
])
model.fit(X_train, y_train)
predicted = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
metrics = {
    'accuracy': accuracy_score(y_test, predicted),
    'precision': precision_score(y_test, predicted, zero_division=0),
    'recall': recall_score(y_test, predicted, zero_division=0),
    'f1': f1_score(y_test, predicted, zero_division=0),
    'roc_auc': roc_auc_score(y_test, probabilities),
    'average_precision': average_precision_score(y_test, probabilities),
    'brier_score': brier_score_loss(y_test, probabilities),
    'majority_baseline_accuracy': accuracy_score(y_test, dummy_pred)
}

# 1. Feature importance for WHOLE original columns; repeated shuffling
# on the holdout set, scoring by average precision (positive-class focus).
importance = permutation_importance(
    model, X_test, y_test, n_repeats=4, scoring='average_precision',
    random_state=42, n_jobs=1
)
imp_df = pd.DataFrame({
    'feature': required,
    'importance': importance.importances_mean,
    'std': importance.importances_std
}).sort_values('importance', ascending=False)
imp_df.to_csv(OUT / '01_permutation_importance.csv', index=False)
plot_imp = imp_df.head(9).iloc[::-1]
fig, ax = new_fig()
bars = ax.barh(plot_imp['feature'], plot_imp['importance'],
               color=[SAGE if v >= 0 else BRONZE for v in plot_imp['importance']],
               height=.62)
ax.axvline(0, color=SUBTEXT, linewidth=.85)
ax.grid(axis='x')
ax.set_xlabel('Drop in average precision when feature is shuffled')
ax.set_ylabel('')
title(fig, 'Which customer factors inform churn predictions?',
      'Permutation importance on the held-out test set  |  larger positive values indicate more predictive value')
fig.subplots_adjust(left=.265, right=.955, top=.80, bottom=.16)
save(fig, '01_feature_importance_grey.png')

# 2. K-Means on UNSUPERVISED behavioral features only; churn labels are
# used AFTER clustering to describe groups, not to create the groups.
CLUSTER_COLS = [
    'Tenure', 'OrderCount', 'DaySinceLastOrder', 'CashbackAmount',
    'HourSpendOnApp', 'SatisfactionScore', 'Complain'
]
cluster_X = X[CLUSTER_COLS].copy()
cluster_prepare = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])
cluster_scaled = cluster_prepare.fit_transform(cluster_X)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = km.fit_predict(cluster_scaled)
clustering = df[['CustomerID', 'Churn']].copy()
clustering['Cluster'] = clusters + 1
cluster_summary = clustering.groupby('Cluster')['Churn'].agg(
    customers='count', churned='sum', churn_rate='mean'
).reset_index()
cluster_summary['churn_rate_pct'] = cluster_summary['churn_rate'] * 100
cluster_summary.to_csv(OUT / '02_cluster_summary.csv', index=False)

profiles = pd.DataFrame(cluster_scaled, columns=CLUSTER_COLS)
profiles['Cluster'] = clusters + 1
profile_means = profiles.groupby('Cluster')[CLUSTER_COLS].mean()
profile_means.to_csv(OUT / '02_cluster_profiles_standardized.csv')

fig, ax = new_fig()
cluster_labels = [f'Group {int(row.Cluster)}   (n={int(row.customers):,})'
                  for row in cluster_summary.itertuples()]
cluster_values = cluster_summary['churn_rate_pct'].values
bars = ax.barh(cluster_labels, cluster_values, color=[SLATE, SAGE, BRONZE], height=.58)
for b, val in zip(bars, cluster_values):
    ax.text(b.get_width()+.3, b.get_y()+b.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=12, color=TEXT, weight='bold')
ax.set_xlim(0, max(cluster_values)*1.22)
ax.set_xlabel('Observed churn rate in group (%)')
ax.invert_yaxis()
ax.grid(axis='x')
title(fig, 'Customer groups show different churn patterns',
      'K-Means (k=3) based on behavior and purchase activity  |  churn used only for comparison after clustering')
fig.subplots_adjust(left=.255, right=.94, top=.8, bottom=.16)
save(fig, '02_customer_clusters_grey.png')

# 3. Risk ranking / cumulative gain on unseen customers.
ranked = pd.DataFrame({
    'CustomerID': df.loc[X_test.index, 'CustomerID'].to_numpy(),
    'estimated_churn_risk': probabilities,
    'actual_churn': y_test.to_numpy()
}).sort_values('estimated_churn_risk', ascending=False).reset_index(drop=True)
ranked.to_csv(OUT / '03_holdout_risk_ranking.csv', index=False)
total_churn = int(ranked['actual_churn'].sum())
n_top = int(np.ceil(len(ranked)*.20))
found_top = int(ranked.iloc[:n_top]['actual_churn'].sum())
capture_pct = found_top / total_churn * 100
x_pct = np.arange(1, len(ranked)+1) / len(ranked) * 100
y_pct = ranked['actual_churn'].cumsum().to_numpy() / total_churn * 100
fig, ax = new_fig()
ax.plot(x_pct, y_pct, color=SLATE, linewidth=3, label='Churn risk ranking')
ax.plot([0, 100], [0, 100], linestyle='--', color=BRONZE,
        linewidth=1.8, label='Random selection')
ax.axvline(20, linestyle=':', color=SUBTEXT, alpha=.8)
ax.scatter([20], [capture_pct], s=80, color=SAGE, zorder=5)
ax.annotate(f'Top 20% capture {capture_pct:.1f}% of churn',
            (20, capture_pct), xytext=(30, max(capture_pct-10, 8)),
            arrowprops={'arrowstyle':'->', 'color':SUBTEXT}, fontsize=11, weight='bold')
ax.set(xlim=(0,100), ylim=(0,100), xlabel='Customers selected, ranked highest-risk first (%)',
       ylabel='Actual churn cases found (%)')
ax.grid(alpha=.7)
ax.legend(loc='lower right', frameon=False)
title(fig, 'Does the model help prioritize customers?',
      'Cumulative gains on held-out customers  |  compared with random selection')
save(fig, '03_risk_ranking_grey.png')

# 4. Joint view of two documented customer indicators, not another
# simple one-variable bar chart: each cell shows observed churn rate and n.
interaction = df.groupby(['SatisfactionScore','Complain'])['Churn'].agg(
    ['mean', 'size']
)
scales = sorted(df['SatisfactionScore'].dropna().unique())
heat = np.full((2, len(scales)), np.nan)
counts = np.zeros((2, len(scales)), dtype=int)
for j, score in enumerate(scales):
    for complaint in (0,1):
        if (score, complaint) in interaction.index:
            item = interaction.loc[(score, complaint)]
            heat[complaint,j] = float(item['mean']) * 100
            counts[complaint,j] = int(item['size'])
fig, ax = new_fig()
masked = np.ma.masked_invalid(heat)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('academic_gray', ['#D1D9DE','#8398A4','#425968'])
plot = ax.imshow(masked, cmap=cmap, aspect='auto', vmin=0,
                 vmax=max(float(np.nanmax(heat)), 1), interpolation='nearest')
ax.set_xticks(range(len(scales)), [str(int(s)) for s in scales])
ax.set_yticks([0,1], ['No complaint', 'Complaint'])
ax.set_xlabel('Satisfaction score')
ax.set_ylabel('')
ax.grid(False)
for i in range(2):
    for j in range(len(scales)):
        if np.isfinite(heat[i,j]):
            ax.text(j, i, f'{heat[i,j]:.1f}%\n(n={counts[i,j]:,})',
                    ha='center', va='center', fontsize=10.5,
                    color='white' if heat[i,j] > np.nanmax(heat)*.57 else TEXT,
                    weight='bold')
cb = fig.colorbar(plot, ax=ax, fraction=.035, pad=.03)
cb.set_label('Observed churn rate (%)', color=SUBTEXT)
title(fig, 'How do complaints and satisfaction relate to churn?',
      'Two-factor comparison  |  each cell shows churn rate and number of customers  |  descriptive, not causal')
fig.subplots_adjust(left=.20, right=.92, top=.81, bottom=.16)
save(fig, '04_complaints_satisfaction_grey.png')

# Report results grounded in this exact uploaded workbook.
missing = df[required].isna().sum().sort_values(ascending=False)
lines = [
    'COMP 641 | E-Commerce Customer Retention | Exploratory Midterm Results',
    '='*68,
    f'Data source: {source.name} / E Comm sheet',
    f'Customers: {len(df):,}',
    f'Customers who churned (Churn=1): {int(y.sum()):,} ({y.mean()*100:.1f}%)',
    f'Customers who stayed (Churn=0): {int((1-y).sum()):,}',
    'Outcome: Churn (0 = retained; 1 = churned)',
    f'Holdout evaluation: {len(X_train):,} training / {len(X_test):,} testing; stratified split, seed=42',
    '',
    'LOGISTIC REGRESSION — HOLDOUT EVALUATION',
    f'Accuracy:          {metrics["accuracy"]:.3f}',
    f'Precision (churn): {metrics["precision"]:.3f}',
    f'Recall (churn):    {metrics["recall"]:.3f}',
    f'F1 (churn):        {metrics["f1"]:.3f}',
    f'ROC AUC:           {metrics["roc_auc"]:.3f}',
    f'Average precision: {metrics["average_precision"]:.3f}',
    f'Majority-class baseline accuracy: {metrics["majority_baseline_accuracy"]:.3f}',
    '',
    'RISK RANKING',
    f'Top 20% of test customers: {n_top:,}',
    f'Churn cases found in top 20%: {found_top:,} / {total_churn:,} ({capture_pct:.1f}%)',
    'Random top-20% benchmark: about 20% of churn cases (in expectation)',
    '',
    'K-MEANS SEGMENTS (k=3; outcome excluded from clustering)',
]
for r in cluster_summary.itertuples():
    lines.append(f'Group {int(r.Cluster)}: {int(r.customers):,} customers, {int(r.churned):,} churned, {r.churn_rate_pct:.1f}% churn')
lines += [
    '', 'TOP PERMUTATION IMPORTANCE (average precision decrease)',
]
for r in imp_df.head(7).itertuples():
    lines.append(f'  {r.feature}: {r.importance:+.4f}')
lines += [
    '', 'MISSING VALUES (top columns)',
]
for name, n in missing.head(10).items():
    lines.append(f'  {name}: {int(n)}')
lines += [
    '', 'HOW TO DISCUSS THESE RESULTS',
    '- Risk ranking is a prioritization experiment, not a tested retention intervention.',
    '- Clusters are groups found from customer characteristics; they are not automatically useful business segments.',
    '- Feature importance indicates predictive usefulness, not proof of cause-and-effect.',
    '- This public workbook does not document collection dates or prove present-day generalization.',
    '- The model uses contemporaneous features; timeline and potential leakage should be checked before real-world deployment.',
    '- Gender, MaritalStatus, and CustomerID were excluded from prediction.',
]
(OUT / 'midterm_results_summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print('\n'.join(lines[:36]))
print('\nDone! See:', OUT)
