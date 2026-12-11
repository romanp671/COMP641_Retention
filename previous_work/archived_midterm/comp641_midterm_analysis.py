
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score, accuracy_score)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'midterm_results'
OUT.mkdir(exist_ok=True)
files = sorted(ROOT.rglob('Baza customer Telecom v2.csv'))
if not files:
    files = [f for f in ROOT.rglob('*.csv') if OUT not in f.parents]
if not files:
    raise SystemExit('ERROR: Put the downloaded Bulgarian Telecom CSV somewhere inside this project folder.')
DATA = files[0]
print('Loading:', DATA)
for enc in ('utf-8-sig', 'cp1251', 'latin1'):
    try:
        df = pd.read_csv(DATA, sep=None, engine='python', encoding=enc)
        if df.shape[1] < 3:
            continue
        break
    except (UnicodeDecodeError, pd.errors.ParserError):
        continue
else:
    raise SystemExit('ERROR: CSV could not be parsed. Please send the terminal output.')
df.columns = [str(c).strip() for c in df.columns]
print('Loaded rows:', len(df), 'Columns:', len(df.columns))
print('Columns:', ', '.join(df.columns))

def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())
COLS = {norm(s): s for s in df.columns}
def get(*names):
    for name in names:
        if norm(name) in COLS:
            return COLS[norm(name)]
    return None

churn_name = get('CHURN', 'churn')
if churn_name is None:
    raise SystemExit('ERROR: Cannot find CHURN column. Please send the printed column list.')
labels = df[churn_name].astype('string').str.strip().str.lower()
y_all = labels.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0, 'y': 1, 'n': 0})
if y_all.isna().any():
    print('WARNING: Dropping', int(y_all.isna().sum()), 'rows with unknown churn labels:', labels[y_all.isna()].unique().tolist()[:10])
valid = y_all.notna()
df, y = df.loc[valid].reset_index(drop=True), y_all.loc[valid].astype(int).reset_index(drop=True)
if y.nunique() != 2:
    raise SystemExit('ERROR: Need both churned and retained customers. Check CHURN values.')

# Use numerical operational fields rather than IDs, manager names or ZIP codes.
feature_map = {
    'Active subscribers': ('Active_subscribers',),
    'Inactive subscribers': ('Not_Active_subscribers',),
    'Suspended subscribers': ('Suspended_subscribers',),
    'Total subscribers': ('Total_SUBs', 'Total Subscribers'),
    'Mobile revenue': ('AvgMobileRevenue',),
    'Fixed revenue': ('AvgFIXRevenue',),
    'Total revenue': ('TotalRevenue',),
    'Revenue per subscriber': ('ARPU',),
}
X = pd.DataFrame(index=df.index)
for friendly, variants in feature_map.items():
    name = get(*variants)
    if name:
        values = df[name]
        if not pd.api.types.is_numeric_dtype(values):
            values = values.astype('string').str.replace(' ', '', regex=False).str.replace(',', '.', regex=False)
        X[friendly] = pd.to_numeric(values, errors='coerce')

if len(X.columns) < 3:
    raise SystemExit('ERROR: Too few numeric feature columns. Please send the printed column list.')
# Exclude wholly empty or constant columns.
X = X.loc[:, X.notna().sum() > 0]
X = X.loc[:, X.nunique(dropna=True) > 1]
if len(X.columns) < 3:
    raise SystemExit('ERROR: Insufficient usable features.')

missing = (X.isna().mean() * 100).sort_values(ascending=False)
print('\nMissingness (%):\n', missing.round(1).to_string())
print('\nClass counts: stayed=', int((y==0).sum()), ', left=', int((y==1).sum()))

# Some reported dataset columns have >90% missing data. Exclude these
# rather than assume missing means zero or impute almost everything.
kept = missing[missing <= 60].index.tolist()
dropped = missing[missing > 60].index.tolist()
if len(kept) < 3:
    raise SystemExit('ERROR: Fewer than 3 features after missing-data check.')
X = X[kept]
print('Model features:', kept)
print('Excluded high-missingness fields:', dropped)

# Model: an unbiased 25% holdout; all imputing/scaling fit only on train.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
model = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)),
])
model.fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
metrics = {
    'Accuracy': accuracy_score(y_test, pred),
    'Precision': precision_score(y_test, pred, zero_division=0),
    'Recall': recall_score(y_test, pred, zero_division=0),
    'F1': f1_score(y_test, pred, zero_division=0),
    'ROC AUC': roc_auc_score(y_test, prob),
    'Average precision': average_precision_score(y_test, prob),
}
print('\nLOGISTIC REGRESSION — HELD-OUT TEST SET')
for k,v in metrics.items():
    print(f'{k}: {v:.3f}')
print(f'Churn rate / average precision random baseline: {y_test.mean():.3f}')

# 1: Model explanation: permutation importance evaluated on held-out data.
perm = permutation_importance(model, X_test, y_test, scoring='roc_auc', n_repeats=5,
                              random_state=42, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values()
fig,ax=plt.subplots(figsize=(9,5.3))
ax.barh(imp.index, imp.values)
ax.axvline(0, color='gray', lw=1)
ax.set(xlabel='Mean decrease in test ROC AUC when shuffled', title='Which data fields matter to this model?')
fig.tight_layout(); fig.savefig(OUT/'01_model_feature_importance.png',dpi=180); plt.close(fig)

# 2: Unsupervised customer clusters (does not use churn labels to form clusters).
# Cluster model is descriptive; fitting it on all rows is intentional.
clust = Pipeline([('impute', SimpleImputer(strategy='median')),
                  ('scale', StandardScaler()),
                  ('kmeans', KMeans(n_clusters=3, n_init=10, random_state=42))])
# Log-transform nonnegative, strongly skewed numeric quantities for clustering.
cluster_X = np.log1p(X.clip(lower=0))
cluster_id = clust.fit_predict(cluster_X)
cluster_summary = pd.DataFrame({'Cluster': cluster_id+1, 'Churn': y})
cluster_stats = cluster_summary.groupby('Cluster').agg(
    Customers=('Churn','size'), ChurnRate=('Churn','mean'))
cluster_stats['ChurnRate'] *= 100
cluster_stats.to_csv(OUT/'02_cluster_summary.csv')
print('\nK-MEANS CLUSTERS (descriptive, not a prediction evaluation):\n', cluster_stats.round(2).to_string())
fig,ax=plt.subplots(figsize=(8,5))
bars=ax.bar([f'Group {i}' for i in cluster_stats.index],cluster_stats['ChurnRate'].values)
for bar,n in zip(bars,cluster_stats['Customers']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'n={n}',ha='center',va='bottom',fontsize=9)
ax.set_ylim(0,max(5,cluster_stats['ChurnRate'].max()*1.2))
ax.set(ylabel='Observed churn rate (%)',title='Different customer clusters, different churn rates?')
fig.tight_layout(); fig.savefig(OUT/'02_kmeans_customer_groups.png',dpi=180); plt.close(fig)

# Additional data for interpretation. Medians are descriptive and not causal.
medians = X.assign(Cluster=cluster_id+1).groupby('Cluster').median().round(2)
medians.to_csv(OUT/'02_cluster_feature_medians.csv')

# 3: Business decision-usefulness: top 20% risk capture, evaluated on holdout.
ranked = pd.DataFrame({'risk':prob, 'churn':y_test.to_numpy()}).sort_values('risk',ascending=False)
n_total=len(ranked); n_top=max(1,int(np.ceil(n_total*.20)))
n_churn=int(ranked['churn'].sum())
n_captured=int(ranked.head(n_top)['churn'].sum())
capture=100*n_captured/n_churn
lift=(capture/20)
print(f'\nTop 20% risk-ranked test customers capture {capture:.1f}% of actual churn cases.')
print(f'Lift vs random ranking: {lift:.2f}x (random expectation: 20%).')
fig,ax=plt.subplots(figsize=(8,5))
ax.plot(np.arange(1,n_total+1)/n_total*100,ranked['churn'].cumsum()/n_churn*100,label='Churn risk model',linewidth=2)
ax.plot([0,100],[0,100],'--',label='Random selection')
ax.axvline(20,linestyle=':',color='gray',label='Top 20% customers')
ax.set(xlabel='Customers selected, highest risk first (%)',
       ylabel='Actual churn cases identified (%)',title='Can we prioritize customer outreach?')
ax.set_xlim(0,100);ax.set_ylim(0,100);ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'03_customer_priority_gains.png',dpi=180);plt.close(fig)

summary=(
    'COMP 641 — Bulgarian Telecom Midterm Analysis\n'
    f'CSV: {DATA.name}\nRecords used: {len(df)}\nChurn rate: {y.mean()*100:.2f}%\n'
    f'Features used: {", ".join(kept)}\n'
    f'Excluded because >60% missing: {", ".join(dropped) if dropped else "none"}\n\n'
    'Logistic Regression (25% held-out test set):\n' +
    ''.join(f'  {k}: {v:.3f}\n' for k,v in metrics.items()) +
    f'  Test-set churn prevalence: {y_test.mean():.3f}\n'
    f'  Top 20% capture: {capture:.1f}% ({n_captured}/{n_churn} churn cases); lift {lift:.2f}x\n\n'
    'K-Means clusters (descriptive, fitted on all records):\n' + cluster_stats.round(2).to_string() +
    '\n\nInterpret carefully: correlation is not causation. Older/undated cross-sectional data '
    'cannot establish model drift or effectiveness of retention interventions.\n'
)
(OUT/'midterm_summary.txt').write_text(summary,encoding='utf-8')
print('\nSaved graphs and summaries in:',OUT)
print('Done. Do not claim the results are from real data until you run this with the downloaded CSV.')
