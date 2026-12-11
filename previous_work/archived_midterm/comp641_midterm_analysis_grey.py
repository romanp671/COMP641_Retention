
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

# Visual theme: a restrained research-report style for PowerPoint slides.
# All figures preserve the original model calculations and underlying data.
INK = '#26323D'
NAVY = '#51677D'
TEAL = '#718E89'
GOLD = '#B18B68'
MUTED = '#61707C'
GRID = '#D6DCE0'
PAPER = '#E1E5E8'
PANEL = '#EEF0F2'
ACCENT = '#536579'
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Segoe UI', 'Aptos', 'DejaVu Sans'],
    'font.size': 11,
    'axes.edgecolor': GRID,
    'axes.labelcolor': INK,
    'xtick.color': MUTED,
    'ytick.color': INK,
    'axes.titleweight': 'semibold',
    'figure.facecolor': PAPER,
    'axes.facecolor': PANEL,
    'savefig.facecolor': PAPER,
    'svg.fonttype': 'none',
})

def make_chart(title, subtitle, xlabel=None, ylabel=None):
    fig, ax = plt.subplots(figsize=(10.8, 6.075))  # 16:9 layout
    fig.subplots_adjust(left=0.16, right=0.94, top=0.76, bottom=0.20)
    # Thin editorial accent, closer to a research report than a default plot.
    fig.add_artist(plt.Rectangle((0, 0.978), 1, 0.022, transform=fig.transFigure,
                                 color=ACCENT, linewidth=0, clip_on=False))
    ax.set_facecolor(PANEL)
    ax.spines['bottom'].set_visible(False)
    fig.text(0.06, 0.92, title, fontsize=20, fontweight='bold', color=INK,
             ha='left', va='top')
    fig.text(0.06, 0.855, subtitle, fontsize=10.5, color=MUTED,
             ha='left', va='top')
    fig.text(0.06, 0.055, 'COMP 641   /   CUSTOMER RETENTION   /   BULGARIAN TELECOM',
             color=MUTED, fontsize=8.5, ha='left')
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(axis='both', which='both', length=0, pad=10)
    ax.grid(False)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, labelpad=13)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, labelpad=13)
    return fig, ax

def save_chart(fig, stem):
    # PNG is ready for slides; SVG stays sharp if resized in PowerPoint.
    fig.savefig(OUT / (stem + '.png'), dpi=200)
    fig.savefig(OUT / (stem + '.svg'))
    plt.close(fig)

# 1: Model explanation: permutation importance evaluated on held-out data.
perm = permutation_importance(model, X_test, y_test, scoring='roc_auc', n_repeats=5,
                              random_state=42, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values()
fig, ax = make_chart(
    'Which customer signals influence the model?',
    'Permutation importance · measured on the held-out test set',
    xlabel='Change in ROC AUC after shuffling a feature'
)
fig.subplots_adjust(left=0.26, right=0.94)
values = imp.values
positions = np.arange(len(imp))
ax.hlines(positions, 0, values, colors=GRID, linewidth=3)
ax.scatter(values, positions, s=90,
           color=[TEAL if v >= 0 else GOLD for v in values], zorder=3)
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_yticks(positions, imp.index)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
span = max(float(np.ptp(values)), abs(float(values.max())), 0.001)
ax.set_xlim(min(0, float(values.min()))-0.12*span,
            max(0, float(values.max()))+0.22*span)
for y_pos, value in enumerate(values):
    ax.annotate(f'{value:+.3f}', (value, y_pos),
                xytext=(8 if value >= 0 else -8, 0), textcoords='offset points',
                ha='left' if value >= 0 else 'right', va='center',
                fontsize=9, color=INK)
fig.text(0.95, 0.055, 'Higher positive values = more useful to this model',
         ha='right', fontsize=8.5, color=MUTED)
save_chart(fig, '01_model_feature_importance')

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
fig, ax = make_chart(
    'Customer groups and observed churn',
    'K-Means clustering · three groups formed without using churn labels',
    ylabel='Observed customer churn (%)'
)
rate = cluster_stats['ChurnRate'].values
sizes = cluster_stats['Customers'].values
names = [f'Group {i}\n(n = {n:,})' for i, n in zip(cluster_stats.index, sizes)]
colors = [NAVY, TEAL, GOLD]
bars = ax.bar(names, rate, color=colors[:len(names)], width=0.55, zorder=3)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_ylim(0, max(5, float(np.max(rate))*1.35))
for bar, percentage, n in zip(bars, rate, sizes):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+ax.get_ylim()[1]*0.025,
            f'{percentage:.1f}%', ha='center', va='bottom', fontsize=13,
            fontweight='bold', color=INK)
fig.text(0.95, 0.055, 'Descriptive comparison; does not establish causation',
         ha='right', fontsize=8.5, color=MUTED)
save_chart(fig, '02_kmeans_customer_groups')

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
fig, ax = make_chart(
    'Can we identify churn cases more efficiently?',
    'Cumulative gains · customers ranked by predicted churn risk on the test set',
    xlabel='Customers contacted, highest risk first (%)',
    ylabel='Actual churn cases identified (%)'
)
cumulative_x = np.r_[0, np.arange(1, n_total+1)/n_total*100]
cumulative_y = np.r_[0, ranked['churn'].cumsum().to_numpy()/n_churn*100]
ax.plot(cumulative_x, cumulative_y, color=NAVY, lw=3, label='Prediction model')
ax.plot([0, 100], [0, 100], color=MUTED, linestyle='--', lw=1.4,
        label='Random selection')
ax.axvline(20, color=GRID, linestyle='-', lw=1.2)
ax.scatter([20], [capture], s=110, color=GOLD, edgecolor=PAPER, linewidth=1.5,
           zorder=5)
ax.text(0.045, 0.9, f'TOP 20% OF CUSTOMERS\n{capture:.1f}% of churn cases',
        transform=ax.transAxes, fontsize=11, fontweight='semibold',
        color=INK, ha='left', va='top',
        bbox={'boxstyle': 'round,pad=0.75', 'facecolor': PAPER,
              'edgecolor': GRID, 'linewidth': 0.8})
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xticks(np.arange(0,101,20))
ax.set_yticks(np.arange(0,101,20))
ax.grid(color=GRID, linewidth=0.8)
ax.legend(frameon=False, loc='lower right', fontsize=10)
fig.text(0.95, 0.055, f'Lift vs random at 20%: {lift:.2f}×',
         ha='right', fontsize=9, color=MUTED)
save_chart(fig, '03_customer_priority_gains')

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
