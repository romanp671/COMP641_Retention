from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score)

ROOT = Path(__file__).resolve().parent
FILES = [ROOT / 'E Commerce Dataset.xlsx', ROOT / 'data' / 'E Commerce Dataset.xlsx']
DATA = next((p for p in FILES if p.exists()), None)
if DATA is None:
    raise FileNotFoundError('Put E Commerce Dataset.xlsx next to this script or in data/')
OUT = ROOT / 'results' / 'figures'
TABLES = ROOT / 'results' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': 'white',
    'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
BLUE, ORANGE, GRAY = '#3177ab', '#bc7c61', '#7c858c'

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.close()
    print('Saved:', name)

raw = pd.read_excel(DATA, sheet_name='E Comm')
raw.columns = raw.columns.astype(str).str.strip()
raw['Churn'] = pd.to_numeric(raw['Churn'], errors='coerce')
raw = raw.loc[raw['Churn'].isin([0, 1])].copy()
raw['Churn'] = raw['Churn'].astype(int)
num = ['Tenure', 'CityTier', 'WarehouseToHome', 'HourSpendOnApp',
    'NumberOfDeviceRegistered', 'SatisfactionScore', 'NumberOfAddress',
    'Complain', 'OrderAmountHikeFromlastYear', 'CouponUsed', 'OrderCount',
    'DaySinceLastOrder', 'CashbackAmount']
cat = ['PreferredLoginDevice', 'PreferredPaymentMode', 'PreferedOrderCat']
for col in num:
    raw[col] = pd.to_numeric(raw[col], errors='coerce')
cleaned = raw.drop_duplicates(subset=[c for c in raw if c != 'CustomerID']).reset_index(drop=True)
print(f'Raw rows: {len(raw):,}; modeling rows: {len(cleaned):,}')

counts = raw['Churn'].value_counts().reindex([0, 1], fill_value=0)
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(['Stayed', 'Left'], counts, color=[BLUE, ORANGE], width=.55)
for bar, count in zip(bars, counts):
    ax.text(bar.get_x()+bar.get_width()/2, count+50,
            f'{count:,} ({count/len(raw):.1%})', ha='center')
ax.set(title='Customer churn distribution', ylabel='Customers', ylim=(0, max(counts)*1.16))
save('01_churn_distribution.png')


missing = raw.isna().sum().sort_values()
missing = missing[missing > 0]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(missing.index, missing.to_numpy(), color=BLUE)
ax.set(title='Missing values by column', xlabel='Missing entries')
ax.grid(axis='x', alpha=.2)
save('02_missing_values.png')

fig, ax = plt.subplots(figsize=(9, 5.3))
rng = np.random.default_rng(42)
for xpos, value, color, label in [(0, 0, BLUE, 'Stayed'), (1, 1, ORANGE, 'Left')]:
    values = cleaned.loc[cleaned.Churn.eq(value), 'Tenure'].dropna().to_numpy()
    sample = rng.choice(values, size=min(400, len(values)), replace=False)
    ax.scatter(xpos+rng.uniform(-.20,.20,len(sample)), sample, s=16,
               alpha=.32, color=color, edgecolors='none')
    median = np.median(values)
    ax.scatter(xpos, median, s=170, color='black', marker='D', zorder=4)
    ax.text(xpos+.16, median+1, f'Median: {median:g}', fontsize=11)
ax.set(xticks=[0,1], xticklabels=['Stayed','Left'],
       ylabel='Tenure (dataset units)', title='Customer tenure by churn status')
ax.grid(axis='y', alpha=.2)
save('03_tenure_dots.png')

rates = cleaned.groupby('Complain')['Churn'].agg(['mean','size'])
fig, ax = plt.subplots(figsize=(8, 5))
for i, group in enumerate([0,1]):
    val = rates.loc[group, 'mean']*100
    ax.bar(i, val, color=[BLUE,ORANGE][i], width=.55)
    ax.text(i, val+1, f'{val:.1f}%\n(n={int(rates.loc[group,"size"]):,})', ha='center')
ax.set(xticks=[0,1], xticklabels=['No complaint','Complaint'],
       ylim=(0,40), ylabel='Observed churn rate (%)',
       title='Churn rate by complaint status')
ax.grid(axis='y', alpha=.2)
save('04_complaints.png')

features = ['Tenure', 'Complain', 'SatisfactionScore',
            'OrderCount', 'DaySinceLastOrder', 'CashbackAmount']
cor = cleaned[['Churn']+features].corr()['Churn'].drop('Churn').sort_values()
fig, ax = plt.subplots(figsize=(9.5,5.5))
ax.barh(cor.index, cor.values, color=[ORANGE if v < 0 else BLUE for v in cor])
ax.axvline(0, color='black', linewidth=1)
for i, value in enumerate(cor):
    ax.text(value+(.012 if value >= 0 else -.012), i, f'{value:+.2f}',
            va='center', ha='left' if value>=0 else 'right')
ax.set(xlabel='Pearson correlation with churn', title='Correlation with customer churn',
       xlim=(-.45,.40))
ax.grid(axis='x', alpha=.2)
save('05_diverging_correlations.png')

cols = ['Churn','Tenure','Complain','SatisfactionScore',
        'OrderCount','DaySinceLastOrder','CashbackAmount']
corr = cleaned[cols].corr()
fig, ax = plt.subplots(figsize=(8.5,6.5))
im = ax.imshow(corr, cmap='RdBu', vmin=-1,vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=40, ha='right')
ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center',va='center',fontsize=9,
                color='white' if abs(corr.iloc[i,j])>.7 else 'black')
fig.colorbar(im, ax=ax, shrink=.78)
ax.set_title('Correlation heatmap')
save('06_correlation_heatmap.png')

X, y = cleaned[num+cat], cleaned['Churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, random_state=42, stratify=y)
def preprocess():
    return ColumnTransformer([
        ('num', Pipeline([('fill',SimpleImputer(strategy='median')),
                          ('scale',StandardScaler())]), num),
        ('cat', Pipeline([('fill',SimpleImputer(strategy='most_frequent')),
                          ('onehot',OneHotEncoder(handle_unknown='ignore'))]), cat)])
models = {
    'Always stay': DummyClassifier(strategy='most_frequent'),
    'Linear regression': Pipeline([('prep',preprocess()),('model',LinearRegression())]),
    'Logistic regression': Pipeline([('prep',preprocess()),
        ('model',LogisticRegression(max_iter=3000,random_state=42))]),
    'KNN (k=15)': Pipeline([('prep',preprocess()),('model',KNeighborsClassifier(n_neighbors=15))]),
    'Random forest': Pipeline([('prep',preprocess()),('model',
        RandomForestClassifier(n_estimators=300,min_samples_leaf=2,
                               random_state=42,n_jobs=-1))])}
rows, fitted, scores = [], {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)
    if name == 'Linear regression':
        raw_score = model.predict(X_test)
        prediction = (raw_score >= .5).astype(int)
        score = np.clip(raw_score, 0, 1)
    else:
        prediction = model.predict(X_test)
        score = model.predict_proba(X_test)[:, 1]
    scores[name] = score
    fitted[name] = model
    rows.append({'Model':name,
        'Accuracy':accuracy_score(y_test,prediction),
        'Precision':precision_score(y_test,prediction,zero_division=0),
        'Recall':recall_score(y_test,prediction,zero_division=0),
        'F1':f1_score(y_test,prediction,zero_division=0),
        'ROC AUC':roc_auc_score(y_test,score)})
results = pd.DataFrame(rows)
results.to_csv(TABLES/'presentation_metrics.csv',index=False)
print('\n', results.to_string(index=False,float_format=lambda v:f'{v:.3f}'))

fig, ax = plt.subplots(figsize=(12.5,4))
ax.axis('off')
head = ['Model','Accuracy','Precision','Recall','F1','ROC AUC']
cell = [[r['Model']] + [f'{r[k]*100:.1f}%' if k!='ROC AUC' else f'{r[k]:.3f}'
                        for k in head[1:]] for _,r in results.iterrows()]
tbl = ax.table(cellText=cell,colLabels=head,cellLoc='center',loc='center',
               colWidths=[.30,.14,.14,.14,.14,.14])
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1,2.3)
for (i,j),cellobj in tbl.get_celld().items():
    cellobj.set_edgecolor('#d7dfe4')
    if i==0:
        cellobj.set_facecolor('#31556d');cellobj.set_text_props(color='white',weight='bold')
    elif i%2==0:
        cellobj.set_facecolor('#edf2f4')
    if i==5:
        cellobj.set_text_props(weight='bold')
ax.set_title('Model results on held-out test data',pad=18,fontsize=16)
save('07_results_table.png')

fig,ax = plt.subplots(figsize=(10,5.4))
chosen = results.iloc[2:].reset_index(drop=True)
xx=np.arange(len(chosen))
for shift,key,col in [(-.25,'Accuracy',BLUE),(0,'Recall',ORANGE),(.25,'F1',GRAY)]:
    ax.bar(xx+shift,chosen[key]*100,width=.24,label=key,color=col)
ax.set(xticks=xx,xticklabels=['Logistic\nregression','KNN','Random\nforest'],
       ylabel='Score (%)',ylim=(0,110),title='Classification model comparison')
ax.legend(ncol=3,frameon=False)
ax.grid(axis='y',alpha=.2)
save('08_model_comparison.png')

rf_prediction = fitted['Random forest'].predict(X_test)
cm=confusion_matrix(y_test,rf_prediction)
fig,ax=plt.subplots(figsize=(7,5.5))
ax.imshow(cm,cmap='Blues')
ax.set(xticks=[0,1],yticks=[0,1], xticklabels=['Predicted stay','Predicted leave'],
       yticklabels=['Actual stay','Actual leave'],title='Random Forest confusion matrix')
for i in range(2):
    for j in range(2):
        ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',fontsize=16,
                color='white' if cm[i,j]>500 else 'black')
save('09_confusion_matrix.png')

fig,ax=plt.subplots(figsize=(8.5,5.5))
for name,color in [('Logistic regression',BLUE),('KNN (k=15)',ORANGE),('Random forest','black')]:
    fpr,tpr,_=roc_curve(y_test,scores[name])
    auc=roc_auc_score(y_test,scores[name])
    ax.plot(fpr,tpr,label=f'{name} (AUC {auc:.3f})',color=color,linewidth=2)
ax.plot([0,1],[0,1],'--',color=GRAY)
ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves')
ax.legend(frameon=False);ax.grid(alpha=.2)
save('10_roc_curves.png')

fig,ax=plt.subplots(figsize=(8.5,5.5))
for name,color in [('Logistic regression',BLUE),('KNN (k=15)',ORANGE),('Random forest','black')]:
    prec,rec,_=precision_recall_curve(y_test,scores[name])
    ap=average_precision_score(y_test,scores[name])
    ax.plot(rec,prec,label=f'{name} (AP {ap:.3f})',color=color,linewidth=2)
ax.axhline(y_test.mean(),ls='--',color=GRAY,label='Churn prevalence')
ax.set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves',xlim=(0,1),ylim=(0,1.02))
ax.legend(frameon=False);ax.grid(alpha=.2)
save('11_precision_recall_curves.png')

cl_cols=['Tenure','OrderCount','DaySinceLastOrder','CashbackAmount',
         'HourSpendOnApp','SatisfactionScore','Complain']
scaled=Pipeline([('fill',SimpleImputer(strategy='median')),
                 ('scale',StandardScaler())]).fit_transform(cleaned[cl_cols])
groups=KMeans(n_clusters=3,n_init=10,random_state=42).fit_predict(scaled)+1
cluster=cleaned.assign(Group=groups).groupby('Group')['Churn'].agg(['mean','size'])
fig,ax=plt.subplots(figsize=(8.5,5.2))
bars=ax.bar([f'Group {n}\n(n={int(cluster.loc[n,"size"]):,})' for n in cluster.index],
            cluster['mean']*100,color=[BLUE,GRAY,ORANGE],width=.6)
for bar,v in zip(bars,cluster['mean']*100):
    ax.text(bar.get_x()+bar.get_width()/2,v+1,f'{v:.1f}%',ha='center')
ax.set(title='Churn rates by K-Means customer group',ylabel='Churn rate (%)',
       ylim=(0,45))
ax.grid(axis='y',alpha=.2)
save('12_customer_clusters.png')

imp=permutation_importance(fitted['Logistic regression'],X_test,y_test,
        n_repeats=4,random_state=42,scoring='average_precision',n_jobs=1)
important=pd.Series(imp.importances_mean,index=num+cat).nlargest(8).sort_values()
fig,ax=plt.subplots(figsize=(9.5,5.3))
ax.barh(important.index,important.values,color=BLUE)
ax.set(title='Logistic Regression feature importance',
       xlabel='Decrease in average precision when shuffled')
ax.grid(axis='x',alpha=.2)
save('13_feature_importance.png')

fig,ax=plt.subplots(figsize=(9,5.3))
for name,color in [('Logistic regression',BLUE),('Random forest',ORANGE)]:
    order=np.argsort(-scores[name])
    n=len(y_test)
    x=np.r_[0,np.arange(1,n+1)/n*100]
    gain=np.r_[0,np.cumsum(y_test.to_numpy()[order])/sum(y_test)*100]
    ax.plot(x,gain,label=name,color=color,linewidth=2.5)
ax.plot([0,100],[0,100],'--',label='Random selection',color=GRAY)
ax.axvline(20,ls=':',color='black',label='Top 20%')
ax.set(xlabel='Customers ranked by risk (%)',ylabel='Actual churn captured (%)',
       title='Customer risk ranking',xlim=(0,100),ylim=(0,105))
ax.legend(frameon=False);ax.grid(alpha=.2)
save('14_risk_ranking.png')

fig,ax=plt.subplots(figsize=(8.5,5.0))
subset=results.iloc[:3]
bars=ax.bar(['Always stay','Linear regression','Logistic regression'],
            subset['Recall']*100,color=[GRAY,ORANGE,BLUE],width=.6)
for bar,val in zip(bars,subset['Recall']*100):
    ax.text(bar.get_x()+bar.get_width()/2,val+1,f'{val:.1f}%',ha='center')
ax.set(title='Baseline comparison: finding churn cases',
       ylabel='Recall (%)',ylim=(0,65))
ax.grid(axis='y',alpha=.2)
save('15_baseline_comparison.png')
print('\nDone. Open results/figures for charts and results/tables/presentation_metrics.csv for scores.')
