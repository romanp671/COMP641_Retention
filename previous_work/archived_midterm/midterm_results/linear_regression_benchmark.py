from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error

# Reuse the existing project functions and exact preprocessing/split protocol.
from run_analysis import (load_and_clean, preprocessing, FEATURES, FIG, TABLE,
                          PAGE, PANEL, DARK, MUTED, SLATE, SAGE, BRONZE, GRID)


def main():
    _, data, _ = load_and_clean()
    X, y = data[FEATURES], data['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    candidates = {
        'Always stay (benchmark)': DummyClassifier(strategy='most_frequent'),
        'Linear regression (illustrative)': Pipeline([
            ('prepare', preprocessing()), ('model', LinearRegression())]),
        'Logistic regression (binary target)': Pipeline([
            ('prepare', preprocessing()),
            ('model', LogisticRegression(max_iter=3000, random_state=42))])
    }

    rows = []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        if name.startswith('Linear regression'):
            raw_scores = model.predict(X_test)  # Can fall outside 0 to 1
            scores = np.clip(raw_scores, 0, 1)
            pred = (raw_scores >= 0.5).astype(int)
            out_of_range = int(((raw_scores < 0) | (raw_scores > 1)).sum())
        else:
            scores = model.predict_proba(X_test)[:, 1]
            pred = model.predict(X_test)
            out_of_range = 0
        rows.append({
            'model': name,
            'accuracy': accuracy_score(y_test, pred),
            'precision': precision_score(y_test, pred, zero_division=0),
            'churn_recall': recall_score(y_test, pred, zero_division=0),
            'f1_score': f1_score(y_test, pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, scores),
            'mae_0_1_target': mean_absolute_error(y_test, scores),
            'mse_0_1_target': mean_squared_error(y_test, scores),
            'raw_linear_predictions_outside_0_1': out_of_range
        })

    results = pd.DataFrame(rows)
    TABLE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLE / 'linear_regression_benchmark.csv', index=False)

    # One authoritative table for the slides, after both scripts have run.
    primary_path = TABLE / 'model_metrics.csv'
    if not primary_path.exists():
        raise FileNotFoundError('First run: py run_analysis.py')
    primary = pd.read_csv(primary_path)[['model', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
    linear_only = results.loc[results['model'].eq('Linear regression (illustrative)'),
                              ['model', 'accuracy', 'precision', 'churn_recall', 'f1_score', 'roc_auc']]
    linear_only = linear_only.rename(columns={'churn_recall': 'recall', 'f1_score': 'f1'})
    all_results = pd.concat([primary, linear_only], ignore_index=True)
    order = ['Always stay', 'Linear regression (illustrative)',
             'Logistic regression', 'KNN (k=15)', 'Random forest']
    all_results = all_results.set_index('model').loc[order].reset_index()
    all_results.to_csv(TABLE / 'all_models_one_table.csv', index=False)
    slide_lines = ['# Verified final presentation numbers', '',
                   'Numbers below come from one 75/25 stratified test split (random_state=42)',
                   'after excluding 556 repeated feature/outcome profiles from 5,630 rows.',
                   'These records are not confirmed duplicate people. This is exploratory,',
                   'single-split evaluation rather than proven out-of-time performance.', '',
                   '| Model | Accuracy | Precision | Recall | F1 | ROC AUC |',
                   '|---|---:|---:|---:|---:|---:|']
    for row in all_results.itertuples(index=False):
        slide_lines.append(f'| {row.model} | {row.accuracy:.1%} | {row.precision:.1%} | '
                           f'{row.recall:.1%} | {row.f1:.1%} | {row.roc_auc:.3f} |')
    slide_lines += ['', '## Confusion matrix for Random Forest',
                    'Actual stayed / predicted stayed: 1,051',
                    'Actual stayed / predicted left: 8',
                    'Actual left / predicted stayed: 69',
                    'Actual left / predicted left: 141', '',
                    'Random Forest captured 91.9% of actual churn in the 20% of test',
                    'customers ranked as highest risk. This is a ranking result, not recall',
                    'at a 0.5 classification cutoff.', '',
                    '## EDA highlights',
                    '- Raw churn rate: 948 / 5,630 = 16.8%.',
                    '- Median tenure on cleaned data: stayed 10, left 1 (dataset units).',
                    '- Complaint group churn: 31.3%; no-complaint group: 10.8%.',
                    '- K-Means group churn: 12.7%, 34.9%, and 6.8%; group labels arbitrary.',
                    '', '## Do not mix older midterm numbers with these final numbers',
                    'The older uploaded Telecom charts were created from a different dataset.',
                    'The earlier E-Commerce analysis also used a different sampling/cleaning',
                    'protocol; its model metrics are not directly comparable.', '']
    (TABLE.parent / 'FINAL_PRESENTATION_NUMBERS.md').write_text('\n'.join(slide_lines), encoding='utf-8')

    # Compact slide-ready chart: recall emphasizes detecting churn.
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(PAGE)
    ax.set_facecolor(PANEL)
    names = ['Always stay', 'Linear\nregression', 'Logistic\nregression']
    values = 100 * results['churn_recall'].to_numpy()
    bars = ax.bar(names, values, color=[BRONZE, SAGE, SLATE], width=0.55)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, max(val,0)+1.5,
                f'{val:.1f}%', ha='center', va='bottom',
                fontsize=14, fontweight='bold', color=DARK)
    ax.set_ylim(0, max(72, max(values)+15))
    ax.set_ylabel('Recall for customers who left (%)', color=MUTED)
    ax.set_title('Why the benchmark matters', fontsize=18, fontweight='bold', color=DARK, pad=40)
    ax.text(0.5, 1.025,
            'Same held-out customers, same input features, same 0.5 cutoff',
            ha='center', transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.grid(axis='y', alpha=0.35, color=GRID)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.02,
             'Linear regression is a class demonstration; Logistic Regression is designed for binary churn.',
             ha='center', fontsize=10, color=MUTED)
    fig.subplots_adjust(left=.12, right=.96, bottom=.20, top=.79)
    fig.savefig(FIG / '11_baseline_linear_logistic_comparison.png', dpi=180,
                facecolor=PAGE)
    plt.close(fig)

    print('\nBenchmark summary (same test set):')
    print(results[['model','accuracy','precision','churn_recall','f1_score','roc_auc']]
          .to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('\nSaved: results/tables/linear_regression_benchmark.csv')
    print('Saved: results/figures/11_baseline_linear_logistic_comparison.png')
    print('Remember: linear regression is educational here, not a proper probability classifier.')


if __name__ == '__main__':
    main()
