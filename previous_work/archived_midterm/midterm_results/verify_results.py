
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'results' / 'figures'
TABLE = ROOT / 'results' / 'tables'
EXPECTED = {f'{i:02d}' for i in range(1,14)}
plots = {p.name[:2] for p in FIG.glob('*.png')}
assert EXPECTED <= plots, f'Missing plot numbers: {EXPECTED - plots}'
metrics = pd.read_csv(TABLE / 'all_models_one_table.csv')
assert set(['Always stay', 'Linear regression (illustrative)',
            'Logistic regression', 'KNN (k=15)', 'Random forest']) == set(metrics.model)
assert metrics['accuracy'].between(0,1).all()
rf = metrics.set_index('model').loc['Random forest']
assert abs(rf.accuracy - .9393223) < .0001
assert abs(rf.recall - .6714286) < .0001
cleaned = pd.read_csv(TABLE / 'cleaned_customer_data.csv')
assert len(cleaned) == 5074 and cleaned.Churn.isin([0,1]).all()
print('PASS: 13 figures present, 5 models in summary, expected 5,074 cleaned rows,')
print('and Random Forest accuracy/recall reproduce the verified dataset run.')
