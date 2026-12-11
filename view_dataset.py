
import pandas as pd
from pathlib import Path

folder = Path(__file__).resolve().parent
files = list(folder.rglob("E Commerce Dataset.xlsx"))

if not files:
    raise FileNotFoundError(
        "Dataset not found. Put E Commerce Dataset.xlsx "
        "inside your COMP641_Retention folder."
    )

df = pd.read_excel(files[0], sheet_name=0)

print("\nDataset loaded successfully!")
print("File:", files[0])

print("\nFirst 10 rows:")
print(df.head(10))

print("\nDataset size:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset statistics:")
print(df.describe())

print(df.to_string(index=False))