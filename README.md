# COMP 641 — Predicting Customer Retention in E-Commerce

This is the **final E-Commerce analysis**, separate from earlier Bulgarian Telecom churn scripts. Run it yourself and review the code before submitting. The analysis and figures have been checked on the included workbook.

## Data and research goal

- Original workbook: `data/E Commerce Dataset.xlsx`, sheet `E Comm`
- Source: [Kaggle — Ecommerce Customer Churn Analysis and Prediction (Ankit Verma)](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
- Original shape: **5,630 customer records x 20 columns**
- Target: `Churn`, coded `0` = stayed and `1` = left
- Question: can customer activity, orders and complaints help identify customers at risk of churn?

## Quick start on Windows (VS Code PowerShell)

Open THIS folder as your VS Code project folder. From its terminal:

```powershell
py -m pip install -r requirements.txt
py run_analysis.py
py linear_regression_benchmark.py
py verify_results.py
```

The plots will appear in **`results/figures/`**, summary statistics in **`results/tables/`**, and slide-ready numbers in **`results/FINAL_PRESENTATION_NUMBERS.md`**. Running `run_all_windows.bat` does the same steps. No external hard-coded path is required.

## What each file does

- `run_analysis.py`: loads/cleans the workbook; makes class-balance, missingness, tenure, complaint and correlation EDA charts; trains a baseline, Logistic Regression, KNN and Random Forest; compares metrics; creates the confusion matrix, K-Means groups, feature importance, cumulative-gain, ROC and precision-recall plots.
- `linear_regression_benchmark.py`: educational comparison of ordinary Linear Regression, Logistic Regression and the always-stay baseline on the **same** train/test split. Linear Regression is **not** the recommended classification model.
- `verify_results.py`: checks that the expected dataset, tables, plots, and selected reported metrics exist.
- `results/figures/`: 13 uniquely numbered PNG figures (one copy of each; insert these into PowerPoint).
- `results/tables/`: CSV analysis outputs, including `all_models_one_table.csv`.
- `docs/SLIDE_VISUAL_GUIDE.md`: simple suggestions for which figures to use on the final presentation.
- `docs/CURRENT_VS_FINAL_FILES.md`: explains which of the previously uploaded files are unrelated or superseded.

## Methods (avoid reporting inconsistent evaluations)

We count **556 identical feature-and-target profiles** when excluding `CustomerID`, then remove those rows for one exploratory sensitivity analysis. They are **not proven duplicate people**. This leaves **5,074** modeling rows and **1,269** rows in a 25% stratified test set. Median/mode imputation, scaling, and one-hot encoding occur inside model pipelines, fitted on training data only. Features include tenure, complaint, satisfaction, transactions, and customer platform information. Customer ID and demographics are excluded from modeling.

We report accuracy, precision, recall, F1, ROC AUC, average precision, and observed confusion-matrix values. The K-Means segmentation is unsupervised and the churn label is not used to form its groups. The final results are **single-split exploratory findings**, not a deployed or externally validated system. Some features may have been captured after warning signs of churn, and their timing relative to churn is not independently established.

## Project / rubric requirements covered here

- Python code for cleaning, feature preparation and EDA — **included**
- At least three EDA charts with reproducible source code — **included**
- Model training, benchmarking and evaluation with relevant classification metrics — **included**
- Results tables and PNGs usable in the presentation and report — **included**
- README, package requirements and instructions to run — **included**
- Ethics & bias topics and future improvements — **documented in `docs/SLIDE_VISUAL_GUIDE.md`**, but still need to be discussed in the presentation and report
- **Separate PDF report (5–10 pages), final presentation (15–20 minutes), and final Canvas ZIP are not included**; these must still be completed separately.

## Cautions, ethics and sources

Observational relationships do **not** prove causation. The collection dates and population representativeness have not been verified; historical validation and subgroup fairness tests would be useful future work. A model can miss churn cases or incorrectly flag customers. Do not use its estimates for automatic adverse treatment. Follow your instructor's rules for disclosing AI-assisted code and evaluate whether the Kaggle dataset may be redistributed on a public GitHub repository; if not, remove the Excel file and retain the download link plus setup instructions.

Core libraries: pandas, NumPy, matplotlib, scikit-learn, openpyxl. Dataset citation is provided above.
