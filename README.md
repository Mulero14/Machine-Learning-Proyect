# Machine Learning Project: predicting term-deposit subscription in bank telemarketing campaigns

Dataset: **Bank Marketing** (UCI Machine Learning Repository, `bank-additional-full.csv`),
Moro, Cortez and Rita (2014). 41,188 clients contacted by a Portuguese bank between
May 2008 and November 2010; the target `y` indicates whether the client subscribed to a
term deposit (≈11 % positives).

**Goal:** segment the clients (K-Means) and predict, **before calling them**, which clients
will subscribe to a term deposit (Logistic Regression, CART and Random Forest), so that the
bank can decide whom to call.

## What `src/main.py` does

1. Loads and cleans the data (dropping `duration`, which is information leakage).
2. Splits into train (80 %) and test (20 %), stratified, before fitting anything.
3. Segments the clients with K-Means (fitted on train only; test clients are only assigned).
4. Fits Dummy, Logistic Regression, CART and Random Forest with `GridSearchCV`
   (5-fold stratified CV on train only, selection metric: average precision).
5. Evaluates on test: ROC-AUC, PR-AUC, precision, recall, F1 (and accuracy, only to show
   why it is misleading).
6. Business analysis: cost-based decision threshold (chosen on train with cross-validated
   predictions, evaluated on test), cumulative gains curve and model interpretation
   (Logistic Regression coefficients, Random Forest permutation importance).
7. Experiments:
   - **E1** – with vs. without `duration` (size of the leakage).
   - **E2** – with vs. without the K-Means segment as an extra feature.
   - **E3** – CART sensitivity to `max_depth` (bias–variance) and a depth-3 tree for
     interpretation.

## How to run

Requirements: Python 3.10 or higher (tested with Python 3.13).

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install the dependencies
python -m pip install -r requirements.txt

# 3. Run the whole project from the project root (takes 5-15 minutes depending on the machine)
python src/main.py

# 4. (Optional) Open the exploratory data analysis in VS Code or Jupyter
#    notebooks/01_eda.ipynb  ->  "Run All"
```

All figures and tables are written to `outputs/`. The random seed is fixed
(`RANDOM_STATE = 42` in `src/config.py`) for the split, cross-validation, K-Means and the
models, so the results are reproducible.

## Project structure

```
data/
  bank-additional-full.csv   Original dataset (UCI)
notebooks/
  01_eda.ipynb               Exploratory data analysis (justifies the preprocessing decisions)
src/
  config.py                  Random seed, paths and shared parameters
  data_prep.py               Loading, cleaning, train/test split and preprocessing
  clustering.py              Client segmentation (K-Means + PCA visualisation + chi-square test)
  supervised.py              Supervised models and hyperparameter tuning (GridSearchCV), E3
  evaluation.py              Test metrics, curves, confusion matrices, cost-based threshold,
                             gains curve and model interpretation
  main.py                    Runs the whole project in order (including experiments E1, E2, E3)
outputs/                     Created when running main.py (not tracked by Git)
  figures/                   Generated plots
  tables/                    Result tables (CSV)
report/
  memoria.pdf                Technical report
requirements.txt             Python dependencies
```

> Note: the EDA notebook is in English; the comments, variable names and figure/table labels
> of the `src/` scripts are written in Spanish.

## Main libraries

- `pandas`, `numpy`: data manipulation
- `scikit-learn`: preprocessing, models, cross-validation and metrics
- `scipy`: chi-square test for the segments
- `matplotlib`, `seaborn`: plots
- `jupyter`, `ipykernel`: exploratory analysis notebook
