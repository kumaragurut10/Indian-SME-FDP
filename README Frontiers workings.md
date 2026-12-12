# SME Financial Distress Prediction — LightGBM Frontiers Workings

This repository contains the full modelling workflow behind a one-year-ahead financial
distress prediction study for small and medium-sized enterprises (SMEs), built on panel
financial data (2016–2025). The notebook benchmarks **Logistic Regression**, a **Decision
Tree**, and **LightGBM** against an Altman Z''-based distress label, develops a final set of
LightGBM specifications (FULL / REDUCED / STRICT / proxy-free / robustness variants), and
evaluates them against a naive-persistence baseline using bootstrap inference, calibration
diagnostics, SHAP explainability, and rolling-origin (temporal) validation.

## Notebook

- `Final_LightGBM_Frontiers_Workings.ipynb` — 121 cells, end-to-end pipeline (data import
  through final results export).

## What the notebook does

### 1. Data preparation and target construction
- Loads the raw company-year panel (`Financial SME Data.xlsx`) and runs data-quality checks
  (missingness, duplicate company-year records, duplicate columns, panel structure).
- Computes the **Altman Z'' score** from four components (working capital, retained
  earnings, PBIT, net worth, scaled by total assets/liabilities) and classifies each
  company-year into Distress / Grey Zone / Safe, plus a binary `Altman_Distress` flag
  (Z'' < 1.10).
- Builds a **one-year-ahead target**: predictors from year *t* are matched to the Altman
  distress outcome in year *t+1* for the same company, with assertions confirming a clean
  1-year lag and no duplicate merges.
- Excludes all Altman-derived variables and their raw accounting inputs, plus identifiers,
  from the predictor set to prevent target leakage; a leakage audit cell verifies this.
- Partitions the panel temporally (not randomly) into:
  | Split | Predictor years | Target years | Observations |
  |---|---|---|---|
  | Train | 2016–2020 | 2017–2021 | 2,755 |
  | Validation | 2021–2022 | 2022–2023 | 1,102 |
  | Test | 2023–2024 | 2024–2025 | 1,102 |
  | Final OOT | 2025 | 2026 | 551 |

### 2. Feature selection
- Runs a **VIF + Pearson correlation** multicollinearity audit on training data only, and
  derives three nested predictor sets:
  - **FULL** — 21 predictors
  - **REDUCED** — 17 predictors (4 redundant ratios dropped)
  - **STRICT** — 13 predictors (4 further redundant ratios dropped)
- Winsorizes financial ratios to control for outliers and validates the winsorized dataset
  before modelling.
- Builds separate preprocessing pipelines for tree-based models (median imputation only)
  and linear models (median imputation + standard scaling).

### 3. Model development and benchmarking
- Trains **Logistic Regression**, **Decision Tree**, and **LightGBM** for each of the three
  feature specifications (3 algorithms × 3 specifications), using class-weighting
  (`scale_pos_weight` / `class_weight="balanced"`) to address the low base rate of distress.
- Selects the best LightGBM boosting iteration per specification via validation-based early
  stopping, then re-fits frozen final models (FULL: 87 trees, REDUCED: 70 trees, STRICT: 70
  trees) on the full 2016–2022 development window, saved as `.pkl` files via `joblib`.
- Evaluates all models on the independent **Test** (2023–2024) and **Final OOT** (2025)
  partitions using AUC, average precision, Brier score, log loss, and a fixed 0.50
  operational threshold.

### 4. Robustness and comparison analysis
- **Paired firm-level bootstrap** resampling to compare FULL vs REDUCED vs STRICT LightGBM
  performance on the OOT sample, with calibration intercept/slope diagnostics.
- Constructs a **naive persistence baseline** (last observed distress status) and compares
  it against the three LightGBM specifications on OOT data, including transition-specific
  performance (e.g. discrimination among previously non-distressed firms) and paired
  bootstrap significance tests.
- **Proxy exclusion**: identifies STRICT predictors with |Spearman ρ| ≥ 0.70 against the
  lagged Altman Z'' score and removes them to build a **PROXY_FREE_STRICT** model (11
  predictors), testing whether LightGBM adds information beyond a mechanical restatement of
  Altman Z''. Includes a threshold-sensitivity check on the 0.70 cutoff.
- Benchmarks the **lagged Altman Z'' score itself** as a univariate predictor against the
  proxy-free LightGBM model (and against Logistic Regression / Decision Tree variants),
  plus a combined specification (`LAGGED_ALTMAN_Z2` + proxy-free predictors) and a
  robustness specification (`LAGGED_ALTMAN_STRICT`) — seven specifications in total.
- Computes **incremental predictive value** metrics (ΔAUC, ΔAP, etc.) across all
  specifications for the 2025 OOT predictor year.

### 5. Explainability (SHAP)
- Global SHAP importance and beeswarm plots, and dependence plots for the top five
  predictors, for both the original STRICT model and the PROXY_FREE_STRICT model.
- A side-by-side comparison of SHAP rankings before and after proxy exclusion, plus a
  SHAP additivity / model-consistency audit.

### 6. Rolling-origin temporal validation
- Pooled and year-by-year ("rolling-origin") out-of-fold performance evaluation and
  temporal stability diagnostics across all specifications, exported to
  `Rolling_Origin_Results.xlsx` (annual performance, pooled performance, temporal
  stability, and out-of-fold predictions sheets).

### 7. Figures
- Dedicated cells regenerate the full figure set used in the write-up (distribution plots,
  transition distributions, SHAP comparisons/importance/rank-change figures, incremental
  performance plots), saved to disk and zipped for download.

## Key modelling choices
- **Target**: binary one-year-ahead Altman Z'' distress flag (Z'' < 1.10).
- **Class imbalance**: handled via `scale_pos_weight` (LightGBM) / `class_weight="balanced"`
  (Logistic Regression, Decision Tree) rather than resampling.
- **LightGBM core parameters** (final models): `learning_rate=0.03`, `num_leaves=15`,
  `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`,
  `reg_lambda=1.0`, `random_state=42`.
- **Validation discipline**: all feature selection, VIF/correlation screening, and
  iteration-count tuning use training/validation data only; test and OOT partitions are
  touched solely for final evaluation.

## Requirements

```
python>=3.9
pandas
numpy
scikit-learn
lightgbm
statsmodels
shap
scipy
matplotlib
seaborn
joblib
openpyxl
```

## Data

The notebook expects a source workbook (`Financial SME Data.xlsx`, company-year panel with
columns including `Company Name`, `year`, and the financial statement items used to build
the Altman Z'' score and predictor ratios) and writes intermediate models (`.pkl`), figures,
and a results workbook (`Rolling_Origin_Results.xlsx`) to disk. File paths in the notebook
are hard-coded to a local Windows directory (`D:\SME Distress Project\...`) and should be
updated to match your environment before re-running.

## Reproducing results

Run cells top-to-bottom. Key stages are sequential and depend on objects created earlier
in the notebook (e.g. `model_df`, `model_df_winsorized`, `FULL_FEATURES` /
`REDUCED_FEATURES` / `STRICT_FEATURES`, `FINAL_DEVELOPMENT_MODELS`), so partial/out-of-order
execution is not supported.
