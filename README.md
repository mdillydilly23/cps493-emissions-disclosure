# Corporate Carbon Emissions — ML Project

![tests](https://github.com/mdillydilly23/cps493-emissions-disclosure/actions/workflows/tests.yml/badge.svg)

**CPS493-01 / CPS536-01 · Machine Learning · SUNY New Paltz**

Predict daily **carbon emissions (tCO₂e)** from operational and ESG-style features (regression), and flag **high-emitter** days (classification). The question behind it: how well can emissions be estimated from what a company discloses, without direct energy measurements?

**Author:** Mitchell Davis

---

## Dataset

[Carbon Emission Forecasting Dataset](https://www.kaggle.com/datasets/freshersstaff/carbon-emission-forecasting-dataset) (Kaggle).

| | Full file (local) | Sample (repo) |
|--|-------------------|---------------|
| Path | `data/raw/carbon_emission.csv` | `data/raw/carbon_emission_sample.csv` |
| Scale | 18,250 daily rows, 50 companies (2024) | 20 illustrative rows |

Download steps are in [`data/raw/README.md`](data/raw/README.md). The full CSV is gitignored (Kaggle license); scripts fall back to the sample only when the full file is missing.

### What the data actually is

The pipeline runs a set of checks on the data (`src/diagnostics.py`, saved under `data_diagnostics` in the results). They show the dataset is synthetic, and that shapes how every result below should be read:

| Check | Value | What it means |
|-------|-------|---------------|
| `Carbon_Tax_USD` ÷ emissions | always between 20.0 and 50.0 | The tax is computed from the target. It is **excluded from every feature set** as leakage. |
| Emissions ÷ non-renewable kWh | always between 0.0003 and 0.0005 | Emissions are non-renewable energy times a random factor. That one column explains most of the target. |
| Spread of emissions across all rows vs. across company averages | 14.48 vs. 0.67 tCO₂e | Companies are nearly interchangeable; almost all variation is day-to-day noise. |
| Day-to-day autocorrelation within a company | 0.01 | No time-series signal: yesterday says nothing about today. |
| Distinct `Industry_Sectors` values per company | 4 | Assigned per row, not per company. |

---

## Quick start

Tested on Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run everything (about a minute on the full file):

```bash
python scripts/run_preliminary.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Method

| Task | Target | Models |
|------|--------|--------|
| **A — Regression** | `Carbon_Emission_tCO2e` | Mean baseline; linear regression; tuned and unrestricted decision trees; random forest; gradient boosting |
| **B — Classification** | `High_Emitter_Flag` | Stratified-random baseline; logistic regression; linear and RBF SVM; tuned decision tree; random forest; gradient boosting |

- **Two feature sets.** *Operational* uses every permitted predictor, including direct energy measurements. *Disclosure* removes the four energy columns, leaving production, logistics and ESG-style fields.
- **High-emitter label.** `1` when emissions exceed the 75th percentile **of the training split**. In cross-validation the threshold is recomputed inside each fold.
- **Evaluation split.** `GroupShuffleSplit` on `Company_ID`: 40 companies train, 10 are held out, so no test day comes from a company seen in training.
- **Cross-validation.** `GroupKFold` (k=5) on the training companies. The RBF SVM's CV uses a 5,000-row subsample.
- **Tuning.** Tree depth and leaf size are chosen by grouped CV over a small grid (`TREE_PARAM_GRID` in `src/config.py`).
- **Preprocessing.** Median imputation + scaling for numeric columns, one-hot encoding for text columns, all fit on training data inside each sklearn pipeline.
- **Feature importance.** Permutation importance on the held-out companies.
- **Cost-aware threshold.** A missed high-emitter day is weighted 5× a false alarm. The decision threshold that minimizes this cost is chosen on out-of-fold training scores and applied once to the test set.

### Leakage rules

Never model inputs, in any feature set (`LEAKAGE_COLS` in `src/config.py`): `Carbon_Emission_tCO2e`, `High_Emitter_Flag`, and `Carbon_Tax_USD`. `Company_ID` and `Date` are used for splitting only. `tests/test_preprocess.py` enforces this.

---

## Results

Full file, 10 held-out companies (3,650 test rows). Full numbers, including train and CV scores, are in `results/model_comparison.json`.

### Regression (test RMSE in tCO₂e, R²)

| Model | Operational | Disclosure |
|-------|-------------|------------|
| Mean baseline | 14.35, 0.000 | 14.35, 0.000 |
| Linear regression | **5.08, 0.875** | **12.77, 0.207** |
| Tuned decision tree | 5.14, 0.872 | 12.77, 0.207 |
| Unrestricted decision tree | 7.24, 0.745 | 18.24, −0.617 |
| Random forest | 5.17, 0.870 | 12.83, 0.199 |
| Gradient boosting | 5.14, 0.872 | 12.80, 0.204 |

### Classification (test F1, ROC-AUC)

| Model | Operational | Disclosure |
|-------|-------------|------------|
| Stratified-random baseline | 0.236, 0.490 | 0.236, 0.490 |
| Logistic regression | 0.812, 0.967 | **0.539, 0.754** |
| Linear SVM | **0.813, 0.967** | 0.538, 0.754 |
| RBF SVM | 0.805, 0.961 | 0.524, 0.745 |
| Tuned decision tree | 0.798, 0.961 | 0.533, 0.749 |
| Random forest | 0.811, 0.966 | 0.526, 0.751 |
| Gradient boosting | 0.807, 0.965 | 0.532, 0.750 |

### What the results say

- **With energy data, emissions are easy to estimate; without it, they mostly are not.** Removing the energy columns raises the best RMSE from 5.08 to 12.77, only 11% better than always predicting the mean.
- **Model choice barely matters.** Linear models match the ensembles on both feature sets, which fits a target built as one column times random noise. The remaining error is noise no model can recover.
- **The unrestricted tree overfits badly**: perfect on training data, worse than the mean baseline on held-out companies in the disclosure set.
- **In the disclosure set, one field does the work.** `Expected_Renewable_Share_Percent` is the only column with meaningful permutation importance; it is an indirect view of the energy mix.
- **Tuning the decision threshold lowers the illustrative cost** for every model, for example from 753 to 580 for operational logistic regression.
- **Lagged emissions add nothing.** Training on January–October and testing on November–December, linear regression scores RMSE 12.53 both with and without each company's recent emissions as features. This dataset supports per-day estimation, not forecasting.
- **Companies do not form meaningful clusters.** K-means on company averages (emissions and energy held out) picks k=3 by silhouette, but the best silhouette is only 0.13 and the clusters' mean emissions differ by under 1 tCO₂e.

---

## Outputs (`results/`)

| File | Description |
|------|-------------|
| `model_comparison.json` | Everything: diagnostics, both tasks and feature sets, temporal check, k-means |
| `kmeans_summary.json` | Clustering summary on its own |
| `correlations_with_target.png` | Strongest numeric correlations with emissions |
| `regression_rmse_*.png`, `regression_scatter_*.png`, `tree_overfitting_*.png` | Regression figures per feature set |
| `classification_cm_*.png`, `classification_roc_*.png` | Confusion matrices and ROC overlays |
| `feature_importance_*.png` | Permutation importance of the tuned trees |
| `kmeans_elbow.png` | Inertia and silhouette by k |
| `regression_metrics.json`, `classification_metrics.json`, `regression_test_scatter.png`, `classification_confusion_matrix.png`, `classification_roc.png` | Single-model copies under the names the written report uses |

`results/` is gitignored; run the script to regenerate it.

---

## Repository layout

| Path | Role |
|------|------|
| `src/config.py` | Paths, targets, leakage list, feature sets, seeds, grids |
| `src/load_data.py` | Resolve sample vs. full CSV; normalize the Kaggle target name |
| `src/preprocess.py` | Cleaning, feature selection, company-level split, sklearn preprocessing |
| `src/evaluation.py` | Metrics, grouped CV, tree tuning, cost threshold, permutation importance |
| `src/train_regression.py` | Task A |
| `src/train_classification.py` | Task B |
| `src/temporal.py` | Time-split check with lagged emissions |
| `src/cluster_companies.py` | K-means on company averages |
| `src/diagnostics.py` | Data-generation checks |
| `src/plots.py` | Figures and JSON output |
| `scripts/run_preliminary.py` | Runs everything on one shared train/test split |
| `scripts/installcheck.py` | Prints installed library versions |
| `tests/` | pytest suite on a small synthetic frame (no Kaggle download needed) |

The written report, Word brief and slides are kept in a local `report/` folder that is not published; their extra dependencies are listed in `requirements-report.txt`.

---

## Note on dataset choice

An early draft used [Green Miles](https://www.kaggle.com/datasets/chaitanyajamble/green-milescorporate-logistics-and-carbon-emissions). The listing describes thousands of companies, but the published download was only about 25 rows embedded in a `README.md`. This project uses Carbon Emission Forecasting instead for enough rows to support company-level train/test evaluation.
