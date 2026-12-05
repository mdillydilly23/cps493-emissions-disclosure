# Corporate Carbon Emissions — ML Project

![tests](https://github.com/mdillydilly23/cps493-emissions-disclosure/actions/workflows/tests.yml/badge.svg)

**CPS493-01 / CPS536-01 · Machine Learning · SUNY New Paltz**

**Author:** Mitchell Davis

Given scale, energy, activity, logistics, management, workforce, and financial features, can we predict whether a company is carbon-intensive **relative to its own sector**?

A steel mill and a retailer are not on the same scale. Absolute tonnes would call the mill a high emitter and the retailer a low one even when each is typical for its business. The regression target is log emissions intensity (scope 1 + scope 2, per million USD of revenue) minus the **training** median intensity in that company's sector. The classification target flags a company-day above the **training** 75th percentile **inside its sector**.

---

## Dataset

The modeling file is `data/raw/sector_company_year.csv`. It is a constructed teaching dataset, not a set of real filings. Company names are fictional. Sector levels follow published orders of magnitude: process industries and power generation are far more carbon-intensive per dollar of revenue than retail or software, and the four regional grid factors span roughly 0.25 to 0.70 tCO2e per MWh. Those factors are external. They are not computed from the company's own emissions.

Each row is one company on one calendar day. Energy, activity, water, and waste are that day's amounts. Revenue, headcount, assets, and the management and workforce fields stay at their values for the year, because those are not measured every day. Emissions intensity takes that day's scope 1 and scope 2, scales them to a full year, and divides by annual revenue.

Rebuild it with:

```bash
python scripts/build_sector_dataset.py
```

| | |
|--|--|
| Rows | 263,088 company-days (144 companies, every day of 2020–2024) |
| Sectors | Heavy Manufacturing, Retail, Energy, Transport, Agriculture, Information Technology |
| Industries | 3 per sector, constant for each company |
| Features | 60, in the groups below |
| Dictionary | `data/feature_dictionary.csv` |

Each company has one sector and one industry on every row. Activity that is not part of that business is 0 (a retailer has no process throughput; a mill has no data-center IT load). Zero means "not this business," and `Sector` is what tells a model which zeros are structural.

### Feature groups

The operational set uses all 60 predictors. The disclosure set uses 45 and excludes physical quantities such as electricity, fuel, throughput, freight, water withdrawn, and waste generated. See `DISCLOSURE_DROP_COLS` in `src/config.py` for the full list. Rates, targets, and workforce fields stay.

| Group | What it holds |
|--|--|
| Context | Sector, industry, region, year, age, listing |
| Scale | Revenue, employees, assets, sites, floor area |
| Energy | Purchased electricity, fuel, renewable share, on-site generation, grid factor, price, steam |
| Activity | Process throughput, efficiency, materials, freight, transport, generation, IT load, farmland |
| Logistics | Suppliers, distance, inventory turnover, cold chain |
| Management | Targets, assurance, strategy spend, internal carbon price, board oversight |
| Workforce | Management mix, injuries, training, turnover, union coverage, local sourcing |
| Financial | Margin, capex, R&D, debt, environmental capex |
| Other environment | Water, waste, recycling share |

No feature is a scope total, an emissions intensity, a carbon tax computed from emissions, or a product of two columns already in the set. Numeric features are kept below a pairwise absolute correlation of 0.90 so the columns are not copies of each other.

The earlier Kaggle daily file can still sit in `data/raw/carbon_emission.csv`. The pipeline does not read it. In that file every sector had the same average emissions, and the industry label changed inside each company, so a mill and a retailer could not be compared.

---

## Quick start

Tested on Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_sector_dataset.py
python scripts/run_preliminary.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

The suite trains the models on three years of the daily panel, so it takes several minutes.

---

## Method

| Task | Target | Models |
|------|--------|--------|
| **A — Regression** | `Log_Intensity_Vs_Sector` | Mean baseline; linear regression; tuned and unrestricted decision trees; random forest; gradient boosting |
| **B — Classification** | `High_Emitter_Flag` | Stratified-random baseline; logistic regression; linear and RBF SVM; tuned decision tree; random forest; gradient boosting |

- **Two feature sets.** Operational uses all 60 predictors. Disclosure removes physical energy and activity quantities, including daily water withdrawal and waste generation.
- **High-emitter label.** `1` when intensity exceeds the 75th percentile of **training companies in the same sector**. In cross-validation the cut is recomputed inside each fold.
- **Evaluation split.** 20% of companies are held out **inside each sector**, so every sector has unseen companies and no test row shares a company with training.
- **Cross-validation.** Up to five company folds. Each fold holds out companies from sectors with at least two training companies. A sector with one training company stays in training in every fold.
- **Tuning.** Tree depth and leaf size are chosen by grouped CV (`TREE_PARAM_GRID` in `src/config.py`). Each fold computes its sector median and high-emitter cutoff from its training companies.
- **Sector contrast.** A separate linear regression for Heavy Manufacturing and for Retail, using only columns that move inside a company. That is where fuel and efficiency can show up for a mill, and electricity, renewable share, and floor area for a retailer.
- **Preprocessing.** Median imputation and scaling for numeric columns, one-hot encoding for text columns, fit on training data inside each sklearn pipeline. Structural zeros are already 0; they are not filled with another sector's median.
- **Feature importance.** Permutation importance on the held-out companies.
- **Cost-aware threshold.** A missed high-emitter company-day is weighted 5× a false alarm. The threshold is chosen on out-of-fold training scores and applied once to the test set.

### Leakage rules

Never model inputs (`LEAKAGE_COLS` in `src/config.py`): `Scope1_tCO2e`, `Scope2_tCO2e`, `Operational_tCO2e`, `Emissions_Intensity`, `Log_Intensity_Vs_Sector`, and `High_Emitter_Flag`. `Company_ID`, `Company_Name`, and `Date` are identifiers. `Reporting_Year` stays a feature. `tests/test_preprocess.py` enforces this.

---

## Outputs (`results/`)

| File | Description |
|------|-------------|
| `model_comparison.json` | Diagnostics, both tasks and feature sets, per-sector test metrics, sector contrast, temporal check, k-means |
| `kmeans_summary.json` | Clustering summary, including a second fit inside Heavy Manufacturing |
| `correlations_with_target.png` | Strongest numeric correlations with emissions intensity |
| `regression_rmse_*.png`, `regression_scatter_*.png`, `tree_overfitting_*.png` | Regression figures per feature set |
| `classification_cm_*.png`, `classification_roc_*.png` | Confusion matrices and ROC overlays |
| `feature_importance_*.png` | Permutation importance of the tuned trees |
| `kmeans_elbow.png`, `kmeans_elbow_heavy_manufacturing.png` | Inertia and silhouette |

`results/` is gitignored. Run `python scripts/run_preliminary.py` to regenerate it. The numbers in that JSON are the results; this README does not copy them.

---

## Repository layout

| Path | Role |
|------|------|
| `src/config.py` | Paths, the 60 features by group, leakage, seeds |
| `src/dataset.py` | Builds and checks the company-day file |
| `scripts/build_sector_dataset.py` | Writes the CSV and `data/feature_dictionary.csv` |
| `src/load_data.py` | Load the company-day CSV |
| `src/preprocess.py` | Cleaning, feature selection, within-sector split and targets |
| `src/evaluation.py` | Metrics, grouped CV, tree tuning, cost threshold, permutation importance |
| `src/train_regression.py` | Task A, plus the manufacturing and retail linear contrast |
| `src/train_classification.py` | Task B |
| `src/temporal.py` | Year split with intensity on the same date one year earlier |
| `src/cluster_companies.py` | K-means with sector labels held out |
| `src/diagnostics.py` | Feature count, correlation, sector gap |
| `src/plots.py` | Figures and JSON output |
| `scripts/run_preliminary.py` | Runs everything on one shared train/test split |
| `tests/` | pytest, including the 50-feature and within-sector checks |

The written report and slides stay in a local `report/` folder that is not published.
