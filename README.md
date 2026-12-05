# Corporate Carbon Emissions — ML Project

![tests](https://github.com/mdillydilly23/cps493-emissions-disclosure/actions/workflows/tests.yml/badge.svg)

**CPS493-01 / CPS536-01 · Machine Learning · SUNY New Paltz**

**Author:** Mitchell Davis

Given scale, energy, activity, logistics, management, workforce, and financial features, can we predict whether a company is carbon-intensive **relative to its own sector**?

A steel mill and a retailer are not on the same scale. Absolute tonnes would call the mill a high emitter and the retailer a low one even when each is typical for its business. The regression target is log emissions intensity (scope 1 + scope 2, per million USD of revenue) minus the log of the **training** median intensity in that company's sector. The classification target flags a company-day above the **training** 75th percentile **inside its sector**.

---

## Dataset

The modeling file is `data/raw/sector_company_year.csv`. It is a constructed teaching dataset, not a set of real filings. Company names are fictional. Sector baselines and regional grid factors are simulation assumptions. The four grid factors start at 0.25–0.70 tCO2e/MWh and decline with reporting year. The generator applies industry baselines, sector-specific drivers, and random day-level noise.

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

The integration tests include two days per month from all 144 companies across three years. The calendar and regeneration tests also exercise complete daily panels.

---

## Running experiments separately

From the repository root, use the same Python environment as the quick start.

```bash
python scripts/run_regression.py --model linear_regression --feature-set operational
python scripts/run_classification.py --model rbf_svc --feature-set disclosure
python scripts/run_tuning.py --model decision_tree_limited --feature-set operational
python scripts/run_tuning.py --model linear_svc --feature-set disclosure
python scripts/run_experiment.py diagnostics
python scripts/run_experiment.py correlations
python scripts/run_experiment.py split-and-balance
python scripts/run_experiment.py sector-weights
python scripts/run_experiment.py driver-recovery
python scripts/run_experiment.py temporal
python scripts/run_experiment.py temporal --model last_year_persistence
python scripts/run_experiment.py kmeans
python scripts/summarize_results.py
```

Use `--help` on either model script to list the model names. Omit `--model` for every model in that task or `--feature-set` for both feature sets. Each command writes its own JSON under `results/`. Selecting a tuned model also runs its training-only search. The tuning script runs that search by itself. The summary script regenerates CSV tables from a completed `model_comparison.json`.

## Method

| Task | Target | Models |
|------|--------|--------|
| **A — Regression** | `Log_Intensity_Vs_Sector` | Mean baseline; linear regression; tuned and unrestricted decision trees; random forest; gradient boosting |
| **B — Classification** | `High_Emitter_Flag` | Stratified-random baseline; logistic regression; linear and RBF SVM; tuned decision tree; random forest; gradient boosting |

- **Two feature sets.** Operational uses all 60 predictors. Disclosure removes physical energy and activity quantities, including daily water withdrawal and waste generation.
- **High-emitter label.** `1` when intensity exceeds the 75th percentile of **training companies in the same sector**. In cross-validation the cut is recomputed inside each fold.
- **Evaluation split.** 20% of companies are held out **inside each sector**, so every sector has unseen companies and no test row shares a company with training.
- **Cross-validation.** Up to five company folds. Each fold holds out companies from sectors with at least two training companies. A sector with one training company stays in training in every fold.
- **Tree depth.** Compare depths 3, 5, 8, and 12 with minimum leaf sizes 5, 20, and 50. Shallow trees pool more companies together. Deeper trees can model sector-specific interactions and can also memorize training companies. Minimize mean validation RMSE for regression and maximize mean validation F1 for classification. Each fold builds its targets before sampling up to 25,000 training rows for the search. The winning tree is refit on the full training panel.
- **Regularization.** Logistic regression, linear SVM, and RBF SVM each compare C = 0.1, 1, and 10 for each feature set. Smaller C increases regularization relative to the data-fit term. Choose the highest mean validation F1. The RBF fit uses up to 5,000 training rows per fold to bound kernel cost. All validation companies contribute scores. Exact ties retain the first candidate in grid order.
- **Random forests.** Each of 200 trees draws a bootstrap sample equal to 10% of training rows. This limits repeated fitting on the dense daily panel. All training companies are eligible for each draw.
- **Sector contrast.** A separate linear regression for Heavy Manufacturing and for Retail, using only columns that move inside a company. That is where fuel and efficiency can show up for a mill, and electricity, renewable share, and floor area for a retailer.
- **Preprocessing.** Median imputation and scaling for numeric columns, one-hot encoding for text columns, fit on training data inside each sklearn pipeline. Structural zeros are already 0; they are not filled with another sector's median.
- **Feature importance.** Permutation importance on the held-out companies.
- **Cost-aware threshold.** A missed high-emitter company-day is weighted 5× a false alarm. The threshold is chosen on out-of-fold training scores and applied once to the test set.

### Why use both RMSE and R²?

RMSE measures the size of prediction errors in log intensity-ratio units and emphasizes large misses. R² measures how much the model reduces squared error relative to predicting the evaluation set’s mean. R² can be negative. On identical rows with a fixed target the two metrics rank models in the same order. Across sectors or folds, target variability changes, so the two numbers answer different questions. The model comparison reports train, grouped CV, test, and per-sector test scores. Comparison and overfitting plots show both metrics. Classification uses F1, precision, recall, accuracy, ROC-AUC, and error cost. K-means uses silhouette and inertia. [Scikit-learn metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html)

### Why hold out whole companies?

The prediction question concerns a new company. A random day split would put the same company's annual revenue, workforce, and other repeated traits on both sides. The main study reserves five of the 24 companies in each sector, giving 114 development and 30 final test companies. The 20% target was specified in advance to retain enough companies per sector for grouped tuning while giving every sector several test companies. The sensitivity study varies 15%, 20%, and 30% across three seeds **inside the 114 development companies**. It measures how conclusions move with the available companies. The final test scores evaluate the selected settings. CV scores for selected settings also reflect model selection and are descriptive.

### Which features drive the result?

The generator starts each industry at its own baseline. Its explicit signals are listed below. It uses activity per unit of revenue for quantities, log transforms for specified rates, and additive noise with standard deviation 0.06 in log intensity. The driver-recovery experiment fits separate sector regressions using these known transformations. Comparing that result with an industry-mean baseline measures whether the simulated drivers carry learnable signal beyond industry identity. This is a positive control informed by the generator.

| Sector | Inputs in the emissions equation beyond industry |
|---|---|
| Heavy Manufacturing | Throughput/revenue, fuel/revenue, thermal efficiency, recycled input share |
| Retail | Purchased electricity/revenue, floor area/revenue, grid factor, renewable electricity share, cold-chain share |
| Energy | Generation/revenue, fossil generation share, renewable electricity share |
| Transport | Vehicle kilometers/revenue, load factor, air freight share |
| Agriculture | Land/revenue, fertilizer per hectare, livestock/revenue |
| Information Technology | IT load/revenue, power usage effectiveness, grid factor, renewable electricity share |

A **deterministic relationship** follows a fixed rule. Industry identifies sector. Region and reporting year determine grid factor. Inapplicable activities have structural zeros. Scope totals and intensity are derived label ingredients and are excluded from the supervised predictors. A large **fitted coefficient** instead describes a model’s response to a change in a predictor while its other inputs are held fixed. The logistic figures rank standardized numeric predictors by absolute weight and show their signs. Each plotted unit is one training standard deviation. The manufacturing and retail figures use within-company deviations. Those retrospective scores use each company’s observed mean and have a different target from the unseen-company comparison. Tree permutation importance measures held-out score loss after shuffling a column. Correlated features can share importance, and globally shuffling a sector-specific feature can create physically unusual combinations. [Scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)

**Class balance and feature scaling are separate choices.** The panel contains equal counts of companies per sector. The training definition puts about 25% of company-days above their sector threshold. Numeric scaling gives each nonconstant training predictor unit variance. Balanced classifier weights give each class approximately equal total training weight. In this panel a positive row typically gets about three times the weight of a negative one. The split study fits weighted and uniform logistic regression on identical data with C = 1 and the default decision threshold. Compare precision, recall, false negatives and false positives to see the effect. Cost-threshold tuning is a separate decision. [Scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

### Leakage rules

Never model inputs (`LEAKAGE_COLS` in `src/config.py`): `Scope1_tCO2e`, `Scope2_tCO2e`, `Operational_tCO2e`, `Emissions_Intensity`, `Log_Intensity_Vs_Sector`, and `High_Emitter_Flag`. `Company_ID`, `Company_Name`, and `Date` are identifiers. `Reporting_Year` stays a feature. `tests/test_preprocess.py` enforces this.

---

## Outputs (`results/`)

| File | Description |
|------|-------------|
| `model_scores.csv`, `tuning_candidates.csv`, `split_and_balance.csv` | Train/test and grouped scores, every search candidate with its selection flag, and nine development holdouts |
| `feature_weights_*.png` | Signed standardized numeric coefficients for logistic models and sector regressions |
| `model_comparison.json` | Diagnostics, both tasks and feature sets, per-sector test metrics, sector contrast, temporal check, k-means |
| `kmeans_summary.json` | Clustering summary, including a second fit inside Heavy Manufacturing |
| `correlations_with_target.png` | Strongest numeric correlations with emissions intensity |
| `regression_rmse_*.png`, `regression_scatter_*.png`, `tree_overfitting_*.png` | Regression figures per feature set |
| `classification_cm_*.png`, `classification_roc_*.png` | Confusion matrices and ROC overlays |
| `feature_importance_*.png` | Permutation importance of the tuned trees |
| `kmeans_elbow.png`, `kmeans_elbow_heavy_manufacturing.png` | Inertia and silhouette |

The aggregate JSON, three comparison tables, and selected weight figures are included for grading. Run `python scripts/run_preliminary.py` to regenerate the results.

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

The experiment results and code review are in [the findings report](docs/experiment-findings.md). The written report and slides stay in a local `report/` folder that is not published.
