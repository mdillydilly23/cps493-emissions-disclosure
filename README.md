# Corporate Carbon Emissions — ML Project

![tests](https://github.com/mdillydilly23/cps493-emissions-disclosure/actions/workflows/tests.yml/badge.svg?branch=updates-v1)

**CPS493-01 / CPS536-01 · Machine Learning · SUNY New Paltz**

**Author:** Mitchell Davis

Given scale, energy, activity, logistics, management, workforce, and financial features, can we predict whether a company is carbon-intensive **relative to its own sector**?

A steel mill and a retailer are not on the same scale. Absolute tonnes would call the mill a high emitter and the retailer a low one even when each is typical for its business. The regression target is the log of a company's **company-year** emissions intensity (that year's scope 1 + scope 2, per million USD of that year's revenue) minus the log of the **training** median company-year intensity in its sector. The classification target flags a company-year above the **training** 75th percentile **inside its sector**.

Results, model selection evidence, and limits are in [the findings report](docs/experiment-findings.md).

---

## Dataset

The modeling file is `data/raw/sector_company_year.csv.gz`. It is a constructed teaching dataset, not a set of real filings. Company names are fictional. Sector baselines and regional grid factors are simulation assumptions. The four grid factors start at 0.25–0.70 tCO2e/MWh and decline with reporting year. The generator applies industry baselines, sector-specific drivers, and random day-level noise.

Each row is one company on one calendar day. Energy, activity, water, and waste are that day's amounts. Revenue, headcount, assets, and the management and workforce fields stay at their values for the year, because those are not measured every day.

**Why the target is company-year.** Mills and fleets run at 40–60% of normal activity on weekends. A daily intensity (that day's tonnes, annualized, over annual revenue) therefore labels a typical steel plant a high emitter on about a third of weekdays and almost no weekends; a company does not become less carbon-intensive on Saturdays. The targets use each company-year's total emissions over its revenue, which is how intensity is reported. Daily rows remain the observations, and three calendar features (`Is_Weekend`, `Season_Sin`, `Season_Cos`, derived from `Date`) let the models read daily quantities in context.

Rebuild the file with:

```bash
python scripts/build_sector_dataset.py
```

| | |
|--|--|
| Rows | 263,088 company-days (144 companies × every day of 2020–2024 = 720 company-years) |
| Sectors | Heavy Manufacturing, Retail, Energy, Transport, Agriculture, Information Technology |
| Industries | 3 per sector, constant for each company |
| Features | 60 stored, in the groups below, plus 3 calendar features |
| Dictionary | `data/feature_dictionary.csv` (unit, role, and `signal` of every column) |

Each company has one sector and one industry on every row. Activity that is not part of that business is 0 (a retailer has no process throughput; a mill has no data-center IT load). Zero means "not this business," and `Sector` is what tells a model which zeros are structural.

**The unit of generalization is the company.** 39 of the 60 features never change within a company-year and 29 never change across all five years, so the 263,088 rows carry 144 companies' worth of between-company information. About 93% of the target's variance lies between companies (64% between industries, 29% between companies in an industry); the rest is year to year. Confidence intervals therefore resample whole companies.

### Feature groups and what drives emissions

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

Not every feature is related to emissions. The `signal` column of the dictionary records what the generator does with each one:

| Signal | Count | Features | Relation to emissions |
|---|---|---|---|
| `driver` | 22 | Sector, industry, revenue, and 19 sector-specific drivers (below) | In the emissions equation, or the industry baseline |
| `indirect` | 2 | Region, reporting year | Set the grid emission factor |
| `proxy` | 11 | Employees, assets, sites, on-site generation, steam, energy price, material input, freight tonne-km, road share, water, waste | Scale with size or activity, so they correlate with drivers; not in the equation |
| `noise` | 25 | Company age, listing, supplier count and distance, inventory turnover, all management, workforce, and financial fields, waste recycled share | Drawn independently of emissions |

| Sector | Inputs in the emissions equation beyond industry |
|---|---|
| Heavy Manufacturing | Throughput/revenue, fuel/revenue, thermal efficiency, recycled input share |
| Retail | Purchased electricity/revenue, floor area/revenue, grid factor, renewable electricity share, cold-chain share |
| Energy | Generation/revenue, fossil generation share, renewable electricity share |
| Transport | Vehicle kilometers/revenue, load factor, air freight share |
| Agriculture | Land/revenue, fertilizer per hectare, livestock/revenue |
| Information Technology | IT load/revenue, power usage effectiveness, grid factor, renewable electricity share |

### The noise features are a deliberate negative control

The 25 `noise` features — injury rate, training hours, carbon targets, board oversight, margins, and the rest — mimic fields that real ESG and sustainability reports contain. In the real world some might relate weakly to emissions (heavy industry has more injuries, but that is a sector effect and the target is already sector-relative; companies with science-based targets might emit less, or high emitters might adopt them under pressure). The generator models none of these effects: within a sector they carry no signal at all, by construction.

They stay in the data on purpose, as a negative control:

- **A model that resists overfitting gives them no weight.** Each company has one fixed value of each field, repeated every day, so with 114 training companies a value such as an injury rate of 3.17 identifies a single company. A tree that splits on it is memorizing companies.
- **Importance analyses are checked against them.** Permutation importance is reported next to random company-constant "probe" columns (`Probe_Noise_*`); a feature that does not beat every probe is indistinguishable from noise. A noise feature ranking high is evidence of memorization, not a finding.
- **The comparison measures their cost.** In company-grouped cross-validation on development companies, an industry-only linear model reaches R² 0.51; adding the 25 noise features drops it to 0.14 (`python scripts/run_experiment.py negative-control`, `results/negative_control.json`).

### Feature sets

| Set | Inputs | Rule |
|---|---|---|
| Operational | 60 stored + 3 calendar | Everything |
| Disclosure | 45 stored + 3 calendar | Drop every metered physical quantity: each column whose dictionary unit is MWh, GJ, tonnes, tonne-km, vehicle-km, m², m³, hectares, or animal units. Keep rates, shares, ratios, categories, headcount, sites, and financial figures, which appear in annual and sustainability reports |

`DISCLOSURE_DROP_COLS` in `src/config.py` lists the 15 dropped columns; a test checks the list against the dictionary units. The rule removes different amounts of signal per sector — of the drivers above, the disclosure set keeps Heavy Manufacturing 2/4, Retail 3/5, Energy 2/3, Transport 2/3, Agriculture 1/3 (fertilizer per hectare), and IT 3/4 — so per-sector results are reported separately.

No feature is a scope total, an emissions intensity, a carbon tax computed from emissions, or a product of two columns already in the set. Numeric features are kept below a pairwise absolute correlation of 0.90.

---

## Quick start

Tested on Python 3.13 and 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt -e .
python scripts/run_preliminary.py
```

The editable install makes `src` importable from the scripts. The full run fits every model on the 263,088-row panel and takes about 36 minutes on four cores (down from 54 minutes before the parallel search and the faster bootstrap; the stored results were checked to be unchanged). Each worker process holds its own fold data, so memory use grows with the worker count; set `EMISSIONS_JOBS=2` if memory is tight. Rebuilding the dataset (`python scripts/build_sector_dataset.py`) is optional: the committed file is current.

Run the checks:

```bash
ruff check .
pytest
```

`pytest -m "not slow"` skips the end-to-end runs and the full-dataset rebuild for a quick local loop; CI runs everything.

---

## Running experiments separately

```bash
python scripts/run_regression.py --model per_sector_lasso --feature-set operational
python scripts/run_classification.py --model rbf_svc --feature-set disclosure
python scripts/run_tuning.py --model hist_gradient_boosting --feature-set operational
python scripts/run_experiment.py diagnostics
python scripts/run_experiment.py variance
python scripts/run_experiment.py correlations
python scripts/run_experiment.py split-and-balance
python scripts/run_experiment.py repeated-splits
python scripts/run_experiment.py negative-control
python scripts/run_experiment.py sector-weights
python scripts/run_experiment.py driver-recovery
python scripts/run_experiment.py temporal
python scripts/run_experiment.py temporal --model last_year_persistence
python scripts/run_experiment.py kmeans
python scripts/summarize_results.py
```

To rerun part of the main comparison, name its stages; the other results are kept from the last saved `results/model_comparison.json`:

```bash
python scripts/run_preliminary.py --only kmeans temporal
```

The stages are `diagnostics`, `regression`, `classification`, `temporal`, `kmeans`, `driver_recovery`, `split_and_balance`, and `repeated_splits`. Each run records every stage's time under `stage_seconds`. Rerun everything after changing the dataset, the split, or shared preprocessing.

Use `--help` on either model script to list the model names. Omit `--model` for every model in that task or `--feature-set` for both feature sets. Each command writes its own JSON under `results/`. A tuned model runs its training-only search first. `run_preliminary.py --report-files` also writes the single-model files used by the local LaTeX report.

---

## Method

| Task | Target | Models |
|------|--------|--------|
| **A — Regression** | `Log_Intensity_Vs_Sector` | Mean and industry-mean baselines; linear regression; tuned and unrestricted decision trees; random forest; tuned gradient boosting; **per-sector Lasso** |
| **B — Classification** | `High_Emitter_Flag` | Stratified and industry-rate baselines; logistic regression; linear and RBF SVM; tuned decision tree; random forest; tuned gradient boosting; **per-sector logistic regression** |

- **Holdout.** 20% of companies are held out **inside each sector** (5 of 24 per sector: 114 development and 30 test companies), drawn round-robin across the sector's three industries (2, 2, and 1) so no draw over-represents one industry. No test row shares a company with training. Only the data audit reads the test companies outside the final scoring; correlations, the temporal check, and clustering use development companies.
- **Cross-validation.** Up to five company folds. Each fold holds out companies from sectors with at least two training companies, and each sector starts filling at a different fold so fold sizes stay balanced. Sector medians and high-emitter cutoffs are rebuilt from each fold's training companies.
- **Baselines.** Industry identity alone explains most of the target, so the industry-mean regressor and the industry positive-rate classifier are the bar every model must beat, not the overall mean.
- **Per-sector models.** Sectors differ in which inputs drive emissions (electricity for a retailer, fuel and throughput for a mill), so one global slope per column cannot fit them. The per-sector models fit one regularized linear model per sector on **unit-aware features**: every extensive quantity (from the dictionary units) enters as `log1p(x)` and `log1p(x / revenue)`, matching the target's form. No knowledge of which columns drive emissions is used.
- **Tuning.** Every search uses the same company folds. Regression minimizes RMSE. Classification maximizes **average precision**, a threshold-free score, because the operating threshold is tuned separately. Among candidates within one standard error of the best, the simplest wins (smaller C, larger α, shallower trees, larger leaves, fewer boosting leaves). A search whose winner sits on a grid edge warns and records it.
  - Trees: depth 2, 3, 5, 8, unlimited; minimum leaf 0.5%, 1%, 3%, 8% of fitted rows (1% is about one company). Fractions mean the same thing on the 25,000-row search sample and on the full panel.
  - Gradient boosting: early stopping is **off** (sklearn's internal validation split is random rows, so the same companies sit on both sides); leaves 7 or 31, minimum leaf 20 or 2,000 rows.
  - Logistic regression and linear SVM: C from 0.001 to 100. RBF SVM: C from 1 to 1,000 and γ from 0.0003 to 0.03, fit on up to 5,000 rows per fold. Per-sector Lasso: α from 0.0005 to 0.3. Per-sector logistic: C from 0.01 to 10.
- **Linear designs are full rank.** Linear models drop `Sector` (industry determines it) and one category of each categorical, which keeps their optimum well defined.
- **Uncertainty.** Every held-out score carries a 95% interval from resampling whole test companies. A separate study refits the fast models on ten company holdouts (seeds 42–51) to show split-to-split variability.
- **Cost-aware threshold.** A missed high-emitter company-day is weighted 5× a false alarm. The threshold is the median of the per-fold cost-minimizing cutoffs on training folds, applied once to the test set. (A pooled out-of-fold cost curve can have distant minima of nearly equal cost.)
- **Feature importance.** Each feature family is shuffled together inside each sector on the best model by CV, so a retailer never receives a mill's throughput. The tuned tree's single-column importance is shown next to random probes.
- **Within-company contrast.** Separate linear regressions for Heavy Manufacturing and Retail on company-year deviations from each company's own mean, with intervals from resampling companies. Company age and reporting year are dropped: once centered they coincide, and the grid factor moves linearly with year inside each region.
- **Temporal check.** Train on 2021–2022 and test on 2023–2024 (development companies), with and without last year's company-year intensity, entered on the target's scale: log(last year's intensity / training sector median).
- **Clustering.** K-means on company averages of all features, and of physical unit-aware features only; silhouette below 0.25 is reported as weak or no structure.
- **Reproducibility.** The run scripts limit BLAS to one thread: linear-model fits otherwise change with the thread count. Independent fits (search candidates and folds) run in parallel on every core, in worker processes held to the same one-thread limit; each fit is deterministic, so the worker count (`EMISSIONS_JOBS`, default: all cores) changes only the run time. `model_comparison.json` records Python, library, BLAS, and CPU details. Results can still differ slightly across machines.

### Why use both RMSE and R²?

RMSE measures the size of prediction errors in log intensity-ratio units and emphasizes large misses. R² measures how much the model reduces squared error relative to predicting the evaluation set's mean, and can be negative. On identical rows with a fixed target the two rank models the same way; across sectors or folds the target's variability changes, so they answer different questions. Classification reports F1, precision, recall, accuracy, ROC-AUC, average precision, and error cost. [Scikit-learn metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html)

### Class balance and feature scaling are separate choices

The training definition puts about 25% of company-years above their sector threshold. Numeric scaling gives each nonconstant training predictor unit variance. Balanced class weights give each class equal total training weight (forests reweight each bootstrap sample). The split study fits weighted and uniform logistic regression on identical data with C = 1 and the default threshold. [Scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

### Leakage rules

Never model inputs (`LEAKAGE_COLS` in `src/config.py`): `Scope1_tCO2e`, `Scope2_tCO2e`, `Operational_tCO2e`, `Emissions_Intensity`, `Annual_Intensity`, `Log_Intensity_Vs_Sector`, and `High_Emitter_Flag`. `Company_ID`, `Company_Name`, and `Date` are identifiers (calendar features are derived from `Date`). `Reporting_Year` stays a feature. The temporal lag and the importance probes become inputs only where an experiment asks for them. `clean_data` refuses a file that is missing any registered feature. `tests/test_preprocess.py` enforces these rules.

---

## Outputs (`results/`)

| File | Description |
|------|-------------|
| `model_comparison.json` | Environment, diagnostics, variance decomposition, both tasks and feature sets with intervals, per-sector scores, searches, importance, contrast, temporal check, clustering, driver recovery, split and repeated-split studies |
| `model_scores.csv`, `sector_scores.csv` | Train, CV, and test scores with 95% company-bootstrap intervals; the same per sector |
| `tuning_candidates.csv` | Every search candidate, its fold mean and standard deviation, and whether it was selected |
| `split_and_balance.csv`, `repeated_splits.csv` | Nine development holdouts; ten full holdouts per model and feature set |
| `negative_control.json` | Grouped-CV comparison of industry alone, industry plus the noise features, and both feature sets |
| `feature_weights_*.png`, `feature_group_importance_*.png`, `feature_importance_*.png` | Signed coefficients (with intervals for the contrasts), family importance, tuned-tree importance with probes |
| `regression_rmse_*.png`, `regression_scatter_*.png`, `tree_overfitting_*.png` | Regression figures per feature set (hexbin scatter) |
| `classification_cm_*.png`, `classification_roc_*.png` | Confusion matrices and ROC overlays |
| `kmeans_*.png`, `kmeans_summary.json`, `correlations_with_target.png` | Clustering and training-set correlations |

The aggregate JSON, the tables, and selected figures are committed. Run `python scripts/run_preliminary.py` to regenerate everything.

---

## Repository layout

| Path | Role |
|------|------|
| `src/config.py` | Paths, the 60 features by group, calendar features, leakage, disclosure rule, grids, seeds |
| `src/dataset.py` | Generates the company-day panel; units and signal of every feature |
| `src/dataset_validation.py`, `src/dataset_io.py` | Checks the file; writes it and `data/feature_dictionary.csv` |
| `src/load_data.py`, `src/preprocess.py` | Load and validate; company-year targets; feature selection; company split; preprocessing |
| `src/features.py`, `src/models.py` | Calendar, unit-aware, and probe features; industry baselines and per-sector models |
| `src/evaluation.py` | Metrics, intervals, grouped CV, parameter search, thresholds, permutation importance |
| `src/train_regression.py`, `src/train_classification.py` | Task A (with the within-company contrast) and Task B |
| `src/temporal.py`, `src/driver_recovery.py`, `src/experiments.py` | Year split, positive control, split and repeated-split studies |
| `src/cluster_companies.py`, `src/diagnostics.py` | K-means; data audit and variance decomposition |
| `src/plots.py`, `src/reporting.py`, `src/cli.py` | Figures and JSON; tables and run metadata; shared command helpers |
| `scripts/` | Command-line entry points; `run_preliminary.py` runs everything on one split |
| `tests/` | pytest: leakage, splits, targets, selection rules, intervals, models, experiments |

The written report and slides stay in a local `report/` folder that is not published. The code is released under the MIT License (`LICENSE`).
