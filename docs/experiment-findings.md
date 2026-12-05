# Emissions disclosure experiment findings

The evaluation asks whether a company is unusually carbon-intensive within its sector. The target is a **company-year** quantity: that year's scope 1 + scope 2 emissions over that year's revenue, relative to the training median in the sector. Rows are still company-days. The locked split holds out 30 of 144 companies (5 per sector, spread 2/2/1 across each sector's industries), leaving 114 development companies. Every held-out score below carries a 95% interval from resampling whole test companies. Numbers come from `results/model_comparison.json` (Python 3.13, numpy 2.5.4, scikit-learn 1.9.1, one BLAS thread; the run took 54 minutes on four cores).

**How to read the results.** The unit of generalization is the company. 93% of the target's variance lies between companies — 63% between industries and 34% between companies within an industry — and 2% between years. With 30 test companies, intervals are wide and one split can favor a model by chance, so model rankings rest on grouped CV and on the ten-split study, not on one test score.

## Predicting intensity relative to sector

| Model | Operational CV R² | Operational test R² [95% CI] | Disclosure CV R² | Disclosure test R² [95% CI] |
|---|---:|---:|---:|---:|
| baseline mean | −0.05 | −0.00 [−0.18, −0.00] | −0.05 | −0.00 [−0.18, −0.00] |
| **baseline industry mean** | 0.51 | **0.77** [0.58, 0.86] | 0.51 | **0.77** [0.58, 0.86] |
| linear regression | −0.00 | 0.63 [0.33, 0.79] | 0.06 | 0.57 [0.11, 0.76] |
| decision tree (tuned) | −0.16 | 0.35 [−0.05, 0.58] | −0.16 | 0.35 [−0.05, 0.58] |
| decision tree (unrestricted) | −0.76 | −0.04 [−1.13, 0.46] | −0.70 | 0.13 [−0.81, 0.55] |
| random forest | −0.32 | 0.16 [−0.70, 0.59] | −0.38 | 0.06 [−0.84, 0.49] |
| gradient boosting (tuned) | 0.15 | 0.57 [0.26, 0.71] | 0.14 | 0.51 [0.18, 0.64] |
| **per-sector Lasso** | **0.60** | 0.76 [0.55, 0.86] | −0.21 | −0.01 [−0.45, 0.21] |

CV R² is the mean over five company folds of development companies. Only the per-sector Lasso on operational features beats the industry baseline in CV. On this particular test split the two tie: the industry baseline happens to score 0.77 here, well above its ten-split mean of 0.60.

**Across ten company holdouts** (seeds 42–51, `results/repeated_splits.csv`; fits use four days per month, scoring uses every row):

| Model | Operational R² mean ± SD (min–max) | Disclosure R² mean ± SD (min–max) | Operational high-emitter AUC |
|---|---:|---:|---:|
| baseline industry mean | 0.60 ± 0.17 (0.24–0.77) | 0.60 ± 0.17 (0.24–0.77) | 0.86 ± 0.05 |
| linear regression | 0.48 ± 0.18 (0.16–0.74) | 0.44 ± 0.17 (0.11–0.60) | 0.86 ± 0.06 |
| **per-sector Lasso** | **0.77 ± 0.07** (0.64–0.86) | −0.02 ± 0.20 (−0.31–0.24) | **0.91 ± 0.04** |

The per-sector Lasso is the only model that beats industry identity consistently, and it varies least from split to split. It fits one Lasso per sector on unit-aware features (`log1p(quantity)` and `log1p(quantity / revenue)` for each extensive quantity named by the dictionary units); it uses no knowledge of which columns drive emissions. **On disclosure features no model beats industry identity**: the per-sector model overfits (its search picked the most regularized α, 0.3, on the grid edge) and the global models stay below the baseline.

### How much signal is there?

The generator-informed regression (the positive control: the simulator's transformations, slopes and intercepts fit on training companies) reaches held-out RMSE **0.003** and R² **1.000** on company-year rows, against 0.564 and 0.769 for the industry mean. The drivers fully determine company-year intensity; the general models recover part of it. The gap between the per-sector Lasso (0.76) and the positive control comes from daily measurement noise in the features and the unknown functional form.

### Per sector

Test R² per sector (5 test companies each, so very noisy; `results/sector_scores.csv` has intervals):

| Sector | Industry mean | Linear (op.) | Gradient boosting (op.) | Per-sector Lasso (op.) |
|---|---:|---:|---:|---:|
| Agriculture | 0.91 | 0.92 | 0.83 | 0.98 |
| Energy | 0.50 | −0.14 | 0.36 | 0.76 |
| Heavy Manufacturing | 0.77 | 0.21 | 0.21 | 0.25 |
| Information Technology | 0.84 | 0.72 | 0.75 | 0.82 |
| Retail | 0.70 | 0.74 | 0.62 | 0.88 |
| Transport | −2.15 | −1.23 | −7.97 | −2.08 |

Transport is negative for every model: its five test companies vary little around a mean that differs from the training sector, so R² against their own mean is harsh. Per-sector R² is descriptive only.

## The noise features are a negative control

25 features (management, workforce, financial, and a few logistics and context fields) are drawn independently of emissions; see the README. Three checks confirm they carry no signal and show which models memorize companies through them:

- **Grouped CV** (`results/negative_control.json`, linear regression on development companies): industry alone R² **0.51**; industry plus the 25 noise features **0.14**; the disclosure set 0.06; the operational set −0.00. Adding company-constant noise costs far more than it can give.
- **Feature-family importance** (each family shuffled inside each sector on the best model by CV). For the operational per-sector Lasso, activity drops held-out R² by 1.21 and scale by 0.20, while management, workforce, and financial each move it by less than 0.003. For disclosure gradient boosting, context (industry) dominates (0.67) but workforce (0.06) and financial (0.02) also register — that model is fitting noise.
- **Coefficients.** The disclosure logistic regression's largest standardized weights are environmental capex share (−3.3), employees (−2.8), sites (+2.7), and capex share (+2.4) — a noise feature and proxies, not drivers. Its test ROC-AUC is 0.56.

The tuned trees are shallow (depth 2–3), and their permutation importance never reaches a random probe column: only `Industry` and `RD_Share_of_Revenue` (an industry proxy: the generator raises R&D for IT and chemicals) beat every probe.

## Flagging high emitters

The positive class is 24.2% of training company-days and 18.7% of test company-days. Searches select on average precision (threshold-free); F1 uses each model's default rule.

| Classifier | Op. CV AP | Op. test F1 [95% CI] | Op. test AUC | Disc. test F1 | Disc. test AUC |
|---|---:|---:|---:|---:|---:|
| baseline stratified | 0.28 | 0.21 [0.10, 0.28] | 0.50 | 0.21 | 0.50 |
| **baseline industry rate** | **0.68** | 0.55 [0.22, 0.80] | **0.87** | 0.55 | 0.87 |
| logistic regression | 0.51 | 0.52 [0.26, 0.73] | 0.85 | 0.17 | 0.56 |
| linear SVM | 0.55 | 0.32 [0.05, 0.53] | 0.74 | 0.17 | 0.56 |
| RBF SVM | 0.52 | 0.45 [0.16, 0.71] | 0.72 | 0.15 | 0.54 |
| decision tree (tuned) | 0.34 | 0.36 [0.10, 0.57] | 0.67 | 0.36 | 0.67 |
| random forest | 0.41 | 0.00 [0.00, 0.00] | 0.80 | 0.00 | 0.74 |
| gradient boosting (tuned) | 0.38 | 0.43 [0.00, 0.72] | 0.73 | 0.39 | 0.70 |
| per-sector logistic | 0.59 | 0.56 [0.10, 0.84] | 0.78 | 0.30 | 0.48 |

**No classifier beats the industry positive rate**, in CV or on test. Labels are company-years, and whether a company-year sits in its sector's top quartile is mostly a matter of industry. The random forest ranks well (AUC 0.80) but its balanced probabilities never reach 0.5, so it predicts no positives at the default rule. Thresholding the per-sector Lasso's regression prediction at each sector's cutoff gives a better ranker than any classifier across the ten splits (AUC 0.91 ± 0.04 against 0.86 ± 0.05 for the industry rate).

At the cost threshold (the median of the per-fold cost-minimizing cutoffs; a missed high-emitter costs 5× a false alarm), the industry rate's default rule already costs 20,822; the cheapest model rule, operational logistic regression, costs 23,998 at its default threshold and 24,808 at the tuned one. Threshold tuning helps models whose scores are badly placed (random forest 51,155 → 36,791; disclosure RBF SVM 56,725 → 40,125) and slightly hurts well-calibrated ones. The JSON lists every model's default and tuned cost.

## Why these settings?

Every search used the same five company folds with fold-local sector baselines. Within one standard error of the best mean, the simplest candidate wins. `results/tuning_candidates.csv` lists every candidate.

| Feature set | Model | Selected | Edge of grid? |
|---|---|---|---|
| operational | regression tree | depth 2, leaf 3% of rows | depth (shallowest) |
| operational | gradient boosting (both tasks) | 7 leaves, min leaf 2,000 rows | yes (simplest corner) |
| operational | per-sector Lasso | α = 0.1 | no |
| operational | logistic regression / linear SVM | C = 0.001 | yes (strongest regularization) |
| operational | RBF SVM | C = 1, γ = 0.0003 | yes (both) |
| operational | per-sector logistic | C = 0.01 | yes |
| disclosure | per-sector Lasso | α = 0.3 | yes |
| disclosure | logistic regression / linear SVM | C = 0.1 / 0.01 | no |

Nearly every edge is on the side of **more** regularization. With 114 development companies and dozens of company-constant columns, the models want to be as simple as the grid allows; that is the same message as the negative control. For the per-sector Lasso, α = 0.03 had the lowest CV RMSE (0.703); the one-standard-error rule chose α = 0.1 (0.737). The rule was fixed before the test scores were seen and is kept as is.

## Split choice and class balance

Inside the 114 development companies, the disclosure linear model was refit on 15%, 20%, and 30% holdouts with seeds 42–44. Mean R² was 0.25, 0.02, and −0.27, and seed-to-seed spread was larger than the fraction effect (at 20%: −0.17, −0.13, 0.37). Balanced class weights raised recall slightly at similar precision (20% holdout: precision 0.43 → 0.44, recall 0.51 → 0.51; 30%: recall 0.51 → 0.56). The 20% fraction was fixed in advance for company coverage.

## Which inputs matter inside a company?

The within-company contrast uses company-year deviations from each company's five-year mean (95 training company-years per sector), with intervals from resampling companies. Reporting year and age are dropped (they coincide once centered, and the grid factor moves linearly with year).

- **Heavy Manufacturing** (held-out within-company R² 0.57): recycled input share −0.11 [−0.14, −0.08], process throughput +0.09 [0.07, 0.11], fuel +0.09 [0.06, 0.12], thermal efficiency −0.07 [−0.10, −0.05]. All four are the generator's manufacturing drivers.
- **Retail** (R² 0.74): purchased electricity +0.19 [0.15, 0.28], renewable share −0.13 [−0.17, −0.09], floor area +0.09 [0.07, 0.12], cold-chain share +0.04 [0.01, 0.06] — again the generator's retail drivers. Revenue's interval includes zero in both sectors.

## Time and clustering checks

On development companies, training on 2021–2022 and testing on 2023–2024: last year's company-year intensity alone gives R² **0.95** (RMSE 0.26). Linear regression improves from 0.82 to 0.93 with the lag on the target's scale; gradient boosting reaches 0.95 without it, because the same companies appear in both periods and their fixed traits identify them. Forecasting a known company is far easier than scoring an unseen one.

K-means on company averages of all features chose k = 6 with 100% sector purity, but the best silhouette was 0.14 (weak structure: structural zeros separate sectors, while 25 noise columns blur everything else); inside Heavy Manufacturing industry purity was 0.42 against 0.33 by chance. On physical unit-aware features only, k = 5 reached silhouette 0.39 with 83% sector purity, and inside Heavy Manufacturing industry purity rose to 0.63 (silhouette 0.14, still weak).

## Limits

- The data are synthetic. The positive control shows the drivers are learnable; it says nothing about real companies.
- With 30 test companies, single-split differences under about 0.2 R² are within noise; the ten-split study and grouped CV carry the comparisons.
- CV scores of selected settings reuse the folds that chose them and are slightly optimistic.
- Results can differ slightly across machines (CPU-specific BLAS kernels). The run scripts pin BLAS to one thread, which makes a given machine repeatable; `model_comparison.json` records the environment.
- Disclosure here means the 45 non-metered columns of this dataset, and most of them are noise by construction. The finding that disclosure features add nothing beyond industry is a property of the generator, which links no disclosure field to emissions.

**Verification.** `ruff check .` passes and the test suite passes (61 tests, including end-to-end runs of both tasks, the full-dataset rebuild, and the experiments).
