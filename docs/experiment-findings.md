# Emissions disclosure experiment findings

The evaluation asks whether a company-day is unusually carbon intensive within its sector. The locked company split contains 114 training companies and 30 held-out companies. Every test company contributes 1,827 days. The synthetic dataset contains 60 operational predictors and 45 disclosure predictors. All results below use the complete five-year panel.

## Predicting emissions intensity

The target is `log(company-day intensity / training-sector median intensity)`. Lower RMSE means smaller errors in those log units. Higher R² means the predictions explain more variation among the held-out observations.

| Model | Operational RMSE | Operational R² | Disclosure RMSE | Disclosure R² |
|---|---:|---:|---:|---:|
| baseline mean | 1.297 | -0.043 | 1.297 | -0.043 |
| linear regression | 1.065 | 0.297 | 0.889 | 0.510 |
| decision tree limited | 1.116 | 0.228 | 1.142 | 0.191 |
| decision tree unlimited | 1.270 | -0.001 | 1.193 | 0.118 |
| random forest | 1.034 | 0.337 | 1.004 | 0.375 |
| hist gradient boosting | 0.879 | 0.521 | 0.998 | 0.383 |

The mean baseline scores below zero on test R² because it predicts the training mean and the held-out companies have a different mean.

### How much signal comes from the generator?

A training-industry mean achieved held-out RMSE **0.805** and R² **0.598**, outperforming every general-purpose regressor in the table on this holdout. Industry identity alone carries substantial signal in this dataset.

A sector regression informed by the simulator’s transformations achieved held-out RMSE **0.060** and R² **0.998**.

The second model estimates its own slopes. Its error is close to the simulator’s injected log-intensity noise of 0.06. This demonstrates recovery of the simulated relationships. Predictive accuracy on real companies requires a separately sourced evaluation set.

## Flagging high emitters

The positive class represented 25.0% of training rows and 37.7% of held-out rows. F1 below uses each estimator’s default decision rule. ROC-AUC uses continuous scores. The separate 5-to-1 cost threshold experiment is recorded in the JSON.

| Classifier | Operational F1 | Operational ROC-AUC | Disclosure F1 | Disclosure ROC-AUC |
|---|---:|---:|---:|---:|
| baseline stratified | 0.296 | 0.498 | 0.296 | 0.498 |
| logistic regression | 0.680 | 0.807 | 0.381 | 0.752 |
| linear svc | 0.639 | 0.820 | 0.339 | 0.728 |
| rbf svc | 0.644 | 0.823 | 0.209 | 0.508 |
| decision tree classifier | 0.315 | 0.647 | 0.464 | 0.629 |
| random forest classifier | 0.159 | 0.743 | 0.238 | 0.725 |
| hist gradient boosting classifier | 0.373 | 0.886 | 0.272 | 0.833 |

Operational boosting ranked high emitters well (ROC-AUC 0.886), but its default threshold caught only 25.5% of them. At the threshold chosen on training-fold scores, its held-out weighted error cost fell from 79,363 to 14,172.

## Why these depths and C values?

Each feature set used the same five company folds. Each candidate received the same validation companies and fold-specific sector reference values. Regression trees minimize mean fold RMSE. The classifiers maximize mean fold F1. The table gives the selected score and the standard deviation across folds. The candidate CSV records every tested setting. When an endpoint wins, the result establishes a winner only within the tested range.

| Feature set | Model | Selected setting | Mean CV score | Fold SD |
|---|---|---|---:|---:|
| operational | regression tree | max_depth=3, min_samples_leaf=5 | 1.1012 RMSE | 0.1269 |
| operational | logistic regression | C=0.1 | 0.6684 F1 | 0.0913 |
| operational | linear svc | C=0.1 | 0.6264 F1 | 0.0638 |
| operational | rbf svc | C=10.0 | 0.6270 F1 | 0.0507 |
| operational | decision tree classifier | max_depth=5, min_samples_leaf=5 | 0.4809 F1 | 0.1171 |
| disclosure | regression tree | max_depth=3, min_samples_leaf=5 | 1.1254 RMSE | 0.1366 |
| disclosure | logistic regression | C=10.0 | 0.6200 F1 | 0.0086 |
| disclosure | linear svc | C=1.0 | 0.5389 F1 | 0.0573 |
| disclosure | rbf svc | C=10.0 | 0.2669 F1 | 0.1599 |
| disclosure | decision tree classifier | max_depth=5, min_samples_leaf=5 | 0.4986 F1 | 0.1048 |

Operational logistic regression lost validation F1 as C increased. The disclosure fit gained F1 over the same range, which supports tuning each feature set separately.

| Feature set | Model | C = 0.1 | C = 1 | C = 10 |
|---|---|---:|---:|---:|
| operational | logistic regression | 0.6684 | 0.6240 | 0.6154 |
| operational | linear svc | 0.6264 | 0.5796 | 0.5849 |
| operational | rbf svc | 0.4769 | 0.5532 | 0.6270 |
| disclosure | logistic regression | 0.5991 | 0.6132 | 0.6200 |
| disclosure | linear svc | 0.5258 | 0.5389 | 0.5387 |
| disclosure | rbf svc | 0.2461 | 0.2346 | 0.2669 |

For each tree depth below, the cell is the best validation score among the three leaf sizes at that depth.

| Feature set | Task and metric | Depth 3 | Depth 5 | Depth 8 | Depth 12 |
|---|---|---:|---:|---:|---:|
| operational | regression, RMSE | 1.1012 | 1.1791 | 1.2384 | 1.2311 |
| operational | classification, F1 | 0.4112 | 0.4809 | 0.4570 | 0.4593 |
| disclosure | regression, RMSE | 1.1254 | 1.1846 | 1.2166 | 1.1790 |
| disclosure | classification, F1 | 0.4233 | 0.4986 | 0.4694 | 0.4278 |

## Split choice and class balance

The 20% target produces five held-out companies per sector and leaves 19 for training. Repeated days from a company always stay together. The sensitivity experiment uses only the 114 development companies and repeats each fraction with seeds 42, 43, and 44. Results below are three-seed means for disclosure models. Regularization and decision threshold are fixed across each weighted/unweighted pair.

| Inner holdout | Validation firms per sector | Linear RMSE | Linear R² | Uniform precision / recall | Balanced precision / recall |
|---|---:|---:|---:|---:|---:|
| 15% | 3 | 0.876 | 0.395 | 0.483 / 0.742 | 0.541 / 0.770 |
| 20% | 4 | 0.928 | 0.441 | 0.541 / 0.770 | 0.513 / 0.808 |
| 30% | 6 | 1.124 | 0.110 | 0.519 / 0.641 | 0.504 / 0.652 |

In the 20% comparison, balanced weighting recovered more positives and produced lower precision on average. Reducing the number of development companies also changed regression performance. The split fraction was fixed by the intended use and company coverage before examining these outcomes.

## Which inputs mattered?

These are the strongest signed numeric slopes in the generator-informed regressions. A unit is one training-sector standard deviation of the displayed predictor. Industry intercepts are fit separately within each sector model.

| Sector | Largest absolute slope | Signed slope |
|---|---|---:|
| Agriculture | log1p(livestock/revenue) | +0.831 |
| Energy | log(Generation_MWh/revenue) | +0.490 |
| Heavy Manufacturing | log(Process_Throughput_Tonnes/revenue) | +0.495 |
| Information Technology | log(Data_Center_IT_Load_MWh/revenue) | +0.988 |
| Retail | log(Purchased_Electricity_MWh/revenue) | +0.647 |
| Transport | log(Vehicle_Km/revenue) | +0.433 |

The logistic classifier assigned the largest absolute standardized numeric coefficients to the following predictors.

- **operational** — Average_Load_Factor (-4.706), Generation_MWh (+3.142), Fossil_Generation_Share (+3.108).
- **disclosure** — Power_Usage_Effectiveness (+6.532), Average_Load_Factor (-4.224), Fossil_Generation_Share (+3.787).

A coefficient can be large because it acts as a proxy for another input. The generator directly determines sector from industry and grid factor from region and year. Sector rules also force inactive activities to zero. The high-emitter flag is deterministic once intensity and the training-sector cutoff are known. Random noise remains in emissions. The weight and permutation plots answer questions about the fitted models.

## Time and clustering checks

Last year’s intensity alone achieved RMSE 0.430 and R² 0.867 in the year holdout. Disclosure boosting with the lag achieved RMSE 0.370 and R² 0.902. The later-year comparison uses prior-year observations as they become available. Models using current annual financial values are retrospective.

K-means selected k=6 by silhouette. Majority-sector purity was 100.0%. Structural zeros help identify sectors, so this result measures the organization built into the teaching data.

## Final code review

| Area reviewed | Finding and verification |
|---|---|
| Dataset, loader, dictionary | The generation command reproduced both committed CSV files byte-for-byte. The audit found zero missing cells, duplicate company-days, or violations of the sector-specific zero rules. Validation now checks the scope sum and annualized intensity identities within the precision of the stored numbers. |
| Preprocessing and holdouts | Replaced the row-split fallback and open-ended predictor selection. Tests cover a small company panel, an injected label-like column, and missing intensity. |
| Supervised training and tuning | Both feature sets share folds and held-out companies. Candidate tables retain scores and selection decisions. Kernel training is capped after fold targets are built. Classification and regression scripts invoke the same estimators as the full run. |
| Coefficients and diagnostics | Removed the redundant centered age column from within-company fits. The fitted slopes, permutation scores, and known simulation equations have distinct interpretations. |
| Temporal analysis and clustering | Corrected date-index alignment and added a prior-year baseline. Clustering uses registered numeric inputs and bounds k by the number of distinct company profiles. |
| Commands, plots, exports, tests and CI | Checked individual commands, the integrated entry point, paired regression metrics, signed coefficient figures, and the serialized candidate and sensitivity tables. CI is configured for the working branch as well as main. |

**Limits for the final presentation.** The unit of generalization is the company, with 30 held out. The 54,810 daily observations describe repeated measurements of those companies. Selected-setting CV scores reuse development folds during tuning. Use the held-out-company scores for the final comparison. The 45-feature disclosure ablation intentionally removes physical measurements from the qualifying 60-feature dataset.

**Verification.** All 35 tests passed. The export check reconciled 78 score rows, 66 search candidates, nine sensitivity runs, and 37 readable PNG figures.
