"""Sensitivity checks using only companies assigned to development, and repeated holdouts."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.config import (
    CLASSIFICATION_TARGET,
    COMPANY_COL,
    DATE_COL,
    FEATURE_SET_DISCLOSURE,
    FEATURE_SETS,
    RANDOM_STATE,
    REGRESSION_TARGET,
    REPEATED_SPLIT_SEEDS,
    SECTOR_ALPHA_GRID,
    SECTOR_COL,
    TEST_COMPANY_FRACTION,
)
from src.evaluation import classification_metrics, illustrative_cost, parameter_search, regression_metrics
from src.models import GroupMeanRegressor, PerSectorLasso
from src.preprocess import (
    add_sector_relative_targets,
    build_xy,
    company_train_test_split,
    make_model_pipeline,
    sector_baselines,
)


def split_and_balance_study(development: pd.DataFrame) -> dict:
    """Vary validation size and seed inside development. Keep the final test set locked."""
    runs = []
    for seed in (RANDOM_STATE, RANDOM_STATE + 1, RANDOM_STATE + 2):
        for fraction in (0.15, TEST_COMPANY_FRACTION, 0.30):
            tr, va = company_train_test_split(development, fraction, seed)
            tr, va = add_sector_relative_targets(tr, va)
            X_tr, y_tr = build_xy(tr, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
            X_va, y_va = build_xy(va, REGRESSION_TARGET, FEATURE_SET_DISCLOSURE)
            linear = make_model_pipeline(tr, FEATURE_SET_DISCLOSURE, LinearRegression())
            regression = regression_metrics(y_va, linear.fit(X_tr, y_tr).predict(X_va))
            balance = {}
            for label, weight in (("uniform", None), ("balanced", "balanced")):
                estimator = LogisticRegression(C=1.0, max_iter=2000, class_weight=weight,
                                               random_state=RANDOM_STATE)
                fit = make_model_pipeline(tr, FEATURE_SET_DISCLOSURE, estimator)
                fit.fit(X_tr, tr[CLASSIFICATION_TARGET])
                pred = fit.predict(X_va)
                actual = va[CLASSIFICATION_TARGET]
                balance[label] = {
                    **classification_metrics(actual, pred, fit.predict_proba(X_va)[:, 1]),
                    **illustrative_cost(actual, pred),
                }
            runs.append({
                "seed": seed, "requested_fraction": fraction,
                "n_train_companies": int(tr[COMPANY_COL].nunique()),
                "validation_companies_by_sector": va.groupby(SECTOR_COL)[COMPANY_COL].nunique().to_dict(),
                "train_positive_rate": float(tr[CLASSIFICATION_TARGET].mean()),
                "validation_positive_rate": float(va[CLASSIFICATION_TARGET].mean()),
                "regression": regression, "logistic": balance,
            })
    return {"feature_set": FEATURE_SET_DISCLOSURE, "logistic_C": 1.0,
            "design": "Repeated sector-stratified company holdouts within development data.",
            "runs": runs}


def _fit_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Four days per month (1st, 8th, 15th, 22nd): every company and weekday, far fewer rows."""
    return frame[frame[DATE_COL].str[-2:].isin(["01", "08", "15", "22"])]


def repeated_split_study(df: pd.DataFrame, seeds=REPEATED_SPLIT_SEEDS) -> dict:
    """Refit fast models on many company holdouts to show split-to-split variability.

    Fits use four days per month to keep ten repeats affordable; scoring uses every
    held-out row. The per-sector Lasso picks alpha by grouped CV inside each repeat's
    development companies. High-emitter scores threshold each regression prediction at
    its sector's training cutoff.
    """
    runs = []
    for seed in seeds:
        train, test = company_train_test_split(df, seed=seed)
        tr, te = add_sector_relative_targets(train, test)
        base = sector_baselines(train)
        cut = np.log(te[SECTOR_COL].map(base["threshold"]) / te[SECTOR_COL].map(base["median"])).to_numpy()
        for feature_set in FEATURE_SETS:
            search = parameter_search(_fit_days(train), REGRESSION_TARGET, feature_set, PerSectorLasso(),
                                      {"alpha": SECTOR_ALPHA_GRID}, simpler=lambda p: -p["alpha"])
            models = {
                "baseline_industry_mean": GroupMeanRegressor(),
                "linear_regression": LinearRegression(),
                "per_sector_lasso": PerSectorLasso(**search.report["best_params"]),
            }
            fit_rows = _fit_days(tr)
            X_fit, y_fit = build_xy(fit_rows, REGRESSION_TARGET, feature_set)
            X_te, y_te = build_xy(te, REGRESSION_TARGET, feature_set)
            for name, estimator in models.items():
                pred = make_model_pipeline(fit_rows, feature_set, estimator).fit(X_fit, y_fit).predict(X_te)
                score = pred - cut
                label = te[CLASSIFICATION_TARGET].to_numpy()
                runs.append({
                    "seed": seed, "feature_set": feature_set, "model": name,
                    **regression_metrics(y_te, pred),
                    "high_emitter_roc_auc": float(roc_auc_score(label, score)),
                    "high_emitter_f1": float(f1_score(label, (score > 0).astype(int), zero_division=0)),
                    "test_positive_rate": float(label.mean()),
                    "alpha": search.report["best_params"]["alpha"] if name == "per_sector_lasso" else None,
                })
    table = pd.DataFrame(runs)
    summary = (
        table.groupby(["feature_set", "model"])[["r2", "rmse", "high_emitter_roc_auc", "high_emitter_f1"]]
        .agg(["mean", "std", "min", "max"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return {
        "seeds": list(seeds),
        "design": "Sector-stratified 20% company holdouts; fits on 4 days per month; scoring on every row.",
        "summary": summary.reset_index().to_dict(orient="records"),
        "runs": runs,
    }
