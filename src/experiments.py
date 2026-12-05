"""Sensitivity checks using only companies assigned to development."""
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.config import (
    CLASSIFICATION_TARGET, COMPANY_COL, FEATURE_SET_DISCLOSURE, RANDOM_STATE,
    REGRESSION_TARGET, SECTOR_COL, TEST_COMPANY_FRACTION,
)
from src.evaluation import classification_metrics, illustrative_cost, regression_metrics
from src.preprocess import add_sector_relative_targets, build_xy, company_train_test_split, make_model_pipeline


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
