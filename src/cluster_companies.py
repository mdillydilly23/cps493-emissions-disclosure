"""Unsupervised check: do companies form groups that differ in emissions?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    COMPANY_COL,
    DISCLOSURE_DROP_COLS,
    LEAKAGE_COLS,
    RANDOM_STATE,
    REGRESSION_TARGET,
)
from src.plots import save_kmeans_plot, write_json


def company_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-company feature averages, with emissions and their energy proxies held out."""
    hold_out = {*LEAKAGE_COLS, *DISCLOSURE_DROP_COLS, COMPANY_COL}
    numeric = df.select_dtypes(include=[np.number]).columns
    use = [c for c in numeric if c not in hold_out]
    agg = df.groupby(COMPANY_COL)[use].mean()
    # Columns identical for every company (e.g. Year) carry no clustering signal.
    agg = agg.loc[:, agg.nunique() > 1]
    agg["mean_emissions"] = df.groupby(COMPANY_COL)[REGRESSION_TARGET].mean()
    return agg.reset_index()


def run_kmeans(df: pd.DataFrame, max_k: int = 8) -> dict:
    company_df = company_features(df)
    feature_cols = [c for c in company_df.columns if c not in (COMPANY_COL, "mean_emissions")]
    n_companies = len(company_df)
    k_values = list(range(2, min(max_k, n_companies - 1) + 1))
    if not feature_cols or not k_values:
        return {"skipped": True, "reason": "Too few companies or features to cluster."}

    X = StandardScaler().fit_transform(company_df[feature_cols].to_numpy())
    inertias: list[float] = []
    silhouettes: list[float] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_by_k[k] = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, labels_by_k[k])))

    chosen_k = k_values[int(np.argmax(silhouettes))]
    company_df["cluster"] = labels_by_k[chosen_k]

    cluster_summary = [
        {
            "cluster": int(cl),
            "n_companies": int(len(sub)),
            "mean_emissions_tCO2e": float(sub["mean_emissions"].mean()),
            "example_companies": sub[COMPANY_COL].head(3).tolist(),
        }
        for cl, sub in company_df.groupby("cluster")
    ]

    save_kmeans_plot(k_values, inertias, silhouettes, chosen_k)
    out = {
        "n_companies": n_companies,
        "n_features": len(feature_cols),
        "chosen_k": chosen_k,
        "selection": "highest mean silhouette",
        "inertia_by_k": {str(k): v for k, v in zip(k_values, inertias)},
        "silhouette_by_k": {str(k): v for k, v in zip(k_values, silhouettes)},
        "cluster_summary": cluster_summary,
    }
    write_json("kmeans_summary.json", out)
    return out
