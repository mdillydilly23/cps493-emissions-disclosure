"""Unsupervised check: do companies form groups that follow sector?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    COMPANY_COL,
    INDUSTRY_COL,
    operational_feature_names,
    MANUFACTURING_SECTOR,
    OPERATIONAL_COL,
    RANDOM_STATE,
    SECTOR_COL,
)
from src.plots import save_kmeans_plot, write_json


def company_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-company averages. Sector labels and emission totals are not features."""
    numeric = df.select_dtypes(include=[np.number]).columns
    use = [column for column in operational_feature_names() if column in numeric]
    agg = df.groupby(COMPANY_COL)[use].mean()
    agg = agg.loc[:, agg.nunique() > 1]
    agg["mean_emissions"] = df.groupby(COMPANY_COL)[OPERATIONAL_COL].mean()
    agg["sector"] = df.groupby(COMPANY_COL)[SECTOR_COL].agg(lambda s: s.mode().iloc[0])
    if INDUSTRY_COL in df.columns:
        agg["industry"] = df.groupby(COMPANY_COL)[INDUSTRY_COL].agg(
            lambda s: s.mode().iloc[0]
        )
    return agg.reset_index()


def _majority_share(labels: pd.Series, clusters: np.ndarray) -> float:
    frame = pd.DataFrame({"label": labels.to_numpy(), "cluster": clusters})
    matched = sum(int(sub["label"].value_counts().iloc[0]) for _, sub in frame.groupby("cluster"))
    return float(matched / len(frame))


def _fit_kmeans(company_df: pd.DataFrame, max_k: int) -> dict | None:
    reserved = {COMPANY_COL, "mean_emissions", "sector", "industry"}
    feature_cols = [column for column in company_df.columns if column not in reserved]
    n_companies = len(company_df)
    distinct = len(company_df[feature_cols].drop_duplicates())
    k_values = list(range(2, min(max_k, distinct, n_companies - 1) + 1))
    if not feature_cols or not k_values:
        return None

    x = StandardScaler().fit_transform(company_df[feature_cols].to_numpy())
    inertias: list[float] = []
    silhouettes: list[float] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_by_k[k] = km.fit_predict(x)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(x, labels_by_k[k])))

    chosen_k = k_values[int(np.argmax(silhouettes))]
    labels = labels_by_k[chosen_k]
    summary = []
    labeled = company_df.copy()
    labeled["cluster"] = labels
    for cluster, sub in labeled.groupby("cluster"):
        entry = {
            "cluster": int(cluster),
            "n_companies": int(len(sub)),
            "mean_emissions_tCO2e": float(sub["mean_emissions"].mean()),
            "example_companies": sub[COMPANY_COL].head(3).tolist(),
        }
        if "sector" in sub.columns:
            entry["majority_sector"] = str(sub["sector"].mode().iloc[0])
        if "industry" in sub.columns:
            entry["majority_industry"] = str(sub["industry"].mode().iloc[0])
        summary.append(entry)
    return {
        "n_companies": n_companies,
        "n_features": len(feature_cols),
        "chosen_k": chosen_k,
        "selection": "highest mean silhouette",
        "inertia_by_k": {str(k): value for k, value in zip(k_values, inertias)},
        "silhouette_by_k": {str(k): value for k, value in zip(k_values, silhouettes)},
        "cluster_summary": summary,
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "labels": labels,
    }


def run_kmeans(df: pd.DataFrame, max_k: int = 8) -> dict:
    company_df = company_features(df)
    fitted = _fit_kmeans(company_df, max_k)
    if fitted is None:
        return {"skipped": True, "reason": "Too few companies or features to cluster."}

    save_kmeans_plot(
        fitted["k_values"],
        fitted["inertias"],
        fitted["silhouettes"],
        fitted["chosen_k"],
        title="K-means on company averages (sector labels and emissions held out)",
    )
    company_df = company_df.copy()
    company_df["cluster"] = fitted["labels"]
    out = {
        "n_companies": fitted["n_companies"],
        "n_features": fitted["n_features"],
        "chosen_k": fitted["chosen_k"],
        "selection": fitted["selection"],
        "inertia_by_k": fitted["inertia_by_k"],
        "silhouette_by_k": fitted["silhouette_by_k"],
        "cluster_summary": fitted["cluster_summary"],
        "sector_purity": _majority_share(company_df["sector"], fitted["labels"]),
    }

    manufacturing = company_df[company_df["sector"] == MANUFACTURING_SECTOR].drop(
        columns=["cluster"]
    )
    within = _fit_kmeans(manufacturing, max_k=min(6, max_k))
    if within is None:
        out["within_heavy_manufacturing"] = {
            "skipped": True,
            "reason": "Too few manufacturing companies to cluster.",
        }
    else:
        save_kmeans_plot(
            within["k_values"],
            within["inertias"],
            within["silhouettes"],
            within["chosen_k"],
            title="K-means within Heavy Manufacturing",
            filename="kmeans_elbow_heavy_manufacturing.png",
        )
        out["within_heavy_manufacturing"] = {
            "n_companies": within["n_companies"],
            "n_features": within["n_features"],
            "chosen_k": within["chosen_k"],
            "selection": within["selection"],
            "inertia_by_k": within["inertia_by_k"],
            "silhouette_by_k": within["silhouette_by_k"],
            "cluster_summary": within["cluster_summary"],
            "industry_purity": (
                _majority_share(manufacturing["industry"], within["labels"])
                if "industry" in manufacturing else None
            ),
        }

    write_json("kmeans_summary.json", out)
    return out
