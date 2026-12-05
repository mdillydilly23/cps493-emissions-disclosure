"""Unsupervised check: do companies form groups that follow sector or industry?

Two feature views are clustered on per-company averages:
- all stored numeric features (structural zeros make sectors trivially separable);
- physical features only, unit-aware (log and per-revenue quantities plus rates),
  which drops the 25 noise columns that otherwise dominate standardized distances.
Silhouette near zero means there is no real cluster structure; the summary says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    COMPANY_COL,
    FEATURE_GROUPS,
    INDUSTRY_COL,
    MANUFACTURING_SECTOR,
    OPERATIONAL_COL,
    RANDOM_STATE,
    REVENUE_COL,
    SECTOR_COL,
    operational_feature_names,
)
from src.features import unit_aware
from src.plots import save_kmeans_plot, write_json

PHYSICAL_GROUPS = ("energy", "activity", "other_environment")
# Silhouette below this is read as "no substantial structure" (Kaufman & Rousseeuw).
WEAK_SILHOUETTE = 0.25


def company_features(df: pd.DataFrame, physical: bool = False) -> pd.DataFrame:
    """Per-company averages. Sector labels and emission totals are not features."""
    if physical:
        columns = [c for g in PHYSICAL_GROUPS for c in FEATURE_GROUPS[g]]
        frame = unit_aware(df[[*columns, REVENUE_COL]]).drop(columns=[REVENUE_COL])
        frame[COMPANY_COL] = df[COMPANY_COL].to_numpy()
        use = [c for c in frame.columns if c != COMPANY_COL]
        agg = frame.groupby(COMPANY_COL)[use].mean()
    else:
        numeric = df.select_dtypes(include=[np.number]).columns
        use = [column for column in operational_feature_names() if column in numeric]
        agg = df.groupby(COMPANY_COL)[use].mean()
    agg = agg.loc[:, agg.nunique() > 1]
    agg["mean_emissions"] = df.groupby(COMPANY_COL)[OPERATIONAL_COL].mean()
    agg["sector"] = df.groupby(COMPANY_COL)[SECTOR_COL].agg(lambda s: s.mode().iloc[0])
    if INDUSTRY_COL in df.columns:
        agg["industry"] = df.groupby(COMPANY_COL)[INDUSTRY_COL].agg(lambda s: s.mode().iloc[0])
    return agg.reset_index()


def _majority_share(labels: pd.Series, clusters: np.ndarray) -> float:
    frame = pd.DataFrame({"label": labels.to_numpy(), "cluster": clusters})
    matched = sum(int(sub["label"].value_counts().iloc[0]) for _, sub in frame.groupby("cluster"))
    return float(matched / len(frame))


def _fit_kmeans(company_df: pd.DataFrame, max_k: int) -> dict | None:
    reserved = {COMPANY_COL, "mean_emissions", "sector", "industry"}
    feature_cols = [column for column in company_df.columns if column not in reserved]
    n_companies = len(company_df)
    distinct = len(company_df[feature_cols].drop_duplicates()) if feature_cols else 0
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
    best = float(max(silhouettes))
    return {
        "n_companies": n_companies,
        "n_features": len(feature_cols),
        "chosen_k": chosen_k,
        "selection": "highest mean silhouette",
        "best_silhouette": best,
        "structure": "weak or none" if best < WEAK_SILHOUETTE else "present",
        "inertia_by_k": {str(k): value for k, value in zip(k_values, inertias)},
        "silhouette_by_k": {str(k): value for k, value in zip(k_values, silhouettes)},
        "cluster_summary": summary,
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "labels": labels,
    }


def _public(fitted: dict) -> dict:
    return {k: v for k, v in fitted.items() if k not in ("k_values", "inertias", "silhouettes", "labels")}


def _view(df: pd.DataFrame, physical: bool, max_k: int, suffix: str) -> dict:
    company_df = company_features(df, physical=physical)
    fitted = _fit_kmeans(company_df, max_k)
    if fitted is None:
        return {"skipped": True, "reason": "Too few companies or features to cluster."}
    save_kmeans_plot(fitted["k_values"], fitted["inertias"], fitted["silhouettes"], fitted["chosen_k"],
                     title=f"K-means on company averages ({suffix.replace('_', ' ')})",
                     filename=f"kmeans_elbow_{suffix}.png")
    out = {**_public(fitted), "sector_purity": _majority_share(company_df["sector"], fitted["labels"])}

    manufacturing = company_df[company_df["sector"] == MANUFACTURING_SECTOR]
    within = _fit_kmeans(manufacturing, max_k=min(6, max_k))
    if within is None:
        out["within_heavy_manufacturing"] = {"skipped": True, "reason": "Too few manufacturing companies."}
    else:
        save_kmeans_plot(within["k_values"], within["inertias"], within["silhouettes"], within["chosen_k"],
                         title=f"K-means within Heavy Manufacturing ({suffix.replace('_', ' ')})",
                         filename=f"kmeans_elbow_heavy_manufacturing_{suffix}.png")
        industries = manufacturing["industry"].nunique()
        out["within_heavy_manufacturing"] = {
            **_public(within),
            "industry_purity": _majority_share(manufacturing["industry"], within["labels"]),
            "industry_purity_by_chance": 1.0 / industries if industries else None,
        }
    return out


def run_kmeans(df: pd.DataFrame, max_k: int = 8) -> dict:
    out = {
        "companies": "development companies only",
        "all_features": _view(df, physical=False, max_k=max_k, suffix="all_features"),
        "physical_unit_aware": _view(df, physical=True, max_k=max_k, suffix="physical_unit_aware"),
    }
    write_json("kmeans_summary.json", out)
    return out
