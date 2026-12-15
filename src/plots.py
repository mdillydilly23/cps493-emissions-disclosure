"""Figure and JSON writers. Everything lands in results/."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

from src.config import LEAKAGE_COLS, REGRESSION_TARGET, RESULTS_DIR  # noqa: E402

POSITIVE, NEGATIVE = "#28648d", "#aa5636"


def _save(fig, filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)


def write_json(filename: str, payload: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / filename).write_text(json.dumps(payload, indent=2, allow_nan=False))


def save_correlation_plot(labeled: pd.DataFrame) -> dict[str, float]:
    """Strongest numeric correlations with the sector-relative target, on training companies."""
    numeric = labeled.select_dtypes(include=[np.number])
    if REGRESSION_TARGET not in numeric.columns:
        return {}
    excluded = [c for c in LEAKAGE_COLS if c in numeric.columns]
    corr = numeric.corr()[REGRESSION_TARGET].drop(labels=excluded, errors="ignore").dropna()
    top = corr.sort_values(key=lambda s: s.abs(), ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [POSITIVE if v >= 0 else NEGATIVE for v in top.values]
    ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Pearson correlation with log intensity vs sector (training companies)")
    ax.set_title("Top numeric associations with the regression target")
    _save(fig, "correlations_with_target.png")
    return {str(k): float(v) for k, v in top.items()}


def save_regression_rmse_bars(models: dict[str, dict], feature_set: str) -> None:
    names = list(models)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, metric, label in zip(axes, ("rmse", "r2"), ("RMSE (log intensity ratio)", "R²")):
        values = [models[n]["metrics"]["test"][metric] for n in names]
        ci = [models[n]["metrics"].get("test_ci95", {}).get(metric) for n in names]
        errors = None
        if all(c is not None for c in ci):
            errors = np.abs(np.array(ci).T - np.array(values))
        colors = ["#95a5a6" if n.startswith("baseline") else POSITIVE for n in names]
        ax.barh(names, values, xerr=errors, color=colors, capsize=3)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_xlabel(label + " with 95% company-bootstrap interval")
    fig.suptitle(f"Regression on held-out companies ({feature_set})")
    _save(fig, f"regression_rmse_{feature_set}.png")


def save_regression_scatter(y_true: np.ndarray, y_pred: np.ndarray, title: str, filename: str) -> None:
    """Hexbin density: tens of thousands of points overplot in a scatter."""
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(y_true, y_pred, gridsize=45, mincnt=1, bins="log", cmap="viridis")
    lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    ax.plot(lims, lims, "r--", label="Ideal")
    ax.set_xlabel("Actual log intensity vs sector")
    ax.set_ylabel("Predicted log intensity vs sector")
    ax.set_title(title)
    ax.legend()
    fig.colorbar(hb, ax=ax, label="Company-days (log scale)")
    _save(fig, filename)


def save_overfitting_bars(limited: dict, unlimited: dict, feature_set: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, label in zip(axes, ("rmse", "r2"), ("RMSE", "R²")):
        for offset, metrics, name in ((-0.2, limited, "Tuned"), (0.2, unlimited, "Unrestricted")):
            ax.bar(np.arange(2) + offset, [metrics[k][metric] for k in ("train", "test")],
                   width=0.4, label=name)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks([0, 1], ["Train", "Test"])
        ax.set_ylabel(label)
        ax.legend()
    fig.suptitle(f"Tree generalization ({feature_set})")
    _save(fig, f"tree_overfitting_{feature_set}.png")


def save_importance_plot(
    pairs: list[tuple[str, float]],
    title: str,
    xlabel: str,
    filename: str,
    reference: float | None = None,
    errors: list | None = None,
) -> None:
    """Signed horizontal bars. ``errors`` are standard deviations or [low, high] intervals."""
    if not pairs:
        return
    labels = [name[:40] for name, _ in pairs][::-1]
    values = np.array([value for _, value in pairs][::-1])
    xerr = None
    if errors is not None:
        errors = errors[::-1]
        if np.ndim(errors[0]) == 1:
            xerr = np.abs(np.array(errors).T - values)
        else:
            xerr = np.array(errors)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, xerr=xerr, capsize=2,
            color=[POSITIVE if v >= 0 else NEGATIVE for v in values])
    ax.axvline(0, color="black", linewidth=0.6)
    if reference is not None:
        ax.axvline(reference, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save(fig, filename)


def save_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray, title: str, filename: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_xlabel("Predicted high emitter")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, filename)


def save_roc_overlay(curves: list[tuple[str, np.ndarray, np.ndarray]], feature_set: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, y_true, y_score in curves:
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves (test) — {feature_set}")
    ax.legend(fontsize=8)
    _save(fig, f"classification_roc_{feature_set}.png")


def save_kmeans_plot(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float],
    chosen_k: int,
    title: str = "K-means on company averages",
    filename: str = "kmeans_elbow.png",
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(k_values, inertias, marker="o")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow")
    ax2.plot(k_values, silhouettes, marker="o", color="#e67e22")
    ax2.axvline(chosen_k, color="k", linestyle="--", linewidth=0.8, label=f"chosen k={chosen_k}")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Mean silhouette")
    ax2.set_title("Silhouette")
    ax2.legend()
    fig.suptitle(title)
    _save(fig, filename)


def save_driver_weights(weights: dict) -> None:
    """Plot the three largest absolute standardized slopes in each sector fit."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
    for ax, (sector, coefficients) in zip(axes.flat, sorted(weights.items())):
        top = list(coefficients.items())[:3][::-1]
        names = [name.replace("_", " ") for name, _ in top]
        values = [value for _, value in top]
        ax.barh(names, values, color=[POSITIVE if v > 0 else NEGATIVE for v in values])
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(sector, loc="left")
    for ax in axes.flat[len(weights):]:
        ax.set_visible(False)
    fig.suptitle("Largest learned slopes in the synthetic driver-recovery experiment")
    fig.supxlabel("Change in fitted log intensity per training-sector standard deviation")
    _save(fig, "feature_weights_sector_drivers.png")
