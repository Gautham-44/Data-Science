"""
model.py
--------
K-Means clustering with elbow method, silhouette evaluation, and plotting.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import Tuple, List


def find_optimal_k(
    X: np.ndarray,
    k_range: range | None = None,
    save_dir: str = "outputs",
) -> Tuple[int, dict]:
    """
    Determine the optimal number of clusters using the Elbow Method
    and Silhouette Scores.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.
    k_range : range | None
        Range of k values to evaluate. Defaults to range(2, 11).
    save_dir : str
        Directory to save the elbow plot.

    Returns
    -------
    (int, dict)
        Best k (max silhouette) and a dict of
        {"inertias": [...], "silhouettes": [...], "k_values": [...]}.
    """
    if k_range is None:
        k_range = range(2, 11)

    os.makedirs(save_dir, exist_ok=True)

    inertias: List[float] = []
    silhouettes: List[float] = []
    k_values = list(k_range)

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil = silhouette_score(X, labels, sample_size=10000, random_state=42) if len(X) > 10000 else silhouette_score(X, labels)
        silhouettes.append(sil)
        print(f"  k={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

    best_k = k_values[int(np.argmax(silhouettes))]
    print(f"[model] Best k by silhouette: {best_k}")

    # ── Plot: Elbow + Silhouette ───────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(k_values, inertias, "o-", color="#E63946", linewidth=2, markersize=7)
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow Method", fontsize=13, fontweight="bold")
    ax1.set_xticks(k_values)

    ax2.plot(k_values, silhouettes, "s-", color="#457B9D", linewidth=2, markersize=7)
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Analysis", fontsize=13, fontweight="bold")
    ax2.set_xticks(k_values)
    ax2.axvline(best_k, color="#2A9D8F", linestyle="--", alpha=0.7, label=f"Best k = {best_k}")
    ax2.legend()

    fig.suptitle("Optimal Cluster Selection", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(save_dir, "elbow_silhouette.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[model] Saved → {path}")

    return best_k, {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
    }


def train_kmeans(
    X: np.ndarray,
    k: int,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray]:
    """
    Fit a K-Means model and return the model + cluster labels.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.
    k : int
        Number of clusters.

    Returns
    -------
    (KMeans, np.ndarray)
        Fitted KMeans model and array of cluster labels.
    """
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10, max_iter=300)
    labels = model.fit_predict(X)
    print(f"[model] KMeans(k={k}) trained. Cluster sizes: "
          f"{dict(zip(*np.unique(labels, return_counts=True)))}")
    return model, labels


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the Silhouette Score for a clustering result.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.
    labels : np.ndarray
        Cluster labels.

    Returns
    -------
    float
        Silhouette score in [-1, 1].
    """
    score = silhouette_score(X, labels, sample_size=10000, random_state=42) if len(X) > 10000 else silhouette_score(X, labels)
    print(f"[model] Silhouette Score: {score:.4f}")
    return score


def plot_clusters_2d(
    df: pd.DataFrame,
    labels: np.ndarray,
    x_col: str = "energy",
    y_col: str = "danceability",
    save_dir: str = "outputs",
) -> str:
    """
    Scatter plot of two features colored by cluster assignment.

    Returns
    -------
    str
        Path to saved plot.
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "clusters_2d.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        df[x_col], df[y_col],
        c=labels, cmap="Set2", alpha=0.65, edgecolors="w", s=35,
    )
    legend = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
    ax.add_artist(legend)
    ax.set_xlabel(x_col.capitalize())
    ax.set_ylabel(y_col.capitalize())
    ax.set_title(f"K-Means Clusters — {x_col.capitalize()} vs {y_col.capitalize()}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[model] Saved → {path}")
    return path
