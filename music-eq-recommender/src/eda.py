"""
eda.py
------
Exploratory Data Analysis — generate and save publication-quality plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# ── Global style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="viridis", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})


def plot_genre_distribution(df: pd.DataFrame, save_dir: str = "outputs") -> str:
    """Bar chart of genre counts."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "genre_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    genre_counts = df["genre"].value_counts().head(20).sort_values(ascending=True)
    colors = sns.color_palette("magma", n_colors=len(genre_counts))
    genre_counts.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("Number of Tracks")
    ax.set_ylabel("Genre")
    ax.set_title("Genre Distribution", fontsize=14, fontweight="bold")
    for i, v in enumerate(genre_counts):
        ax.text(v + 2, i, str(v), va="center", fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    print(f"[eda] Saved → {path}")
    return path


def plot_feature_histograms(
    df: pd.DataFrame,
    features: list[str] | None = None,
    save_dir: str = "outputs",
) -> str:
    """Histograms for selected audio features."""
    if features is None:
        features = ["energy", "danceability", "tempo"]

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "feature_histograms.png")

    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4))
    if len(features) == 1:
        axes = [axes]

    palette = sns.color_palette("rocket", n_colors=len(features))
    for ax, feat, color in zip(axes, features, palette):
        ax.hist(df[feat].dropna(), bins=30, color=color, edgecolor="white", alpha=0.85)
        ax.set_title(feat.capitalize(), fontsize=12, fontweight="bold")
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")

    fig.suptitle("Audio Feature Distributions", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[eda] Saved → {path}")
    return path


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: str = "outputs") -> str:
    """Correlation heatmap of all numerical features."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "correlation_heatmap.png")

    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        linewidths=0.5, ax=ax, vmin=-1, vmax=1,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[eda] Saved → {path}")
    return path


def plot_energy_vs_danceability(
    df: pd.DataFrame,
    cluster_labels: np.ndarray | None = None,
    save_dir: str = "outputs",
) -> str:
    """Scatter plot of energy vs danceability, optionally colored by cluster."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "energy_vs_danceability.png")

    fig, ax = plt.subplots(figsize=(8, 6))

    if cluster_labels is not None:
        scatter = ax.scatter(
            df["energy"], df["danceability"],
            c=cluster_labels, cmap="Set2", alpha=0.6, edgecolors="w", s=30,
        )
        legend = ax.legend(
            *scatter.legend_elements(), title="Cluster", loc="upper right",
        )
        ax.add_artist(legend)
    else:
        ax.scatter(
            df["energy"], df["danceability"],
            alpha=0.5, edgecolors="w", s=30, color="steelblue",
        )

    ax.set_xlabel("Energy")
    ax.set_ylabel("Danceability")
    ax.set_title("Energy vs Danceability", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[eda] Saved → {path}")
    return path


def run_full_eda(
    df: pd.DataFrame,
    df_scaled: pd.DataFrame | None = None,
    cluster_labels: np.ndarray | None = None,
    save_dir: str = "outputs",
) -> list[str]:
    """
    Run the complete EDA pipeline and return paths to all saved plots.

    Parameters
    ----------
    df : pd.DataFrame
        Original (unscaled) data.
    df_scaled : pd.DataFrame | None
        Scaled data (used for scatter if provided).
    cluster_labels : np.ndarray | None
        Cluster labels for coloring scatter.
    save_dir : str
        Directory to save plots.

    Returns
    -------
    list[str]
        Paths to all saved plot files.
    """
    paths = []
    paths.append(plot_genre_distribution(df, save_dir))
    paths.append(plot_feature_histograms(df, save_dir=save_dir))
    paths.append(plot_correlation_heatmap(df, save_dir=save_dir))

    scatter_df = df_scaled if df_scaled is not None else df
    paths.append(plot_energy_vs_danceability(scatter_df, cluster_labels, save_dir))

    print(f"[eda] Full EDA complete — {len(paths)} plots saved to {save_dir}/")
    return paths
