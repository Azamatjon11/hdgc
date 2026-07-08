from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _sample_indices(n: int, debug: bool) -> np.ndarray:
    max_points = 2000 if debug else 10000
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(42)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def reduce_to_2d(embeddings: np.ndarray, reducer: str = "umap", debug: bool = False) -> np.ndarray:
    """Reduce embeddings to 2D with UMAP when available, otherwise t-SNE."""
    if embeddings.shape[0] < 2:
        raise ValueError("Need at least two samples for 2D visualization.")

    reducer = reducer.lower()
    if reducer == "umap":
        try:
            import umap

            n_neighbors = min(15, max(2, embeddings.shape[0] - 1))
            return umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                random_state=42,
            ).fit_transform(embeddings)
        except Exception as exc:
            logging.getLogger("hdgc").warning("UMAP failed or is unavailable; falling back to t-SNE: %s", exc)

    from sklearn.manifold import TSNE

    perplexity = max(1, min(30, embeddings.shape[0] - 1))
    return TSNE(
        n_components=2,
        init="random",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=42,
    ).fit_transform(embeddings)


def _save_scatter(coords: np.ndarray, colors: np.ndarray, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=colors, s=5, cmap="tab20", alpha=0.85)
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.colorbar(scatter, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _save_hist(values: np.ndarray, title: str, xlabel: str, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(values, bins=40, color="#4169E1", alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _save_cluster_sizes(cluster_sizes: dict[int, int], path: Path) -> None:
    labels = list(cluster_sizes.keys())
    sizes = list(cluster_sizes.values())
    plt.figure(figsize=(8, 4))
    plt.bar([str(label) for label in labels], sizes, color="#2E8B57")
    plt.title("HDBSCAN cluster sizes")
    plt.xlabel("cluster")
    plt.ylabel("samples")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_iteration_figures(
    *,
    run_dirs: dict[str, Path],
    embeddings: np.ndarray,
    labels: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    outlier_scores: np.ndarray,
    cluster_sizes: dict[int, int],
    iteration: int,
    reducer: str,
    debug: bool,
) -> None:
    """Save the required per-iteration plots, logging warnings on failure."""
    logger = logging.getLogger("hdgc")
    figures_dir = run_dirs["figures"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    try:
        sample_idx = _sample_indices(embeddings.shape[0], debug)
        coords = reduce_to_2d(embeddings[sample_idx], reducer=reducer, debug=debug)
        _save_scatter(
            coords,
            labels[sample_idx],
            f"Iteration {iteration}: HDBSCAN labels",
            figures_dir / f"iter_{iteration}_hdbscan_labels.png",
        )
        _save_scatter(
            coords,
            y_true[sample_idx],
            f"Iteration {iteration}: ground-truth labels",
            figures_dir / f"iter_{iteration}_ground_truth.png",
        )
    except Exception as exc:
        logger.warning("Skipping 2D embedding figures for iteration %s: %s", iteration, exc)

    try:
        _save_hist(
            probabilities,
            f"Iteration {iteration}: HDBSCAN probabilities",
            "probability",
            figures_dir / f"iter_{iteration}_probability_hist.png",
        )
    except Exception as exc:
        logger.warning("Skipping probability histogram for iteration %s: %s", iteration, exc)

    try:
        _save_hist(
            outlier_scores,
            f"Iteration {iteration}: HDBSCAN outlier scores",
            "outlier score",
            figures_dir / f"iter_{iteration}_outlier_score_hist.png",
        )
    except Exception as exc:
        logger.warning("Skipping outlier score histogram for iteration %s: %s", iteration, exc)

    try:
        _save_cluster_sizes(cluster_sizes, figures_dir / f"iter_{iteration}_cluster_sizes.png")
    except Exception as exc:
        logger.warning("Skipping cluster size bar plot for iteration %s: %s", iteration, exc)


def save_training_curve(metrics_csv: str | Path, figures_dir: str | Path) -> None:
    """Save training curve plot from metrics.csv."""
    logger = logging.getLogger("hdgc")
    try:
        import pandas as pd

        metrics_path = Path(metrics_csv)
        if not metrics_path.exists():
            return
        df = pd.read_csv(metrics_path)
        if df.empty or "method" not in df:
            return
        include_noise = df["include_noise"].astype(str).str.lower().isin(["true", "1"])
        hdgc = df[(df["method"] == "hdgc") & include_noise].sort_values("iteration")
        if hdgc.empty:
            return

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        series = [
            ("nmi", "NMI"),
            ("ari", "ARI"),
            ("discovered_k", "discovered K"),
            ("noise_ratio", "noise ratio"),
        ]
        for ax, (column, title) in zip(axes.ravel(), series):
            ax.plot(hdgc["iteration"], hdgc[column], marker="o")
            ax.set_title(title)
            ax.set_xlabel("outer iteration")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = Path(figures_dir) / "training_curve.png"
        plt.savefig(output_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning("Skipping training curve plot: %s", exc)
