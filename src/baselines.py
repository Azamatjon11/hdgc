from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from tqdm import tqdm

from .hdbscan_teacher import HDBSCANResult, run_hdbscan_teacher
from .metrics import metric_rows_for_clustering


def collect_flat_images(eval_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Collect flattened images and labels in dataset-index order."""
    index_batches: list[np.ndarray] = []
    image_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    for images, labels, indices in tqdm(eval_loader, desc="Collect pixels", leave=False):
        index_batches.append(indices.cpu().numpy())
        image_batches.append(images.view(images.shape[0], -1).cpu().numpy())
        label_batches.append(labels.cpu().numpy())
    indices_np = np.concatenate(index_batches)
    order = np.argsort(indices_np)
    return np.concatenate(image_batches)[order], np.concatenate(label_batches)[order]


def run_kmeans(
    features: np.ndarray,
    true_k: int,
    *,
    seed: int,
) -> np.ndarray:
    """Run KMeans with true K for baseline comparison only."""
    model = KMeans(n_clusters=true_k, n_init=10, random_state=seed)
    return model.fit_predict(features)


def raw_pixels_kmeans_rows(
    eval_loader: DataLoader,
    y_true: np.ndarray,
    *,
    dataset: str,
    true_k: int,
    seed: int,
    is_outlier: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pixels, _ = collect_flat_images(eval_loader)
    labels = run_kmeans(pixels, true_k, seed=seed)
    return metric_rows_for_clustering(
        method="raw_pixels_kmeans_true_k",
        dataset=dataset,
        iteration=0,
        split="train",
        y_true=y_true,
        y_pred=labels,
        embeddings=pixels,
        has_noise=False,
        is_outlier=is_outlier,
    )


def embedding_kmeans_rows(
    embeddings: np.ndarray,
    y_true: np.ndarray,
    *,
    dataset: str,
    true_k: int,
    seed: int,
    is_outlier: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    labels = run_kmeans(embeddings, true_k, seed=seed)
    return metric_rows_for_clustering(
        method="ae_embeddings_kmeans_true_k",
        dataset=dataset,
        iteration=0,
        split="train",
        y_true=y_true,
        y_pred=labels,
        embeddings=embeddings,
        has_noise=False,
        is_outlier=is_outlier,
    )


def ae_hdbscan_rows(
    embeddings: np.ndarray,
    y_true: np.ndarray,
    hdbscan_result: HDBSCANResult,
    *,
    dataset: str,
    is_outlier: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    return metric_rows_for_clustering(
        method="ae_embeddings_hdbscan",
        dataset=dataset,
        iteration=0,
        split="train",
        y_true=y_true,
        y_pred=hdbscan_result.labels,
        embeddings=embeddings,
        probabilities=hdbscan_result.probabilities,
        outlier_scores=hdbscan_result.outlier_scores,
        has_noise=True,
        is_outlier=is_outlier,
    )


def pca_pixels_hdbscan_rows(
    eval_loader: DataLoader,
    y_true: np.ndarray,
    hdbscan_config: dict[str, Any],
    *,
    dataset: str,
    iteration: int = 0,
    seed: int = 42,
    is_outlier: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], HDBSCANResult]:
    pixels, _ = collect_flat_images(eval_loader)
    features = PCA(n_components=32, random_state=seed).fit_transform(pixels)
    result = run_hdbscan_teacher(
        features,
        hdbscan_config,
        method="pca_pixels_hdbscan",
        iteration=iteration,
    )
    rows = metric_rows_for_clustering(
        method="pca_pixels_hdbscan",
        dataset=dataset,
        iteration=iteration,
        split="train",
        y_true=y_true,
        y_pred=result.labels,
        embeddings=features,
        probabilities=result.probabilities,
        outlier_scores=result.outlier_scores,
        has_noise=True,
        is_outlier=is_outlier,
    )
    return rows, result
