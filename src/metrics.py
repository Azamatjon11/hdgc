from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)


METRICS_FIELDS = [
    "method",
    "dataset",
    "iteration",
    "split",
    "include_noise",
    "non_noise_only",
    "acc",
    "nmi",
    "ari",
    "ami",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "discovered_k",
    "noise_ratio",
    "clustered_samples",
    "noise_samples",
    "mean_probability",
    "median_probability",
    "mean_outlier_score",
    "stable_core_samples",
    "stable_core_fraction",
    "label_flip_rate",
    "contrastive_enabled",
    "outlier_recall",
    "outlier_precision",
    "outlier_f1",
    "inlier_rejection_rate",
    "inlier_clustered_rate",
    "outlier_absorption_rate",
    "noise_true_outlier_fraction",
    "discovered_k_excluding_noise",
    "tiny_cluster_count",
    "inlier_acc_include_noise",
    "inlier_nmi_include_noise",
    "inlier_ari_include_noise",
    "inlier_acc_clustered_only",
    "inlier_nmi_clustered_only",
    "inlier_ari_clustered_only",
    "outlier_auroc_score",
    "outlier_auprc_score",
    "probability_auroc",
]


def _nan() -> float:
    return float("nan")


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Clustering accuracy using Hungarian matching."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0 or y_pred.size == 0:
        return _nan()

    pred_values = np.unique(y_pred)
    true_values = np.unique(y_true)
    confusion = np.zeros((len(pred_values), len(true_values)), dtype=np.int64)
    pred_index = {label: i for i, label in enumerate(pred_values)}
    true_index = {label: i for i, label in enumerate(true_values)}
    for pred, true in zip(y_pred, y_true):
        confusion[pred_index[pred], true_index[true]] += 1

    row_ind, col_ind = linear_sum_assignment(-confusion)
    return float(confusion[row_ind, col_ind].sum() / y_true.size)


def external_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """ACC/NMI/ARI/AMI with safe empty-input handling."""
    if len(y_true) == 0:
        return {"acc": _nan(), "nmi": _nan(), "ari": _nan(), "ami": _nan()}
    return {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "ami": float(adjusted_mutual_info_score(y_true, y_pred)),
    }


def _sample_internal_inputs(
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    if len(labels) <= max_samples:
        return embeddings, labels
    rng = np.random.default_rng(42)
    indices = np.sort(rng.choice(len(labels), size=max_samples, replace=False))
    return embeddings[indices], labels[indices]


def internal_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Silhouette, Davies-Bouldin, and Calinski-Harabasz when defined."""
    if embeddings is None or len(labels) < 3:
        return {"silhouette": _nan(), "davies_bouldin": _nan(), "calinski_harabasz": _nan()}

    embeddings, labels = _sample_internal_inputs(embeddings, labels)

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return {"silhouette": _nan(), "davies_bouldin": _nan(), "calinski_harabasz": _nan()}

    try:
        silhouette = float(silhouette_score(embeddings, labels))
    except Exception:
        silhouette = _nan()
    try:
        davies_bouldin = float(davies_bouldin_score(embeddings, labels))
    except Exception:
        davies_bouldin = _nan()
    try:
        calinski_harabasz = float(calinski_harabasz_score(embeddings, labels))
    except Exception:
        calinski_harabasz = _nan()

    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": calinski_harabasz,
    }


def summarize_probabilities(
    probabilities: np.ndarray | None,
    outlier_scores: np.ndarray | None,
    mask: np.ndarray,
) -> dict[str, float]:
    if probabilities is None or probabilities.size == 0 or not mask.any():
        mean_probability = _nan()
        median_probability = _nan()
    else:
        mean_probability = float(np.mean(probabilities[mask]))
        median_probability = float(np.median(probabilities[mask]))

    if outlier_scores is None or outlier_scores.size == 0 or not mask.any():
        mean_outlier_score = _nan()
    else:
        mean_outlier_score = float(np.mean(outlier_scores[mask]))

    return {
        "mean_probability": mean_probability,
        "median_probability": median_probability,
        "mean_outlier_score": mean_outlier_score,
    }


def _safe_binary_score(
    y_true_binary: np.ndarray,
    score: np.ndarray | None,
    scorer: Any,
) -> float:
    if score is None:
        return _nan()
    y_true_binary = np.asarray(y_true_binary, dtype=np.int64)
    score = np.asarray(score, dtype=float)
    if y_true_binary.size == 0 or score.size != y_true_binary.size:
        return _nan()
    if len(np.unique(y_true_binary)) < 2:
        return _nan()
    try:
        return float(scorer(y_true_binary, score))
    except Exception:
        return _nan()


def outlier_evaluation_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_outlier: np.ndarray,
    probabilities: np.ndarray | None = None,
    outlier_scores: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_is_outlier = np.asarray(is_outlier).astype(bool)
    if y_pred.size == 0 or true_is_outlier.size != y_pred.size:
        return {}

    pred_is_outlier = y_pred == -1
    true_outlier_count = int(true_is_outlier.sum())
    predicted_noise_count = int(pred_is_outlier.sum())
    true_noise_count = int(np.sum(true_is_outlier & pred_is_outlier))
    inlier_mask = ~true_is_outlier
    inlier_count = int(inlier_mask.sum())

    outlier_recall = (
        float(true_noise_count / true_outlier_count)
        if true_outlier_count
        else _nan()
    )
    outlier_precision = (
        float(true_noise_count / predicted_noise_count)
        if predicted_noise_count
        else _nan()
    )
    outlier_f1 = (
        float(2.0 * outlier_precision * outlier_recall / (outlier_precision + outlier_recall))
        if np.isfinite(outlier_precision)
        and np.isfinite(outlier_recall)
        and (outlier_precision + outlier_recall) > 0.0
        else _nan()
    )
    inlier_rejected = int(np.sum(inlier_mask & pred_is_outlier))
    inlier_rejection_rate = float(inlier_rejected / inlier_count) if inlier_count else _nan()
    inlier_clustered_rate = (
        float(np.sum(inlier_mask & ~pred_is_outlier) / inlier_count)
        if inlier_count
        else _nan()
    )
    outlier_absorption_rate = (
        float(np.sum(true_is_outlier & ~pred_is_outlier) / true_outlier_count)
        if true_outlier_count
        else _nan()
    )

    non_noise = y_pred != -1
    discovered_k = int(len(np.unique(y_pred[non_noise]))) if non_noise.any() else 0
    tiny_threshold = max(1.0, 0.01 * float(y_pred.size))
    tiny_cluster_count = int(
        sum(int(np.sum(y_pred == label)) < tiny_threshold for label in np.unique(y_pred[non_noise]))
    )

    inlier_include = external_metrics(y_true[inlier_mask], y_pred[inlier_mask])
    clustered_inlier_mask = inlier_mask & non_noise
    inlier_clustered = external_metrics(y_true[clustered_inlier_mask], y_pred[clustered_inlier_mask])

    return {
        "outlier_recall": outlier_recall,
        "outlier_precision": outlier_precision,
        "outlier_f1": outlier_f1,
        "inlier_rejection_rate": inlier_rejection_rate,
        "inlier_clustered_rate": inlier_clustered_rate,
        "outlier_absorption_rate": outlier_absorption_rate,
        "noise_true_outlier_fraction": outlier_precision,
        "discovered_k_excluding_noise": discovered_k,
        "tiny_cluster_count": tiny_cluster_count,
        "inlier_acc_include_noise": inlier_include["acc"],
        "inlier_nmi_include_noise": inlier_include["nmi"],
        "inlier_ari_include_noise": inlier_include["ari"],
        "inlier_acc_clustered_only": inlier_clustered["acc"],
        "inlier_nmi_clustered_only": inlier_clustered["nmi"],
        "inlier_ari_clustered_only": inlier_clustered["ari"],
        "outlier_auroc_score": _safe_binary_score(true_is_outlier, outlier_scores, roc_auc_score),
        "outlier_auprc_score": _safe_binary_score(true_is_outlier, outlier_scores, average_precision_score),
        "probability_auroc": _safe_binary_score(
            true_is_outlier,
            None if probabilities is None else 1.0 - np.asarray(probabilities, dtype=float),
            roc_auc_score,
        ),
    }


def metric_row(
    *,
    method: str,
    dataset: str,
    iteration: int,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embeddings: np.ndarray,
    include_noise: bool,
    probabilities: np.ndarray | None = None,
    outlier_scores: np.ndarray | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one metrics.csv row for one clustering view."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if include_noise:
        mask = np.ones_like(y_pred, dtype=bool)
    else:
        mask = y_pred != -1

    labels_view = y_pred[mask]
    y_true_view = y_true[mask]
    emb_view = embeddings[mask]
    non_noise = labels_view != -1

    external = external_metrics(y_true_view, labels_view)
    internal = internal_metrics(emb_view, labels_view)
    prob_summary = summarize_probabilities(probabilities, outlier_scores, mask)
    discovered_k = int(len(np.unique(labels_view[non_noise]))) if labels_view.size else 0
    noise_samples = int(np.sum(labels_view == -1))
    clustered_samples = int(np.sum(non_noise))
    noise_ratio = float(noise_samples / labels_view.size) if labels_view.size else _nan()

    row = {
        "method": method,
        "dataset": dataset,
        "iteration": iteration,
        "split": split,
        "include_noise": bool(include_noise),
        "non_noise_only": bool(not include_noise),
        **external,
        **internal,
        "discovered_k": discovered_k,
        "noise_ratio": noise_ratio,
        "clustered_samples": clustered_samples,
        "noise_samples": noise_samples,
        **prob_summary,
    }
    if extra_metrics:
        row.update(extra_metrics)
    return row


def metric_rows_for_clustering(
    *,
    method: str,
    dataset: str,
    iteration: int,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embeddings: np.ndarray,
    probabilities: np.ndarray | None = None,
    outlier_scores: np.ndarray | None = None,
    has_noise: bool = False,
    is_outlier: np.ndarray | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return metrics rows, adding non-noise-only view for HDBSCAN-style labels."""
    combined_extra = dict(extra_metrics or {})
    if is_outlier is not None:
        combined_extra.update(
            outlier_evaluation_metrics(
                y_true=y_true,
                y_pred=y_pred,
                is_outlier=is_outlier,
                probabilities=probabilities,
                outlier_scores=outlier_scores,
            )
        )
    rows = [
        metric_row(
            method=method,
            dataset=dataset,
            iteration=iteration,
            split=split,
            y_true=y_true,
            y_pred=y_pred,
            embeddings=embeddings,
            include_noise=True,
            probabilities=probabilities,
            outlier_scores=outlier_scores,
            extra_metrics=combined_extra,
        )
    ]
    if has_noise:
        rows.append(
            metric_row(
                method=method,
                dataset=dataset,
                iteration=iteration,
                split=split,
                y_true=y_true,
                y_pred=y_pred,
                embeddings=embeddings,
                include_noise=False,
                probabilities=probabilities,
                outlier_scores=outlier_scores,
                extra_metrics=combined_extra,
            )
        )
    return rows
