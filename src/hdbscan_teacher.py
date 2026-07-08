from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score


HDBSCAN_TRIAL_FIELDS = [
    "method",
    "iteration",
    "min_cluster_size",
    "min_samples",
    "metric",
    "cluster_selection_method",
    "score_name",
    "score",
    "discovered_k",
    "noise_ratio",
    "selected_fraction",
    "status",
]


@dataclass
class HDBSCANResult:
    labels: np.ndarray
    probabilities: np.ndarray
    outlier_scores: np.ndarray
    discovered_k: int
    noise_ratio: float
    cluster_sizes: dict[int, int]
    selected_mask: np.ndarray
    pseudo_labels: np.ndarray
    selected_fraction: float
    trials: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ClusterStabilityResult:
    iteration: int
    previous_iteration: int
    stable_core_mask: np.ndarray
    stable_mask: np.ndarray
    comparable_mask: np.ndarray
    mapping: dict[int, int]
    comparable_samples: int
    stable_samples: int
    stable_core_samples: int
    stable_fraction: float
    stable_core_fraction: float
    stable_fraction_current_non_noise: float
    stable_core_fraction_current_non_noise: float
    label_flip_rate: float
    matched_cluster_count: int
    total_overlap: int
    contrastive_enabled: bool = False
    contrastive_skip_reason: str = ""

    def to_stats_dict(self) -> dict[str, Any]:
        """JSON-friendly stability summary."""

        def finite_or_none(value: float) -> float | None:
            return float(value) if np.isfinite(value) else None

        return {
            "iteration": int(self.iteration),
            "previous_iteration": int(self.previous_iteration),
            "comparable_samples": int(self.comparable_samples),
            "stable_samples": int(self.stable_samples),
            "stable_core_samples": int(self.stable_core_samples),
            "stable_fraction": finite_or_none(self.stable_fraction),
            "stable_core_fraction": finite_or_none(self.stable_core_fraction),
            "stable_fraction_current_non_noise": finite_or_none(self.stable_fraction_current_non_noise),
            "stable_core_fraction_current_non_noise": finite_or_none(
                self.stable_core_fraction_current_non_noise
            ),
            "label_flip_rate": finite_or_none(self.label_flip_rate),
            "matched_cluster_count": int(self.matched_cluster_count),
            "total_overlap": int(self.total_overlap),
            "mapping": {str(k): int(v) for k, v in self.mapping.items()},
            "matched_cluster_pairs": [
                {"previous_cluster": int(k), "current_cluster": int(v)}
                for k, v in self.mapping.items()
            ],
            "contrastive_enabled": bool(self.contrastive_enabled),
            "contrastive_skip_reason": self.contrastive_skip_reason,
        }


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


def _cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    return {
        int(label): int(np.sum(labels == label))
        for label in sorted(np.unique(labels))
        if int(label) != -1
    }


def _reindex_labels(labels: np.ndarray) -> np.ndarray:
    pseudo = np.full_like(labels, fill_value=-1, dtype=np.int64)
    non_noise_labels = sorted(int(label) for label in np.unique(labels) if int(label) != -1)
    mapping = {label: idx for idx, label in enumerate(non_noise_labels)}
    for old_label, new_label in mapping.items():
        pseudo[labels == old_label] = new_label
    return pseudo


def match_clusters_by_overlap(
    previous_labels: np.ndarray,
    current_labels: np.ndarray,
) -> tuple[dict[int, int], int]:
    """Match previous cluster IDs to current IDs by maximum sample overlap."""
    previous_labels = np.asarray(previous_labels, dtype=np.int64)
    current_labels = np.asarray(current_labels, dtype=np.int64)
    comparable = (previous_labels != -1) & (current_labels != -1)

    previous_clusters = sorted(int(label) for label in np.unique(previous_labels[comparable]))
    current_clusters = sorted(int(label) for label in np.unique(current_labels[comparable]))
    if not previous_clusters or not current_clusters:
        return {}, 0

    previous_index = {label: idx for idx, label in enumerate(previous_clusters)}
    current_index = {label: idx for idx, label in enumerate(current_clusters)}
    overlap = np.zeros((len(previous_clusters), len(current_clusters)), dtype=np.int64)
    for previous_label, current_label in zip(previous_labels[comparable], current_labels[comparable]):
        overlap[previous_index[int(previous_label)], current_index[int(current_label)]] += 1

    if overlap.size == 0 or int(overlap.max()) == 0:
        return {}, 0

    row_ind, col_ind = linear_sum_assignment(-overlap)
    mapping: dict[int, int] = {}
    total_overlap = 0
    for row, col in zip(row_ind, col_ind):
        pair_overlap = int(overlap[row, col])
        if pair_overlap <= 0:
            continue
        mapping[int(previous_clusters[row])] = int(current_clusters[col])
        total_overlap += pair_overlap
    return mapping, total_overlap


def build_cluster_stability(
    previous: HDBSCANResult,
    current: HDBSCANResult,
    *,
    iteration: int,
    previous_iteration: int,
    contrastive_confidence_threshold: float,
    require_previous_confidence: bool,
) -> ClusterStabilityResult:
    """Build stable-core masks from consecutive HDBSCAN pseudo-labels.

    Ground-truth labels are intentionally not used here. Stability is defined
    only by HDBSCAN membership, confidence, and matched cluster continuity.
    """
    previous_labels = np.asarray(previous.pseudo_labels, dtype=np.int64)
    current_labels = np.asarray(current.pseudo_labels, dtype=np.int64)
    n_samples = int(current_labels.shape[0])
    if previous_labels.shape[0] != n_samples:
        raise ValueError("Previous and current HDBSCAN results must have the same number of samples.")

    comparable_mask = (previous_labels != -1) & (current_labels != -1)
    comparable_samples = int(comparable_mask.sum())
    current_non_noise_samples = int(np.sum(current_labels != -1))
    mapping, total_overlap = match_clusters_by_overlap(previous_labels, current_labels)

    mapped_previous = np.full(n_samples, -1, dtype=np.int64)
    for previous_label, current_label in mapping.items():
        mapped_previous[previous_labels == previous_label] = current_label

    stable_mask = comparable_mask & (mapped_previous == current_labels)
    stable_samples = int(stable_mask.sum())

    current_probabilities = np.asarray(current.probabilities, dtype=float)
    previous_probabilities = np.asarray(previous.probabilities, dtype=float)
    stable_core_mask = stable_mask & (current_probabilities >= contrastive_confidence_threshold)
    if require_previous_confidence:
        stable_core_mask = stable_core_mask & (
            previous_probabilities >= contrastive_confidence_threshold
        )
    stable_core_samples = int(stable_core_mask.sum())

    stable_fraction = float(stable_samples / n_samples) if n_samples else float("nan")
    stable_core_fraction = float(stable_core_samples / n_samples) if n_samples else float("nan")
    stable_fraction_current_non_noise = (
        float(stable_samples / current_non_noise_samples)
        if current_non_noise_samples
        else float("nan")
    )
    stable_core_fraction_current_non_noise = (
        float(stable_core_samples / current_non_noise_samples)
        if current_non_noise_samples
        else float("nan")
    )
    label_flip_rate = (
        float(1.0 - stable_samples / comparable_samples)
        if comparable_samples
        else float("nan")
    )

    return ClusterStabilityResult(
        iteration=iteration,
        previous_iteration=previous_iteration,
        stable_core_mask=stable_core_mask.astype(bool),
        stable_mask=stable_mask.astype(bool),
        comparable_mask=comparable_mask.astype(bool),
        mapping=mapping,
        comparable_samples=comparable_samples,
        stable_samples=stable_samples,
        stable_core_samples=stable_core_samples,
        stable_fraction=stable_fraction,
        stable_core_fraction=stable_core_fraction,
        stable_fraction_current_non_noise=stable_fraction_current_non_noise,
        stable_core_fraction_current_non_noise=stable_core_fraction_current_non_noise,
        label_flip_rate=label_flip_rate,
        matched_cluster_count=len(mapping),
        total_overlap=total_overlap,
    )


def _build_result(
    clusterer: Any,
    labels: np.ndarray,
    confidence_threshold: float,
    trials: list[dict[str, Any]] | None = None,
) -> HDBSCANResult:
    probabilities = np.asarray(getattr(clusterer, "probabilities_", np.zeros_like(labels, dtype=float)))
    outlier_scores = np.asarray(getattr(clusterer, "outlier_scores_", np.zeros_like(labels, dtype=float)))
    non_noise = labels != -1
    discovered_k = int(len(np.unique(labels[non_noise]))) if non_noise.any() else 0
    selected_mask = non_noise & (probabilities >= confidence_threshold)
    pseudo_labels = _reindex_labels(labels)
    noise_ratio = float(np.mean(labels == -1)) if labels.size else float("nan")
    selected_fraction = float(np.mean(selected_mask)) if selected_mask.size else 0.0
    return HDBSCANResult(
        labels=labels.astype(np.int64),
        probabilities=probabilities.astype(float),
        outlier_scores=outlier_scores.astype(float),
        discovered_k=discovered_k,
        noise_ratio=noise_ratio,
        cluster_sizes=_cluster_sizes(labels),
        selected_mask=selected_mask,
        pseudo_labels=pseudo_labels,
        selected_fraction=selected_fraction,
        trials=trials or [],
    )


def _all_noise_result(
    n_samples: int,
    confidence_threshold: float,
    trials: list[dict[str, Any]] | None = None,
) -> HDBSCANResult:
    class AllNoiseClusterer:
        pass

    clusterer = AllNoiseClusterer()
    clusterer.probabilities_ = np.zeros(n_samples, dtype=float)
    clusterer.outlier_scores_ = np.ones(n_samples, dtype=float)
    labels = np.full(n_samples, -1, dtype=np.int64)
    return _build_result(clusterer, labels, confidence_threshold, trials)


def _score_clustering(embeddings: np.ndarray, labels: np.ndarray, metric: str) -> tuple[float, str]:
    non_noise = labels != -1
    if np.sum(non_noise) < 3 or len(np.unique(labels[non_noise])) < 2:
        return float("-inf"), "invalid"

    try:
        from hdbscan.validity import validity_index

        score = float(validity_index(embeddings.astype(np.float64), labels, metric=metric))
        if np.isfinite(score):
            return score, "dbcv"
    except Exception:
        pass

    try:
        score = float(silhouette_score(embeddings[non_noise], labels[non_noise], metric=metric))
        if np.isfinite(score):
            return score, "silhouette_non_noise"
    except Exception:
        pass
    return float("-inf"), "invalid"


def _fit_hdbscan(embeddings: np.ndarray, params: dict[str, Any]) -> Any:
    try:
        import hdbscan
    except ImportError as exc:
        raise ImportError(
            "The hdbscan package is required. Install dependencies inside .venv with "
            "`pip install -r requirements.txt`."
        ) from exc

    clusterer = hdbscan.HDBSCAN(**params)
    clusterer.fit(embeddings)
    return clusterer


def _params_from_config(config: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    params = {
        "min_cluster_size": int(config.get("min_cluster_size", 50)),
        "min_samples": config.get("min_samples", 10),
        "metric": config.get("metric", "euclidean"),
        "cluster_selection_method": config.get("cluster_selection_method", "eom"),
        "prediction_data": bool(config.get("prediction_data", True)),
    }
    for key in (
        "core_dist_n_jobs",
        "approx_min_span_tree",
        "gen_min_span_tree",
        "leaf_size",
        "algorithm",
    ):
        if key in config:
            params[key] = config[key]
    if params["min_samples"] is not None:
        params["min_samples"] = int(params["min_samples"])
    if "core_dist_n_jobs" in params:
        params["core_dist_n_jobs"] = int(params["core_dist_n_jobs"])
    if "leaf_size" in params:
        params["leaf_size"] = int(params["leaf_size"])
    if overrides:
        params.update(overrides)
    return params


def _trial_row(
    *,
    method: str,
    iteration: int,
    params: dict[str, Any],
    score: float,
    score_name: str,
    labels: np.ndarray,
    selected_fraction: float,
    status: str,
) -> dict[str, Any]:
    non_noise = labels != -1
    discovered_k = int(len(np.unique(labels[non_noise]))) if non_noise.any() else 0
    return {
        "method": method,
        "iteration": iteration,
        "min_cluster_size": params.get("min_cluster_size"),
        "min_samples": params.get("min_samples"),
        "metric": params.get("metric"),
        "cluster_selection_method": params.get("cluster_selection_method"),
        "score_name": score_name,
        "score": score,
        "discovered_k": discovered_k,
        "noise_ratio": float(np.mean(labels == -1)) if labels.size else float("nan"),
        "selected_fraction": selected_fraction,
        "status": status,
    }


def run_hdbscan_teacher(
    embeddings: np.ndarray,
    config: dict[str, Any],
    *,
    method: str = "hdgc",
    iteration: int = 0,
    grid_search: bool | None = None,
) -> HDBSCANResult:
    """Run HDBSCAN on L2-normalized embeddings and build pseudo-label metadata."""
    if embeddings.size == 0:
        empty = np.asarray([], dtype=np.int64)
        return HDBSCANResult(empty, empty.astype(float), empty.astype(float), 0, float("nan"), {}, empty.astype(bool), empty, 0.0)

    normalized_embeddings = _l2_normalize(np.asarray(embeddings, dtype=np.float64))
    confidence_threshold = float(config.get("confidence_threshold", 0.70))
    use_grid_search = bool(config.get("grid_search", False) if grid_search is None else grid_search)

    if not use_grid_search:
        params = _params_from_config(config)
        try:
            clusterer = _fit_hdbscan(normalized_embeddings, params)
        except ImportError:
            raise
        except Exception:
            labels = np.full(embeddings.shape[0], -1, dtype=np.int64)
            trial = _trial_row(
                method=method,
                iteration=iteration,
                params=params,
                score=float("-inf"),
                score_name="failed",
                labels=labels,
                selected_fraction=0.0,
                status="failed",
            )
            return _all_noise_result(embeddings.shape[0], confidence_threshold, [trial])
        result = _build_result(clusterer, np.asarray(clusterer.labels_), confidence_threshold)
        score, score_name = _score_clustering(normalized_embeddings, result.labels, params["metric"])
        result.trials = [
            _trial_row(
                method=method,
                iteration=iteration,
                params=params,
                score=score,
                score_name=score_name,
                labels=result.labels,
                selected_fraction=result.selected_fraction,
                status="chosen",
            )
        ]
        return result

    trials: list[dict[str, Any]] = []
    best: tuple[float, Any, dict[str, Any], str] | None = None
    min_cluster_sizes = config.get("grid_min_cluster_size", [20, 50, 100])
    min_samples_values = config.get("grid_min_samples", [None, 10, 20])

    for min_cluster_size in min_cluster_sizes:
        for min_samples in min_samples_values:
            params = _params_from_config(
                config,
                {
                    "min_cluster_size": int(min_cluster_size),
                    "min_samples": None if min_samples is None else int(min_samples),
                },
            )
            try:
                clusterer = _fit_hdbscan(normalized_embeddings, params)
                labels = np.asarray(clusterer.labels_)
                score, score_name = _score_clustering(normalized_embeddings, labels, params["metric"])
                selected_fraction = float(
                    np.mean((labels != -1) & (clusterer.probabilities_ >= confidence_threshold))
                )
                status = "ok"
                if best is None or score > best[0]:
                    best = (score, clusterer, params, score_name)
            except Exception:
                labels = np.full(embeddings.shape[0], -1, dtype=np.int64)
                score = float("-inf")
                score_name = "failed"
                selected_fraction = 0.0
                status = "failed"

            trials.append(
                _trial_row(
                    method=method,
                    iteration=iteration,
                    params=params,
                    score=score,
                    score_name=score_name,
                    labels=labels,
                    selected_fraction=selected_fraction,
                    status=status,
                )
            )

    if best is None:
        return _all_noise_result(embeddings.shape[0], confidence_threshold, trials)

    _, best_clusterer, best_params, _ = best
    for trial in trials:
        if (
            trial["min_cluster_size"] == best_params.get("min_cluster_size")
            and trial["min_samples"] == best_params.get("min_samples")
            and trial["status"] == "ok"
        ):
            trial["status"] = "chosen"
            break
    return _build_result(best_clusterer, np.asarray(best_clusterer.labels_), confidence_threshold, trials)
