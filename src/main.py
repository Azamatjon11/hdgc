from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import (
    ae_hdbscan_rows,
    embedding_kmeans_rows,
    pca_pixels_hdbscan_rows,
    raw_pixels_kmeans_rows,
)
from .datasets import build_data_loaders
from .hdbscan_teacher import (
    HDBSCAN_TRIAL_FIELDS,
    ClusterStabilityResult,
    HDBSCANResult,
    build_cluster_stability,
    run_hdbscan_teacher,
)
from .metrics import METRICS_FIELDS, metric_rows_for_clustering, outlier_evaluation_metrics
from .models import Autoencoder, ClusterHead
from .teacher_siglip import get_or_create_teacher_features, teacher_enabled
from .train import (
    TRAIN_LOG_FIELDS,
    decide_contrastive_activation,
    extract_embeddings,
    fine_tune_with_pseudo_labels,
    pretrain_autoencoder,
)
from .utils import (
    append_csv_rows,
    apply_debug_overrides,
    choose_device,
    load_autoencoder_checkpoint,
    load_yaml,
    make_run_dirs,
    save_torch_checkpoint,
    save_yaml,
    resolve_contrastive_settings,
    set_seed,
    setup_logging,
)
from .visualize import save_iteration_figures, save_training_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HDGC: HDBSCAN-Guided Deep Clustering")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--run_name", default=None, help="Output run name.")
    parser.add_argument("--device", default=None, help="Device override, e.g. cpu or cuda.")
    parser.add_argument("--seed", type=int, default=None, help="Seed override.")
    parser.add_argument("--skip_pretrain", action="store_true", help="Skip AE pretraining.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load when skipping pretraining.")
    parser.add_argument("--grid_search_hdbscan", action="store_true", help="Enable optional HDBSCAN grid search.")
    parser.add_argument("--debug", action="store_true", help="Use debug subset and short training schedule.")
    return parser.parse_args()


def _save_hdbscan_artifacts(run_dirs: dict[str, Path], iteration: int, result: HDBSCANResult) -> None:
    np.save(run_dirs["labels"] / f"iter_{iteration}_labels.npy", result.labels)
    np.save(run_dirs["labels"] / f"iter_{iteration}_probabilities.npy", result.probabilities)
    np.save(run_dirs["labels"] / f"iter_{iteration}_outlier_scores.npy", result.outlier_scores)


def _save_embeddings(run_dirs: dict[str, Path], iteration: int, embeddings: np.ndarray) -> None:
    np.save(run_dirs["embeddings"] / f"iter_{iteration}_embeddings.npy", embeddings)


def _append_hdbscan_trials(path: Path, result: HDBSCANResult) -> None:
    append_csv_rows(path, result.trials, HDBSCAN_TRIAL_FIELDS)


def _save_stability_artifacts(run_dirs: dict[str, Path], stability: ClusterStabilityResult) -> None:
    stability_dir = run_dirs["stability"]
    iteration = stability.iteration
    np.save(stability_dir / f"iter_{iteration}_stable_core_mask.npy", stability.stable_core_mask)

    mapping_payload = {
        "iteration": iteration,
        "previous_iteration": stability.previous_iteration,
        "mapping": {str(k): int(v) for k, v in stability.mapping.items()},
        "matched_cluster_pairs": [
            {"previous_cluster": int(k), "current_cluster": int(v)}
            for k, v in stability.mapping.items()
        ],
        "matched_cluster_count": stability.matched_cluster_count,
        "total_overlap": stability.total_overlap,
    }
    with (stability_dir / f"iter_{iteration}_cluster_mapping.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(mapping_payload, f, indent=2)

    with (stability_dir / f"iter_{iteration}_stability_stats.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(stability.to_stats_dict(), f, indent=2)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items() if key != "settings"}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _save_contrastive_decision(run_dirs: dict[str, Path], iteration: int, decision: dict[str, Any]) -> None:
    payload = {
        "iteration": iteration,
        "activation_mode": decision["contrastive_activation_mode"],
        "contrastive_enabled": decision["contrastive_enabled"],
        "contrastive_has_activated": decision["contrastive_has_activated"],
        "decision_type": decision["contrastive_decision_type"],
        "current_discovered_k": decision["current_discovered_k"],
        "previous_discovered_k": decision["previous_discovered_k"],
        "current_noise_ratio": decision["current_noise_ratio"],
        "previous_noise_ratio": decision["previous_noise_ratio"],
        "noise_increase": decision["noise_increase"],
        "selected_fraction": decision["selected_fraction"],
        "stable_core_samples": decision["stable_core_samples"],
        "stable_core_fraction": decision["stable_core_fraction"],
        "label_flip_rate": decision["label_flip_rate"],
        "passed_conditions": decision["contrastive_passed_conditions"],
        "failed_conditions": decision["contrastive_failed_conditions"],
        "skip_reason": decision["contrastive_skip_reason"],
        "thresholds_used": decision["thresholds_used"],
    }
    with (run_dirs["stability"] / f"iter_{iteration}_contrastive_decision.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(_json_safe(payload), f, indent=2)


def _stability_metrics(stability: ClusterStabilityResult | None) -> dict[str, Any]:
    if stability is None:
        return {}
    return {
        "stable_core_samples": stability.stable_core_samples,
        "stable_core_fraction": stability.stable_core_fraction,
        "label_flip_rate": stability.label_flip_rate,
        "contrastive_enabled": stability.contrastive_enabled,
    }


def _log_stability_summary(logger: logging.Logger, stability: ClusterStabilityResult) -> None:
    label_flip = f"{stability.label_flip_rate:.3f}" if np.isfinite(stability.label_flip_rate) else "nan"
    logger.info(
        (
            "HDBSCAN stability iter %s vs %s | stable=%s stable_core=%s "
            "stable_core_fraction=%.3f comparable=%s flip_rate=%s matched_clusters=%s"
        ),
        stability.iteration,
        stability.previous_iteration,
        stability.stable_samples,
        stability.stable_core_samples,
        stability.stable_core_fraction,
        stability.comparable_samples,
        label_flip,
        stability.matched_cluster_count,
    )


def _fmt_float(value: float | None) -> str:
    return f"{value:.3f}" if value is not None and np.isfinite(value) else "nan"


def _log_contrastive_decision(
    logger: logging.Logger,
    iteration: int,
    decision: dict[str, Any],
) -> None:
    logger.info(
        (
            "Adaptive contrastive decision iter %s: enabled=%s | type=%s | "
            "activation_mode=%s has_activated=%s | K=%s prev_K=%s | "
            "noise=%s prev_noise=%s noise_increase=%s | selected_fraction=%.3f | "
            "stable_core_samples=%s stable_core_fraction=%s | flip_rate=%s | "
            "passed=%s | failed=%s | skip=%s"
        ),
        iteration,
        decision["contrastive_enabled"],
        decision["contrastive_decision_type"],
        decision["contrastive_activation_mode"],
        decision["contrastive_has_activated"],
        decision["current_discovered_k"],
        decision["previous_discovered_k"],
        _fmt_float(decision["current_noise_ratio"]),
        _fmt_float(decision["previous_noise_ratio"]),
        _fmt_float(decision["noise_increase"]),
        decision["selected_fraction"],
        decision["stable_core_samples"],
        _fmt_float(decision["stable_core_fraction"]),
        _fmt_float(decision["label_flip_rate"]),
        decision["contrastive_passed_conditions"],
        decision["contrastive_failed_conditions"],
        decision["contrastive_skip_reason"],
    )


def _log_hdbscan_summary(logger: logging.Logger, prefix: str, result: HDBSCANResult) -> None:
    logger.info(
        "%s | discovered_k=%s noise_ratio=%.3f selected=%.3f cluster_sizes=%s",
        prefix,
        result.discovered_k,
        result.noise_ratio,
        result.selected_fraction,
        result.cluster_sizes,
    )
    if result.noise_ratio >= 0.90:
        logger.warning("%s | HDBSCAN marked at least 90%% of samples as noise.", prefix)


def _outlier_eval_active(eval_config: dict[str, Any], is_outlier: np.ndarray | None) -> bool:
    return bool(eval_config.get("outlier_evaluation", False)) and is_outlier is not None


def _log_dataset_summary(logger: logging.Logger, bundle: Any, debug: bool) -> None:
    metadata = bundle.metadata or {}
    if bundle.is_outlier is None:
        logger.info("Dataset: %s | samples=%s | debug=%s", bundle.name, len(bundle.eval_dataset), debug)
        return
    inlier_count = int(np.sum(np.asarray(bundle.is_outlier) == 0))
    outlier_count = int(np.sum(np.asarray(bundle.is_outlier) == 1))
    total_samples = int(len(bundle.eval_dataset))
    outlier_fraction = float(outlier_count / total_samples) if total_samples else float("nan")
    logger.info(
        (
            "Dataset name: %s | total_samples=%s inlier_count=%s outlier_count=%s "
            "outlier_fraction=%.3f debug=%s metadata=%s"
        ),
        bundle.name,
        total_samples,
        inlier_count,
        outlier_count,
        outlier_fraction,
        debug,
        metadata,
    )


def _log_outlier_summary(
    logger: logging.Logger,
    prefix: str,
    metrics: dict[str, Any],
) -> None:
    logger.info(
        (
            "%s | outlier_recall=%s outlier_precision=%s "
            "inlier_rejection_rate=%s outlier_absorption_rate=%s"
        ),
        prefix,
        _fmt_float(metrics.get("outlier_recall")),
        _fmt_float(metrics.get("outlier_precision")),
        _fmt_float(metrics.get("inlier_rejection_rate")),
        _fmt_float(metrics.get("outlier_absorption_rate")),
    )


def _evaluate_hdgc_iteration(
    *,
    run_dirs: dict[str, Path],
    metrics_path: Path,
    trials_path: Path,
    dataset_name: str,
    iteration: int,
    embeddings: np.ndarray,
    y_true: np.ndarray,
    is_outlier: np.ndarray | None,
    hdbscan_config: dict[str, Any],
    eval_config: dict[str, Any],
    debug: bool,
    logger: logging.Logger,
    previous_hdbscan: HDBSCANResult | None = None,
    previous_iteration: int | None = None,
    loss_config: dict[str, Any] | None = None,
) -> tuple[HDBSCANResult, ClusterStabilityResult | None]:
    result = run_hdbscan_teacher(
        embeddings,
        hdbscan_config,
        method="hdgc",
        iteration=iteration,
        grid_search=hdbscan_config.get("grid_search", False),
    )
    _save_embeddings(run_dirs, iteration, embeddings)
    _save_hdbscan_artifacts(run_dirs, iteration, result)
    _append_hdbscan_trials(trials_path, result)
    _log_hdbscan_summary(logger, f"HDGC iteration {iteration}", result)
    outlier_metrics = {}
    if _outlier_eval_active(eval_config, is_outlier):
        outlier_metrics = outlier_evaluation_metrics(
            y_true=y_true,
            y_pred=result.labels,
            is_outlier=is_outlier,
            probabilities=result.probabilities,
            outlier_scores=result.outlier_scores,
        )
        _log_outlier_summary(logger, f"HDGC iteration {iteration}", outlier_metrics)

    stability: ClusterStabilityResult | None = None
    if previous_hdbscan is not None and previous_iteration is not None:
        settings = resolve_contrastive_settings(loss_config or {}, hdbscan_config)
        stability = build_cluster_stability(
            previous_hdbscan,
            result,
            iteration=iteration,
            previous_iteration=previous_iteration,
            contrastive_confidence_threshold=settings["confidence_threshold"],
            require_previous_confidence=settings["require_previous_confidence"],
        )
        _save_stability_artifacts(run_dirs, stability)
        _log_stability_summary(logger, stability)

    rows = metric_rows_for_clustering(
        method="hdgc",
        dataset=dataset_name,
        iteration=iteration,
        split="train",
        y_true=y_true,
        y_pred=result.labels,
        embeddings=embeddings,
        probabilities=result.probabilities,
        outlier_scores=result.outlier_scores,
        has_noise=True,
        is_outlier=is_outlier if _outlier_eval_active(eval_config, is_outlier) else None,
        extra_metrics=_stability_metrics(stability),
    )
    append_csv_rows(metrics_path, rows, METRICS_FIELDS)

    if bool(eval_config.get("visualize", True)):
        save_iteration_figures(
            run_dirs=run_dirs,
            embeddings=embeddings,
            labels=result.labels,
            y_true=y_true,
            probabilities=result.probabilities,
            outlier_scores=result.outlier_scores,
            cluster_sizes=result.cluster_sizes,
            iteration=iteration,
            reducer=str(eval_config.get("reducer", "umap")),
            debug=debug,
        )
    return result, stability


def _run_baselines(
    *,
    bundle: Any,
    embeddings: np.ndarray,
    initial_hdbscan: HDBSCANResult,
    config: dict[str, Any],
    metrics_path: Path,
    trials_path: Path,
    seed: int,
    logger: logging.Logger,
) -> None:
    eval_config = config.get("evaluation", {})
    true_k = int(eval_config.get("true_k_for_baselines", 10))
    dataset_name = bundle.name
    y_true = bundle.y_eval
    is_outlier = bundle.is_outlier if _outlier_eval_active(eval_config, bundle.is_outlier) else None

    baseline_jobs = [
        (
            "Raw pixels + KMeans",
            lambda: raw_pixels_kmeans_rows(
                bundle.eval_loader,
                y_true,
                dataset=dataset_name,
                true_k=true_k,
                seed=seed,
                is_outlier=is_outlier,
            ),
        ),
        (
            "AE embeddings + KMeans",
            lambda: embedding_kmeans_rows(
                embeddings,
                y_true,
                dataset=dataset_name,
                true_k=true_k,
                seed=seed,
                is_outlier=is_outlier,
            ),
        ),
        (
            "AE embeddings + HDBSCAN",
            lambda: ae_hdbscan_rows(
                embeddings,
                y_true,
                initial_hdbscan,
                dataset=dataset_name,
                is_outlier=is_outlier,
            ),
        ),
    ]

    for name, job in baseline_jobs:
        try:
            rows = job()
            append_csv_rows(metrics_path, rows, METRICS_FIELDS)
            logger.info("Finished baseline: %s", name)
        except Exception as exc:
            logger.warning("Skipping baseline '%s' after failure: %s", name, exc)

    if bool(eval_config.get("run_pca_hdbscan", False)):
        try:
            rows, result = pca_pixels_hdbscan_rows(
                bundle.eval_loader,
                y_true,
                config.get("hdbscan", {}),
                dataset=dataset_name,
                seed=seed,
                is_outlier=is_outlier,
            )
            append_csv_rows(metrics_path, rows, METRICS_FIELDS)
            _append_hdbscan_trials(trials_path, result)
            logger.info("Finished optional baseline: PCA pixels + HDBSCAN")
        except Exception as exc:
            logger.warning("Skipping optional PCA pixels + HDBSCAN baseline after failure: %s", exc)


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.debug:
        config = apply_debug_overrides(config)
    if args.seed is not None:
        config.setdefault("training", {})["seed"] = args.seed
    if args.grid_search_hdbscan:
        config.setdefault("hdbscan", {})["grid_search"] = True

    seed = int(config.get("training", {}).get("seed", 42))
    set_seed(seed)
    run_name = args.run_name or f"hdgc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dirs = make_run_dirs(run_name)
    logger = setup_logging(run_dirs["run"])
    logger.info("Starting run: %s", run_name)

    save_yaml(config, run_dirs["run"] / "config.yaml")
    metrics_path = run_dirs["run"] / "metrics.csv"
    train_log_path = run_dirs["run"] / "train_log.csv"
    trials_path = run_dirs["run"] / "hdbscan_trials.csv"

    device = choose_device(args.device)
    logger.info("Using device: %s", device)

    bundle = build_data_loaders(config.get("dataset", {}), seed=seed, debug=args.debug)
    _log_dataset_summary(logger, bundle, args.debug)

    teacher_features = None
    teacher_info: dict[str, Any] | None = None
    if teacher_enabled(config):
        teacher_config = config.get("teacher", {})
        dataset_config = config.get("dataset", {})
        split = str(dataset_config.get("split", "train"))
        logger.info(
            "SigLIP teacher enabled | model_id=%s | cache_dir=%s",
            teacher_config.get("model_id", "google/siglip2-base-patch16-224"),
            teacher_config.get("cache_dir", "./data/teacher_cache"),
        )
        teacher_result = get_or_create_teacher_features(
            bundle.train_dataset,
            bundle.name,
            split,
            teacher_config,
            seed,
        )
        teacher_features = teacher_result.features
        teacher_info = {
            "model_id": teacher_result.model_id,
            "feature_dim": teacher_result.feature_dim,
            "cache_path": str(teacher_result.cache_path or ""),
            "cache_used": teacher_result.cache_used,
            "device": str(teacher_result.device),
        }
        logger.info(
            (
                "SigLIP teacher ready | model_id=%s teacher_device=%s torch_dtype=%s "
                "cache_path=%s cache_used=%s feature_shape=%s"
            ),
            teacher_result.model_id,
            teacher_result.device,
            teacher_result.torch_dtype,
            teacher_result.cache_path,
            teacher_result.cache_used,
            tuple(teacher_result.features.shape),
        )
    else:
        logger.info("SigLIP teacher disabled.")

    latent_dim = int(config.get("model", {}).get("latent_dim", 32))
    siglip_config = config.get("siglip_distillation", {})
    autoencoder = Autoencoder(
        latent_dim=latent_dim,
        siglip_feature_dim=teacher_info["feature_dim"] if teacher_info else None,
        siglip_projection_hidden_dim=int(siglip_config.get("projection_hidden_dim", 256)),
        siglip_projection_dropout=float(siglip_config.get("projection_dropout", 0.0)),
    ).to(device)

    if args.skip_pretrain:
        if args.checkpoint:
            loaded = load_autoencoder_checkpoint(args.checkpoint, autoencoder, device)
            if loaded:
                logger.info("Loaded checkpoint: %s", args.checkpoint)
        else:
            logger.warning("--skip_pretrain was set without --checkpoint; continuing with random weights.")
    else:
        pretrain_autoencoder(
            autoencoder,
            bundle.train_loader,
            config.get("training", {}),
            device,
            train_log_path,
            loss_config=config.get("loss", {}),
            siglip_config=config.get("siglip_distillation", {}),
            teacher_features=teacher_features,
            teacher_info=teacher_info,
        )
        save_torch_checkpoint(
            run_dirs["checkpoints"] / "ae_pretrained.pt",
            autoencoder,
            extra={"latent_dim": latent_dim, "seed": seed},
        )
        logger.info("Saved pretrained autoencoder checkpoint.")

    embeddings, y_eval = extract_embeddings(autoencoder, bundle.eval_loader, device)
    bundle.y_eval = y_eval

    initial_hdbscan, previous_stability = _evaluate_hdgc_iteration(
        run_dirs=run_dirs,
        metrics_path=metrics_path,
        trials_path=trials_path,
        dataset_name=bundle.name,
        iteration=0,
        embeddings=embeddings,
        y_true=bundle.y_eval,
        is_outlier=bundle.is_outlier,
        hdbscan_config=config.get("hdbscan", {}),
        eval_config=config.get("evaluation", {}),
        debug=args.debug,
        logger=logger,
    )

    _run_baselines(
        bundle=bundle,
        embeddings=embeddings,
        initial_hdbscan=initial_hdbscan,
        config=config,
        metrics_path=metrics_path,
        trials_path=trials_path,
        seed=seed,
        logger=logger,
    )

    previous_hdbscan = initial_hdbscan
    trend_hdbscan: HDBSCANResult | None = None
    contrastive_has_activated = False
    outer_iterations = int(config.get("training", {}).get("outer_iterations", 5))
    for outer_iteration in range(1, outer_iterations + 1):
        logger.info("Starting HDGC outer iteration %s/%s", outer_iteration, outer_iterations)
        trained = False
        contrastive_status = decide_contrastive_activation(
            outer_iteration=outer_iteration,
            contrastive_has_activated=contrastive_has_activated,
            hdbscan_result=previous_hdbscan,
            previous_hdbscan=trend_hdbscan,
            loss_config=config.get("loss", {}),
            hdbscan_config=config.get("hdbscan", {}),
            stability=previous_stability,
        )
        contrastive_has_activated = bool(contrastive_status["contrastive_has_activated"])
        _save_contrastive_decision(run_dirs, outer_iteration, contrastive_status)
        _log_contrastive_decision(logger, outer_iteration, contrastive_status)
        if previous_stability is not None:
            previous_stability.contrastive_enabled = bool(contrastive_status["contrastive_enabled"])
            previous_stability.contrastive_skip_reason = str(
                contrastive_status["contrastive_skip_reason"]
            )
            _save_stability_artifacts(run_dirs, previous_stability)

        if previous_hdbscan.discovered_k < 2:
            logger.warning(
                "Skipping pseudo-label fine-tuning at iteration %s: previous HDBSCAN found %s clusters.",
                outer_iteration,
                previous_hdbscan.discovered_k,
            )
            if (
                contrastive_status["contrastive_mode"] == "stable_core"
                and not contrastive_status["contrastive_enabled"]
            ):
                logger.warning(
                    "Stable-core contrastive skipped: %s",
                    contrastive_status["contrastive_skip_reason"],
                )
        else:
            cluster_head = ClusterHead(latent_dim, previous_hdbscan.discovered_k).to(device)
            trained = fine_tune_with_pseudo_labels(
                autoencoder,
                cluster_head,
                bundle.train_loader,
                previous_hdbscan,
                config.get("training", {}),
                config.get("loss", {}),
                config.get("hdbscan", {}),
                device,
                outer_iteration,
                train_log_path,
                stability=previous_stability,
                contrastive_status=contrastive_status,
                siglip_config=config.get("siglip_distillation", {}),
                teacher_features=teacher_features,
                teacher_info=teacher_info,
            )
            if trained:
                save_torch_checkpoint(
                    run_dirs["checkpoints"] / f"iter_{outer_iteration}_model.pt",
                    autoencoder,
                    cluster_head,
                    extra={
                        "latent_dim": latent_dim,
                        "discovered_k": previous_hdbscan.discovered_k,
                        "seed": seed,
                        "outer_iteration": outer_iteration,
                    },
                )
                logger.info("Saved iteration %s checkpoint.", outer_iteration)

        if not trained:
            append_csv_rows(
                train_log_path,
                [
                    {
                        "epoch": 0,
                        "stage": "pseudo_finetune_skipped",
                        "outer_iteration": outer_iteration,
                        "total_loss": "",
                        "reconstruction_loss": "",
                        "pseudo_cls_loss": "",
                        "contrastive_loss": "",
                        "selected_pseudo_samples": int(previous_hdbscan.selected_mask.sum()),
                        "discovered_k": previous_hdbscan.discovered_k,
                        "noise_ratio": previous_hdbscan.noise_ratio,
                        "contrastive_mode": contrastive_status["contrastive_mode"],
                        "contrastive_enabled": contrastive_status["contrastive_enabled"],
                        "contrastive_start_iteration": contrastive_status[
                            "contrastive_start_iteration"
                        ],
                        "contrastive_confidence_threshold": contrastive_status[
                            "contrastive_confidence_threshold"
                        ],
                        "contrastive_samples_total": contrastive_status[
                            "contrastive_samples_total"
                        ],
                        "contrastive_samples_batch": 0,
                        "stable_core_samples": contrastive_status["stable_core_samples"],
                        "stable_core_fraction": contrastive_status["stable_core_fraction"],
                        "comparable_samples": contrastive_status["comparable_samples"],
                        "label_flip_rate": contrastive_status["label_flip_rate"],
                        "matched_cluster_count": contrastive_status["matched_cluster_count"],
                        "contrastive_activation_mode": contrastive_status[
                            "contrastive_activation_mode"
                        ],
                        "contrastive_has_activated": contrastive_status[
                            "contrastive_has_activated"
                        ],
                        "contrastive_decision_type": contrastive_status[
                            "contrastive_decision_type"
                        ],
                        "contrastive_skip_reason": contrastive_status[
                            "contrastive_skip_reason"
                        ],
                        "contrastive_failed_conditions": ";".join(
                            contrastive_status["contrastive_failed_conditions"]
                        ),
                        "contrastive_passed_conditions": ";".join(
                            contrastive_status["contrastive_passed_conditions"]
                        ),
                        "current_discovered_k": contrastive_status["current_discovered_k"],
                        "previous_discovered_k": contrastive_status["previous_discovered_k"],
                        "current_noise_ratio": contrastive_status["current_noise_ratio"],
                        "previous_noise_ratio": contrastive_status["previous_noise_ratio"],
                        "noise_increase": contrastive_status["noise_increase"],
                        "selected_fraction": contrastive_status["selected_fraction"],
                    }
                ],
                TRAIN_LOG_FIELDS,
            )

        embeddings, y_eval = extract_embeddings(autoencoder, bundle.eval_loader, device)
        bundle.y_eval = y_eval
        current_hdbscan, current_stability = _evaluate_hdgc_iteration(
            run_dirs=run_dirs,
            metrics_path=metrics_path,
            trials_path=trials_path,
            dataset_name=bundle.name,
            iteration=outer_iteration,
            embeddings=embeddings,
            y_true=bundle.y_eval,
            is_outlier=bundle.is_outlier,
            hdbscan_config=config.get("hdbscan", {}),
            eval_config=config.get("evaluation", {}),
            debug=args.debug,
            logger=logger,
            previous_hdbscan=previous_hdbscan,
            previous_iteration=outer_iteration - 1,
            loss_config=config.get("loss", {}),
        )
        trend_hdbscan = previous_hdbscan
        previous_hdbscan = current_hdbscan
        previous_stability = current_stability

    save_training_curve(metrics_path, run_dirs["figures"])
    logger.info("Run complete. Outputs saved under: %s", run_dirs["run"])


if __name__ == "__main__":
    main()
