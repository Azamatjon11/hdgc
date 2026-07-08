from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .hdbscan_teacher import ClusterStabilityResult, HDBSCANResult
from .losses import siglip_alignment_loss, supervised_contrastive_loss, weighted_cross_entropy
from .utils import append_csv_rows, resolve_contrastive_settings


TRAIN_LOG_FIELDS = [
    "epoch",
    "stage",
    "outer_iteration",
    "total_loss",
    "reconstruction_loss",
    "pseudo_cls_loss",
    "contrastive_loss",
    "selected_pseudo_samples",
    "discovered_k",
    "noise_ratio",
    "contrastive_mode",
    "contrastive_enabled",
    "contrastive_start_iteration",
    "contrastive_confidence_threshold",
    "contrastive_samples_total",
    "contrastive_samples_batch",
    "stable_core_samples",
    "stable_core_fraction",
    "comparable_samples",
    "label_flip_rate",
    "matched_cluster_count",
    "contrastive_activation_mode",
    "contrastive_has_activated",
    "contrastive_decision_type",
    "contrastive_skip_reason",
    "contrastive_failed_conditions",
    "contrastive_passed_conditions",
    "current_discovered_k",
    "previous_discovered_k",
    "current_noise_ratio",
    "previous_noise_ratio",
    "noise_increase",
    "selected_fraction",
    "siglip_enabled",
    "siglip_model_id",
    "siglip_loss",
    "lambda_siglip",
    "teacher_feature_dim",
    "teacher_cache_path",
    "teacher_cache_used",
    "teacher_device",
]


def _batch_images(batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return batch[0]


def _is_finite(value: float | None) -> bool:
    return value is not None and np.isfinite(value)


def _stable_core_pseudo_cluster_count(
    hdbscan_result: HDBSCANResult,
    stability: ClusterStabilityResult | None,
) -> int:
    if stability is None:
        return 0
    if stability.stable_core_mask.shape[0] != hdbscan_result.pseudo_labels.shape[0]:
        return 0
    labels = hdbscan_result.pseudo_labels[stability.stable_core_mask]
    labels = labels[labels != -1]
    return int(len(np.unique(labels))) if labels.size else 0


def _thresholds_for_decision(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "contrastive_activation_mode": settings["activation_mode"],
        "contrastive_start_iteration": settings["start_iteration"],
        "contrastive_confidence_threshold": settings["confidence_threshold"],
        "min_contrastive_samples": settings["min_samples"],
        "adaptive_min_warmup_iterations": settings["adaptive_min_warmup_iterations"],
        "adaptive_min_stable_core_fraction": settings["adaptive_min_stable_core_fraction"],
        "adaptive_max_label_flip_rate": settings["adaptive_max_label_flip_rate"],
        "adaptive_max_noise_ratio": settings["adaptive_max_noise_ratio"],
        "adaptive_max_noise_increase": settings["adaptive_max_noise_increase"],
        "adaptive_min_selected_fraction": settings["adaptive_min_selected_fraction"],
        "adaptive_require_k_not_increased_before_activation": settings[
            "adaptive_require_k_not_increased_before_activation"
        ],
        "adaptive_latch_once_enabled": settings["adaptive_latch_once_enabled"],
        "adaptive_stop_on_safety_failure": settings["adaptive_stop_on_safety_failure"],
        "adaptive_safety_min_stable_core_fraction": settings[
            "adaptive_safety_min_stable_core_fraction"
        ],
        "adaptive_safety_max_label_flip_rate": settings["adaptive_safety_max_label_flip_rate"],
        "adaptive_safety_max_noise_ratio": settings["adaptive_safety_max_noise_ratio"],
        "adaptive_safety_max_k_jump": settings["adaptive_safety_max_k_jump"],
    }


def _record_condition(
    condition: bool,
    passed_name: str,
    failed_name: str,
    passed: list[str],
    failed: list[str],
) -> None:
    if condition:
        passed.append(passed_name)
    else:
        failed.append(failed_name)


def decide_contrastive_activation(
    *,
    outer_iteration: int,
    contrastive_has_activated: bool,
    hdbscan_result: HDBSCANResult,
    previous_hdbscan: HDBSCANResult | None,
    stability: ClusterStabilityResult | None,
    loss_config: dict[str, Any],
    hdbscan_config: dict[str, Any],
) -> dict[str, Any]:
    """Decide whether contrastive loss should run without using ground truth labels."""
    settings = resolve_contrastive_settings(loss_config, hdbscan_config)
    mode = settings["mode"]
    activation_mode = settings["activation_mode"]
    lambda_contrastive = float(settings["lambda_contrastive"])

    selected_count = int(hdbscan_result.selected_mask.sum())
    stable_core_samples = int(stability.stable_core_samples) if stability is not None else 0
    stable_core_fraction = float(stability.stable_core_fraction) if stability is not None else 0.0
    comparable_samples = int(stability.comparable_samples) if stability is not None else 0
    label_flip_rate = float(stability.label_flip_rate) if stability is not None else float("nan")
    matched_cluster_count = int(stability.matched_cluster_count) if stability is not None else 0
    stable_core_clusters = _stable_core_pseudo_cluster_count(hdbscan_result, stability)

    previous_discovered_k = (
        int(previous_hdbscan.discovered_k) if previous_hdbscan is not None else None
    )
    previous_noise_ratio = (
        float(previous_hdbscan.noise_ratio) if previous_hdbscan is not None else None
    )
    current_noise_ratio = float(hdbscan_result.noise_ratio)
    noise_increase = (
        current_noise_ratio - previous_noise_ratio
        if _is_finite(current_noise_ratio) and _is_finite(previous_noise_ratio)
        else None
    )

    passed: list[str] = []
    failed: list[str] = []
    decision_type = activation_mode
    enabled = False
    samples_total = 0
    skip_reason = ""
    next_has_activated = bool(contrastive_has_activated)

    if lambda_contrastive <= 0.0 or mode == "none" or activation_mode == "none":
        decision_type = "none"
        skip_reason = "contrastive disabled by lambda, contrastive_mode, or activation mode"
        failed.append("contrastive_disabled")
    elif mode == "naive":
        decision_type = "naive"
        enabled = True
        samples_total = selected_count
        next_has_activated = True
        passed.append("naive_contrastive")
    elif mode != "stable_core":
        decision_type = "none"
        skip_reason = f"unsupported contrastive_mode {mode}"
        failed.append("unsupported_contrastive_mode")
    elif activation_mode == "fixed":
        decision_type = "fixed"
        _record_condition(
            outer_iteration >= int(settings["start_iteration"]),
            "start_iteration_reached",
            "before_start_iteration",
            passed,
            failed,
        )
        _record_condition(stability is not None, "stability_available", "stability_missing", passed, failed)
        _record_condition(
            hdbscan_result.discovered_k >= 2,
            "discovered_k_valid",
            "discovered_k_lt_2",
            passed,
            failed,
        )
        _record_condition(
            matched_cluster_count >= 2,
            "matched_cluster_count",
            "matched_cluster_count_lt_2",
            passed,
            failed,
        )
        _record_condition(
            stable_core_clusters >= 2,
            "stable_core_pseudo_clusters",
            "stable_core_pseudo_clusters_lt_2",
            passed,
            failed,
        )
        _record_condition(
            stable_core_samples >= int(settings["min_samples"]),
            "stable_core_samples",
            "stable_core_samples_low",
            passed,
            failed,
        )
        enabled = not failed
        if enabled:
            samples_total = stable_core_samples
            next_has_activated = True
        else:
            skip_reason = ", ".join(failed)
    elif activation_mode == "adaptive":
        latch_once = bool(settings["adaptive_latch_once_enabled"])
        if contrastive_has_activated and latch_once:
            decision_type = "latched_safety"
            _record_condition(
                stable_core_samples >= int(settings["min_samples"]),
                "stable_core_samples",
                "stable_core_samples_low",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(stable_core_fraction)
                and stable_core_fraction >= float(settings["adaptive_safety_min_stable_core_fraction"]),
                "safety_stable_core_fraction",
                "safety_stable_core_fraction_low",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(label_flip_rate)
                and label_flip_rate <= float(settings["adaptive_safety_max_label_flip_rate"]),
                "safety_label_flip_rate",
                "safety_label_flip_rate_high",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(current_noise_ratio)
                and current_noise_ratio <= float(settings["adaptive_safety_max_noise_ratio"]),
                "safety_noise_ratio",
                "safety_noise_ratio_high",
                passed,
                failed,
            )
            if previous_discovered_k is not None:
                _record_condition(
                    abs(int(hdbscan_result.discovered_k) - previous_discovered_k)
                    <= int(settings["adaptive_safety_max_k_jump"]),
                    "safety_k_jump",
                    "safety_k_jump_too_high",
                    passed,
                    failed,
                )
            else:
                passed.append("safety_k_jump_unavailable")
            _record_condition(
                stable_core_clusters >= 2,
                "stable_core_pseudo_clusters",
                "stable_core_pseudo_clusters_lt_2",
                passed,
                failed,
            )
            if failed and bool(settings["adaptive_stop_on_safety_failure"]):
                enabled = False
                skip_reason = "safety failed: " + ", ".join(failed)
            else:
                enabled = True
                samples_total = stable_core_samples
                if failed:
                    skip_reason = "safety failed but continuing: " + ", ".join(failed)
            next_has_activated = True
        else:
            decision_type = "first_activation"
            _record_condition(
                outer_iteration > int(settings["adaptive_min_warmup_iterations"]),
                "warmup",
                "warmup_not_complete",
                passed,
                failed,
            )
            _record_condition(stability is not None, "stability_available", "stability_missing", passed, failed)
            _record_condition(
                stable_core_samples >= int(settings["min_samples"]),
                "stable_core_samples",
                "stable_core_samples_low",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(stable_core_fraction)
                and stable_core_fraction >= float(settings["adaptive_min_stable_core_fraction"]),
                "stable_core_fraction",
                "stable_core_fraction_low",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(label_flip_rate)
                and label_flip_rate <= float(settings["adaptive_max_label_flip_rate"]),
                "flip_rate",
                "label_flip_rate_high",
                passed,
                failed,
            )
            _record_condition(
                _is_finite(current_noise_ratio)
                and current_noise_ratio <= float(settings["adaptive_max_noise_ratio"]),
                "noise_ratio",
                "noise_ratio_high",
                passed,
                failed,
            )
            _record_condition(
                float(hdbscan_result.selected_fraction)
                >= float(settings["adaptive_min_selected_fraction"]),
                "selected_fraction",
                "selected_fraction_low",
                passed,
                failed,
            )
            if noise_increase is None:
                passed.append("noise_trend_unavailable")
            else:
                _record_condition(
                    noise_increase <= float(settings["adaptive_max_noise_increase"]),
                    "noise_trend",
                    "noise_increase_too_high",
                    passed,
                    failed,
                )
            if (
                bool(settings["adaptive_require_k_not_increased_before_activation"])
                and previous_discovered_k is not None
            ):
                _record_condition(
                    int(hdbscan_result.discovered_k) <= previous_discovered_k,
                    "k_not_increased",
                    "k_increased_before_activation",
                    passed,
                    failed,
                )
            else:
                passed.append("k_not_increased_unavailable_or_not_required")
            _record_condition(
                stable_core_clusters >= 2,
                "stable_core_pseudo_clusters",
                "stable_core_pseudo_clusters_lt_2",
                passed,
                failed,
            )
            enabled = not failed
            if enabled:
                samples_total = stable_core_samples
                next_has_activated = True
            else:
                skip_reason = ", ".join(failed)
    else:
        decision_type = "none"
        skip_reason = f"unsupported contrastive_activation_mode {activation_mode}"
        failed.append("unsupported_activation_mode")

    return {
        "contrastive_mode": mode,
        "contrastive_activation_mode": activation_mode,
        "contrastive_enabled": enabled,
        "contrastive_has_activated": next_has_activated,
        "contrastive_decision_type": decision_type,
        "contrastive_skip_reason": skip_reason,
        "contrastive_failed_conditions": failed,
        "contrastive_passed_conditions": passed,
        "contrastive_start_iteration": settings["start_iteration"],
        "contrastive_confidence_threshold": settings["confidence_threshold"],
        "contrastive_samples_total": samples_total,
        "stable_core_samples": stable_core_samples,
        "stable_core_fraction": stable_core_fraction,
        "comparable_samples": comparable_samples,
        "label_flip_rate": label_flip_rate,
        "matched_cluster_count": matched_cluster_count,
        "stable_core_pseudo_clusters": stable_core_clusters,
        "selected_pseudo_samples": selected_count,
        "selected_fraction": float(hdbscan_result.selected_fraction),
        "current_discovered_k": int(hdbscan_result.discovered_k),
        "previous_discovered_k": previous_discovered_k,
        "current_noise_ratio": current_noise_ratio,
        "previous_noise_ratio": previous_noise_ratio,
        "noise_increase": noise_increase,
        "thresholds_used": _thresholds_for_decision(settings),
        "settings": settings,
    }


def contrastive_status_for_iteration(
    *,
    loss_config: dict[str, Any],
    hdbscan_config: dict[str, Any],
    hdbscan_result: HDBSCANResult,
    stability: ClusterStabilityResult | None,
    outer_iteration: int,
) -> dict[str, Any]:
    """Resolve whether contrastive loss should run for this outer iteration."""
    return decide_contrastive_activation(
        outer_iteration=outer_iteration,
        contrastive_has_activated=False,
        hdbscan_result=hdbscan_result,
        previous_hdbscan=None,
        stability=stability,
        loss_config=loss_config,
        hdbscan_config=hdbscan_config,
    )


def _siglip_is_active(
    siglip_config: dict[str, Any] | None,
    teacher_features: torch.Tensor | None,
) -> bool:
    return bool(siglip_config and siglip_config.get("enabled", False)) and teacher_features is not None


def _siglip_log_fields(
    siglip_config: dict[str, Any] | None,
    teacher_info: dict[str, Any] | None,
    siglip_loss_value: float,
    teacher_features: torch.Tensor | None,
) -> dict[str, Any]:
    siglip_config = siglip_config or {}
    teacher_info = teacher_info or {}
    return {
        "siglip_enabled": bool(siglip_config.get("enabled", False) and teacher_features is not None),
        "siglip_model_id": teacher_info.get("model_id", ""),
        "siglip_loss": siglip_loss_value,
        "lambda_siglip": float(siglip_config.get("lambda_siglip", 0.0)),
        "teacher_feature_dim": teacher_info.get("feature_dim", ""),
        "teacher_cache_path": teacher_info.get("cache_path", ""),
        "teacher_cache_used": teacher_info.get("cache_used", ""),
        "teacher_device": teacher_info.get("device", ""),
    }


def pretrain_autoencoder(
    autoencoder: nn.Module,
    train_loader: DataLoader,
    training_config: dict[str, Any],
    device: torch.device,
    train_log_path: str | Path,
    loss_config: dict[str, Any] | None = None,
    siglip_config: dict[str, Any] | None = None,
    teacher_features: torch.Tensor | None = None,
    teacher_info: dict[str, Any] | None = None,
) -> None:
    """Pretrain the autoencoder with reconstruction loss only."""
    logger = logging.getLogger("hdgc")
    epochs = int(training_config.get("pretrain_epochs", 20))
    lr = float(training_config.get("lr", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 1e-5))
    lambda_rec = float((loss_config or {}).get("lambda_rec", 1.0))
    lambda_siglip = float((siglip_config or {}).get("lambda_siglip", 0.0))
    siglip_pretrain = _siglip_is_active(siglip_config, teacher_features) and str(
        (siglip_config or {}).get("start_stage", "pretrain")
    ).lower() == "pretrain"
    siglip_loss_type = str((siglip_config or {}).get("loss_type", "cosine"))
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr, weight_decay=weight_decay)
    autoencoder.train()

    for epoch in tqdm(range(1, epochs + 1), desc="AE pretrain", leave=False):
        sums = {"total": 0.0, "rec": 0.0, "siglip": 0.0}
        total_samples = 0
        for images, _, indices in train_loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            recon, embeddings = autoencoder(images)
            rec_loss = F.mse_loss(recon, images)
            siglip_loss = embeddings.sum() * 0.0
            if siglip_pretrain:
                teacher_batch = teacher_features[indices.cpu()].to(device=device, dtype=embeddings.dtype)
                pred_teacher = autoencoder.predict_siglip(embeddings)
                if pred_teacher is None:
                    raise ValueError("SigLIP distillation is enabled but the projection head is missing.")
                siglip_loss = siglip_alignment_loss(
                    pred_teacher,
                    teacher_batch,
                    loss_type=siglip_loss_type,
                )
            loss = lambda_rec * rec_loss + lambda_siglip * siglip_loss
            loss.backward()
            optimizer.step()

            batch_size = images.shape[0]
            sums["total"] += float(loss.item()) * batch_size
            sums["rec"] += float(rec_loss.item()) * batch_size
            sums["siglip"] += float(siglip_loss.item()) * batch_size
            total_samples += batch_size

        avg_loss = sums["total"] / max(total_samples, 1)
        avg_rec = sums["rec"] / max(total_samples, 1)
        avg_siglip = sums["siglip"] / max(total_samples, 1)
        append_csv_rows(
            train_log_path,
            [
                {
                    "epoch": epoch,
                    "stage": "pretrain",
                    "outer_iteration": 0,
                    "total_loss": avg_loss,
                    "reconstruction_loss": avg_rec,
                    "pseudo_cls_loss": 0.0,
                    "contrastive_loss": 0.0,
                    "selected_pseudo_samples": 0,
                    "discovered_k": "",
                    "noise_ratio": "",
                    **_siglip_log_fields(siglip_config, teacher_info, avg_siglip, teacher_features),
                }
            ],
            TRAIN_LOG_FIELDS,
        )
        logger.info(
            "Pretrain epoch %s/%s | total=%.6f recon_loss=%.6f siglip_loss=%.6f",
            epoch,
            epochs,
            avg_loss,
            avg_rec,
            avg_siglip,
        )


@torch.no_grad()
def extract_embeddings(
    autoencoder: nn.Module,
    eval_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract latent embeddings and labels in dataset-index order."""
    autoencoder.eval()
    index_batches: list[np.ndarray] = []
    embedding_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []

    for images, labels, indices in tqdm(eval_loader, desc="Extract embeddings", leave=False):
        images = images.to(device, non_blocking=True)
        embeddings = autoencoder.encoder(images)
        index_batches.append(indices.cpu().numpy())
        embedding_batches.append(embeddings.cpu().numpy())
        label_batches.append(labels.cpu().numpy())

    indices_np = np.concatenate(index_batches)
    embeddings_np = np.concatenate(embedding_batches)
    labels_np = np.concatenate(label_batches)
    order = np.argsort(indices_np)
    return embeddings_np[order], labels_np[order]


def _conditions_to_csv(conditions: list[str] | tuple[str, ...] | None) -> str:
    if not conditions:
        return ""
    return ";".join(str(condition) for condition in conditions)


def fine_tune_with_pseudo_labels(
    autoencoder: nn.Module,
    cluster_head: nn.Module,
    train_loader: DataLoader,
    hdbscan_result: HDBSCANResult,
    training_config: dict[str, Any],
    loss_config: dict[str, Any],
    hdbscan_config: dict[str, Any],
    device: torch.device,
    outer_iteration: int,
    train_log_path: str | Path,
    stability: ClusterStabilityResult | None = None,
    contrastive_status: dict[str, Any] | None = None,
    siglip_config: dict[str, Any] | None = None,
    teacher_features: torch.Tensor | None = None,
    teacher_info: dict[str, Any] | None = None,
) -> bool:
    """Fine-tune with reconstruction plus confidence-weighted pseudo-label losses."""
    logger = logging.getLogger("hdgc")
    selected_mask = torch.as_tensor(hdbscan_result.selected_mask, dtype=torch.bool)
    pseudo_labels = torch.as_tensor(hdbscan_result.pseudo_labels, dtype=torch.long)
    probabilities = torch.as_tensor(hdbscan_result.probabilities, dtype=torch.float32)
    selected_count = int(selected_mask.sum().item())
    if contrastive_status is None:
        contrastive_status = contrastive_status_for_iteration(
            loss_config=loss_config,
            hdbscan_config=hdbscan_config,
            hdbscan_result=hdbscan_result,
            stability=stability,
            outer_iteration=outer_iteration,
        )
    settings = contrastive_status["settings"]
    contrastive_mode = str(contrastive_status["contrastive_mode"])
    contrastive_enabled = bool(contrastive_status["contrastive_enabled"])
    stable_core_mask = torch.zeros_like(selected_mask)
    if stability is not None:
        stable_core_mask = torch.as_tensor(stability.stable_core_mask, dtype=torch.bool)
        if stable_core_mask.shape != selected_mask.shape:
            raise ValueError("stable_core_mask must be aligned with the HDBSCAN result.")

    logger.info(
        (
            "HDGC iter %s pre-train | discovered_k=%s noise_ratio=%.3f "
            "selected_pseudo_samples=%s stable_core_samples=%s stable_core_fraction=%.3f "
            "label_flip_rate=%s contrastive_enabled=%s"
        ),
        outer_iteration,
        hdbscan_result.discovered_k,
        hdbscan_result.noise_ratio,
        selected_count,
        contrastive_status["stable_core_samples"],
        contrastive_status["stable_core_fraction"],
        (
            f"{contrastive_status['label_flip_rate']:.3f}"
            if np.isfinite(contrastive_status["label_flip_rate"])
            else "nan"
        ),
        contrastive_enabled,
    )
    logger.info(
        (
            "Contrastive decision iter %s | activation_mode=%s enabled=%s has_activated=%s "
            "type=%s | K=%s prev_K=%s | noise=%s prev_noise=%s noise_increase=%s | "
            "selected_fraction=%.3f stable_core_samples=%s stable_core_fraction=%.3f "
            "flip_rate=%s | failed=%s | skip=%s"
        ),
        outer_iteration,
        contrastive_status["contrastive_activation_mode"],
        contrastive_enabled,
        contrastive_status["contrastive_has_activated"],
        contrastive_status["contrastive_decision_type"],
        contrastive_status["current_discovered_k"],
        contrastive_status["previous_discovered_k"],
        (
            f"{contrastive_status['current_noise_ratio']:.3f}"
            if np.isfinite(contrastive_status["current_noise_ratio"])
            else "nan"
        ),
        (
            f"{contrastive_status['previous_noise_ratio']:.3f}"
            if contrastive_status["previous_noise_ratio"] is not None
            and np.isfinite(contrastive_status["previous_noise_ratio"])
            else "nan"
        ),
        (
            f"{contrastive_status['noise_increase']:.3f}"
            if contrastive_status["noise_increase"] is not None
            and np.isfinite(contrastive_status["noise_increase"])
            else "nan"
        ),
        contrastive_status["selected_fraction"],
        contrastive_status["stable_core_samples"],
        contrastive_status["stable_core_fraction"],
        (
            f"{contrastive_status['label_flip_rate']:.3f}"
            if np.isfinite(contrastive_status["label_flip_rate"])
            else "nan"
        ),
        contrastive_status["contrastive_failed_conditions"],
        contrastive_status["contrastive_skip_reason"],
    )
    if contrastive_mode == "stable_core":
        if contrastive_enabled:
            logger.info(
                (
                    "Stable-core contrastive: enabled at iteration %s | "
                    "stable_core_samples=%s | flip_rate=%s"
                ),
                outer_iteration,
                contrastive_status["stable_core_samples"],
                (
                    f"{contrastive_status['label_flip_rate']:.3f}"
                    if np.isfinite(contrastive_status["label_flip_rate"])
                    else "nan"
                ),
            )
        else:
            logger.warning(
                "Stable-core contrastive skipped: %s",
                contrastive_status["contrastive_skip_reason"],
            )

    if hdbscan_result.discovered_k < 2:
        logger.warning(
            "Skipping pseudo-label fine-tuning at iteration %s: HDBSCAN found %s clusters.",
            outer_iteration,
            hdbscan_result.discovered_k,
        )
        return False

    min_selected_fraction = float(hdbscan_config.get("min_selected_fraction", 0.10))
    if hdbscan_result.selected_fraction < min_selected_fraction:
        logger.warning(
            "Skipping pseudo-label fine-tuning at iteration %s: selected %.2f%% < %.2f%%.",
            outer_iteration,
            100.0 * hdbscan_result.selected_fraction,
            100.0 * min_selected_fraction,
        )
        return False

    epochs = int(training_config.get("pseudo_epochs", 5))
    lr = float(training_config.get("lr", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 1e-5))
    lambda_rec = float(loss_config.get("lambda_rec", 1.0))
    lambda_cls = float(loss_config.get("lambda_cls", 1.0))
    lambda_contrastive = float(settings["lambda_contrastive"])
    lambda_siglip = float((siglip_config or {}).get("lambda_siglip", 0.0))
    temperature = float(settings["temperature"])
    max_contrastive_samples = settings["max_samples_per_batch"]
    siglip_finetune = _siglip_is_active(siglip_config, teacher_features) and bool(
        (siglip_config or {}).get("use_in_hdgc_finetune", True)
    )
    siglip_loss_type = str((siglip_config or {}).get("loss_type", "cosine"))

    optimizer = torch.optim.Adam(
        list(autoencoder.parameters()) + list(cluster_head.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    autoencoder.train()
    cluster_head.train()

    for epoch in tqdm(range(1, epochs + 1), desc=f"HDGC iter {outer_iteration}", leave=False):
        sums = {"total": 0.0, "rec": 0.0, "siglip": 0.0, "cls": 0.0, "contrastive": 0.0}
        total_samples = 0
        batches = 0
        contrastive_batch_samples = 0

        for images, _, indices in train_loader:
            images = images.to(device, non_blocking=True)
            batch_indices = indices.cpu()
            batch_selected = selected_mask[batch_indices]
            batch_pseudo_labels = pseudo_labels[batch_indices]
            batch_probabilities = probabilities[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            recon, embeddings = autoencoder(images)
            rec_loss = F.mse_loss(recon, images)
            siglip_loss = embeddings.sum() * 0.0
            cls_loss = embeddings.sum() * 0.0
            contrastive_loss = embeddings.sum() * 0.0

            if siglip_finetune:
                teacher_batch = teacher_features[batch_indices].to(device=device, dtype=embeddings.dtype)
                pred_teacher = autoencoder.predict_siglip(embeddings)
                if pred_teacher is None:
                    raise ValueError("SigLIP distillation is enabled but the projection head is missing.")
                siglip_loss = siglip_alignment_loss(
                    pred_teacher,
                    teacher_batch,
                    loss_type=siglip_loss_type,
                )

            if batch_selected.any():
                selected_embeddings = embeddings[batch_selected.to(device)]
                selected_targets = batch_pseudo_labels[batch_selected].to(device)
                selected_weights = batch_probabilities[batch_selected].to(device)
                logits = cluster_head(selected_embeddings)
                cls_loss = weighted_cross_entropy(logits, selected_targets, selected_weights)

                if contrastive_enabled and contrastive_mode == "naive":
                    raw_count = int(batch_selected.sum().item())
                    contrastive_batch_samples += (
                        min(raw_count, max_contrastive_samples)
                        if max_contrastive_samples is not None
                        else raw_count
                    )
                    contrastive_loss = supervised_contrastive_loss(
                        selected_embeddings,
                        selected_targets,
                        temperature=temperature,
                        weights=selected_weights,
                        max_samples=max_contrastive_samples,
                    )

            if contrastive_enabled and contrastive_mode == "stable_core":
                batch_stable_core = stable_core_mask[batch_indices]
                raw_count = int(batch_stable_core.sum().item())
                contrastive_batch_samples += (
                    min(raw_count, max_contrastive_samples)
                    if max_contrastive_samples is not None
                    else raw_count
                )
                if batch_stable_core.any():
                    contrastive_loss = supervised_contrastive_loss(
                        embeddings,
                        batch_pseudo_labels.to(device),
                        stable_core_mask=batch_stable_core.to(device),
                        temperature=temperature,
                        weights=batch_probabilities.to(device),
                        max_samples=max_contrastive_samples,
                    )

            total_loss = (
                lambda_rec * rec_loss
                + lambda_siglip * siglip_loss
                + lambda_cls * cls_loss
                + lambda_contrastive * contrastive_loss
            )
            total_loss.backward()
            optimizer.step()

            batch_size = images.shape[0]
            total_samples += batch_size
            batches += 1
            sums["total"] += float(total_loss.item()) * batch_size
            sums["rec"] += float(rec_loss.item()) * batch_size
            sums["siglip"] += float(siglip_loss.item()) * batch_size
            sums["cls"] += float(cls_loss.item()) * batch_size
            sums["contrastive"] += float(contrastive_loss.item()) * batch_size

        row = {
            "epoch": epoch,
            "stage": "pseudo_finetune",
            "outer_iteration": outer_iteration,
            "total_loss": sums["total"] / max(total_samples, 1),
            "reconstruction_loss": sums["rec"] / max(total_samples, 1),
            "siglip_loss": sums["siglip"] / max(total_samples, 1),
            "pseudo_cls_loss": sums["cls"] / max(total_samples, 1),
            "contrastive_loss": sums["contrastive"] / max(total_samples, 1),
            "selected_pseudo_samples": selected_count,
            "discovered_k": hdbscan_result.discovered_k,
            "noise_ratio": hdbscan_result.noise_ratio,
            "contrastive_mode": contrastive_mode,
            "contrastive_enabled": contrastive_enabled,
            "contrastive_start_iteration": contrastive_status["contrastive_start_iteration"],
            "contrastive_confidence_threshold": contrastive_status[
                "contrastive_confidence_threshold"
            ],
            "contrastive_samples_total": contrastive_status["contrastive_samples_total"],
            "contrastive_samples_batch": contrastive_batch_samples / max(batches, 1),
            "stable_core_samples": contrastive_status["stable_core_samples"],
            "stable_core_fraction": contrastive_status["stable_core_fraction"],
            "comparable_samples": contrastive_status["comparable_samples"],
            "label_flip_rate": contrastive_status["label_flip_rate"],
            "matched_cluster_count": contrastive_status["matched_cluster_count"],
            "contrastive_activation_mode": contrastive_status["contrastive_activation_mode"],
            "contrastive_has_activated": contrastive_status["contrastive_has_activated"],
            "contrastive_decision_type": contrastive_status["contrastive_decision_type"],
            "contrastive_skip_reason": contrastive_status["contrastive_skip_reason"],
            "contrastive_failed_conditions": _conditions_to_csv(
                contrastive_status["contrastive_failed_conditions"]
            ),
            "contrastive_passed_conditions": _conditions_to_csv(
                contrastive_status["contrastive_passed_conditions"]
            ),
            "current_discovered_k": contrastive_status["current_discovered_k"],
            "previous_discovered_k": contrastive_status["previous_discovered_k"],
            "current_noise_ratio": contrastive_status["current_noise_ratio"],
            "previous_noise_ratio": contrastive_status["previous_noise_ratio"],
            "noise_increase": contrastive_status["noise_increase"],
            "selected_fraction": contrastive_status["selected_fraction"],
            **_siglip_log_fields(
                siglip_config,
                teacher_info,
                sums["siglip"] / max(total_samples, 1),
                teacher_features,
            ),
        }
        append_csv_rows(train_log_path, [row], TRAIN_LOG_FIELDS)
        logger.info(
            (
                "HDGC iter %s epoch %s/%s | total=%.6f rec=%.6f siglip=%.6f "
                "cls=%.6f contrastive=%.6f selected=%s"
            ),
            outer_iteration,
            epoch,
            epochs,
            row["total_loss"],
            row["reconstruction_loss"],
            row["siglip_loss"],
            row["pseudo_cls_loss"],
            row["contrastive_loss"],
            selected_count,
        )

    return True
