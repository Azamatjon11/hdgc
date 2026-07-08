from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Cross entropy weighted by HDBSCAN confidence probabilities."""
    losses = F.cross_entropy(logits, targets, reduction="none")
    weights = weights.to(losses.dtype)
    denom = weights.sum().clamp_min(1e-8)
    return (losses * weights).sum() / denom


def siglip_alignment_loss(
    pred_features: torch.Tensor,
    teacher_features: torch.Tensor,
    loss_type: str = "cosine",
) -> torch.Tensor:
    """Align student-predicted features to frozen SigLIP teacher features."""
    if pred_features.numel() == 0 or teacher_features.numel() == 0:
        return pred_features.sum() * 0.0
    teacher_features = teacher_features.to(device=pred_features.device, dtype=pred_features.dtype)
    loss_name = str(loss_type).strip().lower()

    pred_norm = F.normalize(pred_features, dim=1, eps=1e-8)
    teacher_norm = F.normalize(teacher_features, dim=1, eps=1e-8)
    if loss_name == "cosine":
        return (1.0 - (pred_norm * teacher_norm).sum(dim=1)).mean()
    if loss_name == "mse":
        return F.mse_loss(pred_norm, teacher_norm)
    raise ValueError(f"Unsupported SigLIP alignment loss_type: {loss_type}")


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    stable_core_mask: torch.Tensor | None = None,
    temperature: float = 0.2,
    weights: torch.Tensor | None = None,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Supervised contrastive loss over selected pseudo-labeled samples.

    When ``stable_core_mask`` is provided, only stable high-confidence samples
    contribute to the loss. Early pseudo-labels can drift, so stable-core mode
    deliberately ignores noisy, low-confidence, and cluster-changing samples.
    """
    if stable_core_mask is not None:
        selected = stable_core_mask.to(device=embeddings.device, dtype=torch.bool)
        if selected.ndim != 1 or selected.shape[0] != embeddings.shape[0]:
            raise ValueError("stable_core_mask must be a 1D tensor aligned with embeddings.")
        embeddings = embeddings[selected]
        labels = labels.to(embeddings.device)[selected]
        if weights is not None:
            weights = weights.to(embeddings.device)[selected]
    else:
        labels = labels.to(embeddings.device)
        if weights is not None:
            weights = weights.to(embeddings.device)

    if max_samples is not None and embeddings.shape[0] > max_samples:
        sample_indices = torch.randperm(embeddings.shape[0], device=embeddings.device)[:max_samples]
        embeddings = embeddings[sample_indices]
        labels = labels[sample_indices]
        if weights is not None:
            weights = weights[sample_indices]

    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0.0
    if torch.unique(labels).numel() < 2:
        return embeddings.sum() * 0.0

    z = F.normalize(embeddings, dim=1)
    logits = torch.matmul(z, z.T) / max(float(temperature), 1e-8)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    same_label = labels[:, None].eq(labels[None, :])
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    positive_mask = same_label & ~eye
    valid_anchor = positive_mask.sum(dim=1) > 0
    if not valid_anchor.any():
        return embeddings.sum() * 0.0

    logits_mask = ~eye
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
    losses = -mean_log_prob_pos[valid_anchor]

    if weights is not None:
        anchor_weights = weights[valid_anchor].to(losses.dtype)
        return (losses * anchor_weights).sum() / anchor_weights.sum().clamp_min(1e-8)
    return losses.mean()
