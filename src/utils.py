from __future__ import annotations

import csv
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(config: dict[str, Any], path: str | Path) -> None:
    """Save a YAML config copy for reproducibility."""
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device(requested: str | None = None) -> torch.device:
    """Return a safe torch device, falling back to CPU when CUDA is unavailable."""
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA was requested but is unavailable; using CPU.")
            return torch.device("cpu")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_run_dirs(run_name: str, output_root: str | Path = "outputs") -> dict[str, Path]:
    """Create the requested output directory structure."""
    run_dir = Path(output_root) / run_name
    dirs = {
        "run": run_dir,
        "labels": run_dir / "labels",
        "embeddings": run_dir / "embeddings",
        "checkpoints": run_dir / "checkpoints",
        "figures": run_dir / "figures",
        "stability": run_dir / "stability",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_contrastive_settings(
    loss_config: dict[str, Any],
    hdbscan_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return contrastive settings with backward-compatible defaults."""
    hdbscan_config = hdbscan_config or {}
    lambda_contrastive = float(loss_config.get("lambda_contrastive", 0.0))
    mode = loss_config.get("contrastive_mode")
    if mode is None:
        mode = "none" if lambda_contrastive <= 0.0 else "naive"
    mode = str(mode).strip().lower()
    if mode not in {"none", "naive", "stable_core"}:
        logging.warning("Unknown contrastive_mode=%r; disabling contrastive loss.", mode)
        mode = "none"

    max_samples = loss_config.get("max_contrastive_samples_per_batch")
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples <= 0:
            max_samples = None

    activation_mode = loss_config.get("contrastive_activation_mode")
    if activation_mode is None:
        if lambda_contrastive <= 0.0 or mode == "none":
            activation_mode = "none"
        else:
            activation_mode = "fixed"
    activation_mode = str(activation_mode).strip().lower()
    if activation_mode not in {"none", "fixed", "adaptive"}:
        logging.warning(
            "Unknown contrastive_activation_mode=%r; falling back to fixed activation.",
            activation_mode,
        )
        activation_mode = "fixed"

    return {
        "mode": mode,
        "lambda_contrastive": lambda_contrastive,
        "temperature": float(loss_config.get("contrastive_temperature", 0.2)),
        "activation_mode": activation_mode,
        "start_iteration": int(loss_config.get("contrastive_start_iteration", 1)),
        "confidence_threshold": float(
            loss_config.get(
                "contrastive_confidence_threshold",
                hdbscan_config.get("confidence_threshold", 0.70),
            )
        ),
        "require_previous_confidence": _as_bool(loss_config.get("require_previous_confidence", False)),
        "min_samples": int(loss_config.get("min_contrastive_samples", 2)),
        "max_samples_per_batch": max_samples,
        "adaptive_min_warmup_iterations": int(loss_config.get("adaptive_min_warmup_iterations", 2)),
        "adaptive_min_stable_core_fraction": float(
            loss_config.get("adaptive_min_stable_core_fraction", 0.20)
        ),
        "adaptive_max_label_flip_rate": float(
            loss_config.get("adaptive_max_label_flip_rate", 0.01)
        ),
        "adaptive_max_noise_ratio": float(loss_config.get("adaptive_max_noise_ratio", 0.35)),
        "adaptive_max_noise_increase": float(
            loss_config.get("adaptive_max_noise_increase", 0.01)
        ),
        "adaptive_min_selected_fraction": float(
            loss_config.get("adaptive_min_selected_fraction", 0.50)
        ),
        "adaptive_require_k_not_increased_before_activation": _as_bool(
            loss_config.get("adaptive_require_k_not_increased_before_activation", True)
        ),
        "adaptive_latch_once_enabled": _as_bool(
            loss_config.get("adaptive_latch_once_enabled", True)
        ),
        "adaptive_stop_on_safety_failure": _as_bool(
            loss_config.get("adaptive_stop_on_safety_failure", True)
        ),
        "adaptive_safety_min_stable_core_fraction": float(
            loss_config.get("adaptive_safety_min_stable_core_fraction", 0.15)
        ),
        "adaptive_safety_max_label_flip_rate": float(
            loss_config.get("adaptive_safety_max_label_flip_rate", 0.05)
        ),
        "adaptive_safety_max_noise_ratio": float(
            loss_config.get("adaptive_safety_max_noise_ratio", 0.45)
        ),
        "adaptive_safety_max_k_jump": int(loss_config.get("adaptive_safety_max_k_jump", 1)),
    }


def setup_logging(run_dir: str | Path) -> logging.Logger:
    """Configure console and file logging for one run."""
    logger = logging.getLogger("hdgc")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(Path(run_dir) / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def append_csv_rows(
    path: str | Path,
    rows: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    fieldnames: list[str],
) -> None:
    """Append rows to a CSV file, writing the header on first use."""
    if not rows:
        return
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def save_torch_checkpoint(
    path: str | Path,
    autoencoder: torch.nn.Module,
    cluster_head: torch.nn.Module | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model state for the autoencoder and optional cluster head."""
    checkpoint: dict[str, Any] = {"autoencoder": autoencoder.state_dict()}
    if cluster_head is not None:
        checkpoint["cluster_head"] = cluster_head.state_dict()
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, Path(path))


def load_autoencoder_checkpoint(
    path: str | Path,
    autoencoder: torch.nn.Module,
    device: torch.device,
) -> bool:
    """Load an autoencoder checkpoint if it exists. Returns whether loading worked."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        logging.warning("Checkpoint not found: %s", ckpt_path)
        return False
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = checkpoint.get("autoencoder", checkpoint)
    autoencoder.load_state_dict(state)
    return True


def apply_debug_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Reduce runtime while preserving the full pipeline in debug mode."""
    config = dict(config)
    config.setdefault("training", {})
    config["training"] = dict(config["training"])
    config["training"]["pretrain_epochs"] = 2
    config["training"]["pseudo_epochs"] = 1
    config["training"]["outer_iterations"] = 1
    return config
