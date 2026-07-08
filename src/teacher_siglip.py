from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm


@dataclass
class TeacherFeatureResult:
    features: torch.Tensor
    feature_dim: int
    cache_path: Path | None
    cache_used: bool
    model_id: str
    device: torch.device
    torch_dtype: torch.dtype


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def teacher_enabled(config: dict[str, Any]) -> bool:
    teacher_config = config.get("teacher", {})
    distill_config = config.get("siglip_distillation", {})
    return _as_bool(teacher_config.get("enabled", False)) and _as_bool(distill_config.get("enabled", False))


def resolve_teacher_device(device_config: str) -> torch.device:
    requested = str(device_config or "auto").strip().lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if device.type == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return device
        return torch.device("cpu")
    return device


def resolve_teacher_torch_dtype(device: torch.device, dtype_config: str | None = "auto") -> torch.dtype:
    requested = str(dtype_config or "auto").strip().lower()
    if requested == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if requested in {"float32", "fp32"}:
        return torch.float32
    if requested in {"float16", "fp16", "half"}:
        return torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(
        "Unsupported teacher.torch_dtype=%r. Use auto, float32, float16, or bfloat16."
        % dtype_config
    )


def load_siglip_teacher(
    model_id: str,
    device: torch.device,
    torch_dtype: torch.dtype | None = None,
    low_memory: bool = False,
) -> tuple[Any, Any]:
    try:
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "SigLIP teacher support requires transformers. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    if low_memory:
        load_kwargs["low_cpu_mem_usage"] = True
    try:
        model = AutoModel.from_pretrained(model_id, **load_kwargs).to(device).eval()
    except TypeError:
        logging.getLogger("hdgc").warning(
            "Retrying SigLIP model load without optional dtype/low-memory kwargs."
        )
        model = AutoModel.from_pretrained(model_id).to(device).eval()
    model.requires_grad_(False)
    return processor, model


def _available_output_attributes(output: Any) -> list[str]:
    names: list[str] = []
    if isinstance(output, Mapping) or hasattr(output, "keys"):
        try:
            names.extend(str(name) for name in output.keys())
        except Exception:
            pass

    for name in ("image_embeds", "pooler_output", "last_hidden_state"):
        if hasattr(output, name):
            names.append(name)

    try:
        for name in dir(output):
            if name.startswith("_"):
                continue
            try:
                value = getattr(output, name)
            except Exception:
                names.append(name)
                continue
            if not callable(value):
                names.append(name)
    except Exception:
        pass
    return sorted(set(names))


def _output_value(output: Any, name: str) -> Any:
    if isinstance(output, Mapping):
        value = output.get(name)
        if value is not None:
            return value
    return getattr(output, name, None)


def _ensure_2d_feature_tensor(tensor: torch.Tensor, source: str) -> torch.Tensor:
    if not torch.is_tensor(tensor):
        raise TypeError(f"SigLIP feature output {source} is not a tensor: {type(tensor)!r}")
    if tensor.ndim == 0:
        raise ValueError(f"SigLIP feature output {source} is scalar; expected [B, D].")
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    if tensor.shape[0] <= 0:
        raise ValueError(f"SigLIP feature output {source} has empty batch dimension: {tuple(tensor.shape)}")
    return tensor.flatten(start_dim=1)


def extract_feature_tensor_with_source(output: Any) -> tuple[torch.Tensor, str]:
    if torch.is_tensor(output):
        return _ensure_2d_feature_tensor(output, "tensor"), "tensor"

    for attr_name in ("image_embeds", "pooler_output"):
        value = _output_value(output, attr_name)
        if torch.is_tensor(value):
            return _ensure_2d_feature_tensor(value, attr_name), attr_name

    last_hidden_state = _output_value(output, "last_hidden_state")
    if torch.is_tensor(last_hidden_state):
        if last_hidden_state.ndim == 3:
            if last_hidden_state.shape[1] <= 0:
                raise ValueError(
                    "SigLIP last_hidden_state has no token dimension; "
                    f"shape={tuple(last_hidden_state.shape)}"
                )
            features = last_hidden_state[:, 0, :]
            return _ensure_2d_feature_tensor(features, "last_hidden_state[:, 0, :]"), "last_hidden_state[:, 0, :]"
        return _ensure_2d_feature_tensor(last_hidden_state, "last_hidden_state"), "last_hidden_state"

    if isinstance(output, (tuple, list)):
        for index, value in enumerate(output):
            if torch.is_tensor(value):
                source = f"{type(output).__name__}[{index}]"
                return _ensure_2d_feature_tensor(value, source), source

    attrs = ", ".join(_available_output_attributes(output)) or "<none>"
    raise TypeError(
        "Could not extract a 2D SigLIP image feature tensor from output "
        f"type {type(output)!r}. Available attributes: {attrs}"
    )


def extract_feature_tensor(output: Any) -> torch.Tensor:
    """
    Convert possible Hugging Face model outputs into a 2D image feature tensor [B, D].
    Supported cases:
    1. output is already a torch.Tensor
    2. output has image_embeds
    3. output has pooler_output
    4. output has last_hidden_state
       - if last_hidden_state is [B, T, D], use CLS token output[:, 0, :]
       - or mean-pool if there is no CLS convention
    5. output is tuple/list and first valid tensor is used
    Otherwise raise a clear TypeError showing type(output) and available attributes.
    """
    features, _ = extract_feature_tensor_with_source(output)
    return features


def _pil_images(
    images: torch.Tensor,
    *,
    input_size: int,
    grayscale_to_rgb: bool,
) -> list[Any]:
    pil_images = []
    for image in images.detach().cpu():
        if grayscale_to_rgb and image.ndim == 3 and image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        pil = to_pil_image(image.clamp(0, 1))
        if input_size > 0:
            pil = pil.resize((input_size, input_size))
        pil_images.append(pil)
    return pil_images


def prepare_images_for_siglip(
    images: torch.Tensor,
    processor: Any,
    input_size: int,
    grayscale_to_rgb: bool,
    device: torch.device,
    model_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    pil_images = _pil_images(
        images,
        input_size=int(input_size),
        grayscale_to_rgb=bool(grayscale_to_rgb),
    )
    inputs = processor(images=pil_images, return_tensors="pt")
    prepared: dict[str, torch.Tensor] = {}
    for key, value in inputs.items():
        if not torch.is_tensor(value):
            continue
        if model_dtype is not None and torch.is_floating_point(value):
            value = value.to(dtype=model_dtype)
        prepared[key] = value.to(device)
    return prepared


def _sanitize_model_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id.replace("/", "_")).strip("_")


def _unwrap_dataset(dataset: Dataset) -> Dataset:
    return getattr(dataset, "dataset", dataset)


def _dataset_cache_metadata(dataset: Dataset) -> dict[str, Any]:
    base_dataset = _unwrap_dataset(dataset)
    metadata = getattr(base_dataset, "teacher_cache_metadata", None)
    if not metadata:
        return {}
    return dict(metadata)


def _format_outlier_fraction(value: Any) -> str:
    return f"{float(value):.2f}"


def _mixed_cache_folder(
    dataset_name: str,
    dataset_size: int,
    model_id: str,
    input_size: int,
    dtype_name: str,
    dataset_metadata: dict[str, Any],
) -> str:
    total_samples = int(dataset_metadata.get("total_samples", dataset_size))
    outlier_fraction = _format_outlier_fraction(dataset_metadata.get("outlier_fraction", 0.0))
    seed = int(dataset_metadata.get("seed", 0))
    return (
        f"{dataset_name}_n{total_samples}_out{outlier_fraction}_seed{seed}_"
        f"{_sanitize_model_id(model_id)}_{input_size}_{dtype_name}"
    )


def _cache_paths(
    dataset_name: str,
    split: str,
    dataset_size: int,
    teacher_config: dict[str, Any],
    dataset_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    model_id = str(teacher_config.get("model_id", "google/siglip2-base-patch16-224"))
    input_size = int(teacher_config.get("input_size", 224))
    dtype_name = str(teacher_config.get("feature_dtype", "float32"))
    cache_dir = Path(teacher_config.get("cache_dir", "./data/teacher_cache"))
    dataset_metadata = dataset_metadata or {}
    if dataset_name == "mnist_emnist_outlier" or dataset_metadata:
        folder = _mixed_cache_folder(
            dataset_name,
            dataset_size,
            model_id,
            input_size,
            dtype_name,
            dataset_metadata,
        )
    else:
        folder = (
            f"{dataset_name}_{split}_n{dataset_size}_"
            f"{_sanitize_model_id(model_id)}_{input_size}_{dtype_name}"
        )
    run_dir = cache_dir / folder
    return run_dir / "features.pt", run_dir / "meta.json"


def _expected_cache_metadata(
    dataset_name: str,
    split: str,
    dataset_size: int,
    teacher_config: dict[str, Any],
    dataset_metadata: dict[str, Any] | None = None,
    feature_dim: int | None = None,
) -> dict[str, Any]:
    metadata = dataset_metadata or {}
    expected = {
        "dataset_name": dataset_name,
        "split": split,
        "dataset_size": int(dataset_size),
        "model_id": str(teacher_config.get("model_id", "google/siglip2-base-patch16-224")),
        "normalize_features": _as_bool(teacher_config.get("normalize_features", True)),
        "input_size": int(teacher_config.get("input_size", 224)),
        "grayscale_to_rgb": _as_bool(teacher_config.get("grayscale_to_rgb", True)),
        "feature_dtype": str(teacher_config.get("feature_dtype", "float32")),
    }
    if feature_dim is not None:
        expected["feature_dim"] = int(feature_dim)
    if metadata:
        expected.update(
            {
                "total_samples": int(metadata.get("total_samples", dataset_size)),
                "outlier_fraction": float(metadata.get("outlier_fraction", 0.0)),
                "inlier_count": int(metadata.get("inlier_count", dataset_size)),
                "outlier_count": int(metadata.get("outlier_count", 0)),
                "seed": int(metadata.get("seed", 0)),
            }
        )
        expected["dataset"] = {"name": dataset_name}
    return expected


def _cache_metadata_matches(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> tuple[bool, str]:
    keys = [
        "dataset_name",
        "split",
        "dataset_size",
        "model_id",
        "normalize_features",
        "input_size",
        "grayscale_to_rgb",
        "feature_dtype",
        "total_samples",
        "outlier_fraction",
        "inlier_count",
        "outlier_count",
        "seed",
    ]
    for key in keys:
        if key not in expected:
            continue
        actual_value = actual.get(key)
        expected_value = expected[key]
        if isinstance(expected_value, float):
            if actual_value is None or abs(float(actual_value) - expected_value) > 1e-12:
                return False, f"{key}: expected {expected_value!r}, found {actual_value!r}"
        elif actual_value != expected_value:
            return False, f"{key}: expected {expected_value!r}, found {actual_value!r}"
    if "dataset" in expected:
        actual_dataset = actual.get("dataset", {})
        if not isinstance(actual_dataset, Mapping) or actual_dataset.get("name") != expected["dataset"]["name"]:
            return False, f"dataset.name: expected {expected['dataset']['name']!r}, found {actual_dataset!r}"
    return True, ""


def _load_cached_features(
    features_path: Path,
    meta_path: Path,
    dataset_size: int,
    teacher_config: dict[str, Any],
    dataset_name: str,
    split: str,
    dataset_metadata: dict[str, Any] | None = None,
) -> torch.Tensor | None:
    if not features_path.exists() or not meta_path.exists():
        return None
    logger = logging.getLogger("hdgc")
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    expected = _expected_cache_metadata(
        dataset_name,
        split,
        dataset_size,
        teacher_config,
        dataset_metadata=dataset_metadata,
    )
    matches, reason = _cache_metadata_matches(meta, expected)
    if not matches:
        logger.warning("Teacher feature cache metadata mismatch at %s; recomputing. %s", meta_path, reason)
        return None
    features = torch.load(features_path, map_location="cpu")
    if not torch.is_tensor(features) or features.ndim != 2 or features.shape[0] != dataset_size:
        logger.warning("Teacher feature cache tensor mismatch at %s; recomputing.", features_path)
        return None
    dtype_name = str(teacher_config.get("feature_dtype", "float32")).lower()
    return features.half() if dtype_name == "float16" else features.float()


@torch.no_grad()
def extract_siglip_features(
    dataset: Dataset,
    dataset_name: str,
    split: str,
    teacher_config: dict[str, Any],
    seed: int,
) -> TeacherFeatureResult:
    del seed
    model_id = str(teacher_config.get("model_id", "google/siglip2-base-patch16-224"))
    device = resolve_teacher_device(str(teacher_config.get("device", "auto")))
    model_dtype = resolve_teacher_torch_dtype(device, str(teacher_config.get("torch_dtype", "auto")))
    low_memory = _as_bool(teacher_config.get("low_memory", False))
    logger = logging.getLogger("hdgc")
    logger.info(
        (
            "Loading SigLIP teacher | model_id=%s resolved_device=%s torch_dtype=%s "
            "low_memory=%s"
        ),
        model_id,
        device,
        model_dtype,
        low_memory,
    )
    processor, model = load_siglip_teacher(
        model_id,
        device,
        torch_dtype=model_dtype,
        low_memory=low_memory,
    )
    batch_size = int(teacher_config.get("batch_size", 64))
    input_size = int(teacher_config.get("input_size", 224))
    grayscale_to_rgb = _as_bool(teacher_config.get("grayscale_to_rgb", True))
    normalize_features = _as_bool(teacher_config.get("normalize_features", True))
    dtype_name = str(teacher_config.get("feature_dtype", "float32")).lower()
    logger.info(
        "Extracting SigLIP teacher features | model_id=%s input_size=%s batch_size=%s normalize=%s",
        model_id,
        input_size,
        batch_size,
        normalize_features,
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feature_tensor: torch.Tensor | None = None
    for images, _, indices in tqdm(loader, desc="Extract SigLIP teacher", leave=False):
        inputs = prepare_images_for_siglip(
            images,
            processor,
            input_size,
            grayscale_to_rgb,
            device,
            model_dtype=model_dtype,
        )
        raw_output = model.get_image_features(**inputs)
        features, feature_source = extract_feature_tensor_with_source(raw_output)
        if feature_tensor is None:
            logger.info("SigLIP raw image feature output type: %s", type(raw_output).__name__)
            logger.info(
                "SigLIP extracted image features: source=%s shape=%s dtype=%s",
                feature_source,
                tuple(features.shape),
                features.dtype,
            )
        features = features.detach()
        if features.ndim != 2:
            raise ValueError(f"SigLIP features must be 2D [B, D], got shape {tuple(features.shape)}")
        if features.shape[0] != images.shape[0]:
            raise ValueError(
                "SigLIP feature batch size mismatch: "
                f"got {features.shape[0]} features for {images.shape[0]} images"
            )
        if normalize_features:
            features = F.normalize(features, dim=1, eps=1e-8)
        features = features.cpu().float()
        if feature_tensor is None:
            feature_tensor = torch.empty(len(dataset), features.shape[1], dtype=torch.float32)
        feature_tensor[indices.cpu().long()] = features

    if feature_tensor is None:
        feature_tensor = torch.empty(len(dataset), 0, dtype=torch.float32)
    if dtype_name == "float16":
        feature_tensor = feature_tensor.half()
    else:
        feature_tensor = feature_tensor.float()

    return TeacherFeatureResult(
        features=feature_tensor,
        feature_dim=int(feature_tensor.shape[1]),
        cache_path=None,
        cache_used=False,
        model_id=model_id,
        device=device,
        torch_dtype=model_dtype,
    )


def get_or_create_teacher_features(
    dataset: Dataset,
    dataset_name: str,
    split: str,
    teacher_config: dict[str, Any],
    seed: int,
) -> TeacherFeatureResult:
    model_id = str(teacher_config.get("model_id", "google/siglip2-base-patch16-224"))
    device = resolve_teacher_device(str(teacher_config.get("device", "auto")))
    model_dtype = resolve_teacher_torch_dtype(device, str(teacher_config.get("torch_dtype", "auto")))
    dataset_metadata = _dataset_cache_metadata(dataset)
    features_path, meta_path = _cache_paths(
        dataset_name,
        split,
        len(dataset),
        teacher_config,
        dataset_metadata=dataset_metadata,
    )

    logger = logging.getLogger("hdgc")
    cache_enabled = _as_bool(teacher_config.get("cache_features", True))
    force_recompute = _as_bool(teacher_config.get("force_recompute", False))
    logger.info(
        "Teacher feature cache | path=%s cache_enabled=%s force_recompute=%s",
        features_path,
        cache_enabled,
        force_recompute,
    )
    if cache_enabled and not force_recompute:
        cached = _load_cached_features(
            features_path,
            meta_path,
            len(dataset),
            teacher_config,
            dataset_name,
            split,
            dataset_metadata=dataset_metadata,
        )
        if cached is not None:
            logger.info("Using cached SigLIP teacher features | shape=%s", tuple(cached.shape))
            return TeacherFeatureResult(
                features=cached,
                feature_dim=int(cached.shape[1]),
                cache_path=features_path,
                cache_used=True,
                model_id=model_id,
                device=device,
                torch_dtype=model_dtype,
            )

    logger.info("Recomputing SigLIP teacher features.")
    result = extract_siglip_features(dataset, dataset_name, split, teacher_config, seed)
    result.cache_path = features_path if cache_enabled else None
    result.cache_used = False
    if cache_enabled:
        features_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.features.cpu(), features_path)
        meta = {
            **_expected_cache_metadata(
                dataset_name,
                split,
                len(dataset),
                teacher_config,
                dataset_metadata=dataset_metadata,
                feature_dim=result.feature_dim,
            ),
            "torch_dtype": str(result.torch_dtype).replace("torch.", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info("Saved SigLIP teacher feature cache | path=%s shape=%s", features_path, tuple(result.features.shape))
    return result
