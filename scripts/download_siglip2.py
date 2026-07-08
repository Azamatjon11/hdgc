from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.teacher_siglip import (
    extract_feature_tensor_with_source,
    load_siglip_teacher,
    resolve_teacher_device,
    resolve_teacher_torch_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/cache a SigLIP 2 teacher model.")
    parser.add_argument(
        "--model_id",
        default="google/siglip2-base-patch16-224",
        help="Hugging Face model id.",
    )
    parser.add_argument(
        "--dummy_image_count",
        type=int,
        default=2,
        help="Number of dummy RGB images for an image-feature extraction smoke test.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for the smoke test. Defaults to cpu for memory-safe downloads.",
    )
    parser.add_argument(
        "--torch_dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Torch dtype for the loaded model.",
    )
    parser.add_argument(
        "--low_memory",
        dest="low_memory",
        action="store_true",
        default=True,
        help="Load with low_cpu_mem_usage=True when supported by transformers.",
    )
    parser.add_argument(
        "--no_low_memory",
        dest="low_memory",
        action="store_false",
        help="Disable low-memory loading.",
    )
    return parser.parse_args()


def _dummy_images(count: int) -> list[Image.Image]:
    images = []
    for index in range(count):
        color = ((index * 67) % 255, (index * 113) % 255, (index * 31) % 255)
        images.append(Image.new("RGB", (224, 224), color=color))
    return images


def check_image_feature_extraction(
    processor,
    model,
    image_count: int,
    model_dtype: torch.dtype,
) -> tuple[str, str, tuple[int, ...], torch.dtype]:
    if image_count <= 0:
        raise ValueError("dummy_image_count must be positive.")
    device = next(model.parameters()).device
    inputs = processor(images=_dummy_images(image_count), return_tensors="pt")
    inputs = {
        key: value.to(device=device, dtype=model_dtype) if torch.is_floating_point(value) else value.to(device)
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }
    with torch.inference_mode():
        raw_output = model.get_image_features(**inputs)
        features, source = extract_feature_tensor_with_source(raw_output)
    features = features.detach().cpu()
    if features.ndim != 2:
        raise RuntimeError(f"Expected 2D image features [B, D], got {tuple(features.shape)}")
    if features.shape[0] != image_count:
        raise RuntimeError(f"Expected {image_count} image features, got {features.shape[0]}")
    print(f"Raw feature output type: {type(raw_output).__name__}")
    print(f"Feature source: {source}")
    print(f"Feature shape: {tuple(features.shape)}")
    print(f"Feature dtype: {features.dtype}")
    return type(raw_output).__name__, source, tuple(features.shape), features.dtype


def main() -> None:
    args = parse_args()

    print(f"Model id: {args.model_id}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    print(f"MPS available: {mps_available}")
    device = resolve_teacher_device(args.device)
    model_dtype = resolve_teacher_torch_dtype(device, args.torch_dtype)
    print(f"Device: {device}")
    print(f"Model dtype: {model_dtype}")
    print(f"Low-memory loading: {args.low_memory}")
    try:
        processor, model = load_siglip_teacher(
            args.model_id,
            device,
            torch_dtype=model_dtype,
            low_memory=args.low_memory,
        )
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc
    param_count = sum(param.numel() for param in model.parameters())
    print(f"Processor: {processor.__class__.__name__}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameter count: {param_count:,}")
    check_image_feature_extraction(processor, model, args.dummy_image_count, model_dtype)
    print("SigLIP 2 download/cache succeeded.")


if __name__ == "__main__":
    main()
