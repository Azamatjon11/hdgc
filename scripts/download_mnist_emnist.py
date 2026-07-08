from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_mnist_emnist_outlier_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/check MNIST + EMNIST letters outlier benchmark data.")
    parser.add_argument("--data_dir", default="./data", help="Torchvision data directory.")
    parser.add_argument("--total_samples", type=int, default=60000)
    parser.add_argument("--outlier_fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transform = transforms.ToTensor()
    mnist = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    emnist = datasets.EMNIST(args.data_dir, split="letters", train=True, download=True, transform=transform)
    print(f"MNIST train size: {len(mnist)}")
    print(f"EMNIST letters train size: {len(emnist)}")

    mixed = build_mnist_emnist_outlier_dataset(
        {
            "data_dir": args.data_dir,
            "total_samples": args.total_samples,
            "outlier_fraction": args.outlier_fraction,
            "seed": args.seed,
            "stratified_inliers": True,
        },
        seed=args.seed,
        debug=False,
    )
    image, label = mixed[0]
    outlier_count = int(np.sum(mixed.is_outlier == 1))
    inlier_count = int(np.sum(mixed.is_outlier == 0))
    print(f"Mixed total samples: {len(mixed)}")
    print(f"MNIST inliers: {inlier_count}")
    print(f"EMNIST outliers: {outlier_count}")
    print(f"Outlier fraction: {outlier_count / len(mixed):.2f}")
    print(f"First image shape: {tuple(image.shape)}")
    print(f"First cluster label: {label}")
    print(f"Cluster label examples: {mixed.cluster_labels[:20].tolist()}")
    print(f"Original label examples: {mixed.original_labels[:20].tolist()}")
    print(f"Source examples: {mixed.source[:20].tolist()}")
    print("MNIST + EMNIST letters download/check succeeded.")


if __name__ == "__main__":
    main()
