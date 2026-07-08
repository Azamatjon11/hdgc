from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def _orient_emnist_letter(image: Any) -> Any:
    image = transforms.functional.rotate(image, -90)
    return transforms.functional.hflip(image)


@dataclass
class DatasetBundle:
    """Training/evaluation loaders plus labels aligned to eval_loader order."""

    name: str
    train_loader: DataLoader
    eval_loader: DataLoader
    train_dataset: Dataset
    eval_dataset: Dataset
    y_eval: np.ndarray
    input_shape: tuple[int, int, int]
    is_outlier: np.ndarray | None = None
    source: np.ndarray | None = None
    original_labels: np.ndarray | None = None
    cluster_labels: np.ndarray | None = None
    metadata: dict[str, Any] | None = None


class IndexedDataset(Dataset):
    """Wrap a dataset so every item includes its index in this wrapped dataset."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, int(label), int(index)


class MNISTEMNISTOutlierDataset(Dataset):
    """Mixed MNIST inlier and EMNIST-letter outlier benchmark dataset.

    Labels returned from this dataset are evaluation labels only. MNIST digits
    keep labels 0-9; EMNIST letters use -1 so HDBSCAN noise predictions can be
    compared against true outliers without training on that flag.
    """

    def __init__(
        self,
        *,
        data_dir: str | Path,
        total_samples: int,
        outlier_fraction: float,
        seed: int,
        stratified_inliers: bool,
    ) -> None:
        if total_samples <= 0:
            raise ValueError("total_samples must be positive.")
        if not 0.0 <= outlier_fraction < 1.0:
            raise ValueError("outlier_fraction must be in [0, 1).")

        self.name = "mnist_emnist_outlier"
        self.total_samples = int(total_samples)
        self.outlier_fraction = float(outlier_fraction)
        self.seed = int(seed)
        self.stratified_inliers = bool(stratified_inliers)
        self.inlier_count = int(round(self.total_samples * (1.0 - self.outlier_fraction)))
        self.outlier_count = self.total_samples - self.inlier_count

        self.mnist = datasets.MNIST(
            data_dir,
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        emnist_transform = transforms.Compose(
            [
                transforms.Lambda(_orient_emnist_letter),
                transforms.ToTensor(),
            ]
        )
        self.emnist = datasets.EMNIST(
            data_dir,
            split="letters",
            train=True,
            download=True,
            transform=emnist_transform,
        )

        mnist_targets = _targets(self.mnist)
        emnist_targets = _targets(self.emnist)
        rng = np.random.default_rng(self.seed)
        mnist_indices = self._sample_mnist_indices(mnist_targets, rng)
        emnist_indices = self._sample_without_replacement(
            np.arange(len(self.emnist), dtype=np.int64),
            self.outlier_count,
            rng,
            "EMNIST letters",
        )

        records: list[tuple[str, int, int, int, int]] = []
        for index in mnist_indices:
            label = int(mnist_targets[index])
            records.append(("mnist", int(index), label, 0, label))
        for index in emnist_indices:
            label = int(emnist_targets[index])
            records.append(("emnist_letters", int(index), -1, 1, label))

        order = rng.permutation(len(records))
        self.records = [records[int(i)] for i in order]
        self.source = np.asarray([record[0] for record in self.records], dtype=object)
        self.base_indices = np.asarray([record[1] for record in self.records], dtype=np.int64)
        self.cluster_labels = np.asarray([record[2] for record in self.records], dtype=np.int64)
        self.is_outlier = np.asarray([record[3] for record in self.records], dtype=np.int64)
        self.original_labels = np.asarray([record[4] for record in self.records], dtype=np.int64)
        self.teacher_cache_metadata = {
            "dataset_name": self.name,
            "total_samples": self.total_samples,
            "outlier_fraction": self.outlier_fraction,
            "inlier_count": self.inlier_count,
            "outlier_count": self.outlier_count,
            "seed": self.seed,
        }

    @staticmethod
    def _sample_without_replacement(
        candidates: np.ndarray,
        count: int,
        rng: np.random.Generator,
        source_name: str,
    ) -> np.ndarray:
        if count < 0:
            raise ValueError("sample count must be non-negative.")
        if count > len(candidates):
            raise ValueError(f"Requested {count} samples from {source_name}, but only {len(candidates)} exist.")
        if count == 0:
            return np.asarray([], dtype=np.int64)
        return rng.choice(candidates, size=count, replace=False).astype(np.int64)

    def _sample_mnist_indices(
        self,
        targets: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if not self.stratified_inliers:
            return self._sample_without_replacement(
                np.arange(len(self.mnist), dtype=np.int64),
                self.inlier_count,
                rng,
                "MNIST",
            )

        indices: list[np.ndarray] = []
        base = self.inlier_count // 10
        remainder = self.inlier_count % 10
        for digit in range(10):
            count = base + (1 if digit < remainder else 0)
            digit_candidates = np.flatnonzero(targets == digit)
            indices.append(self._sample_without_replacement(digit_candidates, count, rng, f"MNIST digit {digit}"))
        sampled = np.concatenate(indices) if indices else np.asarray([], dtype=np.int64)
        return sampled[rng.permutation(len(sampled))]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        source, base_index, cluster_label, _, _ = self.records[index]
        if source == "mnist":
            image, _ = self.mnist[base_index]
        else:
            image, _ = self.emnist[base_index]
        return image, int(cluster_label)


def _normalise_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def _load_torchvision_dataset(name: str, data_dir: str | Path, train: bool) -> Dataset:
    transform = transforms.ToTensor()
    dataset_name = _normalise_name(name)
    if dataset_name == "mnist":
        return datasets.MNIST(data_dir, train=train, download=True, transform=transform)
    if dataset_name in {"fashion_mnist", "fashionmnist"}:
        return datasets.FashionMNIST(data_dir, train=train, download=True, transform=transform)
    if dataset_name in {"emnist_letters", "emnistletters"}:
        return datasets.EMNIST(data_dir, split="letters", train=train, download=True, transform=transform)
    raise ValueError(f"Unsupported dataset: {name}")


def _targets(dataset: Dataset) -> np.ndarray:
    cluster_labels = getattr(dataset, "cluster_labels", None)
    if cluster_labels is not None:
        return np.asarray(cluster_labels, dtype=np.int64)
    if isinstance(dataset, Subset):
        base_targets = _targets(dataset.dataset)
        return base_targets[np.asarray(dataset.indices)]
    targets = getattr(dataset, "targets", None)
    if targets is None:
        labels = [int(dataset[i][1]) for i in range(len(dataset))]
        return np.asarray(labels, dtype=np.int64)
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    return np.asarray(targets, dtype=np.int64)


def _debug_subset(dataset: Dataset, size: int | None, seed: int) -> Dataset:
    if size is None or size <= 0 or size >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
    return Subset(dataset, indices)


def build_mnist_emnist_outlier_dataset(
    dataset_config: dict[str, Any],
    *,
    seed: int,
    debug: bool = False,
) -> MNISTEMNISTOutlierDataset:
    total_samples = int(dataset_config.get("total_samples", 60000))
    if debug:
        debug_size = int(dataset_config.get("debug_subset_size", 5000))
        if debug_size > 0:
            total_samples = min(total_samples, debug_size)
    dataset_seed = int(dataset_config.get("seed", seed))
    return MNISTEMNISTOutlierDataset(
        data_dir=dataset_config.get("data_dir", "./data"),
        total_samples=total_samples,
        outlier_fraction=float(dataset_config.get("outlier_fraction", 0.20)),
        seed=dataset_seed,
        stratified_inliers=bool(dataset_config.get("stratified_inliers", True)),
    )


def build_data_loaders(
    dataset_config: dict[str, Any],
    seed: int,
    debug: bool = False,
) -> DatasetBundle:
    """Build train/eval loaders for MNIST-style torchvision datasets.

    The first prototype uses one split for both representation learning and
    evaluation. Labels are returned only for evaluation code.
    """
    name = dataset_config.get("name", "mnist")
    data_dir = dataset_config.get("data_dir", "./data")
    batch_size = int(dataset_config.get("batch_size", 256))
    num_workers = int(dataset_config.get("num_workers", 4))
    split = dataset_config.get("split", "train")
    train_split = split != "test"

    normalized_name = _normalise_name(name)
    if normalized_name == "mnist_emnist_outlier":
        base_dataset = build_mnist_emnist_outlier_dataset(dataset_config, seed=seed, debug=debug)
    else:
        base_dataset = _load_torchvision_dataset(name, data_dir, train=train_split)
    if debug and normalized_name != "mnist_emnist_outlier":
        base_dataset = _debug_subset(
            base_dataset,
            int(dataset_config.get("debug_subset_size", 5000)),
            seed,
        )

    train_dataset = IndexedDataset(base_dataset)
    eval_dataset = IndexedDataset(base_dataset)
    y_eval = _targets(base_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return DatasetBundle(
        name=normalized_name,
        train_loader=train_loader,
        eval_loader=eval_loader,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        y_eval=y_eval,
        input_shape=(1, 28, 28),
        is_outlier=getattr(base_dataset, "is_outlier", None),
        source=getattr(base_dataset, "source", None),
        original_labels=getattr(base_dataset, "original_labels", None),
        cluster_labels=getattr(base_dataset, "cluster_labels", y_eval),
        metadata=getattr(base_dataset, "teacher_cache_metadata", None),
    )
