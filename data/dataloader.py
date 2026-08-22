"""CIFAR-10 datasets, transforms, and reproducible data loaders."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.5, 0.5, 0.5)
CIFAR10_STD = (0.5, 0.5, 0.5)
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def get_train_transform(augment: bool = False) -> transforms.Compose:
    """Build the real-image training transform.

    Horizontal flipping is the only optional augmentation in the first
    baseline. Tensor conversion and normalization map pixels from [0, 1] to
    [-1, 1], matching the Generator's final Tanh activation.
    """

    operations: list[Any] = []
    if augment:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )
    return transforms.Compose(operations)


def get_test_transform() -> transforms.Compose:
    """Build the deterministic CIFAR-10 test transform."""

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python inside each DataLoader worker process."""

    del worker_id  # The seed is supplied by PyTorch through initial_seed().
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(
    config: Mapping[str, Any],
) -> tuple[DataLoader, DataLoader]:
    """Create reproducible CIFAR-10 train and test data loaders.

    Expected configuration keys are ``training.batch_size``, ``data.data_root``,
    ``data.num_workers``, ``data.augment``, and ``seed``. ``CGAN_DATA_ROOT`` can
    override the YAML path so the cluster can keep the dataset under $SCRATCH.
    """

    training_config = config.get("training", {})
    data_config = config.get("data", {})

    batch_size = int(training_config.get("batch_size", 128))
    num_workers = int(data_config.get("num_workers", 4))
    persistent_workers = bool(data_config.get("persistent_workers", False))
    augment = bool(data_config.get("augment", False))
    download = bool(data_config.get("download", True))
    seed = int(config.get("seed", 42))

    configured_root = str(data_config.get("data_root", "./data/cifar10"))
    data_root = Path(os.environ.get("CGAN_DATA_ROOT", configured_root)).expanduser()
    data_root.mkdir(parents=True, exist_ok=True)

    train_dataset = datasets.CIFAR10(
        root=str(data_root),
        train=True,
        download=download,
        transform=get_train_transform(augment=augment),
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_root),
        train=False,
        download=download,
        transform=get_test_transform(),
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    pin_memory = torch.cuda.is_available()

    shared_loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers and num_workers > 0,
        "worker_init_fn": seed_worker,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=loader_generator,
        **shared_loader_options,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        drop_last=False,
        **shared_loader_options,
    )

    return train_loader, test_loader
