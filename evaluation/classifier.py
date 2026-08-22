"""CIFAR-10 classifier architecture and preprocessing for cGAN evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from data.dataloader import CIFAR10_CLASSES

CLASSIFIER_MEAN = (0.4914, 0.4822, 0.4465)
CLASSIFIER_STD = (0.2023, 0.1994, 0.2010)


def build_cifar10_resnet18(num_classes: int = 10) -> nn.Module:
    """Build a ResNet-18 adapted to 32x32 CIFAR-10 images."""

    if num_classes <= 1:
        raise ValueError("num_classes must be greater than one.")
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    return model


def classifier_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CLASSIFIER_MEAN, CLASSIFIER_STD),
        ]
    )


def classifier_test_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CLASSIFIER_MEAN, CLASSIFIER_STD),
        ]
    )


def normalize_classifier_inputs(images: torch.Tensor) -> torch.Tensor:
    """Normalize an RGB float tensor whose values are in [0, 1]."""

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected images shaped [B, 3, H, W], got {images.shape}.")
    mean = images.new_tensor(CLASSIFIER_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CLASSIFIER_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def stratified_train_validation_indices(
    targets: Sequence[int],
    *,
    validation_per_class: int,
    num_classes: int = 10,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return deterministic stratified train/validation indices."""

    if validation_per_class <= 0:
        raise ValueError("validation_per_class must be positive.")
    if num_classes <= 1:
        raise ValueError("num_classes must be greater than one.")

    targets_array = np.asarray(targets, dtype=np.int64)
    rng = np.random.default_rng(seed)
    training_indices: list[int] = []
    validation_indices: list[int] = []
    for class_index in range(num_classes):
        class_indices = np.flatnonzero(targets_array == class_index)
        if class_indices.size <= validation_per_class:
            raise ValueError(
                f"Class {class_index} has {class_indices.size} images, which is "
                "insufficient for the requested validation split."
            )
        shuffled = rng.permutation(class_indices)
        validation_indices.extend(
            int(index) for index in shuffled[:validation_per_class]
        )
        training_indices.extend(int(index) for index in shuffled[validation_per_class:])

    training_indices.sort()
    validation_indices.sort()
    return training_indices, validation_indices


def validate_classifier_metadata(checkpoint: dict[str, object]) -> None:
    """Reject a classifier checkpoint with incompatible preprocessing."""

    if tuple(checkpoint.get("classes", ())) != tuple(CIFAR10_CLASSES):
        raise ValueError("Classifier checkpoint has incompatible class names.")
    if tuple(checkpoint.get("normalization_mean", ())) != CLASSIFIER_MEAN:
        raise ValueError("Classifier checkpoint has incompatible normalization mean.")
    if tuple(checkpoint.get("normalization_std", ())) != CLASSIFIER_STD:
        raise ValueError("Classifier checkpoint has incompatible normalization std.")
