"""Download CIFAR-10 and verify one normalized training batch."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from torchvision.utils import save_image

from data.dataloader import CIFAR10_CLASSES, get_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/baseline_config.yaml")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("CGAN_DATA_ROOT", "./data/cifar10"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument(
        "--output",
        default="results/data_check/real_cifar10_samples.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    config["training"]["batch_size"] = args.batch_size
    config["data"]["data_root"] = args.data_root
    config["data"]["num_workers"] = args.num_workers
    config["data"]["augment"] = args.augment

    train_loader, test_loader = get_dataloaders(config)
    images, labels = next(iter(train_loader))

    expected_shape = (args.batch_size, 3, 32, 32)
    if tuple(images.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected image shape {tuple(images.shape)}; expected {expected_shape}."
        )
    if labels.shape != (args.batch_size,):
        raise RuntimeError(f"Unexpected label shape {tuple(labels.shape)}.")
    if images.min().item() < -1.001 or images.max().item() > 1.001:
        raise RuntimeError("Normalized image values are outside [-1, 1].")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display_images = images.mul(0.5).add(0.5).clamp(0.0, 1.0)
    save_image(display_images, output_path, nrow=8)

    class_names = [CIFAR10_CLASSES[label] for label in labels.tolist()]
    print(f"Data root: {Path(args.data_root).expanduser().resolve()}")
    print(f"Training examples: {len(train_loader.dataset)}")
    print(f"Test examples: {len(test_loader.dataset)}")
    print(f"Image batch shape: {tuple(images.shape)}")
    print(f"Label batch shape: {tuple(labels.shape)}")
    print(f"Normalized minimum: {images.min().item():.4f}")
    print(f"Normalized maximum: {images.max().item():.4f}")
    print(f"Labels: {labels.tolist()}")
    print(f"Classes: {class_names}")
    print(f"Sample grid: {output_path.resolve()}")
    print("CIFAR-10 data check: PASSED")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
