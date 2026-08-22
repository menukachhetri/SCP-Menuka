"""Train and validate the fixed CIFAR-10 classifier used for cGAN scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import __version__ as torchvision_version
from torchvision import datasets

from data.dataloader import CIFAR10_CLASSES, seed_worker
from evaluation.classifier import (
    CLASSIFIER_MEAN,
    CLASSIFIER_STD,
    build_cifar10_resnet18,
    classifier_test_transform,
    classifier_train_transform,
    stratified_train_validation_indices,
)
from evaluation.visualize import apply_publication_style, save_figure
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("CGAN_DATA_ROOT", "data/cifar10"),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--validation-per-class", type=int, default=500)
    parser.add_argument("--minimum-test-accuracy", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint", default="checkpoints/evaluation/cifar10_resnet18.pt"
    )
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError(
            "learning-rate must be positive and weight-decay non-negative."
        )
    if not 0 <= args.momentum < 1:
        raise ValueError("momentum must be in [0, 1).")
    if args.validation_per_class <= 0:
        raise ValueError("validation-per-class must be positive.")
    if not 0 < args.minimum_test_accuracy <= 1:
        raise ValueError("minimum-test-accuracy must be in (0, 1].")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    return torch.device(requested)


def build_loaders(args: argparse.Namespace, device: torch.device) -> tuple[Any, ...]:
    data_root = str(Path(args.data_root).expanduser())
    augmented_training_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=args.download,
        transform=classifier_train_transform(),
    )
    deterministic_training_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=False,
        transform=classifier_test_transform(),
    )
    test_dataset = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=False,
        transform=classifier_test_transform(),
    )
    training_indices, validation_indices = stratified_train_validation_indices(
        augmented_training_dataset.targets,
        validation_per_class=args.validation_per_class,
        num_classes=len(CIFAR10_CLASSES),
        seed=args.seed,
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    training_loader = DataLoader(
        Subset(augmented_training_dataset, training_indices),
        shuffle=True,
        generator=loader_generator,
        drop_last=False,
        **common,
    )
    validation_loader = DataLoader(
        Subset(deterministic_training_dataset, validation_indices),
        shuffle=False,
        drop_last=False,
        **common,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return training_loader, validation_loader, test_loader


def run_training_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite classifier training loss encountered.")
        loss.backward()
        optimizer.step()
        batch_size = labels.shape[0]
        loss_sum += loss.item() * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        count += batch_size
    return loss_sum / count, correct / count


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            batch_size = labels.shape[0]
            loss_sum += loss.item() * batch_size
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += batch_size
    return loss_sum / count, correct / count


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_history(rows: list[dict[str, Any]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "cifar10_classifier_history.csv"
    temporary = path.with_suffix(".csv.tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def write_summary(summary: dict[str, Any], output_dir: Path) -> Path:
    path = output_dir / "cifar10_classifier_summary.json"
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
        output_file.write("\n")
    os.replace(temporary, path)
    return path


def create_history_plot(
    history: list[dict[str, Any]], output_dir: Path
) -> list[Path]:
    apply_publication_style()
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    axes[0].plot(
        epochs,
        [float(row["training_loss"]) for row in history],
        label="Training",
    )
    axes[0].plot(
        epochs,
        [float(row["validation_loss"]) for row in history],
        label="Validation",
    )
    axes[0].set_title("Classifier cross-entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(frameon=False)

    axes[1].plot(
        epochs,
        [100.0 * float(row["training_accuracy"]) for row in history],
        label="Training",
    )
    axes[1].plot(
        epochs,
        [100.0 * float(row["validation_accuracy"]) for row in history],
        label="Validation",
    )
    axes[1].set_title("Classifier accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0.0, 100.0)
    axes[1].legend(frameon=False)
    figure.suptitle("CIFAR-10 label-evaluation classifier")
    return save_figure(figure, output_dir / "cifar10_classifier_training")


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = select_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    training_loader, validation_loader, test_loader = build_loaders(args, device)

    model = build_cifar10_resnet18(len(CIFAR10_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-5,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Training images: {len(training_loader.dataset)}")
    print(f"Validation images: {len(validation_loader.dataset)}")
    print(f"Test images: {len(test_loader.dataset)}")
    print(f"Classifier parameters: {parameter_count:,}")
    print(f"Epochs: {args.epochs}")
    print(f"Checkpoint: {checkpoint_path.resolve()}")

    history: list[dict[str, Any]] = []
    best_validation_accuracy = -1.0
    best_epoch = -1
    training_started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.monotonic()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        training_loss, training_accuracy = run_training_epoch(
            model, training_loader, optimizer, criterion, device
        )
        validation_loss, validation_accuracy = evaluate_classifier(
            model, validation_loader, criterion, device
        )
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = time.monotonic() - epoch_started
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "training_loss": training_loss,
            "training_accuracy": training_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "duration_seconds": duration,
        }
        history.append(row)
        write_history(history, output_dir)

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            atomic_torch_save(
                {
                    "architecture": "cifar10_resnet18_32x32",
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "classes": tuple(CIFAR10_CLASSES),
                    "normalization_mean": CLASSIFIER_MEAN,
                    "normalization_std": CLASSIFIER_STD,
                    "seed": args.seed,
                    "training_images": len(training_loader.dataset),
                    "validation_images": len(validation_loader.dataset),
                    "hyperparameters": {
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "momentum": args.momentum,
                        "weight_decay": args.weight_decay,
                        "scheduler": "CosineAnnealingLR",
                    },
                },
                checkpoint_path,
            )

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} "
            f"lr={learning_rate:.6f} "
            f"train_loss={training_loss:.4f} "
            f"train_acc={100.0 * training_accuracy:.2f}% "
            f"val_loss={validation_loss:.4f} "
            f"val_acc={100.0 * validation_accuracy:.2f}% "
            f"seconds={duration:.2f}"
        )

    total_training_seconds = time.monotonic() - training_started
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    test_loss, test_accuracy = evaluate_classifier(
        model, test_loader, criterion, device
    )
    checkpoint["test_loss"] = test_loss
    checkpoint["test_accuracy"] = test_accuracy
    atomic_torch_save(checkpoint, checkpoint_path)
    checkpoint_sha256 = sha256_file(checkpoint_path)

    history_path = write_history(history, output_dir)
    plot_paths = create_history_plot(history, output_dir)
    summary = {
        "architecture": "cifar10_resnet18_32x32",
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "minimum_required_test_accuracy": args.minimum_test_accuracy,
        "classifier_accepted": test_accuracy >= args.minimum_test_accuracy,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "training_seconds": total_training_seconds,
        "parameter_count": parameter_count,
        "training_images": len(training_loader.dataset),
        "validation_images": len(validation_loader.dataset),
        "test_images": len(test_loader.dataset),
        "seed": args.seed,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
        "numpy": package_version("numpy"),
        "git_commit": os.environ.get("CGAN_COMMIT", "unavailable"),
    }
    summary_path = write_summary(summary, output_dir)

    print(f"Best validation epoch: {best_epoch}")
    print(f"Best validation accuracy: {100.0 * best_validation_accuracy:.2f}%")
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {100.0 * test_accuracy:.2f}%")
    print(f"Checkpoint SHA-256: {checkpoint_sha256}")
    print(f"Created: {history_path.resolve()}")
    print(f"Created: {summary_path.resolve()}")
    for path in plot_paths:
        print(f"Created: {path.resolve()}")

    if test_accuracy < args.minimum_test_accuracy:
        raise RuntimeError(
            f"Classifier test accuracy {test_accuracy:.4f} is below the required "
            f"threshold {args.minimum_test_accuracy:.4f}."
        )
    print("CIFAR-10 label-evaluation classifier: PASSED")


if __name__ == "__main__":
    main()
