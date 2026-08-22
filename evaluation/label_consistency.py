"""Measure whether cGAN images match their requested CIFAR-10 labels."""

from __future__ import annotations

import argparse
import csv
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
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import __version__ as torchvision_version
from torchvision import datasets

from data.dataloader import CIFAR10_CLASSES
from evaluation.classifier import (
    build_cifar10_resnet18,
    classifier_test_transform,
    normalize_classifier_inputs,
    validate_classifier_metadata,
)
from evaluation.evaluate import (
    Experiment,
    load_generator,
    select_device,
    sha256_file,
)
from evaluation.visualize import apply_publication_style, save_figure
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classifier-checkpoint",
        default="checkpoints/evaluation/cifar10_resnet18.pt",
    )
    parser.add_argument("--minimum-classifier-accuracy", type=float, default=0.85)
    parser.add_argument(
        "--baseline-config", default="config/baseline_config.yaml"
    )
    parser.add_argument(
        "--baseline-checkpoint", default="checkpoints/baseline/final.pt"
    )
    parser.add_argument(
        "--improved-config", default="config/improved_config.yaml"
    )
    parser.add_argument(
        "--improved-checkpoint", default="checkpoints/improved/final.pt"
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("CGAN_DATA_ROOT", "data/cifar10"),
    )
    parser.add_argument("--num-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.minimum_classifier_accuracy <= 1:
        raise ValueError("minimum-classifier-accuracy must be in (0, 1].")
    if args.num_samples <= 0 or args.batch_size <= 0:
        raise ValueError("num-samples and batch-size must be positive.")
    if args.num_samples % len(CIFAR10_CLASSES) != 0:
        raise ValueError(
            "num-samples must be divisible by the CIFAR-10 class count."
        )
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    if args.log_every <= 0:
        raise ValueError("log-every must be positive.")


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def load_classifier(
    path: Path, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid classifier checkpoint: {path}")
    validate_classifier_metadata(checkpoint)
    model = build_cifar10_resnet18(len(CIFAR10_CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def evaluate_real_classifier(
    *,
    classifier: nn.Module,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> float:
    dataset = datasets.CIFAR10(
        root=str(data_root),
        train=False,
        download=False,
        transform=classifier_test_transform(),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
    correct = 0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            predictions = classifier(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            count += labels.shape[0]
    return correct / count


def score_generator(
    *,
    classifier: nn.Module,
    generator: nn.Module,
    latent_dim: int,
    num_classes: int,
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    log_every: int,
) -> dict[str, Any]:
    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(seed)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    target_confidence_sums = torch.zeros(num_classes, dtype=torch.float64)
    predicted_confidence_sums = torch.zeros(num_classes, dtype=torch.float64)
    class_counts = torch.zeros(num_classes, dtype=torch.int64)
    total_batches = (num_samples + batch_size - 1) // batch_size
    started = time.monotonic()

    with torch.inference_mode():
        for batch_index, start in enumerate(
            range(0, num_samples, batch_size), start=1
        ):
            current_size = min(batch_size, num_samples - start)
            requested_labels = torch.arange(start, start + current_size) % num_classes
            noise = torch.randn(
                current_size,
                latent_dim,
                generator=noise_generator,
            )
            generated = generator(
                noise.to(device, non_blocking=True),
                requested_labels.to(device, non_blocking=True),
            )
            generated = generated.mul(0.5).add(0.5).clamp(0.0, 1.0)
            logits = classifier(normalize_classifier_inputs(generated))
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            labels_device = requested_labels.to(device, non_blocking=True)
            target_confidence = probabilities.gather(
                1, labels_device[:, None]
            ).squeeze(1)
            predicted_confidence = probabilities.max(dim=1).values

            labels_cpu = requested_labels.cpu()
            predictions_cpu = predictions.cpu()
            encoded = labels_cpu * num_classes + predictions_cpu
            confusion += torch.bincount(
                encoded, minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)
            class_counts += torch.bincount(labels_cpu, minlength=num_classes)
            target_confidence_sums += torch.bincount(
                labels_cpu,
                weights=target_confidence.double().cpu(),
                minlength=num_classes,
            )
            predicted_confidence_sums += torch.bincount(
                labels_cpu,
                weights=predicted_confidence.double().cpu(),
                minlength=num_classes,
            )
            if batch_index % log_every == 0 or batch_index == total_batches:
                print(
                    f"Label scoring: batch {batch_index:04d}/{total_batches:04d}, "
                    f"images={start + current_size}"
                )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    class_correct = confusion.diag()
    per_class_accuracy = class_correct.double() / class_counts.double()
    per_class_target_confidence = target_confidence_sums / class_counts.double()
    per_class_predicted_confidence = predicted_confidence_sums / class_counts.double()
    return {
        "confusion_matrix": confusion.tolist(),
        "label_accuracy": float(class_correct.sum().item() / num_samples),
        "macro_label_accuracy": float(per_class_accuracy.mean().item()),
        "mean_target_confidence": float(
            target_confidence_sums.sum().item() / num_samples
        ),
        "mean_predicted_confidence": float(
            predicted_confidence_sums.sum().item() / num_samples
        ),
        "per_class_accuracy": per_class_accuracy.tolist(),
        "per_class_target_confidence": per_class_target_confidence.tolist(),
        "per_class_predicted_confidence": per_class_predicted_confidence.tolist(),
        "class_counts": class_counts.tolist(),
        "duration_seconds": time.monotonic() - started,
    }


def write_csv_files(
    rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "label_consistency_summary.csv"
    summary_temporary = summary_path.with_suffix(".csv.tmp")
    with open(summary_temporary, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(summary_temporary, summary_path)

    per_class_path = output_dir / "label_consistency_per_class.csv"
    per_class_temporary = per_class_path.with_suffix(".csv.tmp")
    with open(per_class_temporary, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(per_class_rows[0]))
        writer.writeheader()
        writer.writerows(per_class_rows)
    os.replace(per_class_temporary, per_class_path)
    return summary_path, per_class_path


def write_json(payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "label_consistency_results.json"
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    os.replace(temporary, path)
    return path


def create_summary_plot(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    apply_publication_style()
    names = [str(row["experiment"]) for row in rows]
    colors = ["#1f77b4", "#ff7f0e"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
    accuracy = [100.0 * float(row["label_accuracy"]) for row in rows]
    confidence = [100.0 * float(row["mean_target_confidence"]) for row in rows]
    accuracy_bars = axes[0].bar(names, accuracy, color=colors)
    confidence_bars = axes[1].bar(names, confidence, color=colors)
    axes[0].bar_label(accuracy_bars, fmt="%.2f%%", padding=3)
    axes[1].bar_label(confidence_bars, fmt="%.2f%%", padding=3)
    axes[0].set_title("Requested-label top-1 accuracy")
    axes[1].set_title("Mean requested-label confidence")
    for axis in axes:
        axis.set_ylabel("Percentage")
        axis.set_ylim(0.0, 100.0)
    figure.suptitle("Baseline vs improved cGAN — conditional label consistency")
    return save_figure(figure, output_dir / "baseline_vs_improved_label_consistency")


def create_confusion_plot(
    results: list[dict[str, Any]], output_dir: Path
) -> list[Path]:
    apply_publication_style()
    matrices = []
    for result in results:
        matrix = np.asarray(result["confusion_matrix"], dtype=np.float64)
        matrices.append(matrix / matrix.sum(axis=1, keepdims=True))
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    image = None
    for axis, result, matrix in zip(axes, results, matrices):
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues")
        axis.set_title(str(result["experiment"]))
        axis.set_xlabel("Classifier-predicted class")
        axis.set_ylabel("Requested class")
        axis.set_xticks(
            range(len(CIFAR10_CLASSES)),
            CIFAR10_CLASSES,
            rotation=55,
            ha="right",
        )
        axis.set_yticks(range(len(CIFAR10_CLASSES)), CIFAR10_CLASSES)
    if image is not None:
        figure.colorbar(image, ax=axes, label="Row-normalized proportion", shrink=0.82)
    figure.suptitle("Generated-image requested vs predicted classes")
    return save_figure(figure, output_dir / "label_consistency_confusion_matrices")


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser()
    data_root = Path(args.data_root).expanduser()
    classifier_path = Path(args.classifier_checkpoint).expanduser()
    experiments = [
        Experiment(
            "Baseline",
            Path(args.baseline_config).expanduser(),
            Path(args.baseline_checkpoint).expanduser(),
        ),
        Experiment(
            "Improved",
            Path(args.improved_config).expanduser(),
            Path(args.improved_checkpoint).expanduser(),
        ),
    ]

    classifier, classifier_checkpoint = load_classifier(classifier_path, device)
    real_test_accuracy = evaluate_real_classifier(
        classifier=classifier,
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    if real_test_accuracy < args.minimum_classifier_accuracy:
        raise RuntimeError(
            f"Classifier test accuracy {real_test_accuracy:.4f} is below the "
            f"required threshold {args.minimum_classifier_accuracy:.4f}."
        )

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Classifier real-test accuracy: {100.0 * real_test_accuracy:.2f}%")
    print(f"Generated images per experiment: {args.num_samples}")
    print(f"Generation seed: {args.seed}")

    rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    detailed_results: list[dict[str, Any]] = []
    for experiment in experiments:
        print(f"\nEvaluating {experiment.name} label consistency...")
        generator, generator_info = load_generator(experiment, device)
        if int(generator_info["num_classes"]) != len(CIFAR10_CLASSES):
            raise ValueError("Generator class count is incompatible with CIFAR-10.")
        metrics = score_generator(
            classifier=classifier,
            generator=generator,
            latent_dim=int(generator_info["latent_dim"]),
            num_classes=int(generator_info["num_classes"]),
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            log_every=args.log_every,
        )
        row = {
            "experiment": experiment.name,
            "conditioning": generator_info["conditioning"],
            "generator_checkpoint": str(experiment.checkpoint_path),
            "generator_checkpoint_sha256": generator_info["checkpoint_sha256"],
            "generator_epoch": generator_info["checkpoint_epoch"],
            "classifier_test_accuracy": real_test_accuracy,
            "label_accuracy": metrics["label_accuracy"],
            "macro_label_accuracy": metrics["macro_label_accuracy"],
            "mean_target_confidence": metrics["mean_target_confidence"],
            "mean_predicted_confidence": metrics["mean_predicted_confidence"],
            "num_generated": args.num_samples,
            "duration_seconds": metrics["duration_seconds"],
        }
        rows.append(row)
        detailed_result = {
            "experiment": experiment.name,
            "conditioning": generator_info["conditioning"],
            "generator_checkpoint": str(experiment.checkpoint_path),
            "generator_checkpoint_sha256": generator_info["checkpoint_sha256"],
            "generator_epoch": generator_info["checkpoint_epoch"],
            **metrics,
        }
        detailed_results.append(detailed_result)
        for class_index, class_name in enumerate(CIFAR10_CLASSES):
            per_class_rows.append(
                {
                    "experiment": experiment.name,
                    "class_index": class_index,
                    "class_name": class_name,
                    "count": metrics["class_counts"][class_index],
                    "label_accuracy": metrics["per_class_accuracy"][class_index],
                    "mean_target_confidence": metrics[
                        "per_class_target_confidence"
                    ][class_index],
                    "mean_predicted_confidence": metrics[
                        "per_class_predicted_confidence"
                    ][class_index],
                }
            )
        print(
            f"{experiment.name} label accuracy: "
            f"{100.0 * float(metrics['label_accuracy']):.2f}%"
        )
        print(
            f"{experiment.name} mean target confidence: "
            f"{100.0 * float(metrics['mean_target_confidence']):.2f}%"
        )
        del generator
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_path, per_class_path = write_csv_files(rows, per_class_rows, output_dir)
    protocol = {
        "metric": "CIFAR-10 classifier label consistency",
        "interpretation": "classifier-based proxy, not human semantic judgment",
        "paired_noise_and_labels_between_experiments": True,
        "balanced_generated_labels": True,
        "num_generated_per_experiment": args.num_samples,
        "generation_seed": args.seed,
        "classifier_checkpoint": str(classifier_path),
        "classifier_checkpoint_sha256": sha256_file(classifier_path),
        "classifier_selected_epoch": classifier_checkpoint.get("epoch"),
        "classifier_recorded_test_accuracy": classifier_checkpoint.get("test_accuracy"),
        "classifier_recomputed_test_accuracy": real_test_accuracy,
        "minimum_classifier_accuracy": args.minimum_classifier_accuracy,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
        "numpy": package_version("numpy"),
        "git_commit": os.environ.get("CGAN_COMMIT", "unavailable"),
    }
    json_path = write_json(
        {"protocol": protocol, "experiments": detailed_results}, output_dir
    )
    plot_paths = create_summary_plot(rows, output_dir)
    plot_paths.extend(create_confusion_plot(detailed_results, output_dir))

    print(f"\nCreated: {summary_path.resolve()}")
    print(f"Created: {per_class_path.resolve()}")
    print(f"Created: {json_path.resolve()}")
    for path in plot_paths:
        print(f"Created: {path.resolve()}")
    print("Baseline-versus-improved label consistency: PASSED")


if __name__ == "__main__":
    main()
