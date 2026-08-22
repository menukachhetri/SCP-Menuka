"""Reproducible FID/KID comparison for trained CIFAR-10 cGAN checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import __version__ as torchvision_version
from torchvision import datasets, transforms

from evaluation.visualize import apply_publication_style, save_figure
from models.generator import Generator
from utils.seed import set_seed


@dataclass(frozen=True)
class Experiment:
    name: str
    config_path: Path
    checkpoint_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--reference-split", choices=("train", "test"), default="test")
    parser.add_argument("--num-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_samples < 2:
        raise ValueError("num-samples must be at least 2.")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    if args.kid_subsets <= 0:
        raise ValueError("kid-subsets must be positive.")
    if not 2 <= args.kid_subset_size <= args.num_samples:
        raise ValueError("kid-subset-size must be between 2 and num-samples.")
    if args.log_every <= 0:
        raise ValueError("log-every must be positive.")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    return torch.device(requested)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with open(path, "r", encoding="utf-8") as input_file:
        config = yaml.safe_load(input_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_generator(
    experiment: Experiment,
    device: torch.device,
) -> tuple[Generator, dict[str, Any]]:
    if not experiment.checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {experiment.checkpoint_path}")

    config = load_yaml(experiment.config_path)
    checkpoint = torch.load(
        experiment.checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint has no model_state_dict: {experiment.checkpoint_path}"
        )

    checkpoint_config = checkpoint.get("config")
    if isinstance(checkpoint_config, dict) and (
        checkpoint_config.get("model") != config.get("model")
    ):
        raise ValueError(
            f"Checkpoint model configuration does not match {experiment.config_path}."
        )

    generator = Generator.from_config(config)
    state_dict = checkpoint["model_state_dict"]
    generator_state = {
        key.removeprefix("generator."): value
        for key, value in state_dict.items()
        if key.startswith("generator.")
    }
    if not generator_state:
        raise ValueError(
            f"Checkpoint has no Generator parameters: {experiment.checkpoint_path}"
        )
    generator.load_state_dict(generator_state, strict=True)
    generator.to(device).eval()

    model_config = config.get("model", {})
    info = {
        "conditioning": str(model_config.get("conditioning", "late_concatenation")),
        "latent_dim": int(model_config.get("latent_dim", 100)),
        "num_classes": int(model_config.get("num_classes", 10)),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_global_step": int(checkpoint.get("global_step", -1)),
        "checkpoint_sha256": sha256_file(experiment.checkpoint_path),
    }
    return generator, info


def balanced_indices(targets: list[int], count: int, num_classes: int) -> list[int]:
    """Select a deterministic class-balanced prefix from a labelled dataset."""

    by_class: list[list[int]] = [[] for _ in range(num_classes)]
    for index, target in enumerate(targets):
        if 0 <= int(target) < num_classes:
            by_class[int(target)].append(index)

    base_count, remainder = divmod(count, num_classes)
    selected: list[int] = []
    for class_index, indices in enumerate(by_class):
        class_count = base_count + int(class_index < remainder)
        if len(indices) < class_count:
            raise ValueError(
                f"Class {class_index} has {len(indices)} images, but {class_count} "
                "are required for the requested balanced reference set."
            )
        selected.extend(indices[:class_count])
    return selected


def build_reference_loader(
    *,
    data_root: Path,
    split: str,
    num_samples: int,
    batch_size: int,
    num_workers: int,
    download: bool,
    num_classes: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = datasets.CIFAR10(
        root=str(data_root),
        train=split == "train",
        download=download,
        transform=transforms.PILToTensor(),
    )
    if num_samples > len(dataset):
        raise ValueError(
            f"Requested {num_samples} real images, but CIFAR-10 {split} contains "
            f"only {len(dataset)}."
        )
    indices = balanced_indices(dataset.targets, num_samples, num_classes)
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def build_metrics(
    *,
    device: torch.device,
    kid_subsets: int,
    kid_subset_size: int,
) -> Any:
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        from torchmetrics.wrappers import FeatureShare
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "FID/KID dependencies are missing. On the login node run: "
            "bash cluster/setup_environment.sh"
        ) from exc

    fid = FrechetInceptionDistance(
        feature=2048,
        normalize=False,
        reset_real_features=False,
    )
    kid = KernelInceptionDistance(
        feature=2048,
        subsets=kid_subsets,
        subset_size=kid_subset_size,
        normalize=False,
        reset_real_features=False,
    )
    return FeatureShare({"fid": fid, "kid": kid}, max_cache_size=2).to(device)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def update_real_features(
    metrics: Any,
    loader: DataLoader,
    device: torch.device,
    log_every: int,
) -> float:
    started = time.monotonic()
    total_batches = len(loader)
    seen = 0
    with torch.inference_mode():
        for batch_index, (images, _) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            metrics.update(images, real=True)
            seen += images.shape[0]
            if batch_index % log_every == 0 or batch_index == total_batches:
                print(
                    f"Real features: batch {batch_index:04d}/{total_batches:04d}, "
                    f"images={seen}"
                )
    synchronize(device)
    return time.monotonic() - started


def update_fake_features(
    *,
    metrics: Any,
    generator: Generator,
    latent_dim: int,
    num_classes: int,
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    log_every: int,
) -> float:
    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(seed)
    total_batches = (num_samples + batch_size - 1) // batch_size
    started = time.monotonic()
    seen = 0

    with torch.inference_mode():
        for batch_index, start in enumerate(
            range(0, num_samples, batch_size), start=1
        ):
            current_size = min(batch_size, num_samples - start)
            labels = torch.arange(start, start + current_size) % num_classes
            noise = torch.randn(
                current_size,
                latent_dim,
                generator=noise_generator,
            )
            generated = generator(
                noise.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            generated = (
                generated.mul(127.5)
                .add(127.5)
                .clamp(0.0, 255.0)
                .round()
                .to(torch.uint8)
            )
            metrics.update(generated, real=False)
            seen += current_size
            if batch_index % log_every == 0 or batch_index == total_batches:
                print(
                    f"Generated features: batch {batch_index:04d}/{total_batches:04d}, "
                    f"images={seen}"
                )
    synchronize(device)
    return time.monotonic() - started


def compute_metrics(metrics: Any, metric_seed: int) -> tuple[float, float, float]:
    torch.manual_seed(metric_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(metric_seed)
    computed = metrics.compute()
    if "fid" not in computed or "kid" not in computed:
        raise RuntimeError(f"Unexpected TorchMetrics result keys: {sorted(computed)}")
    fid = float(computed["fid"].detach().cpu().item())
    kid_mean_tensor, kid_std_tensor = computed["kid"]
    kid_mean = float(kid_mean_tensor.detach().cpu().item())
    kid_std = float(kid_std_tensor.detach().cpu().item())
    return fid, kid_mean, kid_std


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def write_results(
    *,
    rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "fid_kid_results.csv"
    csv_temporary = csv_path.with_suffix(".csv.tmp")
    with open(csv_temporary, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_temporary, csv_path)

    json_path = output_dir / "fid_kid_results.json"
    json_temporary = json_path.with_suffix(".json.tmp")
    payload = {"protocol": protocol, "experiments": rows}
    with open(json_temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    os.replace(json_temporary, json_path)
    return csv_path, json_path


def create_comparison_plot(
    rows: list[dict[str, Any]], output_dir: Path
) -> list[Path]:
    apply_publication_style()
    names = [str(row["experiment"]) for row in rows]
    colors = ["#1f77b4", "#ff7f0e"]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)

    fid_values = [float(row["fid"]) for row in rows]
    fid_bars = axes[0].bar(names, fid_values, color=colors)
    axes[0].bar_label(fid_bars, fmt="%.3f", padding=3)
    axes[0].set_title("Fréchet Inception Distance")
    axes[0].set_ylabel("FID (lower is better)")
    axes[0].set_ylim(bottom=0.0)

    kid_values = [1_000.0 * float(row["kid_mean"]) for row in rows]
    kid_errors = [1_000.0 * float(row["kid_std"]) for row in rows]
    kid_bars = axes[1].bar(names, kid_values, yerr=kid_errors, capsize=5, color=colors)
    axes[1].bar_label(kid_bars, fmt="%.3f", padding=3)
    axes[1].axhline(0.0, color="#555555", linewidth=0.8)
    axes[1].set_title("Kernel Inception Distance")
    axes[1].set_ylabel("KID mean × 1,000 (lower is better)")

    figure.suptitle("Baseline vs improved cGAN — image-distribution metrics")
    return save_figure(figure, output_dir / "baseline_vs_improved_fid_kid")


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser()
    data_root = Path(args.data_root).expanduser()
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

    configs = [load_yaml(experiment.config_path) for experiment in experiments]
    class_counts = {
        int(config.get("model", {}).get("num_classes", 10)) for config in configs
    }
    if len(class_counts) != 1:
        raise ValueError("Both experiments must use the same number of classes.")
    num_classes = class_counts.pop()

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Reference split: CIFAR-10 {args.reference_split}")
    print(f"Real/generated images per experiment: {args.num_samples}")
    print(f"Batch size: {args.batch_size}")
    print(f"Generation seed: {args.seed}")
    print(f"KID subsets/subset size: {args.kid_subsets}/{args.kid_subset_size}")
    print(f"Data root: {data_root.resolve()}")
    print(f"Output directory: {output_dir.resolve()}")

    reference_loader = build_reference_loader(
        data_root=data_root,
        split=args.reference_split,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        num_classes=num_classes,
        pin_memory=device.type == "cuda",
    )
    metrics = build_metrics(
        device=device,
        kid_subsets=args.kid_subsets,
        kid_subset_size=args.kid_subset_size,
    )

    print("Extracting shared real-image Inception features...")
    real_feature_seconds = update_real_features(
        metrics, reference_loader, device, args.log_every
    )
    print(f"Real feature extraction seconds: {real_feature_seconds:.2f}")

    rows: list[dict[str, Any]] = []
    for experiment in experiments:
        print(f"\nEvaluating {experiment.name}...")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        generator, info = load_generator(experiment, device)
        fake_feature_seconds = update_fake_features(
            metrics=metrics,
            generator=generator,
            latent_dim=int(info["latent_dim"]),
            num_classes=int(info["num_classes"]),
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            log_every=args.log_every,
        )
        compute_started = time.monotonic()
        fid, kid_mean, kid_std = compute_metrics(metrics, args.seed + 1)
        synchronize(device)
        metric_compute_seconds = time.monotonic() - compute_started
        peak_memory_mib = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else 0.0
        )
        row = {
            "experiment": experiment.name,
            "conditioning": info["conditioning"],
            "checkpoint": str(experiment.checkpoint_path),
            "checkpoint_epoch": info["checkpoint_epoch"],
            "checkpoint_global_step": info["checkpoint_global_step"],
            "checkpoint_sha256": info["checkpoint_sha256"],
            "fid": fid,
            "kid_mean": kid_mean,
            "kid_std": kid_std,
            "num_real": args.num_samples,
            "num_generated": args.num_samples,
            "fake_feature_seconds": fake_feature_seconds,
            "metric_compute_seconds": metric_compute_seconds,
            "peak_cuda_memory_mib": peak_memory_mib,
        }
        rows.append(row)
        print(f"{experiment.name} FID: {fid:.6f}")
        print(f"{experiment.name} KID: {kid_mean:.8f} ± {kid_std:.8f}")
        metrics.reset()
        del generator
        if device.type == "cuda":
            torch.cuda.empty_cache()

    protocol = {
        "reference_dataset": "CIFAR-10",
        "reference_split": args.reference_split,
        "balanced_reference_sampling": True,
        "balanced_generated_labels": True,
        "paired_noise_and_labels_between_experiments": True,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "generation_seed": args.seed,
        "inception_feature_dimension": 2048,
        "metric_input": "uint8 RGB [0, 255]",
        "kid_subsets": args.kid_subsets,
        "kid_subset_size": args.kid_subset_size,
        "real_feature_seconds": real_feature_seconds,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
        "torchmetrics": package_version("torchmetrics"),
        "torch_fidelity": package_version("torch-fidelity"),
        "git_commit": os.environ.get("CGAN_COMMIT", "unavailable"),
    }
    csv_path, json_path = write_results(
        rows=rows, protocol=protocol, output_dir=output_dir
    )
    plot_paths = create_comparison_plot(rows, output_dir)

    print(f"\nCreated: {csv_path.resolve()}")
    print(f"Created: {json_path.resolve()}")
    for plot_path in plot_paths:
        print(f"Created: {plot_path.resolve()}")
    print("Baseline-versus-improved FID/KID evaluation: PASSED")


if __name__ == "__main__":
    main()
