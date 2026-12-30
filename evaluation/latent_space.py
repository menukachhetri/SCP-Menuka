"""Latent interpolation and class-variation grids for trained cGAN checkpoints.

Two qualitative views of the conditional latent space are produced, each with
the baseline and improved Generators side by side:

* ``latent_interpolation``: every row keeps one class label fixed and walks
  from a start latent vector to an end latent vector. Smooth transitions
  indicate a continuous latent space; abrupt jumps indicate memorization or
  disconnected modes.
* ``class_variation``: every row keeps one latent vector fixed and changes
  only the requested class label. The label should change the object category
  while the latent vector controls shared attributes such as pose, colour, and
  background.

Both Generators receive the identical latent vectors and labels, so the panels
are a paired comparison rather than two unrelated random draws.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from data.dataloader import CIFAR10_CLASSES
from evaluation.evaluate import Experiment, load_generator, select_device
from evaluation.visualize import apply_publication_style, save_figure
from models.generator import Generator
from utils.seed import set_seed

GRID_PADDING = 2
INTERPOLATION_METHODS = ("linear", "slerp")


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
        "--interpolation-steps",
        type=int,
        default=10,
        help="Images per interpolation row, including both endpoints",
    )
    parser.add_argument(
        "--interpolation-method",
        choices=INTERPOLATION_METHODS,
        default="linear",
        help="slerp keeps intermediate vectors near the Gaussian shell",
    )
    parser.add_argument(
        "--variation-rows",
        type=int,
        default=8,
        help="Fixed latent vectors shown in the class-variation grid",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.interpolation_steps < 2:
        raise ValueError("interpolation-steps must be at least 2.")
    if args.variation_rows < 1:
        raise ValueError("variation-rows must be positive.")


def class_names(num_classes: int) -> list[str]:
    if num_classes == len(CIFAR10_CLASSES):
        return list(CIFAR10_CLASSES)
    return [f"class {index}" for index in range(num_classes)]


def interpolate(
    start: torch.Tensor,
    end: torch.Tensor,
    alphas: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """Interpolate row-wise from ``start`` to ``end``.

    ``start`` and ``end`` have shape ``[R, D]`` and ``alphas`` has shape
    ``[S]``. The result has shape ``[R, S, D]`` and reproduces both endpoints
    exactly at ``alpha = 0`` and ``alpha = 1``.
    """

    if start.shape != end.shape or start.ndim != 2:
        raise ValueError("start and end must both have shape [rows, latent_dim].")
    start = start.double()
    end = end.double()
    alphas = alphas.double()
    weight_end = alphas[None, :, None]
    linear = start[:, None, :] * (1.0 - weight_end) + end[:, None, :] * weight_end
    if method == "linear":
        return linear.float()
    if method != "slerp":
        raise ValueError(f"Unknown interpolation method: {method!r}")

    cosine = torch.nn.functional.cosine_similarity(start, end, dim=1).clamp(-1.0, 1.0)
    omega = torch.arccos(cosine)[:, None, None]
    sin_omega = torch.sin(omega)
    # Nearly parallel endpoints make slerp numerically unstable; it then
    # coincides with linear interpolation, so fall back to that.
    stable = sin_omega.abs() > 1e-6
    safe_sin = torch.where(stable, sin_omega, torch.ones_like(sin_omega))
    spherical = (
        torch.sin((1.0 - weight_end) * omega) / safe_sin * start[:, None, :]
        + torch.sin(weight_end * omega) / safe_sin * end[:, None, :]
    )
    return torch.where(stable, spherical, linear).float()


def sample_latents(
    *,
    latent_dim: int,
    num_classes: int,
    interpolation_steps: int,
    variation_rows: int,
    method: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw every latent vector once from a dedicated CPU random stream."""

    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(seed)
    start = torch.randn(num_classes, latent_dim, generator=noise_generator)
    end = torch.randn(num_classes, latent_dim, generator=noise_generator)
    variation = torch.randn(variation_rows, latent_dim, generator=noise_generator)
    alphas = torch.linspace(0.0, 1.0, interpolation_steps, dtype=torch.float64)
    path = interpolate(start, end, alphas, method)
    return alphas, path, variation


def generate_images(
    generator: Generator,
    noise: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Generate images and map them from ``[-1, 1]`` to ``[0, 1]`` on the CPU."""

    with torch.inference_mode():
        images = generator(noise.to(device), labels.to(device))
    return images.mul(0.5).add(0.5).clamp(0.0, 1.0).cpu()


def interpolation_statistics(frames: torch.Tensor) -> dict[str, Any]:
    """Summarize step sizes along each interpolation path.

    ``frames`` has shape ``[rows, steps, C, H, W]`` in ``[0, 1]``. A maximum
    step far above the mean step points to an abrupt jump along the path.
    """

    frames = frames.double()
    adjacent = (frames[:, 1:] - frames[:, :-1]).abs().mean(dim=(2, 3, 4))
    endpoint = (frames[:, -1] - frames[:, 0]).abs().mean(dim=(1, 2, 3))
    return {
        "mean_adjacent_frame_l1": float(adjacent.mean().item()),
        "max_adjacent_frame_l1": float(adjacent.max().item()),
        "mean_endpoint_l1": float(endpoint.mean().item()),
        "per_class_max_adjacent_frame_l1": adjacent.max(dim=1).values.tolist(),
    }


def add_grid_panel(
    axis: plt.Axes,
    images: torch.Tensor,
    *,
    columns: int,
    title: str,
    row_labels: list[str],
    column_labels: list[str],
    column_rotation: float,
) -> None:
    grid = make_grid(images, nrow=columns, padding=GRID_PADDING, pad_value=1.0)
    axis.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")

    image_size = int(images.shape[-1])
    cell = image_size + GRID_PADDING
    offset = GRID_PADDING + image_size / 2
    axis.set_xticks(
        [offset + index * cell for index in range(len(column_labels))],
        column_labels,
        rotation=column_rotation,
        ha="right" if column_rotation else "center",
        rotation_mode="anchor",
        fontsize=8,
    )
    axis.set_yticks(
        [offset + index * cell for index in range(len(row_labels))],
        row_labels,
        fontsize=9,
    )
    axis.tick_params(length=0)
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(title, fontweight="bold")


def create_interpolation_figure(
    results: list[dict[str, Any]],
    *,
    alphas: torch.Tensor,
    names: list[str],
    method: str,
    output_dir: Path,
) -> list[Path]:
    apply_publication_style()
    steps = int(alphas.numel())
    figure, axes = plt.subplots(
        1,
        len(results),
        figsize=(1.5 + 0.72 * steps * len(results), 1.6 + 0.72 * len(names)),
        squeeze=False,
        constrained_layout=True,
    )
    alpha_labels = [f"{float(alpha):.2f}" for alpha in alphas]
    for axis, result in zip(axes[0], results):
        frames = result["interpolation_frames"]
        add_grid_panel(
            axis,
            frames.flatten(0, 1),
            columns=steps,
            title=str(result["experiment"]),
            row_labels=names,
            column_labels=alpha_labels,
            column_rotation=0.0,
        )
        axis.set_xlabel("Interpolation weight α  (start latent → end latent)")
    figure.suptitle(
        f"Latent interpolation at a fixed class ({method}); "
        "both models share the same endpoints"
    )
    return save_figure(figure, output_dir / "latent_interpolation")


def create_class_variation_figure(
    results: list[dict[str, Any]],
    *,
    names: list[str],
    variation_rows: int,
    output_dir: Path,
) -> list[Path]:
    apply_publication_style()
    figure, axes = plt.subplots(
        1,
        len(results),
        figsize=(1.5 + 0.72 * len(names) * len(results), 2.4 + 0.72 * variation_rows),
        squeeze=False,
        constrained_layout=True,
    )
    row_labels = [f"z{index + 1}" for index in range(variation_rows)]
    for axis, result in zip(axes[0], results):
        add_grid_panel(
            axis,
            result["variation_images"],
            columns=len(names),
            title=str(result["experiment"]),
            row_labels=row_labels,
            column_labels=names,
            column_rotation=45.0,
        )
        axis.set_xlabel("Requested class")
        axis.set_ylabel("Fixed latent vector")
    figure.suptitle(
        "Class variation: one latent vector per row, only the class label changes"
    )
    return save_figure(figure, output_dir / "class_variation")


def write_json(payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "latent_space_results.json"
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    os.replace(temporary, path)
    return path


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser()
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

    loaded = [load_generator(experiment, device) for experiment in experiments]
    latent_dims = {int(info["latent_dim"]) for _, info in loaded}
    class_counts = {int(info["num_classes"]) for _, info in loaded}
    if len(latent_dims) != 1 or len(class_counts) != 1:
        raise ValueError(
            "Both experiments must share latent_dim and num_classes so they can "
            "receive identical latent vectors and labels."
        )
    latent_dim = latent_dims.pop()
    num_classes = class_counts.pop()
    names = class_names(num_classes)

    print(f"Device: {device}")
    print(f"Generation seed: {args.seed}")
    print(
        f"Interpolation: {args.interpolation_method}, "
        f"{args.interpolation_steps} steps x {num_classes} classes"
    )
    print(f"Class variation: {args.variation_rows} latent vectors x {num_classes} classes")
    print(f"Output directory: {output_dir.resolve()}")

    alphas, path, variation = sample_latents(
        latent_dim=latent_dim,
        num_classes=num_classes,
        interpolation_steps=args.interpolation_steps,
        variation_rows=args.variation_rows,
        method=args.interpolation_method,
        seed=args.seed,
    )
    steps = args.interpolation_steps
    interpolation_labels = torch.arange(num_classes).repeat_interleave(steps)
    interpolation_noise = path.reshape(num_classes * steps, latent_dim)
    variation_labels = torch.arange(num_classes).repeat(args.variation_rows)
    variation_noise = variation.repeat_interleave(num_classes, dim=0)

    results: list[dict[str, Any]] = []
    for experiment, (generator, info) in zip(experiments, loaded):
        frames = generate_images(
            generator, interpolation_noise, interpolation_labels, device
        )
        frames = frames.reshape(num_classes, steps, *frames.shape[1:])
        variation_images = generate_images(
            generator, variation_noise, variation_labels, device
        )
        statistics = interpolation_statistics(frames)
        results.append(
            {
                "experiment": experiment.name,
                "info": info,
                "checkpoint": str(experiment.checkpoint_path),
                "interpolation_frames": frames,
                "variation_images": variation_images,
                "interpolation_statistics": statistics,
            }
        )
        print(
            f"{experiment.name}: epoch {info['checkpoint_epoch']}, "
            f"mean/max adjacent-frame L1 "
            f"{statistics['mean_adjacent_frame_l1']:.4f}/"
            f"{statistics['max_adjacent_frame_l1']:.4f}"
        )

    plot_paths = create_interpolation_figure(
        results,
        alphas=alphas,
        names=names,
        method=args.interpolation_method,
        output_dir=output_dir,
    )
    plot_paths.extend(
        create_class_variation_figure(
            results,
            names=names,
            variation_rows=args.variation_rows,
            output_dir=output_dir,
        )
    )

    protocol = {
        "purpose": "qualitative latent interpolation and class-variation grids",
        "paired_noise_and_labels_between_experiments": True,
        "generation_seed": args.seed,
        "latent_dim": latent_dim,
        "num_classes": num_classes,
        "interpolation_method": args.interpolation_method,
        "interpolation_steps": steps,
        "interpolation_alphas": [float(alpha) for alpha in alphas],
        "interpolation_endpoints": (
            "one independent N(0, I) start/end pair per class row"
        ),
        "class_variation_rows": args.variation_rows,
        "class_variation_noise": (
            "one N(0, I) vector per row, repeated for every class column"
        ),
        "statistics_pixel_range": "[0, 1]",
        "device": str(device),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "git_commit": os.environ.get("CGAN_COMMIT", "unavailable"),
    }
    experiments_payload = [
        {
            "experiment": result["experiment"],
            "conditioning": result["info"]["conditioning"],
            "generator_checkpoint": result["checkpoint"],
            "generator_checkpoint_sha256": result["info"]["checkpoint_sha256"],
            "generator_epoch": result["info"]["checkpoint_epoch"],
            "interpolation": result["interpolation_statistics"],
        }
        for result in results
    ]
    json_path = write_json(
        {"protocol": protocol, "experiments": experiments_payload}, output_dir
    )

    print()
    for plot_path in plot_paths:
        print(f"Created: {plot_path.resolve()}")
    print(f"Created: {json_path.resolve()}")
    print("Latent interpolation and class variation: PASSED")


if __name__ == "__main__":
    main()
