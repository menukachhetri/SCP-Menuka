"""Compare completed baseline and improved cGAN experiments."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import matplotlib.image as image_reader
import matplotlib.pyplot as plt
import numpy as np

from evaluation.visualize import (
    apply_publication_style,
    read_history,
    save_figure,
    trailing_average,
)

EXPERIMENTS = ("Baseline", "Improved")
COLORS = {"Baseline": "#1f77b4", "Improved": "#ff7f0e"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-history",
        default="results/baseline/history.csv",
    )
    parser.add_argument(
        "--improved-history",
        default="results/improved/history.csv",
    )
    parser.add_argument(
        "--baseline-samples-dir",
        default="results/baseline/samples",
    )
    parser.add_argument(
        "--improved-samples-dir",
        default="results/improved/samples",
    )
    parser.add_argument("--output-dir", default="results/comparison")
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=(1, 25, 50, 75, 100),
    )
    parser.add_argument("--rolling-window", type=int, default=5)
    parser.add_argument("--tail-window", type=int, default=20)
    return parser.parse_args()


def validate_histories(
    baseline: dict[str, np.ndarray],
    improved: dict[str, np.ndarray],
    rolling_window: int,
    tail_window: int,
) -> None:
    if not np.array_equal(baseline["epoch"], improved["epoch"]):
        raise ValueError(
            "Baseline and improved histories must contain identical epoch indices."
        )
    epoch_count = baseline["epoch"].size
    if rolling_window <= 0 or rolling_window > epoch_count:
        raise ValueError("rolling-window must be between 1 and the epoch count.")
    if tail_window <= 0 or tail_window > epoch_count:
        raise ValueError("tail-window must be between 1 and the epoch count.")


def experiment_histories(
    baseline: dict[str, np.ndarray],
    improved: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    return {"Baseline": baseline, "Improved": improved}


def add_smoothed_comparison(
    axis: plt.Axes,
    histories: dict[str, dict[str, np.ndarray]],
    metric: str,
    rolling_window: int,
    title: str,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    for name in EXPERIMENTS:
        history = histories[name]
        epochs = history["epoch"]
        values = history[metric]
        offsets, smoothed = trailing_average(values, rolling_window)
        axis.plot(
            epochs,
            values,
            color=COLORS[name],
            alpha=0.16,
            linewidth=1,
        )
        axis.plot(
            epochs[offsets],
            smoothed,
            color=COLORS[name],
            linewidth=2.3,
            label=f"{name} ({rolling_window}-epoch mean)",
        )

    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.set_xlim(
        float(histories["Baseline"]["epoch"].min()),
        float(histories["Baseline"]["epoch"].max()),
    )
    if ylim is not None:
        axis.set_ylim(*ylim)
    else:
        axis.set_ylim(bottom=0.0)
    axis.legend(frameon=False)


def create_loss_comparison(
    histories: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    rolling_window: int,
) -> list[Path]:
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9),
        constrained_layout=True,
    )
    add_smoothed_comparison(
        axes[0],
        histories,
        "generator_loss",
        rolling_window,
        "Generator loss",
        "Binary cross-entropy loss",
    )
    add_smoothed_comparison(
        axes[1],
        histories,
        "discriminator_loss",
        rolling_window,
        "Discriminator loss",
        "Binary cross-entropy loss",
    )
    figure.suptitle("Baseline vs improved cGAN — loss dynamics")
    return save_figure(figure, output_dir / "baseline_vs_improved_losses")


def create_probability_comparison(
    histories: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    rolling_window: int,
) -> list[Path]:
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9),
        constrained_layout=True,
    )
    add_smoothed_comparison(
        axes[0],
        histories,
        "real_probability",
        rolling_window,
        "Mean D(real)",
        "Predicted probability",
        (0.0, 1.0),
    )
    add_smoothed_comparison(
        axes[1],
        histories,
        "fake_probability",
        rolling_window,
        "Mean D(fake)",
        "Predicted probability",
        (0.0, 1.0),
    )
    for axis in axes:
        axis.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
    figure.suptitle("Baseline vs improved cGAN — discriminator confidence")
    return save_figure(
        figure,
        output_dir / "baseline_vs_improved_discriminator_probabilities",
    )


def summarize_history(
    name: str,
    conditioning: str,
    history: dict[str, np.ndarray],
    tail_window: int,
) -> dict[str, str | int | float]:
    tail = slice(-tail_window, None)
    generator_loss = history["generator_loss"]
    minimum_index = int(np.argmin(generator_loss))
    return {
        "experiment": name,
        "conditioning": conditioning,
        "epochs": int(history["epoch"].size),
        "total_batches": int(history["batches"].sum()),
        "total_training_seconds": float(history["duration_seconds"].sum()),
        "mean_epoch_seconds": float(history["duration_seconds"].mean()),
        "final_discriminator_loss": float(history["discriminator_loss"][-1]),
        "final_generator_loss": float(generator_loss[-1]),
        "final_real_probability": float(history["real_probability"][-1]),
        "final_fake_probability": float(history["fake_probability"][-1]),
        "final_probability_gap": float(
            history["real_probability"][-1] - history["fake_probability"][-1]
        ),
        "tail_window_epochs": tail_window,
        "tail_discriminator_loss_mean": float(
            history["discriminator_loss"][tail].mean()
        ),
        "tail_generator_loss_mean": float(generator_loss[tail].mean()),
        "tail_real_probability_mean": float(
            history["real_probability"][tail].mean()
        ),
        "tail_fake_probability_mean": float(
            history["fake_probability"][tail].mean()
        ),
        "tail_probability_gap_mean": float(
            (
                history["real_probability"][tail]
                - history["fake_probability"][tail]
            ).mean()
        ),
        "minimum_generator_loss": float(generator_loss[minimum_index]),
        "minimum_generator_loss_epoch": int(history["epoch"][minimum_index]),
    }


def write_summary_csv(
    rows: list[dict[str, str | int | float]],
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "baseline_vs_improved_summary.csv"
    temporary_path = output_path.with_suffix(".csv.tmp")
    with open(temporary_path, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, output_path)
    return output_path


def create_tail_metric_comparison(
    rows: list[dict[str, str | int | float]],
    output_dir: Path,
) -> list[Path]:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4.8),
        constrained_layout=True,
    )
    x_positions = np.arange(2)
    width = 0.36

    for experiment_index, row in enumerate(rows):
        name = str(row["experiment"])
        loss_values = [
            float(row["tail_discriminator_loss_mean"]),
            float(row["tail_generator_loss_mean"]),
        ]
        probability_values = [
            float(row["tail_real_probability_mean"]),
            float(row["tail_fake_probability_mean"]),
        ]
        offset = (experiment_index - 0.5) * width
        loss_bars = axes[0].bar(
            x_positions + offset,
            loss_values,
            width,
            label=name,
            color=COLORS[name],
        )
        probability_bars = axes[1].bar(
            x_positions + offset,
            probability_values,
            width,
            label=name,
            color=COLORS[name],
        )
        axes[0].bar_label(loss_bars, fmt="%.3f", padding=3, fontsize=8)
        axes[1].bar_label(probability_bars, fmt="%.3f", padding=3, fontsize=8)

    tail_window = int(rows[0]["tail_window_epochs"])
    axes[0].set_title(f"Mean losses — final {tail_window} epochs")
    axes[0].set_ylabel("Binary cross-entropy loss")
    axes[0].set_xticks(x_positions, ("Discriminator", "Generator"))
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(frameon=False)

    axes[1].set_title(f"Mean probabilities — final {tail_window} epochs")
    axes[1].set_ylabel("Predicted probability")
    axes[1].set_xticks(x_positions, ("D(real)", "D(fake)"))
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(frameon=False)

    figure.suptitle("Baseline vs improved cGAN — late-training summary")
    return save_figure(
        figure,
        output_dir / "baseline_vs_improved_tail_metrics",
    )


def create_sample_comparison(
    baseline_samples_dir: Path,
    improved_samples_dir: Path,
    selected_epochs: list[int],
    output_dir: Path,
) -> list[Path]:
    if not selected_epochs:
        raise ValueError("At least one sample epoch is required.")

    sample_paths = {
        "Baseline": [
            baseline_samples_dir / f"epoch_{epoch:03d}.png"
            for epoch in selected_epochs
        ],
        "Improved": [
            improved_samples_dir / f"epoch_{epoch:03d}.png"
            for epoch in selected_epochs
        ],
    }
    missing_paths = [
        path
        for name in EXPERIMENTS
        for path in sample_paths[name]
        if not path.is_file()
    ]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing saved sample grids: {missing_text}")

    figure, axes = plt.subplots(
        len(selected_epochs),
        2,
        figsize=(14, 1.9 * len(selected_epochs) + 1.5),
        squeeze=False,
        constrained_layout=True,
    )
    for column_index, name in enumerate(EXPERIMENTS):
        axes[0, column_index].set_title(name, fontweight="bold")
        for row_index, (epoch, sample_path) in enumerate(
            zip(selected_epochs, sample_paths[name])
        ):
            axis = axes[row_index, column_index]
            axis.imshow(image_reader.imread(sample_path), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if column_index == 0:
                axis.set_ylabel(
                    f"Epoch {epoch}",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=14,
                    fontsize=10,
                    fontweight="bold",
                )

    figure.suptitle("Baseline vs improved class-balanced sample progression")
    figure.supxlabel(
        "Each run uses a fixed latent grid across epochs; columns repeat CIFAR-10 classes.",
        fontsize=9,
    )
    return save_figure(
        figure,
        output_dir / "baseline_vs_improved_sample_progression",
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    baseline = read_history(Path(args.baseline_history).expanduser())
    improved = read_history(Path(args.improved_history).expanduser())
    validate_histories(
        baseline,
        improved,
        args.rolling_window,
        args.tail_window,
    )
    histories = experiment_histories(baseline, improved)

    apply_publication_style()
    output_paths = create_loss_comparison(
        histories,
        output_dir,
        args.rolling_window,
    )
    output_paths.extend(
        create_probability_comparison(
            histories,
            output_dir,
            args.rolling_window,
        )
    )

    summary_rows = [
        summarize_history(
            "Baseline",
            "late_concatenation",
            baseline,
            args.tail_window,
        ),
        summarize_history(
            "Improved",
            "projection",
            improved,
            args.tail_window,
        ),
    ]
    summary_path = write_summary_csv(summary_rows, output_dir)
    output_paths.extend(create_tail_metric_comparison(summary_rows, output_dir))
    output_paths.extend(
        create_sample_comparison(
            Path(args.baseline_samples_dir).expanduser(),
            Path(args.improved_samples_dir).expanduser(),
            list(args.epochs),
            output_dir,
        )
    )

    print(f"Compared epochs: {baseline['epoch'].size}")
    print(f"Summary CSV: {summary_path.resolve()}")
    for output_path in output_paths:
        print(f"Created: {output_path.resolve()}")
    print("Baseline-versus-improved comparison: PASSED")


if __name__ == "__main__":
    main()
