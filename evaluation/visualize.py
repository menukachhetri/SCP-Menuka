"""Create presentation-ready training and sample-progression plots."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as image_reader
import matplotlib.pyplot as plt
import numpy as np

REQUIRED_HISTORY_COLUMNS = (
    "epoch",
    "batches",
    "discriminator_loss",
    "generator_loss",
    "real_probability",
    "fake_probability",
    "duration_seconds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="results/baseline/history.csv")
    parser.add_argument("--samples-dir", default="results/baseline/samples")
    parser.add_argument("--output-dir", default="results/baseline/plots")
    parser.add_argument("--experiment-name", default="Baseline")
    parser.add_argument("--file-prefix", default="baseline")
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=(1, 25, 50, 75, 100),
        help="Saved sample-grid epochs to compare",
    )
    parser.add_argument("--rolling-window", type=int, default=5)
    return parser.parse_args()


def read_history(path: Path) -> dict[str, np.ndarray]:
    """Read and validate the epoch-level trainer CSV."""

    if not path.is_file():
        raise FileNotFoundError(f"Training history not found: {path}")

    with open(path, "r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        missing_columns = set(REQUIRED_HISTORY_COLUMNS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"History is missing required columns: {sorted(missing_columns)}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError("Training history contains no epoch rows.")

    history: dict[str, np.ndarray] = {}
    for column in REQUIRED_HISTORY_COLUMNS:
        try:
            values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"History column {column!r} contains non-numeric data.") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"History column {column!r} contains non-finite values.")
        history[column] = values

    epoch_values = history["epoch"]
    if not np.all(np.diff(epoch_values) > 0):
        raise ValueError("History epochs must be unique and strictly increasing.")
    return history


def trailing_average(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return x-offsets and a trailing moving average."""

    if window <= 0:
        raise ValueError("rolling-window must be positive.")
    if window > values.size:
        raise ValueError("rolling-window cannot exceed the number of epochs.")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.arange(window - 1, values.size), np.convolve(values, kernel, mode="valid")


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.7,
            "savefig.bbox": "tight",
        }
    )


def save_figure(figure: plt.Figure, output_stem: Path) -> list[Path]:
    """Save one figure as a high-resolution PNG and vector PDF."""

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(pdf_path, facecolor="white")
    plt.close(figure)
    return [png_path, pdf_path]


def add_loss_plot(
    axis: plt.Axes,
    history: dict[str, np.ndarray],
    rolling_window: int,
) -> None:
    epochs = history["epoch"]
    discriminator_loss = history["discriminator_loss"]
    generator_loss = history["generator_loss"]

    axis.plot(epochs, discriminator_loss, color="#1f77b4", alpha=0.25, linewidth=1)
    axis.plot(epochs, generator_loss, color="#d62728", alpha=0.25, linewidth=1)
    offsets, discriminator_smooth = trailing_average(
        discriminator_loss, rolling_window
    )
    _, generator_smooth = trailing_average(generator_loss, rolling_window)
    axis.plot(
        epochs[offsets],
        discriminator_smooth,
        color="#1f77b4",
        linewidth=2.2,
        label=f"Discriminator ({rolling_window}-epoch mean)",
    )
    axis.plot(
        epochs[offsets],
        generator_smooth,
        color="#d62728",
        linewidth=2.2,
        label=f"Generator ({rolling_window}-epoch mean)",
    )

    best_index = int(np.argmin(generator_loss))
    best_epoch = int(epochs[best_index])
    best_loss = generator_loss[best_index]
    axis.scatter(
        [best_epoch],
        [best_loss],
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )
    axis.annotate(
        f"Minimum G loss\nepoch {best_epoch}: {best_loss:.3f}",
        xy=(best_epoch, best_loss),
        xytext=(best_epoch + 8, best_loss + 0.65),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=9,
    )
    axis.set_title("Adversarial loss dynamics")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Binary cross-entropy loss")
    axis.set_xlim(float(epochs.min()), float(epochs.max()))
    axis.set_ylim(bottom=0.0)
    axis.legend(frameon=False)


def add_probability_plot(
    axis: plt.Axes,
    history: dict[str, np.ndarray],
    rolling_window: int,
) -> None:
    epochs = history["epoch"]
    real_probability = history["real_probability"]
    fake_probability = history["fake_probability"]

    axis.plot(epochs, real_probability, color="#2ca02c", alpha=0.25, linewidth=1)
    axis.plot(epochs, fake_probability, color="#9467bd", alpha=0.25, linewidth=1)
    offsets, real_smooth = trailing_average(real_probability, rolling_window)
    _, fake_smooth = trailing_average(fake_probability, rolling_window)
    axis.plot(
        epochs[offsets],
        real_smooth,
        color="#2ca02c",
        linewidth=2.2,
        label=f"D(real) ({rolling_window}-epoch mean)",
    )
    axis.plot(
        epochs[offsets],
        fake_smooth,
        color="#9467bd",
        linewidth=2.2,
        label=f"D(fake) ({rolling_window}-epoch mean)",
    )
    axis.axhline(
        0.5,
        color="#666666",
        linestyle="--",
        linewidth=1,
        label="Uncertain discriminator (0.5)",
    )
    axis.fill_between(
        epochs,
        fake_probability,
        real_probability,
        where=real_probability >= fake_probability,
        color="#7f7f7f",
        alpha=0.08,
    )
    axis.set_title("Discriminator confidence")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean predicted probability")
    axis.set_xlim(float(epochs.min()), float(epochs.max()))
    axis.set_ylim(0.0, 1.0)
    axis.legend(frameon=False)


def create_training_plots(
    history: dict[str, np.ndarray],
    output_dir: Path,
    rolling_window: int,
    experiment_name: str,
    file_prefix: str,
) -> list[Path]:
    generated_paths: list[Path] = []

    loss_figure, loss_axis = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    add_loss_plot(loss_axis, history, rolling_window)
    loss_figure.suptitle(f"{experiment_name} conditional DCGAN — CIFAR-10")
    generated_paths.extend(
        save_figure(loss_figure, output_dir / f"{file_prefix}_loss_curves")
    )

    probability_figure, probability_axis = plt.subplots(
        figsize=(10, 5.4), constrained_layout=True
    )
    add_probability_plot(probability_axis, history, rolling_window)
    probability_figure.suptitle(
        f"{experiment_name} conditional DCGAN — CIFAR-10"
    )
    generated_paths.extend(
        save_figure(
            probability_figure,
            output_dir / f"{file_prefix}_discriminator_probabilities",
        )
    )

    summary_figure, summary_axes = plt.subplots(
        2, 1, figsize=(10, 9), constrained_layout=True
    )
    add_loss_plot(summary_axes[0], history, rolling_window)
    add_probability_plot(summary_axes[1], history, rolling_window)
    summary_figure.suptitle(f"{experiment_name} cGAN training summary")
    generated_paths.extend(
        save_figure(
            summary_figure,
            output_dir / f"{file_prefix}_training_summary",
        )
    )
    return generated_paths


def create_sample_progression(
    samples_dir: Path,
    selected_epochs: list[int],
    output_dir: Path,
    experiment_name: str,
    file_prefix: str,
) -> list[Path]:
    if not selected_epochs:
        raise ValueError("At least one sample epoch is required.")

    sample_paths = [
        samples_dir / f"epoch_{epoch:03d}.png" for epoch in selected_epochs
    ]
    missing_paths = [path for path in sample_paths if not path.is_file()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing saved sample grids: {missing_text}")

    figure, axes = plt.subplots(
        len(selected_epochs),
        1,
        figsize=(13, 1.9 * len(selected_epochs) + 1.2),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, epoch, sample_path in zip(
        axes[:, 0], selected_epochs, sample_paths
    ):
        sample_grid = image_reader.imread(sample_path)
        axis.imshow(sample_grid, interpolation="nearest")
        axis.set_ylabel(
            f"Epoch {epoch}",
            rotation=0,
            ha="right",
            va="center",
            labelpad=16,
            fontsize=11,
            fontweight="bold",
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    class_names = (
        "Columns repeat: airplane · automobile · bird · cat · deer · "
        "dog · frog · horse · ship · truck"
    )
    figure.suptitle(
        f"{experiment_name} fixed-noise sample progression",
        fontsize=15,
    )
    figure.supxlabel(class_names, fontsize=9)
    return save_figure(
        figure,
        output_dir / f"{file_prefix}_sample_progression",
    )


def main() -> None:
    args = parse_args()
    history_path = Path(args.history).expanduser()
    samples_dir = Path(args.samples_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    experiment_name = args.experiment_name.strip()
    file_prefix = args.file_prefix.strip()
    if not experiment_name:
        raise ValueError("experiment-name cannot be empty.")
    if not file_prefix or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for character in file_prefix
    ):
        raise ValueError(
            "file-prefix must contain only letters, numbers, hyphens, or underscores."
        )

    apply_publication_style()
    history = read_history(history_path)
    output_paths = create_training_plots(
        history,
        output_dir,
        args.rolling_window,
        experiment_name,
        file_prefix,
    )
    output_paths.extend(
        create_sample_progression(
            samples_dir,
            list(args.epochs),
            output_dir,
            experiment_name,
            file_prefix,
        )
    )

    print(f"History epochs: {history['epoch'].size}")
    print(f"History source: {history_path.resolve()}")
    for output_path in output_paths:
        print(f"Created: {output_path.resolve()}")
    print(f"{experiment_name} comparison plots: PASSED")


if __name__ == "__main__":
    main()
