"""Command-line training loop for baseline and later cGAN experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from data.dataloader import get_dataloaders
from models.cgan import CGAN, ConditionalGAN
from training.losses import discriminator_bce_loss, generator_bce_loss
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/baseline_config.yaml")
    parser.add_argument("--resume", help="Checkpoint path to resume from")
    parser.add_argument("--epochs", type=int, help="Override total configured epochs")
    parser.add_argument("--max-batches", type=int, help="Limit batches per epoch")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--num-workers", type=int, help="Override DataLoader workers")
    parser.add_argument("--data-root", help="Override CIFAR-10 storage directory")
    parser.add_argument("--results-dir", help="Override results directory")
    parser.add_argument("--checkpoint-dir", help="Override checkpoint directory")
    parser.add_argument("--log-every", type=int, help="Override batch log interval")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a mapping.")
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.epochs is not None:
        config["training"]["num_epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["data"]["num_workers"] = args.num_workers
    if args.data_root is not None:
        config["data"]["data_root"] = args.data_root
    if args.results_dir is not None:
        config["logging"]["results_dir"] = args.results_dir
    if args.checkpoint_dir is not None:
        config["logging"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_every is not None:
        config["logging"]["log_every_batches"] = args.log_every


def validate_config(config: dict[str, Any], max_batches: int | None) -> None:
    training_config = config["training"]
    if int(training_config["num_epochs"]) <= 0:
        raise ValueError("num_epochs must be positive.")
    if int(training_config["batch_size"]) < 2:
        raise ValueError("batch_size must be at least 2 for BatchNorm training.")
    if int(training_config.get("d_steps_per_g", 1)) <= 0:
        raise ValueError("d_steps_per_g must be positive.")
    if str(training_config.get("loss", "bce")).lower() != "bce":
        raise ValueError("This baseline trainer currently supports loss: bce only.")
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max-batches must be positive when provided.")
    if int(config["logging"].get("sample_every", 1)) <= 0:
        raise ValueError("sample_every must be positive.")
    if int(config["logging"].get("checkpoint_every", 10)) <= 0:
        raise ValueError("checkpoint_every must be positive.")
    if int(config["logging"].get("log_every_batches", 100)) <= 0:
        raise ValueError("log_every_batches must be positive.")


def select_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested_device)


def set_requires_grad(module: torch.nn.Module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(requires_grad)


def gradients_are_finite(module: torch.nn.Module) -> bool:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    return bool(gradients) and torch.stack(
        [torch.isfinite(gradient).all() for gradient in gradients]
    ).all().item()


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def write_resolved_config(config: dict[str, Any], results_dir: Path) -> None:
    path = results_dir / "resolved_config.yaml"
    temporary_path = path.with_suffix(".yaml.tmp")
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        yaml.safe_dump(config, output_file, sort_keys=False)
    os.replace(temporary_path, path)


def write_history(history: list[dict[str, Any]], results_dir: Path) -> None:
    json_path = results_dir / "history.json"
    json_temporary = json_path.with_suffix(".json.tmp")
    with open(json_temporary, "w", encoding="utf-8") as output_file:
        json.dump(history, output_file, indent=2)
    os.replace(json_temporary, json_path)

    csv_path = results_dir / "history.csv"
    csv_temporary = csv_path.with_suffix(".csv.tmp")
    fieldnames = [
        "epoch",
        "batches",
        "discriminator_loss",
        "generator_loss",
        "real_probability",
        "fake_probability",
        "duration_seconds",
    ]
    with open(csv_temporary, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    os.replace(csv_temporary, csv_path)


def save_sample_grid(
    model: ConditionalGAN,
    fixed_noise: torch.Tensor,
    fixed_labels: torch.Tensor,
    path: Path,
) -> None:
    was_training = model.generator.training
    model.generator.eval()
    with torch.no_grad():
        samples = model.generate(fixed_labels, fixed_noise)
        display_samples = samples.mul(0.5).add(0.5).clamp(0.0, 1.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_image(display_samples.cpu(), path, nrow=model.num_classes)
    model.generator.train(was_training)


def loader_generator_state(train_loader: DataLoader) -> torch.Tensor | None:
    generator = getattr(train_loader, "generator", None)
    return generator.get_state() if generator is not None else None


def build_checkpoint(
    *,
    epoch: int,
    global_step: int,
    model: ConditionalGAN,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    history: list[dict[str, Any]],
    config: dict[str, Any],
    fixed_noise: torch.Tensor,
    fixed_labels: torch.Tensor,
    train_loader: DataLoader,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "generator_optimizer_state_dict": generator_optimizer.state_dict(),
        "discriminator_optimizer_state_dict": discriminator_optimizer.state_dict(),
        "history": history,
        "config": config,
        "fixed_noise": fixed_noise.detach().cpu(),
        "fixed_labels": fixed_labels.detach().cpu(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "loader_generator_state": loader_generator_state(train_loader),
    }


def restore_checkpoint(
    path: Path,
    *,
    device: torch.device,
    model: ConditionalGAN,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    current_config: dict[str, Any],
) -> tuple[int, int, list[dict[str, Any]], torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", {})
    if saved_config.get("model") != current_config.get("model"):
        raise ValueError("Checkpoint model configuration does not match current YAML.")

    model.load_state_dict(checkpoint["model_state_dict"])
    generator_optimizer.load_state_dict(checkpoint["generator_optimizer_state_dict"])
    discriminator_optimizer.load_state_dict(
        checkpoint["discriminator_optimizer_state_dict"]
    )

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    cuda_states = checkpoint.get("cuda_rng_state_all")
    if device.type == "cuda" and cuda_states is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    data_generator = getattr(train_loader, "generator", None)
    loader_state = checkpoint.get("loader_generator_state")
    if data_generator is not None and loader_state is not None:
        data_generator.set_state(loader_state.cpu())

    start_epoch = int(checkpoint["epoch"]) + 1
    global_step = int(checkpoint.get("global_step", 0))
    history = list(checkpoint.get("history", []))
    fixed_noise = checkpoint["fixed_noise"].to(device)
    fixed_labels = checkpoint["fixed_labels"].to(device)
    return start_epoch, global_step, history, fixed_noise, fixed_labels


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    apply_overrides(config, args)
    validate_config(config, args.max_batches)

    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = select_device(args.device)
    results_dir = Path(config["logging"]["results_dir"]).expanduser()
    checkpoint_dir = Path(config["logging"]["checkpoint_dir"]).expanduser()
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "samples").mkdir(parents=True, exist_ok=True)
    write_resolved_config(config, results_dir)

    train_loader, _ = get_dataloaders(config)
    model = CGAN.from_config(config).to(device).train()

    training_config = config["training"]
    beta_values = (
        float(training_config["beta1"]),
        float(training_config["beta2"]),
    )
    generator_optimizer = torch.optim.Adam(
        model.generator.parameters(),
        lr=float(training_config["lr_g"]),
        betas=beta_values,
    )
    discriminator_optimizer = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=float(training_config["lr_d"]),
        betas=beta_values,
    )

    fixed_labels = torch.arange(20, device=device) % model.num_classes
    fixed_noise = model.sample_noise(fixed_labels.shape[0])
    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        (
            start_epoch,
            global_step,
            history,
            fixed_noise,
            fixed_labels,
        ) = restore_checkpoint(
            resume_path,
            device=device,
            model=model,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            train_loader=train_loader,
            current_config=config,
        )
        print(f"Resumed checkpoint: {resume_path}")
        print(f"Next epoch: {start_epoch}")

    total_epochs = int(training_config["num_epochs"])
    d_steps_per_g = int(training_config.get("d_steps_per_g", 1))
    sample_every = int(config["logging"].get("sample_every", 1))
    checkpoint_every = int(config["logging"].get("checkpoint_every", 10))
    log_every = int(config["logging"].get("log_every_batches", 100))
    planned_batches = len(train_loader)
    if args.max_batches is not None:
        planned_batches = min(planned_batches, args.max_batches)

    generator_parameters = sum(
        parameter.numel() for parameter in model.generator.parameters()
    )
    discriminator_parameters = sum(
        parameter.numel() for parameter in model.discriminator.parameters()
    )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Training examples: {len(train_loader.dataset)}")
    print(f"Batch size: {training_config['batch_size']}")
    print(f"Batches per epoch: {planned_batches}")
    print(f"Epoch range: {start_epoch}..{total_epochs}")
    print(f"Generator parameters: {generator_parameters:,}")
    print(f"Discriminator parameters: {discriminator_parameters:,}")
    print(f"Results directory: {results_dir.resolve()}")
    print(f"Checkpoint directory: {checkpoint_dir.resolve()}")

    if start_epoch > total_epochs:
        print("Checkpoint already reached the requested total number of epochs.")
        return

    for epoch in range(start_epoch, total_epochs + 1):
        epoch_started = time.monotonic()
        discriminator_loss_sum = 0.0
        generator_loss_sum = 0.0
        real_probability_sum = 0.0
        fake_probability_sum = 0.0
        completed_batches = 0

        model.train()
        for batch_index, (real_images, labels) in enumerate(train_loader, start=1):
            if args.max_batches is not None and batch_index > args.max_batches:
                break
            real_images = real_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            set_requires_grad(model.discriminator, True)
            discriminator_loss_value = 0.0
            real_probability_value = 0.0
            fake_probability_value = 0.0
            for _ in range(d_steps_per_g):
                discriminator_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    detached_fake_images = model.generate(labels)
                real_probabilities = model.discriminate(real_images, labels)
                fake_probabilities = model.discriminate(
                    detached_fake_images.detach(), labels
                )
                discriminator_loss = discriminator_bce_loss(
                    real_probabilities,
                    fake_probabilities,
                )
                if not torch.isfinite(discriminator_loss).item():
                    raise RuntimeError("Non-finite Discriminator loss encountered.")
                discriminator_loss.backward()
                if not gradients_are_finite(model.discriminator):
                    raise RuntimeError("Non-finite Discriminator gradients encountered.")
                discriminator_optimizer.step()
                discriminator_loss_value += discriminator_loss.item()
                real_probability_value += real_probabilities.mean().item()
                fake_probability_value += fake_probabilities.mean().item()

            discriminator_loss_value /= d_steps_per_g
            real_probability_value /= d_steps_per_g
            fake_probability_value /= d_steps_per_g

            set_requires_grad(model.discriminator, False)
            generator_optimizer.zero_grad(set_to_none=True)
            try:
                generated_images = model.generate(labels)
                fooled_probabilities = model.discriminate(generated_images, labels)
                generator_loss = generator_bce_loss(fooled_probabilities)
                if not torch.isfinite(generator_loss).item():
                    raise RuntimeError("Non-finite Generator loss encountered.")
                generator_loss.backward()
                if not gradients_are_finite(model.generator):
                    raise RuntimeError("Non-finite Generator gradients encountered.")
                generator_optimizer.step()
            finally:
                set_requires_grad(model.discriminator, True)

            completed_batches += 1
            global_step += 1
            discriminator_loss_sum += discriminator_loss_value
            generator_loss_sum += generator_loss.item()
            real_probability_sum += real_probability_value
            fake_probability_sum += fake_probability_value

            if batch_index % log_every == 0 or batch_index == planned_batches:
                print(
                    f"Epoch {epoch:03d}/{total_epochs:03d} "
                    f"batch {batch_index:04d}/{planned_batches:04d} "
                    f"D={discriminator_loss_value:.4f} "
                    f"G={generator_loss.item():.4f} "
                    f"D(real)={real_probability_value:.4f} "
                    f"D(fake)={fake_probability_value:.4f}"
                )

        if completed_batches == 0:
            raise RuntimeError("No training batches were completed.")
        if device.type == "cuda":
            torch.cuda.synchronize()
        duration_seconds = time.monotonic() - epoch_started
        epoch_record = {
            "epoch": epoch,
            "batches": completed_batches,
            "discriminator_loss": discriminator_loss_sum / completed_batches,
            "generator_loss": generator_loss_sum / completed_batches,
            "real_probability": real_probability_sum / completed_batches,
            "fake_probability": fake_probability_sum / completed_batches,
            "duration_seconds": duration_seconds,
        }
        history.append(epoch_record)
        write_history(history, results_dir)

        if epoch % sample_every == 0 or epoch == total_epochs:
            save_sample_grid(
                model,
                fixed_noise,
                fixed_labels,
                results_dir / "samples" / f"epoch_{epoch:03d}.png",
            )

        checkpoint = build_checkpoint(
            epoch=epoch,
            global_step=global_step,
            model=model,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            history=history,
            config=config,
            fixed_noise=fixed_noise,
            fixed_labels=fixed_labels,
            train_loader=train_loader,
        )
        atomic_torch_save(checkpoint, checkpoint_dir / "latest.pt")
        if epoch % checkpoint_every == 0:
            atomic_torch_save(
                checkpoint,
                checkpoint_dir / f"epoch_{epoch:03d}.pt",
            )

        print(
            f"Epoch {epoch:03d} complete: "
            f"D={epoch_record['discriminator_loss']:.4f}, "
            f"G={epoch_record['generator_loss']:.4f}, "
            f"seconds={duration_seconds:.2f}"
        )

    final_checkpoint = build_checkpoint(
        epoch=total_epochs,
        global_step=global_step,
        model=model,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        history=history,
        config=config,
        fixed_noise=fixed_noise,
        fixed_labels=fixed_labels,
        train_loader=train_loader,
    )
    atomic_torch_save(final_checkpoint, checkpoint_dir / "final.pt")
    if device.type == "cuda":
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / 2**20:.2f} MiB")
    print(f"Final checkpoint: {(checkpoint_dir / 'final.pt').resolve()}")
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
