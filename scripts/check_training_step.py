"""Run and verify exactly one baseline cGAN optimization step."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from torchvision.utils import save_image

from data.dataloader import get_dataloaders
from models.cgan import CGAN
from training.losses import discriminator_bce_loss, generator_bce_loss
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/baseline_config.yaml")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("CGAN_DATA_ROOT", "./data/cifar10"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        default="results/training_step/one_step_samples.png",
    )
    return parser.parse_args()


def select_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested_device)


def clone_parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def parameter_update_l1(
    before: list[torch.Tensor],
    module: torch.nn.Module,
) -> float:
    return sum(
        (parameter.detach() - original).abs().sum().item()
        for original, parameter in zip(before, module.parameters())
    )


def gradients_are_finite(module: torch.nn.Module) -> bool:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    return bool(gradients) and all(
        torch.isfinite(gradient).all().item() for gradient in gradients
    )


def set_requires_grad(module: torch.nn.Module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(requires_grad)


def main() -> None:
    args = parse_args()
    if args.batch_size < 2:
        raise ValueError("batch-size must be at least 2 for BatchNorm training.")

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    config["training"]["batch_size"] = args.batch_size
    config["data"]["data_root"] = args.data_root
    config["data"]["num_workers"] = args.num_workers

    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = select_device(args.device)
    model = CGAN.from_config(config).to(device).train()

    train_loader, _ = get_dataloaders(config)
    real_images, labels = next(iter(train_loader))
    real_images = real_images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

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

    discriminator_before = clone_parameters(model.discriminator)
    discriminator_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        fake_for_discriminator = model.generate(labels)
    real_probabilities = model.discriminate(real_images, labels)
    fake_probabilities = model.discriminate(fake_for_discriminator.detach(), labels)
    discriminator_loss = discriminator_bce_loss(
        real_probabilities,
        fake_probabilities,
    )
    if not torch.isfinite(discriminator_loss).item():
        raise RuntimeError("Discriminator loss is not finite.")
    discriminator_loss.backward()
    if not gradients_are_finite(model.discriminator):
        raise RuntimeError("Discriminator gradients are missing or non-finite.")
    discriminator_optimizer.step()
    discriminator_update = parameter_update_l1(
        discriminator_before,
        model.discriminator,
    )
    if discriminator_update == 0.0:
        raise RuntimeError("Discriminator optimizer did not change any parameters.")

    generator_before = clone_parameters(model.generator)
    discriminator_after_own_step = clone_parameters(model.discriminator)
    generator_optimizer.zero_grad(set_to_none=True)
    discriminator_optimizer.zero_grad(set_to_none=True)
    set_requires_grad(model.discriminator, False)
    try:
        fake_for_generator = model.generate(labels)
        fooled_probabilities = model.discriminate(fake_for_generator, labels)
        generator_loss = generator_bce_loss(fooled_probabilities)
        if not torch.isfinite(generator_loss).item():
            raise RuntimeError("Generator loss is not finite.")
        generator_loss.backward()
        if not gradients_are_finite(model.generator):
            raise RuntimeError("Generator gradients are missing or non-finite.")
        generator_optimizer.step()
    finally:
        set_requires_grad(model.discriminator, True)

    generator_update = parameter_update_l1(generator_before, model.generator)
    if generator_update == 0.0:
        raise RuntimeError("Generator optimizer did not change any parameters.")
    discriminator_drift = parameter_update_l1(
        discriminator_after_own_step,
        model.discriminator,
    )
    if discriminator_drift != 0.0:
        raise RuntimeError("Discriminator changed during the Generator-only update.")

    model.generator.eval()
    with torch.no_grad():
        grid_labels = torch.arange(20, device=device) % model.num_classes
        sample_images = model.generate(grid_labels)
        display_images = sample_images.mul(0.5).add(0.5).clamp(0.0, 1.0)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(display_images.cpu(), output_path, nrow=model.num_classes)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / 2**20:.2f} MiB")
    print(f"Data root: {Path(args.data_root).expanduser().resolve()}")
    print(f"Batch shape: {tuple(real_images.shape)}")
    print(f"Mean real probability: {real_probabilities.mean().item():.6f}")
    print(f"Mean detached-fake probability: {fake_probabilities.mean().item():.6f}")
    print(f"Discriminator BCE loss: {discriminator_loss.item():.6f}")
    print(f"Generator BCE loss: {generator_loss.item():.6f}")
    print(f"Discriminator parameter update L1: {discriminator_update:.6f}")
    print(f"Generator parameter update L1: {generator_update:.6f}")
    print(f"Discriminator parameter drift during G step: {discriminator_drift:.6f}")
    print(f"Sample grid: {output_path.resolve()}")
    print("One complete baseline cGAN optimization step: PASSED")


if __name__ == "__main__":
    main()
