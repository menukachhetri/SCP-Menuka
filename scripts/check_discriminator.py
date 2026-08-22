"""Validate a configured conditional Discriminator on real and fake images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as functional
import yaml

from data.dataloader import get_dataloaders
from models.discriminator import Discriminator
from models.generator import Generator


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
    return parser.parse_args()


def select_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested_device)


def main() -> None:
    args = parse_args()
    if args.batch_size < 2:
        raise ValueError("batch-size must be at least 2 for BatchNorm testing.")

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    config["training"]["batch_size"] = args.batch_size
    config["data"]["data_root"] = args.data_root
    config["data"]["num_workers"] = args.num_workers

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_loader, _ = get_dataloaders(config)
    real_images, labels = next(iter(train_loader))
    real_images = real_images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    generator = Generator.from_config(config).to(device).eval()
    discriminator = Discriminator.from_config(config).to(device).train()
    latent_dim = int(config["model"]["latent_dim"])

    with torch.no_grad():
        noise = torch.randn(args.batch_size, latent_dim, device=device)
        fake_images = generator(noise, labels)

    real_probabilities = discriminator(real_images, labels)
    fake_probabilities = discriminator(fake_images.detach(), labels)
    expected_shape = (args.batch_size, 1)
    if tuple(real_probabilities.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected real-score shape {tuple(real_probabilities.shape)}; "
            f"expected {expected_shape}."
        )
    if tuple(fake_probabilities.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected fake-score shape {tuple(fake_probabilities.shape)}; "
            f"expected {expected_shape}."
        )

    all_probabilities = torch.cat((real_probabilities, fake_probabilities))
    if not torch.isfinite(all_probabilities).all():
        raise RuntimeError("Discriminator output contains NaN or infinite values.")
    if all_probabilities.min().item() < 0.0 or all_probabilities.max().item() > 1.0:
        raise RuntimeError("Sigmoid probabilities are outside [0, 1].")

    discriminator_loss = functional.binary_cross_entropy(
        real_probabilities, torch.ones_like(real_probabilities)
    ) + functional.binary_cross_entropy(
        fake_probabilities, torch.zeros_like(fake_probabilities)
    )
    discriminator_loss.backward()
    gradients = [
        parameter.grad
        for parameter in discriminator.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("Discriminator backward pass did not produce finite gradients.")

    discriminator.eval()
    with torch.no_grad():
        shared_image = real_images[:1].repeat(2, 1, 1, 1)
        conditioned_pair = discriminator(
            shared_image, torch.tensor([0, 1], device=device)
        )
        label_difference = (conditioned_pair[0] - conditioned_pair[1]).abs()
        if label_difference.item() == 0.0:
            raise RuntimeError("Different class labels produced identical output.")

    parameter_count = sum(parameter.numel() for parameter in discriminator.parameters())
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Data root: {Path(args.data_root).expanduser().resolve()}")
    print(f"Conditioning: {discriminator.conditioning}")
    print(f"Discriminator parameters: {parameter_count:,}")
    print(f"Real image shape: {tuple(real_images.shape)}")
    print(f"Fake image shape: {tuple(fake_images.shape)}")
    print(f"Probability shape: {tuple(real_probabilities.shape)}")
    print(f"Mean real probability: {real_probabilities.mean().item():.6f}")
    print(f"Mean fake probability: {fake_probabilities.mean().item():.6f}")
    print(f"BCE test loss: {discriminator_loss.item():.6f}")
    print(f"Difference for labels 0 and 1: {label_difference.item():.8f}")
    print("Conditional Discriminator forward/backward check: PASSED")


if __name__ == "__main__":
    main()
