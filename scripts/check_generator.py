"""Validate the baseline conditional Generator on CPU or CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torchvision.utils import save_image

from models.generator import Generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/baseline_config.yaml")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        default="results/generator_check/untrained_generator_samples.png",
    )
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

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    generator = Generator.from_config(config).to(device)
    model_config = config["model"]
    latent_dim = int(model_config["latent_dim"])
    num_classes = int(model_config["num_classes"])
    expected_shape = (
        args.batch_size,
        int(model_config["image_channels"]),
        int(model_config["image_size"]),
        int(model_config["image_size"]),
    )

    noise = torch.randn(args.batch_size, latent_dim, device=device)
    labels = torch.arange(args.batch_size, device=device) % num_classes

    generator.train()
    generated_images = generator(noise, labels)
    if tuple(generated_images.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected generated shape {tuple(generated_images.shape)}; "
            f"expected {expected_shape}."
        )
    if not torch.isfinite(generated_images).all():
        raise RuntimeError("Generator output contains NaN or infinite values.")
    if generated_images.min().item() < -1.001 or generated_images.max().item() > 1.001:
        raise RuntimeError("Tanh output is outside [-1, 1].")

    test_loss = generated_images.square().mean()
    test_loss.backward()
    gradients = [
        parameter.grad
        for parameter in generator.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("Generator backward pass did not produce finite gradients.")

    generator.eval()
    with torch.no_grad():
        shared_noise = torch.randn(1, latent_dim, device=device).repeat(2, 1)
        conditioned_pair = generator(
            shared_noise, torch.tensor([0, 1], device=device)
        )
        label_difference = (conditioned_pair[0] - conditioned_pair[1]).abs().mean()
        if label_difference.item() == 0.0:
            raise RuntimeError("Different class labels produced identical output.")

        display_images = generated_images.detach().mul(0.5).add(0.5).clamp(0.0, 1.0)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(display_images.cpu(), output_path, nrow=num_classes)

    parameter_count = sum(parameter.numel() for parameter in generator.parameters())
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Generator parameters: {parameter_count:,}")
    print(f"Noise shape: {tuple(noise.shape)}")
    print(f"Label shape: {tuple(labels.shape)}")
    print(f"Generated image shape: {tuple(generated_images.shape)}")
    print(f"Output minimum: {generated_images.min().item():.6f}")
    print(f"Output maximum: {generated_images.max().item():.6f}")
    print(f"Test loss: {test_loss.item():.6f}")
    print(f"Mean difference for labels 0 and 1: {label_difference.item():.8f}")
    print(f"Sample grid: {output_path.resolve()}")
    print("Conditional Generator forward/backward check: PASSED")


if __name__ == "__main__":
    main()
