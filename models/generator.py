"""Class-conditional DCGAN Generator used by the baseline experiment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


class ConditionalGenerator(nn.Module):
    """Generate an RGB image from noise and a class label.

    For the baseline configuration, noise ``[B, 100]`` is concatenated with a
    learned label embedding ``[B, 50]``. A linear layer projects the result to
    ``[B, 256, 4, 4]`` before three factor-of-two upsampling stages produce
    ``[B, 3, 32, 32]``.
    """

    def __init__(
        self,
        latent_dim: int = 100,
        num_classes: int = 10,
        embed_dim: int = 50,
        image_channels: int = 3,
        image_size: int = 32,
        channels: Sequence[int] = (256, 128, 64),
    ) -> None:
        super().__init__()

        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.channels = tuple(int(channel) for channel in channels)

        if min(self.latent_dim, self.num_classes, self.embed_dim) <= 0:
            raise ValueError("latent_dim, num_classes, and embed_dim must be positive.")
        if self.image_channels <= 0 or not self.channels or min(self.channels) <= 0:
            raise ValueError("image_channels and all Generator channels must be positive.")

        upsample_factor = 2 ** len(self.channels)
        if self.image_size % upsample_factor != 0:
            raise ValueError(
                "image_size must be divisible by 2 ** len(generator_channels)."
            )
        self.initial_size = self.image_size // upsample_factor
        if self.initial_size < 1:
            raise ValueError("Generator channel plan has too many upsampling stages.")

        self.label_embedding = nn.Embedding(self.num_classes, self.embed_dim)
        projected_features = self.channels[0] * self.initial_size**2
        self.project = nn.Sequential(
            nn.Linear(self.latent_dim + self.embed_dim, projected_features),
            nn.ReLU(inplace=True),
        )

        upsampling_layers: list[nn.Module] = []
        for input_channels, output_channels in zip(
            self.channels[:-1], self.channels[1:]
        ):
            upsampling_layers.extend(
                [
                    nn.ConvTranspose2d(
                        input_channels,
                        output_channels,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                ]
            )

        upsampling_layers.extend(
            [
                nn.ConvTranspose2d(
                    self.channels[-1],
                    self.image_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.Tanh(),
            ]
        )
        self.upsample = nn.Sequential(*upsampling_layers)
        self.apply(self._initialize_weights)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ConditionalGenerator":
        """Construct a Generator from either the full YAML or its model section."""

        model_config = config.get("model", config)
        return cls(
            latent_dim=int(model_config.get("latent_dim", 100)),
            num_classes=int(model_config.get("num_classes", 10)),
            embed_dim=int(model_config.get("embed_dim", 50)),
            image_channels=int(model_config.get("image_channels", 3)),
            image_size=int(model_config.get("image_size", 32)),
            channels=model_config.get("generator_channels", (256, 128, 64)),
        )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Apply the standard DCGAN initialization scheme."""

        if isinstance(module, (nn.ConvTranspose2d, nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, mean=1.0, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return class-conditioned images with values constrained to [-1, 1]."""

        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(
                f"noise must have shape [B, {self.latent_dim}], got {tuple(noise.shape)}."
            )
        if labels.ndim != 1 or labels.shape[0] != noise.shape[0]:
            raise ValueError(
                f"labels must have shape [{noise.shape[0]}], got {tuple(labels.shape)}."
            )

        labels = labels.to(device=noise.device, dtype=torch.long)
        if labels.numel() and (
            labels.min().item() < 0 or labels.max().item() >= self.num_classes
        ):
            raise ValueError(f"labels must be between 0 and {self.num_classes - 1}.")

        embedded_labels = self.label_embedding(labels)
        conditioned_noise = torch.cat((noise, embedded_labels), dim=1)
        projected = self.project(conditioned_noise)
        projected = projected.view(
            noise.shape[0], self.channels[0], self.initial_size, self.initial_size
        )
        return self.upsample(projected)


# Short name used by the later cGAN wrapper and training loop.
Generator = ConditionalGenerator
