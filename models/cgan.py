"""Wrapper connecting the conditional Generator and Discriminator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from models.discriminator import Discriminator
from models.generator import Generator


class ConditionalGAN(nn.Module):
    """Keep both adversarial networks and their sampling helpers together."""

    def __init__(
        self,
        generator: Generator,
        discriminator: Discriminator,
        latent_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)

        if self.latent_dim <= 0 or self.num_classes <= 0:
            raise ValueError("latent_dim and num_classes must be positive.")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ConditionalGAN":
        """Build both baseline networks from a shared YAML configuration."""

        model_config = config.get("model", config)
        return cls(
            generator=Generator.from_config(model_config),
            discriminator=Discriminator.from_config(model_config),
            latent_dim=int(model_config.get("latent_dim", 100)),
            num_classes=int(model_config.get("num_classes", 10)),
        )

    @property
    def device(self) -> torch.device:
        """Return the device holding the model parameters."""

        return next(self.parameters()).device

    def sample_noise(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample standard-normal latent vectors on the model device."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return torch.randn(
            batch_size,
            self.latent_dim,
            device=self.device,
            generator=generator,
        )

    def sample_labels(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample class indices uniformly on the model device."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return torch.randint(
            low=0,
            high=self.num_classes,
            size=(batch_size,),
            device=self.device,
            generator=generator,
        )

    def generate(
        self,
        labels: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate one image for every supplied class label."""

        labels = labels.to(device=self.device, dtype=torch.long)
        if noise is None:
            noise = self.sample_noise(labels.shape[0])
        else:
            noise = noise.to(self.device)
        return self.generator(noise, labels)

    def discriminate(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Return class-conditioned real/fake probabilities."""

        return self.discriminator(
            images.to(self.device),
            labels.to(device=self.device, dtype=torch.long),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Alias the wrapper's forward pass to class-conditioned generation."""

        return self.generate(labels=labels, noise=noise)


CGAN = ConditionalGAN
