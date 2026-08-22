"""Class-conditional Discriminators for baseline and improved experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


class ConditionalDiscriminator(nn.Module):
    """Estimate whether an image is real while conditioning on its class label.

    The baseline converts ``[B, 3, 32, 32]`` images into
    ``[B, 256, 4, 4]`` features. Flattened image features are concatenated with
    a learned class embedding before a Sigmoid real/fake prediction. The
    improved variant uses a projection head: globally pooled image features
    contribute both an unconditional score and an inner product with the
    selected class embedding.
    """

    def __init__(
        self,
        num_classes: int = 10,
        embed_dim: int = 50,
        image_channels: int = 3,
        image_size: int = 32,
        channels: Sequence[int] = (64, 128, 256),
        negative_slope: float = 0.2,
        conditioning: str = "concatenate",
    ) -> None:
        super().__init__()

        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.channels = tuple(int(channel) for channel in channels)
        self.negative_slope = float(negative_slope)
        self.conditioning = str(conditioning).lower()

        if min(self.num_classes, self.embed_dim, self.image_channels) <= 0:
            raise ValueError("num_classes, embed_dim, and image_channels must be positive.")
        if not self.channels or min(self.channels) <= 0:
            raise ValueError("All Discriminator channels must be positive.")
        if self.negative_slope < 0:
            raise ValueError("negative_slope cannot be negative.")
        if self.conditioning not in {"concatenate", "projection"}:
            raise ValueError(
                "conditioning must be either 'concatenate' or 'projection'."
            )

        downsample_factor = 2 ** len(self.channels)
        if self.image_size % downsample_factor != 0:
            raise ValueError(
                "image_size must be divisible by 2 ** len(discriminator_channels)."
            )
        self.feature_size = self.image_size // downsample_factor
        if self.feature_size < 1:
            raise ValueError("Discriminator channel plan has too many downsampling stages.")

        convolution_layers: list[nn.Module] = []
        input_channels = self.image_channels
        for layer_index, output_channels in enumerate(self.channels):
            convolution_layers.append(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=layer_index == 0,
                )
            )
            if layer_index > 0:
                convolution_layers.append(nn.BatchNorm2d(output_channels))
            convolution_layers.append(
                nn.LeakyReLU(self.negative_slope, inplace=True)
            )
            input_channels = output_channels

        self.features = nn.Sequential(*convolution_layers)
        if self.conditioning == "concatenate":
            self.label_embedding = nn.Embedding(self.num_classes, self.embed_dim)
            flattened_features = self.channels[-1] * self.feature_size**2
            self.classifier = nn.Sequential(
                nn.Linear(flattened_features + self.embed_dim, 1),
                nn.Sigmoid(),
            )
        else:
            projection_features = self.channels[-1]
            self.label_embedding = nn.Embedding(
                self.num_classes,
                projection_features,
            )
            self.classifier = nn.Linear(projection_features, 1)
        self.apply(self._initialize_weights)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ConditionalDiscriminator":
        """Construct a Discriminator from either the full YAML or model section."""

        model_config = config.get("model", config)
        return cls(
            num_classes=int(model_config.get("num_classes", 10)),
            embed_dim=int(model_config.get("embed_dim", 50)),
            image_channels=int(model_config.get("image_channels", 3)),
            image_size=int(model_config.get("image_size", 32)),
            channels=model_config.get("discriminator_channels", (64, 128, 256)),
            conditioning=str(model_config.get("conditioning", "concatenate")),
        )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Apply the standard DCGAN initialization scheme."""

        if isinstance(module, (nn.Conv2d, nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, mean=1.0, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return one class-conditioned real/fake probability per image."""

        expected_image_shape = (
            self.image_channels,
            self.image_size,
            self.image_size,
        )
        if images.ndim != 4 or tuple(images.shape[1:]) != expected_image_shape:
            raise ValueError(
                "images must have shape "
                f"[B, {self.image_channels}, {self.image_size}, {self.image_size}], "
                f"got {tuple(images.shape)}."
            )
        if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
            raise ValueError(
                f"labels must have shape [{images.shape[0]}], got {tuple(labels.shape)}."
            )

        labels = labels.to(device=images.device, dtype=torch.long)
        if labels.numel() and (
            labels.min().item() < 0 or labels.max().item() >= self.num_classes
        ):
            raise ValueError(f"labels must be between 0 and {self.num_classes - 1}.")

        feature_maps = self.features(images)
        embedded_labels = self.label_embedding(labels)
        if self.conditioning == "concatenate":
            image_features = feature_maps.flatten(start_dim=1)
            conditioned_features = torch.cat(
                (image_features, embedded_labels),
                dim=1,
            )
            return self.classifier(conditioned_features)

        pooled_features = feature_maps.sum(dim=(2, 3))
        unconditional_logits = self.classifier(pooled_features)
        projection_logits = (pooled_features * embedded_labels).sum(
            dim=1,
            keepdim=True,
        )
        return torch.sigmoid(unconditional_logits + projection_logits)


# Short name used by the later cGAN wrapper and training loop.
Discriminator = ConditionalDiscriminator
