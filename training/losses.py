"""Adversarial loss functions for baseline and later experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def discriminator_bce_loss(
    real_probabilities: torch.Tensor,
    fake_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Return vanilla Discriminator BCE for real targets 1 and fake targets 0."""

    real_loss = functional.binary_cross_entropy(
        real_probabilities,
        torch.ones_like(real_probabilities),
    )
    fake_loss = functional.binary_cross_entropy(
        fake_probabilities,
        torch.zeros_like(fake_probabilities),
    )
    return real_loss + fake_loss


def generator_bce_loss(fake_probabilities: torch.Tensor) -> torch.Tensor:
    """Return the non-saturating Generator BCE using target 1 for fake images."""

    return functional.binary_cross_entropy(
        fake_probabilities,
        torch.ones_like(fake_probabilities),
    )
