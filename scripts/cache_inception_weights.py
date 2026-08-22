"""Cache the TorchMetrics Inception weights before submitting a cluster job."""

from __future__ import annotations

import torch
from torchmetrics.image.fid import FrechetInceptionDistance


def main() -> None:
    FrechetInceptionDistance(feature=2048, normalize=False)
    print(f"Torch cache: {torch.hub.get_dir()}")
    print("TorchMetrics Inception weights are available.")


if __name__ == "__main__":
    main()
