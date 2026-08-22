"""CIFAR-10 data pipeline: loading, normalization, augmentation.

    STATUS: placeholder. Implemented in Phase 3.

Will provide:
  - get_train_transform() / get_test_transform()
      ToTensor + Normalize(mean=(.5,.5,.5), std=(.5,.5,.5))  -> maps [0,1] to [-1,1]
      train transform additionally applies augmentation (flip, small rotation, ...)
      applied to REAL images only; test/val use ToTensor + Normalize only.
  - get_dataloaders(config) -> (train_loader, test_loader)
      each batch: images [B, 3, 32, 32] in [-1,1], labels [B] in {0..9}.
"""

raise NotImplementedError(
    "data/dataloader.py is a scaffold placeholder — we implement it in Phase 3."
)
