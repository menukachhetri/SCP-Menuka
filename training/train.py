"""Training entry point with command-line interface.

    STATUS: placeholder. Implemented in Phase 6 (loop) / Phase 8 (cluster runs).

Responsibilities:
  - parse --config (YAML), --resume (checkpoint)
  - set_seed(), pick torch.device (CUDA if available)
  - build dataloaders, generator, discriminator, optimizers (Adam b1=.5 b2=.999)
  - training loop: D step (real + detached fake), G step
  - log losses, save checkpoints, save periodic sample grids.
"""

raise NotImplementedError(
    "training/train.py is a scaffold placeholder — we implement it in Phase 6 (loop) / Phase 8 (cluster runs)."
)
