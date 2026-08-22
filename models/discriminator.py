"""Discriminator architectures (baseline conditional DCGAN + improved).

    STATUS: placeholder. Implemented in Phase 5 (derive) / Phase 6 (baseline impl) / Phase 11 (improved).

Baseline forward:
  image [B, 3, 32, 32] (+ class conditioning)
  -> Conv2d stride2 (LeakyReLU 0.2, no BN on first) -> [B, 64, 16, 16]
  -> Conv2d stride2 (BN, LeakyReLU)                 -> [B, 128, 8, 8]
  -> Conv2d stride2 (BN, LeakyReLU)                 -> [B, 256, 4, 4]
  -> flatten + class embedding                      -> single real/fake scalar.
"""

raise NotImplementedError(
    "models/discriminator.py is a scaffold placeholder — we implement it in Phase 5 (derive) / Phase 6 (baseline impl) / Phase 11 (improved)."
)
