"""Generator architectures (baseline conditional DCGAN + improved).

    STATUS: placeholder. Implemented in Phase 4 (derive) / Phase 6 (baseline impl) / Phase 11 (improved).

Baseline forward:
  z [B, 100] + embed(label) [B, 50]  -> concat [B, 150]
  -> linear project + reshape         -> [B, 256, 4, 4]
  -> ConvTranspose2d (BN, ReLU)       -> [B, 128, 8, 8]
  -> ConvTranspose2d (BN, ReLU)       -> [B, 64, 16, 16]
  -> ConvTranspose2d (Tanh, no BN)    -> [B, 3, 32, 32] in [-1,1]
"""

raise NotImplementedError(
    "models/generator.py is a scaffold placeholder — we implement it in Phase 4 (derive) / Phase 6 (baseline impl) / Phase 11 (improved)."
)
