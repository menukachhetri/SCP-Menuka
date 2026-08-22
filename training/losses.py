"""Loss functions.

    STATUS: placeholder. Implemented in Phase 6 (BCE) / Phase 11 (WGAN-GP, LSGAN).

Baseline: binary cross-entropy (vanilla GAN loss).
  d_loss = BCE(D(real), 1) + BCE(D(fake.detach()), 0)
  g_loss = BCE(D(fake), 1)
Later options: WGAN-GP (gradient penalty), LSGAN (least squares).
"""

raise NotImplementedError(
    "training/losses.py is a scaffold placeholder — we implement it in Phase 6 (BCE) / Phase 11 (WGAN-GP, LSGAN)."
)
