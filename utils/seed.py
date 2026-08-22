"""Global reproducibility control.

Sets seeds for Python, NumPy and PyTorch (CPU + CUDA) so that weight
initialization, data shuffling, dropout and augmentation are repeatable.

Used at the very start of every training / evaluation script.
See assignment: "Random Seed Management".
"""

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed all RNGs used in the project.

    Args:
        seed: the seed value shared across libraries.
        deterministic: if True, force deterministic cuDNN algorithms.
            This makes results reproducible but can slow training down.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
