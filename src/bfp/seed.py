"""Random seeds."""
import contextlib
import os
import random

import numpy as np
import torch


def set_seed(seed, deterministic=True):
    """Seed all random generators. deterministic: also use only exactly repeatable GPU operations.

    Those make training an image network from scratch about twice as slow.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = deterministic, not deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)


@contextlib.contextmanager
def keep_random_state():
    """Afterwards, all random generators and the settings of `set_seed` are as before."""
    states, cudnn = (random.getstate(), np.random.get_state()), torch.backends.cudnn
    flags = cudnn.deterministic, cudnn.benchmark, torch.are_deterministic_algorithms_enabled()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            cudnn.deterministic, cudnn.benchmark = flags[:2]
            torch.use_deterministic_algorithms(flags[2])
