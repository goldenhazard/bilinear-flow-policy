"""CTA (Compositional Transduction with latent Analogies), a goal-conditioned baseline.

PyTorch port of https://github.com/rllab-snu/CTA. Unlike the rest of this repository, this folder is under
CC BY-NC-SA 4.0 (non-commercial, share alike).
"""
from .data import HindsightSampler
from .impala import Impala
from .policy import CTAPolicy

__all__ = ["CTAPolicy", "HindsightSampler", "Impala"]
