"""EquiDP, a policy that is equivariant to mirroring or rotating the table plane.

Adapted from Equivariant Diffusion Policy and EfficientFlow (MIT, see THIRD_PARTY_NOTICES.md). Needs `escnn`.
"""
from .policy import EquiDPPolicy

__all__ = ["EquiDPPolicy"]
