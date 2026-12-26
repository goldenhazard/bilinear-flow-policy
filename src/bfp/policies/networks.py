"""The two kinds of network behind the policies: a single trunk, and two trunks with a bilinear head."""
import torch
import torch.nn as nn

from . import blocks
from .blocks import FourierFeatures, TimeEmbedding
from .trunks import MLP, TIME_DIM, Transformer, UNet

BACKBONES = ("mlp", "unet", "transformer")


class InnerProduct(nn.Module):
    """Plain inner product, for features that an MLP outputs as one flat vector."""

    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def forward(self, anchor, residual):
        # The diagonal of the full product, rather than an equivalent sum, to match the paper's runs exactly.
        B = anchor.shape[0]
        return torch.diagonal(anchor.view(B, -1, self.rank) @ residual.view(B, self.rank, -1), dim1=1, dim2=2)


class MixedInnerProduct(nn.Module):
    """Inner product after a learned mixing of the rank dimensions, shared by all steps and dimensions."""

    def __init__(self, rank):
        super().__init__()
        self.WA = nn.Linear(rank, rank, bias=False)
        self.WD = nn.Linear(rank, rank, bias=False)
        self.reset()

    @torch.no_grad()
    def reset(self):
        for layer in (self.WA, self.WD):
            layer.weight.copy_(torch.eye(layer.in_features))

    def forward(self, anchor, residual):
        return (self.WA(anchor) * self.WD(residual)).sum(dim=-1)


class Network(nn.Module):
    """Input handling shared by both networks. The MLP takes flat actions and one shared time embedding."""

    def __init__(self, backbone, action_dim, action_horizon, fourier_freqs=None):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
        if fourier_freqs and backbone != "mlp":
            raise ValueError("Fourier features are only available with the MLP backbone")
        self.backbone, self.action_dim, self.action_horizon = backbone, action_dim, action_horizon
        self.fourier_freqs = fourier_freqs

    def add_fourier(self, cond_dim):
        if not self.fourier_freqs:
            return cond_dim
        self.fourier = FourierFeatures(cond_dim, self.fourier_freqs)
        return self.fourier.output_dim

    def prepare(self, x, t):
        x = x.reshape(x.shape[0], self.action_horizon, self.action_dim)
        return (x.flatten(1), self.timestep_encoder(t)) if self.backbone == "mlp" else (x, t)

    def lift(self, cond):
        return self.fourier(cond) if self.fourier_freqs else cond

    def as_sequence(self, out):
        return out.reshape(out.shape[0], self.action_horizon, self.action_dim)


class SingleTrunk(Network):
    """One trunk over all conditions side by side. Returns (B, H, D).

    action_first: whether the MLP reads the action before the conditions.
    """

    def __init__(self, cond_dims, action_dim, action_horizon=1, backbone="mlp", action_first=False,
                 fourier_freqs=None, **trunk_args):
        super().__init__(backbone, action_dim, action_horizon, fourier_freqs)
        bilinear_only = {"rank"} | ({"hidden_dim", "learned_query"} if backbone == "unet" else set())
        if bilinear_only & trunk_args.keys():
            raise TypeError(f"without a bilinear head there is no {sorted(bilinear_only & trunk_args.keys())}")
        self.action_first = action_first and backbone == "mlp"
        cond_dim = self.add_fourier(cond_dims[0]) * len(cond_dims)
        if backbone == "mlp":
            flat = action_dim * action_horizon
            self.timestep_encoder = TimeEmbedding(TIME_DIM)
            self.trunk = MLP(cond_dim + flat + TIME_DIM, flat, **trunk_args)
            self.apply(blocks.orthogonal_init)
        elif backbone == "unet":
            self.trunk = UNet(cond_dim, action_dim, action_horizon, **trunk_args)
        else:
            self.trunk = Transformer(cond_dim, action_dim, action_horizon, **trunk_args)
            self.trunk.apply(blocks.dit_init)
            self.trunk.init_modulation()

    def forward(self, x, t, *conds):
        x, t = self.prepare(x, t)
        cond = torch.cat([self.lift(c) for c in conds], dim=-1)
        first, second = (x, cond) if self.action_first else (cond, x)
        return self.as_sequence(self.trunk(first, second, t))


class Bilinear(Network):
    """A trunk for the anchor, a trunk for the residual, and a bilinear head of rank `rank`. Returns (B, H, D).

    flow: whether the trunks also see a noisy action and the flow time.
    """

    def __init__(self, cond_dim, action_dim, action_horizon=1, backbone="mlp", rank=128, flow=True,
                 fourier_freqs=None, **trunk_args):
        super().__init__(backbone, action_dim, action_horizon, fourier_freqs)
        self.rank = rank
        cond_dim = self.add_fourier(cond_dim)
        if backbone == "mlp":
            flat = action_dim * action_horizon
            if flow:
                self.timestep_encoder = TimeEmbedding(TIME_DIM)
                cond_dim += flat + TIME_DIM
            self.anchor_trunk = MLP(cond_dim, flat * rank, **trunk_args)
            self.delta_trunk = MLP(cond_dim, flat * rank, **trunk_args)
            self.apply(blocks.orthogonal_init)
            self.head = InnerProduct(rank)
            return
        if backbone == "unet":
            trunk_args["learned_query"] = not flow
        elif not flow:
            raise ValueError("the transformer backbone needs flow=True")
        trunk = UNet if backbone == "unet" else Transformer
        self.anchor_trunk = trunk(cond_dim, action_dim, action_horizon, rank, **trunk_args)
        self.delta_trunk = trunk(cond_dim, action_dim, action_horizon, rank, **trunk_args)
        self.head = MixedInnerProduct(rank)
        if backbone == "transformer":
            self.apply(blocks.dit_init)
            self.anchor_trunk.init_modulation()
            self.delta_trunk.init_modulation()
            self.head.reset()

    def forward(self, x, t, anchor, residual):
        inputs = () if x is None else self.prepare(x, t)
        anchor, residual = self.lift(anchor), self.lift(residual)
        return self.as_sequence(self.head(self.anchor_trunk(anchor, *inputs), self.delta_trunk(residual, *inputs)))
