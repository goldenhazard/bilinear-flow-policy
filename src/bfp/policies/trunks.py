"""The three backbones. A trunk maps (condition, noisy action, flow time) to features of each action dimension.

Every trunk is called as `trunk(cond, x, t)`. With `rank=None` it returns the velocity itself, (B, H, D);
otherwise it returns `rank` features per action dimension, (B, H, D, rank), for a bilinear head to combine.
"""
import torch
import torch.nn as nn

from . import blocks
from .blocks import DiTBlock, DiTFinalLayer, TimeEmbedding, UNet1D

TIME_DIM = 128
TIME_STEPS = 100  # the U-Net and the transformer see the flow time as an integer step


class MLP(nn.Sequential):
    """Works on the flattened action sequence. Expects an embedded time, which both branches share."""

    def __init__(self, input_dim, output_dim, hidden_dim=512, hidden_depth=2):
        dims = [input_dim, *[hidden_dim] * hidden_depth]
        hidden = [m for a, b in zip(dims, dims[1:]) for m in (nn.Linear(a, b), nn.ReLU(inplace=True))]
        super().__init__(*hidden, nn.Linear(dims[-1], output_dim))

    def forward(self, *inputs):
        return super().forward(torch.cat(inputs, dim=-1))


class UNet(nn.Module):
    """1-D U-Net over the action sequence.

    learned_query: use a learned sequence in place of the noisy action (for policies without flow).
    """

    def __init__(self, cond_dim, action_dim, action_horizon, rank=None, hidden_dim=64, base_channels=64,
                 num_levels=2, learned_query=False):
        super().__init__()
        if action_horizon % 2 ** num_levels:
            raise ValueError(f"the U-Net needs an action_horizon that is a multiple of {2 ** num_levels}")
        self.action_dim, self.rank = action_dim, rank
        self.obs_proj = nn.Linear(cond_dim, TIME_DIM)
        if learned_query:
            self.query = nn.Parameter(torch.empty(1, action_horizon, action_dim).normal_(std=0.02))
        self.unet = UNet1D(action_dim, action_dim if rank is None else hidden_dim, TIME_DIM, TIME_DIM,
                           [base_channels * 2 ** i for i in range(num_levels + 1)])
        if rank is not None:
            self.lift = nn.Linear(hidden_dim, action_dim * rank)
            blocks.normal_init(self.lift)

    def forward(self, cond, x=None, t=None):
        if x is None:
            x, t = self.query.expand(cond.shape[0], -1, -1), cond.new_zeros(cond.shape[0])
        z = self.unet(x, (t * TIME_STEPS).long(), self.obs_proj(cond))
        return z if self.rank is None else self.lift(z).view(*z.shape[:2], self.action_dim, self.rank)


class Transformer(nn.Module):
    """Diffusion transformer over the action sequence."""

    def __init__(self, cond_dim, action_dim, action_horizon, rank=None, embed_dim=128, depth=6, num_heads=8,
                 mlp_ratio=4.0):
        super().__init__()
        self.action_dim, self.rank = action_dim, rank
        width = int(max(action_dim, embed_dim) * mlp_ratio)
        self.timestep_encoder = TimeEmbedding(TIME_DIM)
        self.obs_proj = nn.Linear(cond_dim, embed_dim)
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, width), nn.Mish(), nn.Linear(width, embed_dim))
        if rank is None:
            self.action_decoder = nn.Sequential(
                nn.Linear(embed_dim, width), nn.Mish(), nn.Linear(width, action_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, action_horizon, embed_dim).normal_(std=0.02))
        self.dit_blocks = nn.ModuleList([
            DiTBlock(embed_dim, embed_dim + TIME_DIM, num_heads, mlp_ratio) for _ in range(depth)])
        self.head = DiTFinalLayer(embed_dim, embed_dim + TIME_DIM)
        if rank is not None:
            self.lift = nn.Linear(embed_dim, action_dim * rank)

    def init_modulation(self):
        """Second half of the initialisation, after `dit_init` ran over the whole network."""
        self.timestep_encoder.apply(blocks.normal_init)
        for block in self.dit_blocks:
            block.ada_ln_modulation.apply(blocks.zero_init)
        self.head.ada_ln_modulation.apply(blocks.zero_init)
        if self.rank is None:
            self.head.final_linear.apply(blocks.zero_init)
        else:  # a product of two zeros has no gradient, so bilinear trunks start small instead
            blocks.normal_init(self.head.final_linear)
            nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, cond, x, t):
        cond = torch.cat([self.obs_proj(cond), self.timestep_encoder((t * TIME_STEPS).long().float())], dim=-1)
        z = self.action_encoder(x) + self.pos_embed
        for block in self.dit_blocks:
            z = block(z, cond)
        z = self.head(z, cond)
        if self.rank is None:
            return self.action_decoder(z)
        return self.lift(z).view(*z.shape[:2], self.action_dim, self.rank)
