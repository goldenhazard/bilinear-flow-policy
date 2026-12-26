"""Network building blocks: embeddings, the 1-D U-Net and the diffusion transformer (DiT)."""
import math

import torch
import torch.nn as nn


def orthogonal_init(module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def normal_init(module, std=0.02):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
        angles = x[:, None] * freqs[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimeEmbedding(nn.Sequential):
    """Learned embedding of the flow time."""

    def __init__(self, dim=128):
        super().__init__(SinusoidalEmbedding(dim), nn.Linear(dim, 4 * dim), nn.Mish(), nn.Linear(4 * dim, dim))


class FourierFeatures(nn.Module):
    """Append sines and cosines of each input at many frequencies (used by the toy problems)."""

    def __init__(self, input_dim, num_freqs=64):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.linspace(0, 6, num_freqs))
        self.output_dim = input_dim * (1 + 2 * num_freqs)

    def forward(self, x):
        angles = x.unsqueeze(-1) * self.freqs * 2 * math.pi
        return torch.cat([x, angles.sin().flatten(1), angles.cos().flatten(1)], dim=-1)


# --- 1-D U-Net, adapted from diffusion_policy (MIT, see THIRD_PARTY_NOTICES.md) ---------------------------


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Learned 2x upsampling. With near_identity it starts as nearest-neighbour upsampling."""

    def __init__(self, dim, near_identity=True):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)
        if not near_identity:
            return
        with torch.no_grad():
            self.conv.weight.zero_()
            for c in range(dim):
                self.conv.weight[c, c, 1:3] = 1.0
            self.conv.bias.zero_()

    def forward(self, x):
        return self.conv(x)


class ResidualBlock(nn.Module):
    """Two convolutions with a scale and shift predicted from the condition (FiLM) between them."""

    def __init__(self, in_channels, out_channels, cond_dim, kernel_size, groups=8, near_identity=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConvBlock(in_channels, out_channels, kernel_size, groups),
            ConvBlock(out_channels, out_channels, kernel_size, groups),
        ])
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out_channels))
        if near_identity:  # only the bias is set: a zero weight would stop gradients to the condition
            with torch.no_grad():
                self.cond_encoder[-1].bias[:out_channels] = 1.0
                self.cond_encoder[-1].bias[out_channels:] = 0.0
        same = in_channels == out_channels
        self.residual_conv = nn.Identity() if same else nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x, cond):
        scale, shift = self.cond_encoder(cond).unsqueeze(-1).chunk(2, dim=1)
        return self.blocks[1](scale * self.blocks[0](x) + shift) + self.residual_conv(x)


class UNet1D(nn.Module):
    """(B, H, input_dim) -> (B, H, output_dim), conditioned on the flow time and a vector.

    near_identity: start with layers that pass their input on, instead of PyTorch's random initial weights.
    """

    def __init__(self, input_dim, output_dim, cond_dim, time_dim, channels, kernel_size=5, groups=8,
                 near_identity=True):
        super().__init__()

        def block(a, b):
            return ResidualBlock(a, b, time_dim + cond_dim, kernel_size, groups, near_identity)

        # The order of creation fixes the random initial weights. The order of assignment fixes the order of
        # the parameters, which gradient clipping sums over. Keep both to reproduce training runs exactly.
        pairs = list(zip([input_dim, *channels[:-1]], channels))
        time_encoder = TimeEmbedding(time_dim)
        mid = nn.ModuleList([block(channels[-1], channels[-1]) for _ in range(2)])
        down = nn.ModuleList([
            nn.ModuleList([block(a, b), block(b, b), Downsample(b) if i < len(pairs) - 1 else nn.Identity()])
            for i, (a, b) in enumerate(pairs)
        ])
        up = nn.ModuleList([
            nn.ModuleList([block(2 * b, a), block(a, a), Upsample(a, near_identity)]) for a, b in reversed(pairs[1:])
        ])
        self.mid_modules = mid
        self.final_latent = ConvBlock(channels[0], channels[0], kernel_size)
        self.final_proj = nn.Conv1d(channels[0], output_dim, 1)
        self.timestep_encoder = time_encoder
        self.up_modules = up
        self.down_modules = down

    def forward(self, x, t, cond):
        cond = torch.cat([self.timestep_encoder(t), cond], dim=-1)
        x, skips = x.transpose(1, 2), []
        for first, second, down in self.down_modules:
            x = second(first(x, cond), cond)
            skips.append(x)
            x = down(x)
        for block in self.mid_modules:
            x = block(x, cond)
        for first, second, up in self.up_modules:
            x = up(second(first(torch.cat((x, skips.pop()), dim=1), cond), cond))
        return self.final_proj(self.final_latent(x)).transpose(1, 2)


# --- Diffusion transformer ---------------------------------------------------------------------------------
# After "Scalable Diffusion Models with Transformers" (Peebles and Xie, 2023) and the action transformer of
# NVIDIA Cosmos.


def dit_init(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def zero_init(module):
    if isinstance(module, nn.Linear):
        nn.init.zeros_(module.weight)
        nn.init.zeros_(module.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale, self.eps = dim ** -0.5, eps
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / norm.clamp(min=self.eps) * self.g


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        weights = (q @ (k.transpose(-2, -1) / ((D // self.num_heads) ** 0.5))).softmax(dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(B, N, D))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DiTBlock(nn.Module):
    """Self-attention and an MLP; the condition sets the shift, scale and gate of both."""

    def __init__(self, dim, cond_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.pre_norm, self.post_norm = RMSNorm(dim), RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio))
        self.ada_ln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))

    def forward(self, x, cond):
        a_shift, a_scale, a_gate, m_shift, m_scale, m_gate = (
            self.ada_ln_modulation(cond).unsqueeze(1).chunk(6, dim=-1))
        x = x + a_gate * self.attn(self.pre_norm(x) * (1 + a_scale) + a_shift)
        return x + m_gate * self.mlp(self.post_norm(x) * (1 + m_scale) + m_shift)


class DiTFinalLayer(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ada_ln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * dim))
        self.final_linear = nn.Linear(dim, dim)

    def forward(self, x, cond):
        shift, scale = self.ada_ln_modulation(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.final_linear(self.norm(x) * (1 + scale) + shift)
