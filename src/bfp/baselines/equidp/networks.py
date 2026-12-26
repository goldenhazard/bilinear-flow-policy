"""Symmetry groups, the equivariant image encoder and the two backbones of EquiDP."""
import math

import torch
import torch.nn as nn
from escnn import gspaces, group
from escnn import nn as enn
from torchvision.models import resnet18

from ...policies.blocks import TimeEmbedding, UNet1D


class Symmetry:
    """mirror: left and right swapped (x -> -x). c4: rotations of the table plane by 90 degrees.

    Numbers transform in one of three ways: `vector` for a pair (x, y), `odd` for a number that changes sign
    under the mirror, such as a yaw angle, and `scalar` for a number that stays the same, such as a height.
    """

    def __init__(self, name):
        if name == "mirror":
            self.images = gspaces.flip2dOnR2(axis=math.pi / 2)
            self.vectors = gspaces.no_base_space(self.images.fibergroup)
            sign, same = self.vectors.fibergroup.irrep(1), self.vectors.fibergroup.irrep(0)
            self.vector, self.odd = sign + same, sign
        elif name == "c4":
            self.images = gspaces.rot2dOnR2(4)
            self.vectors = gspaces.no_base_space(group.cyclic_group(4))
            self.vector, self.odd = self.vectors.fibergroup.irrep(1), None
        else:
            raise ValueError(f"symmetry must be 'mirror' or 'c4', not {name!r}")
        self.scalar, self.regular = self.vectors.trivial_repr, self.vectors.regular_repr
        self.order = self.vectors.fibergroup.order()

    def fields(self, regular=0, vectors=0, odd=0, scalars=0):
        """Type of a feature vector: so many regular features, then pairs, sign-changing numbers and scalars."""
        if odd and self.odd is None:
            raise ValueError("numbers that change sign need the mirror symmetry")
        return enn.FieldType(self.vectors, regular * [self.regular] + vectors * [self.vector] + odd * [self.odd]
                             + scalars * [self.scalar])


class ResBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.layer1 = enn.SequentialModule(enn.R2Conv(a, b, 3, padding=1), enn.ReLU(b, inplace=True))
        self.layer2 = enn.SequentialModule(enn.R2Conv(b, b, 3, padding=1))
        self.relu = enn.ReLU(b, inplace=True)
        self.upscale = enn.R2Conv(a, b, 1, bias=False) if a != b else None

    def forward(self, x):
        out = self.layer2(self.layer1(x))
        return self.relu(out + (x if self.upscale is None else self.upscale(x)))


def image_encoder(symmetry, width):
    """(B, 3, 76, 76) images -> `width` regular features."""
    rgb = enn.FieldType(symmetry.images, 3 * [symmetry.images.trivial_repr])
    c1, c2, c3, c4 = (enn.FieldType(symmetry.images, width // k * [symmetry.images.regular_repr]) for k in (8, 4, 2, 1))
    return nn.Sequential(
        enn.R2Conv(rgb, c1, 5), enn.ReLU(c1, inplace=True),
        ResBlock(c1, c1), ResBlock(c1, c1), enn.PointwiseMaxPool(c1, 2),
        ResBlock(c1, c2), ResBlock(c2, c2), enn.PointwiseMaxPool(c2, 2),
        ResBlock(c2, c3), ResBlock(c3, c3), enn.PointwiseMaxPool(c3, 2),
        ResBlock(c3, c4), ResBlock(c4, c4), enn.PointwiseMaxPool(c4, 3),
        enn.R2Conv(c4, c4, 3), enn.ReLU(c4, inplace=True),
    )


class WristEncoder(nn.Module):
    """(B, 3, 76, 76) images -> (B, width) numbers: the mean positions of width / 2 feature maps.

    An ordinary network. The wrist camera moves with the gripper, so its image stays the same under the symmetry.
    """

    def __init__(self, width):
        super().__init__()
        self.resnet = nn.Sequential(*list(resnet18(weights=None, norm_layer=nn.Identity).children())[:-2])
        self.proj = nn.Conv2d(512, width // 2, 1)
        line = torch.linspace(-1.0, 1.0, 3)
        self.register_buffer("pos_x", line.repeat(3), persistent=False)
        self.register_buffer("pos_y", line.repeat_interleave(3), persistent=False)

    def forward(self, x):
        weight = self.proj(self.resnet(x)).flatten(2).softmax(dim=-1)
        return torch.cat([(self.pos_x * weight).sum(-1), (self.pos_y * weight).sum(-1)], dim=-1)


# The backbones are ordinary networks. The policy runs them once per group element, as extra rows of the batch,
# so they must not mix rows: layer and group normalisation are fine, batch normalisation is not.


class ResidualMLP(nn.Module):
    """(B, H, width) -> (B, H, width) for any H, also a single action."""

    def __init__(self, width, horizon, time_dim=128, hidden_dim=512, num_layers=3):
        super().__init__()
        self.timestep_encoder = TimeEmbedding(time_dim)
        self.inp = nn.Sequential(nn.Linear(width * horizon + time_dim + width, hidden_dim), nn.Mish())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
                          nn.Linear(hidden_dim, hidden_dim)) for _ in range(num_layers)])
        self.out = nn.Linear(hidden_dim, width * horizon)

    def forward(self, x, t, cond):
        h = self.inp(torch.cat([x.flatten(1), self.timestep_encoder(t), cond], dim=-1))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h).view_as(x)


class UNet(UNet1D):
    """The U-Net of the other policies, but with PyTorch's random initial weights, as in the authors' code."""

    def __init__(self, width, time_dim=128, channels=(512, 1024, 2048)):
        super().__init__(width, width, width, time_dim, channels, near_identity=False)
        # Gradient clipping sums over the parameters in order. The paper's runs had the time encoder first.
        for name in [n for n in self._modules if n != "timestep_encoder"]:
            self._modules[name] = self._modules.pop(name)
