"""The image network of CTA: a small IMPALA ResNet that is trained from scratch, usually on 64 x 64 pixels."""
import torch
import torch.nn as nn


def xavier(layer):
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


class Stack(nn.Module):
    """A convolution, a maximum over 3 x 3 pixels with stride 2, and a residual block."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.conv = nn.Conv2d(input_dim, output_dim, 3, padding=1).apply(xavier)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.residual = nn.Sequential(nn.ReLU(), nn.Conv2d(output_dim, output_dim, 3, padding=1),
                                      nn.ReLU(), nn.Conv2d(output_dim, output_dim, 3, padding=1)).apply(xavier)

    def forward(self, x):
        x = self.pool(self.conv(x))
        return x + self.residual(x)


class Impala(nn.Module):
    """Images as bytes (B, H, W, 3) -> features (B, output_dim). image_size: H and W."""

    name = "impala"

    def __init__(self, image_size=64, dims=(16, 32, 32), output_dim=512):
        super().__init__()
        self.output_dim = output_dim
        self.stacks = nn.Sequential(*[Stack(a, b) for a, b in zip([3, *dims], dims)])
        for _ in dims:
            image_size = (image_size + 1) // 2
        self.out = nn.Linear(dims[-1] * image_size ** 2, output_dim).apply(xavier)

    def forward(self, images):
        x = self.stacks((images.float() / 255.0).permute(0, 3, 1, 2).contiguous())
        x = torch.relu(x).permute(0, 2, 3, 1).flatten(1)  # features last, as in the JAX code
        return torch.relu(self.out(x))
