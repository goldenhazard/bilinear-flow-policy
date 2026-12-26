"""Networks of CTA, with the initialisation of the authors' JAX code."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def dense(input_dim, output_dim, scale=1.0):
    """Linear layer with uniform variance scaling over the average of both sizes, and zero bias."""
    layer = nn.Linear(input_dim, output_dim)
    bound = math.sqrt(3.0 * (scale / ((input_dim + output_dim) / 2.0)))
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.zeros_(layer.bias)
    return layer


def finite(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def length(x, eps=1e-12):
    """Length of each row, without overflow for large values and never zero."""
    x = finite(x)
    largest = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    return largest * ((x / largest).square().sum(dim=-1, keepdim=True) + eps).sqrt()


def unit_length(x):
    x = finite(x)
    return x / length(x)


class MLP(nn.Module):
    """GELU and then layer normalisation after every layer; after the last one only with activate_final."""

    def __init__(self, input_dim, dims, activate_final=False):
        super().__init__()
        self.linears = nn.ModuleList([dense(a, b) for a, b in zip([input_dim, *dims], dims)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in (dims if activate_final else dims[:-1])])

    def forward(self, x):
        for i, linear in enumerate(self.linears):
            x = linear(x)
            if i < len(self.norms):
                x = self.norms[i](F.gelu(x))
        return x


class Pair(nn.Module):
    """Two independent copies of a network. Returns (2, B, ...). Without `shared`, copy i gets input x[i]."""

    def __init__(self, build, shared=True):
        super().__init__()
        self.members = nn.ModuleList([build() for _ in range(2)])
        self.shared = shared

    def forward(self, x):
        return torch.stack([m(x if self.shared else x[i]) for i, m in enumerate(self.members)])


class DualValue(nn.Module):
    """V(s, g), or Q(s, a, g): the inner product of a state embedding phi and a goal embedding psi. Two copies."""

    def __init__(self, obs_dim, latent_dim, action_dim=0, hidden_dims=(512, 512, 512)):
        super().__init__()
        self.latent_dim, dims = latent_dim, (*hidden_dims, latent_dim)
        self.phi = Pair(lambda: MLP(obs_dim + action_dim, dims))
        self.psi = Pair(lambda: MLP(obs_dim, dims))

    def embed_goal(self, goal):
        return self.psi(goal).mean(dim=0)

    def forward(self, obs, goal, action=None):
        obs = obs if action is None else torch.cat([obs, action], dim=-1)
        return (self.phi(obs) * self.psi(goal) / math.sqrt(self.latent_dim)).sum(dim=-1)


class GoalCode(nn.Module):
    """Compresses an analogy into a short code of fixed length sqrt(output_dim)."""

    def __init__(self, input_dim, output_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.mlp = MLP(input_dim, (*hidden_dims, output_dim))

    def forward(self, analogy):
        code = self.mlp(analogy)
        return unit_length(code) * math.sqrt(code.shape[-1])


class BilinearNet(nn.Module):
    """Features of a goal code times features of an anchor observation, followed by an MLP.

    twin: keep two copies of every part and return (2, B, output_dim).
    """

    def __init__(self, code_dim, anchor_dim, output_dim, latent_dim, twin=False, hidden_dims=(128, 128, 128),
                 head_dims=(128, 128)):
        super().__init__()

        def make(build, shared=False):
            return Pair(build, shared) if twin else build()

        self.width, self.latent_dim = hidden_dims[-1], latent_dim
        dims = (*hidden_dims[:-1], self.width * latent_dim)
        self.delta = make(lambda: MLP(code_dim, dims, activate_final=True), shared=True)
        self.anchor = make(lambda: MLP(anchor_dim, dims, activate_final=True), shared=True)
        self.head = make(lambda: MLP(self.width, head_dims, activate_final=True))
        self.out = make(lambda: dense(head_dims[-1], output_dim, scale=1e-2))

    def forward(self, code, anchor):
        f, g = self.delta(code), self.anchor(anchor)
        shape = (*f.shape[:-1], self.width, self.latent_dim)
        return self.out(self.head((f.reshape(shape) * g.reshape(shape)).sum(dim=-1)))
