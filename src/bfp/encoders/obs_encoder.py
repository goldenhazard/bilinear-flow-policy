"""Turns the observation of a task into one vector."""
import torch
import torch.nn as nn


class ObsEncoder(nn.Module):
    """Puts the features of every camera image and the other parts of the observation into one vector.

    low_dim: {name: size} of the parts that are used as they are.
    cameras: names of the images. image_model: a function that builds a network for images, see images.py.
    frozen: the image network is pretrained and does not change, so all cameras share it. Otherwise each has its own.
        The images of the demonstrations can be replaced by the features of a frozen network, see bfp.data.features.
        So a camera holds images (B, H, W, 3) or their features (B, F).
    """

    def __init__(self, low_dim, cameras=(), image_model=None, frozen=True):
        super().__init__()
        self.low_dim, self.cameras, self.frozen = dict(low_dim), list(cameras), frozen
        if frozen and cameras:
            self.image_models = nn.ModuleDict(dict.fromkeys(self.cameras, image_model().requires_grad_(False)))
        else:
            self.image_models = nn.ModuleDict({camera: image_model() for camera in self.cameras})
        sizes = {**{camera: model.output_dim for camera, model in self.image_models.items()}, **self.low_dim}
        self.layout, end = {}, 0  # {part: (start, end)} in the vector
        for name, size in sizes.items():
            self.layout[name] = (end, end + size)
            end += size
        self.output_dim = end
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.image_models.eval()  # keeps the statistics of batch normalisation fixed
        return self

    def forward(self, obs):
        parts = []
        for camera in self.cameras:
            x = obs[camera]
            parts.append(x if x.dim() == 2 else self.image_models[camera](x))
        out = torch.cat(parts + [obs[name].flatten(1) for name in self.low_dim], dim=-1)
        if out.shape[1] != self.output_dim:
            raise ValueError(f"the parts of the observation have {out.shape[1]} numbers instead of {self.output_dim}")
        return out
