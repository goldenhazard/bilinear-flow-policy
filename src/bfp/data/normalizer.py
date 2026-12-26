"""Linear scaling of observations and actions, with statistics of the training demonstrations."""

import numpy as np
import torch
import torch.nn as nn

EPS = 0.01  # added to standard deviations and ranges, for parts that hardly change
STATISTICS = {"std": ("mean", "std"), "minmax": ("min", "max"), "identity": ()}


class Normalizer(nn.Module):
    """Scales each part of the data on its own: `normalizer["obs.goal"].normalize(x)`.

    modes: {part: mode}. "std" gives zero mean and unit variance, "minmax" the range -1 to 1, "identity" no change.
    """

    def __init__(self, modes):
        super().__init__()
        wrong = set(modes.values()) - set(STATISTICS)
        if wrong:
            raise ValueError(f"unknown normalisation: {sorted(wrong)}")
        self.modes = dict(modes)
        self.parts = nn.ModuleDict({_module_name(part): Scale(mode) for part, mode in modes.items()})

    def __getitem__(self, part):
        if part not in self.modes:
            raise KeyError(f"no statistics for {part!r}, only for {sorted(self.modes)}")
        return self.parts[_module_name(part)]

    def fit(self, data):
        """data: {part: array (N, D)} for all parts that are not left unchanged."""
        for part, mode in self.modes.items():
            if mode != "identity":
                self[part].fit(data[part])
        return self


class Scale(nn.Module):
    """Scaling of one part."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        for name in STATISTICS[mode]:
            self.register_buffer(name, None)

    def _load_from_state_dict(self, weights, prefix, *args):
        for name in STATISTICS[self.mode]:
            if getattr(self, name) is None and prefix + name in weights:  # without `fit`, the sizes are not known yet
                setattr(self, name, torch.empty_like(weights[prefix + name]))
        super()._load_from_state_dict(weights, prefix, *args)

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.mode == "std":
            values = x.mean(axis=0), x.std(axis=0) + EPS
        else:
            values = x.min(axis=0), x.max(axis=0)
        for name, value in zip(STATISTICS[self.mode], values):
            setattr(self, name, torch.from_numpy(value.astype(np.float32)))

    def normalize(self, x):
        x = torch.as_tensor(x).float()
        if self.mode == "std":
            return (x - self.mean) / self.std
        if self.mode == "minmax":
            return 2.0 * (x - self.min) / (self.max - self.min + EPS) - 1.0
        return x

    def unnormalize(self, x):
        x = torch.as_tensor(x).float()
        if self.mode == "std":
            return x * self.std + self.mean
        if self.mode == "minmax":
            return (x + 1.0) / 2.0 * (self.max - self.min + EPS) + self.min
        return x


def _module_name(part):
    return part.replace(".", "|")  # module names cannot contain dots
