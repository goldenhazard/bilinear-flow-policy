"""Demonstrations of a task, and training examples from them."""
import copy
import os
from pathlib import Path

import numpy as np
import torch

from .images import image_id, shrink
from .normalizer import Normalizer


class Demonstrations:
    """All demonstrations of a task, one after the other in one array per part of the observation.

    lengths (N,): number of actions of each demonstration.
    actions (sum of lengths, action_dim).
    obs: {part: (rows, ...)}. Images are uint8 (rows, H, W, 3). A demonstration can have one more observation than
        actions, the one after its last action.
    parts: the parts of the observation that the policy gets. Default: all.
    image_ids: {camera: fingerprint of its images}. With them, features of the images can be used without the images.

    A training example is the observation at one step of a demonstration and the next `action_horizon` actions. After
    the end of a demonstration, its last action is repeated.
    """

    def __init__(self, lengths, actions, obs, action_horizon=1, parts=None, device="cpu", image_ids=None):
        self.lengths, self.actions, self.obs = np.asarray(lengths), actions, obs
        self.action_horizon, self.action_dim, self.device = action_horizon, actions.shape[1], device
        self.parts = list(obs if parts is None else parts)
        self.image_ids = image_ids or {name: image_id(x) for name, x in obs.items() if is_images(x)}
        extra = (len(next(iter(obs.values()))) - len(actions)) // len(lengths)
        self.obs_lengths = self.lengths + extra
        if extra not in (0, 1) or self.lengths.sum() != len(actions) or any(
                len(x) != self.obs_lengths.sum() for x in obs.values()):
            raise ValueError("the arrays do not have the length that `lengths` says")
        self.first_action = np.cumsum(self.lengths) - self.lengths
        self.first_obs = np.cumsum(self.obs_lengths) - self.obs_lengths

    # --- Files ----------------------------------------------------------------------------------------------

    @classmethod
    def from_list(cls, demos, **options):
        """From a list of {"obs": {part: (T or T + 1, ...)}, "action": (T, action_dim)}."""
        if len({len(x) - len(demo["action"]) for demo in demos for x in demo["obs"].values()}) != 1:
            raise ValueError("either all or none of the demonstrations must have an observation after the last action")
        return cls([len(demo["action"]) for demo in demos], np.concatenate([demo["action"] for demo in demos]),
                   {name: np.concatenate([demo["obs"][name] for demo in demos]) for name in demos[0]["obs"]}, **options)

    @classmethod
    def load(cls, file, cameras=(), **options):
        """From <name>.npz, and <name>_<camera>.npy for each camera, if this file exists. Images stay on disk."""
        file = Path(file)
        with np.load(file) as data:
            obs = {name[4:]: data[name] for name in data.files if name.startswith("obs/")}
            lengths, actions = data["lengths"], data["actions"]
            missing = [camera for camera in cameras if f"image_id/{camera}" not in data.files]
            if missing:
                raise ValueError(f"{file} has no images of the cameras {missing}")
            ids = {camera: str(data[f"image_id/{camera}"]) for camera in cameras}
        files = {camera: image_file(file, camera) for camera in cameras}
        obs.update({camera: np.load(x, mmap_mode="r") for camera, x in files.items() if x.exists()})
        return cls(lengths, actions, obs, image_ids=ids, **options)

    def save(self, file):
        if self.lengths.sum() != len(self.actions):
            raise ValueError("only all demonstrations can be saved, not a subset of them")
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        images = {name for name, x in self.obs.items() if is_images(x)}
        # First write to other files: the images may come from the file that is replaced here.
        for camera in images:
            partial = file.with_name(f"{file.stem}_{camera}.{os.getpid()}.npy")
            np.save(partial, self.obs[camera])
            partial.replace(image_file(file, camera))
        partial = file.with_name(f"{file.stem}.{os.getpid()}.npz")
        np.savez(partial, lengths=self.lengths, actions=self.actions,
                 **{f"image_id/{camera}": self.image_ids[camera] for camera in images},
                 **{f"obs/{name}": x for name, x in self.obs.items() if name not in images})
        partial.replace(file)

    # --- Demonstrations -------------------------------------------------------------------------------------

    def __len__(self):
        return len(self.lengths)

    def subset(self, demos):
        """Only the demonstrations with these indices. The arrays are shared."""
        new = copy.copy(self)
        for name in ("lengths", "obs_lengths", "first_action", "first_obs"):
            setattr(new, name, getattr(self, name)[demos])
        return new

    def split(self, share):
        """Keep the last `share` of the demonstrations for validation: (training, validation)."""
        n = len(self) - round(share * len(self))
        return self.subset(np.arange(n)), self.subset(np.arange(n, len(self)))

    def obs_of(self, demo, parts=None):
        """The observations of one demonstration."""
        rows = slice(self.first_obs[demo], self.first_obs[demo] + self.obs_lengths[demo])
        return {name: self.obs[name][rows] for name in parts or self.obs}

    def shrink_images(self, size):
        """Keep the images at height and width `size`, for networks that are trained from scratch on small images."""
        self.obs = {name: shrink(x, size) if is_images(x) else x for name, x in self.obs.items()}
        self.image_ids = {**self.image_ids, **{name: image_id(x) for name, x in self.obs.items() if is_images(x)}}

    # --- Examples -------------------------------------------------------------------------------------------

    def fetch_obs(self, demo, step):
        return self.fetch_rows(self.first_obs[demo] + step)

    def fetch_rows(self, rows):
        obs = {name: torch.from_numpy(self.obs[name][rows]) for name in self.parts}
        return {k: (v if v.dtype == torch.uint8 else v.float()).to(self.device) for k, v in obs.items()}

    def next_actions(self, demo, step):
        ahead = np.asarray(step)[:, None] + np.arange(self.action_horizon)
        return self.actions[self.first_action[demo][:, None] + np.minimum(ahead, self.lengths[demo][:, None] - 1)]

    def fetch_action(self, demo, step):
        """The next actions (B, action_horizon, action_dim)."""
        return torch.from_numpy(self.next_actions(demo, step)).float().to(self.device)

    def sample_step(self, demo):
        """A random step of each given demonstration."""
        if (self.lengths == self.lengths[0]).all():
            return np.random.randint(self.lengths[0], size=len(demo))
        return np.minimum((np.random.rand(len(demo)) * self.lengths[demo]).astype(np.int64), self.lengths[demo] - 1)

    def sample(self, batch_size, demos=None):
        """Random examples: obs, action, demo and step. `demos`: only from these demonstrations."""
        if not len(self):
            raise ValueError("there are no demonstrations, for example because none were kept for validation")
        demo = np.random.randint(len(self) if demos is None else len(demos), size=batch_size)
        demo = demo if demos is None else demos[demo]
        step = self.sample_step(demo)
        return {"obs": self.fetch_obs(demo, step), "action": self.fetch_action(demo, step), "demo": demo, "step": step}

    def all_steps(self, lengths=None):
        """All examples: demonstrations and steps."""
        lengths = self.lengths if lengths is None else lengths
        return np.repeat(np.arange(len(self)), lengths), np.concatenate([np.arange(n) for n in lengths])

    def fit_normalizer(self, modes, last_obs=False):
        """Statistics of all examples. modes: {"action": mode, "obs.<part>": mode}, see normalizer.py.

        last_obs: include observations after the last action, for policies that use them as goals.
        """
        demo, step = self.all_steps(self.obs_lengths if last_obs else None)
        data = {part: self.obs[part[4:]][self.first_obs[demo] + step] for part, mode in modes.items()
                if mode != "identity" and part != "action"}
        demo, step = self.all_steps()
        data["action"] = self.next_actions(demo, step).reshape(-1, self.action_dim)
        return Normalizer(modes).fit(data).to(self.device)


def is_images(x):
    return x.dtype == np.uint8 and x.ndim == 4


def image_file(file, camera):
    return file.with_name(f"{file.stem}_{camera}.npy")
