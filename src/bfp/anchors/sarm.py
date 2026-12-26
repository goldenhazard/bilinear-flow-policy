"""SARM: a network that sees the images and estimates the phase and the progress within it (Chen et al., 2026).

A transformer reads nine frames, the first of the episode and the last ones in steps of four, as features of the image
network CLIP together with the robot's own state and the goal. It learns from the labels of a hand-written rule that
reads the state of the simulator, but it does not need this rule afterwards.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..encoders.images import pixels

STRIDE, RECENT = 4, 8


class Network(nn.Module):
    """Inputs (B, 9, dim) with the newest frame at the end. Returns scores of the phases (B, phases), progress (B,)."""

    def __init__(self, num_phases, proprio_dim, goal_dim=3, image_dim=512, dim=768, num_layers=8, num_heads=12):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, dim))
        self.proprio = nn.Linear(proprio_dim, dim)
        self.goal = nn.Linear(goal_dim, dim)
        self.place = nn.Parameter(torch.empty(1 + RECENT, dim).normal_(std=0.02))
        layer = nn.TransformerEncoderLayer(dim, num_heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(dim)
        self.phase, self.progress = (nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, n))
                                     for n in (num_phases, 1))
        for name, size in (("proprio", proprio_dim), ("goal", goal_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def forward(self, image, proprio, goal):
        proprio, goal = (proprio - self.proprio_mean) / self.proprio_std, (goal - self.goal_mean) / self.goal_std
        x = self.image(image) + self.proprio(proprio) + self.goal(goal) + self.place
        x = self.norm(self.transformer(x)[:, -1])
        return self.phase(x), torch.sigmoid(self.progress(x))[:, 0]

    @classmethod
    def load(cls, file):
        weights = load_file(str(file))
        network = cls(len(weights["phase.2.bias"]), len(weights["proprio_mean"]), len(weights["goal_mean"]))
        network.load_state_dict(weights)
        return network.eval()


class Clip(nn.Module):
    """The image network ViT-B/32 of CLIP. Images (B, 224, 224, 3) as bytes -> features (B, 512)."""

    def __init__(self):
        super().__init__()
        import timm

        self.network = timm.create_model("vit_base_patch32_clip_224.openai", pretrained=True)
        for name in ("mean", "std"):
            self.register_buffer(name, torch.tensor(self.network.pretrained_cfg[name]).view(1, 3, 1, 1))

    def forward(self, images):
        return self.network((pixels(images) - self.mean) / self.std)


class SARM:
    """file: the weights. camera: the one whose images the network sees.

    The networks are loaded when they are first needed, to the device of the demonstrations.
    """

    def __init__(self, file, camera, device="cpu"):
        self.file, self.camera, self.device = Path(file), camera, device
        self.clip = self.network = None
        self.reset()

    def reset(self):
        self.seen = []

    def step(self, obs):
        """Phase and progress of the newest frame of a rollout."""
        self.seen.append({name: x[0] for name, x in self.read({k: np.asarray(obs[k])[None] for k in (
            self.camera, "proprio", "goal")}).items()})
        frames = {name: torch.stack([frame[name] for frame in self.seen]) for name in self.seen[0]}
        labels, progress = self.estimate(frames, [len(self.seen) - 1])
        return int(labels[0]), float(progress[0])

    def label(self, obs):
        """Phase and progress of all frames of a demonstration."""
        return self.estimate(self.read(obs), range(len(obs["proprio"])))

    @torch.no_grad()
    def read(self, obs):
        """The inputs of the network for each frame."""
        if self.clip is None:
            self.clip = Clip().eval().to(self.device)
        images = torch.from_numpy(np.array(obs[self.camera]))
        return {"image": torch.cat([self.clip(x.to(self.device)) for x in images.split(64)]), **{
            name: torch.as_tensor(np.asarray(obs[name], np.float32), device=self.device) for name in (
                "proprio", "goal")}}

    @torch.no_grad()
    def estimate(self, frames, steps):
        if self.network is None:
            self.network = Network.load(self.file).to(self.device)
        rows = torch.as_tensor(np.stack([window(t) for t in steps]), device=self.device)
        scores, progress = zip(*(self.network(**{name: x[r] for name, x in frames.items()}) for r in rows.split(512)))
        return torch.cat(scores).argmax(-1).cpu().numpy(), torch.cat(progress).cpu().numpy()

    def train(self, demos, rule, **options):
        """Learn the labels of a RulePhases object for these demonstrations, and save the weights."""
        self.device = demos.device
        episodes = [demos.obs_of(j, [self.camera, "proprio", "goal"]) for j in range(len(demos))]
        self.network = fit_network([self.read(obs) for obs in episodes], rule.label_demos(demos)[0],
                                   rule.num_phases, self.device, **options)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous().cpu() for k, v in self.network.state_dict().items()}, str(self.file))


def window(step, num_recent=RECENT):
    """The first frame, and the last ones up to `step`."""
    return np.concatenate([[0], np.maximum(step - STRIDE * np.arange(num_recent - 1, -1, -1), 0)])


def rewound_window(step, num_back):
    """The episode seems to go back at the end: up to `step`, and then `num_back` frames in the other direction."""
    back = np.maximum(step - STRIDE * np.arange(1, num_back + 1), 0)
    return np.concatenate([window(step, RECENT - num_back), back])


def fit_network(episodes, labels, num_phases, device, num_epochs=2, batch_size=64, seed=0):
    """episodes: inputs of each demonstration, from SARM.read. labels: phase of each of its frames."""
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    network = Network(num_phases, episodes[0]["proprio"].shape[1], episodes[0]["goal"].shape[1])
    for name in ("proprio", "goal"):
        values = np.concatenate([x[name].cpu().numpy() for x in episodes])
        getattr(network, f"{name}_mean").copy_(torch.from_numpy(values.mean(0)))
        getattr(network, f"{name}_std").copy_(torch.from_numpy(values.std(0) + 1e-6))
    network.to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=5e-5, weight_decay=1e-3)
    progress = [progress_within(x) for x in labels]
    frames = np.array([(j, t) for j, x in enumerate(labels) for t in range(len(x))])
    step = 0
    for epoch in range(num_epochs):
        network.train(epoch == 0)  # dropout only in the first epoch
        order = random.permutation(len(frames))
        for first in range(0, len(order), batch_size):
            rows = []
            for j, t in frames[order[first:first + batch_size]]:
                rewind = random.random() < 0.5 and t >= STRIDE
                rows.append((j, rewound_window(t, int(random.integers(1, 5))) if rewind else window(t)))
            inputs = {name: torch.stack([episodes[j][name][torch.as_tensor(r, device=device)] for j, r in rows])
                      for name in episodes[0]}
            phase = torch.as_tensor(np.array([labels[j][r[-1]] for j, r in rows], np.int64), device=device)
            target = torch.as_tensor(np.array([progress[j][r[-1]] for j, r in rows], np.float32), device=device)
            scores, estimate = network(**inputs)
            loss = F.cross_entropy(scores, phase) + ((estimate - target) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step}: loss {float(loss):.4g}", flush=True)
    return network.eval()


def progress_within(labels):
    """Elapsed share of its phase for each frame, 0 at its start."""
    progress = np.zeros(len(labels), np.float32)
    for phase in np.unique(labels):
        frames = np.flatnonzero(labels == phase)
        progress[frames] = (frames - frames[0]) / len(frames)
    return progress
