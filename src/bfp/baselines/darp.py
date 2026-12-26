"""DARP: a flow policy conditioned on each of the k nearest demonstration states, averaged over all k.

Our flow-matching version of the diffusion policy in the DARP paper. Every neighbour is its own training
example with its own noise, and gets its own sampling chain at test time.
"""
from functools import cached_property

import numpy as np
import torch

from ..anchors.base import AnchorPolicy
from ..policies import blocks
from ..policies.base import AnchoredPolicy
from ..policies.blocks import TimeEmbedding, UNet1D
from ..policies.flow import FlowMatching
from ..policies.trunks import MLP, TIME_DIM, TIME_STEPS


class DARPPolicy(FlowMatching, AnchoredPolicy):
    """The network sees the neighbour's observation and action, and the residual to the query."""

    def __init__(self, action_dim, obs_encoder, action_horizon=1, backbone="mlp", num_inference_steps=16,
                 predict="velocity", channels=(256, 512, 1024), **trunk_args):
        super().__init__(action_dim, action_horizon, obs_encoder)
        self.init_flow(num_inference_steps, predict)
        self.backbone = backbone
        cond_dim = 2 * obs_encoder.output_dim + self.flat_action_dim
        if backbone == "mlp":
            self.timestep_encoder = TimeEmbedding(TIME_DIM)
            self.trunk = MLP(self.flat_action_dim + TIME_DIM + cond_dim, self.flat_action_dim, **trunk_args)
            self.timestep_encoder.apply(blocks.orthogonal_init)
            self.trunk.apply(blocks.orthogonal_init)
        elif backbone == "unet":
            self.trunk = UNet1D(action_dim, action_dim, cond_dim, time_dim=256, channels=list(channels), **trunk_args)
        else:
            raise ValueError(f"backbone must be 'mlp' or 'unet', got {backbone!r}")

    def network(self, x, t, cond):
        if self.backbone == "unet":
            return self.trunk(x, (t * TIME_STEPS).long(), cond)
        return self.trunk(x.flatten(1), self.timestep_encoder(t), cond).view(x.shape)

    def condition(self, obs, neighbours):
        """One row per pair of query and neighbour; the k neighbours of a query are consecutive rows."""
        neighbour, residual = self.encode_pair(obs, neighbours["obs"])
        action = self.normalizer["action"].normalize(neighbours["action"])
        return torch.cat([neighbour, action.flatten(1), residual], dim=-1)

    def loss(self, batch):
        cond = self.condition(batch["obs"], batch["anchor"])
        action = batch["action"].repeat_interleave(len(cond) // len(batch["action"]), dim=0)
        return self.flow_error(lambda x, t: self.network(x, t, cond), action).mean()

    @torch.no_grad()
    def predict_action(self, obs, anchor):
        """The next actions (H, D), averaged over the neighbours."""
        cond = self.condition(self.prepare(obs), anchor)
        actions = self.integrate(lambda x, t: self.network(x, t, cond), len(cond))
        return self.normalizer["action"].unnormalize(actions).mean(dim=0)


class NearestFrames(AnchorPolicy):
    """The frames whose recent past is closest to that of the query, in the normalised encoded observation.

    The `num_near` closest frames are ranked again by a distance over the last `lookback` steps, in which a step
    s steps ago has the weight (s + 1) ** decay. The first `keep_share` of them are the neighbours, closest first.
    """

    def __init__(self, dataset, policy, num_near=174, keep_share=0.381, lookback=34, decay=-0.508):
        super().__init__(dataset, policy)
        self.num_near, self.lookback = num_near, lookback
        self.candidates_per_query = max(1, int(num_near * keep_share))
        steps = torch.arange(lookback, 0, -1, dtype=torch.float32, device=self.device)
        self.step_weight = steps ** decay  # oldest step first
        self.frame_demo, self.frame_step = dataset.all_steps()
        if num_near >= len(self.frame_demo):
            raise ValueError(f"num_near must be less than the number of frames, {len(self.frame_demo)}")
        if not policy.obs_encoder.frozen:
            raise ValueError("the encodings of all frames are computed once, so the encoder must be frozen")
        self.first_row = np.cumsum(self.lengths) - self.lengths  # like dataset.first_action, but also for a subset
        self.reset()

    @cached_property
    @torch.no_grad()
    def bank(self):
        """Normalised encoding of every frame."""
        rows = np.array_split(np.arange(len(self.frame_demo)), -(-len(self.frame_demo) // 1024))
        return torch.cat([self.policy.normalize_obs(self.encode(self.frame_demo[r], self.frame_step[r])) for r in rows])

    @torch.no_grad()
    def sample_anchors(self, query):
        row = torch.as_tensor(self.first_row[query["demo"]] + query["step"], device=self.device)
        ago = torch.arange(self.lookback - 1, -1, -1, device=self.device)
        past = self.bank[(row[:, None] - ago).clamp(min=0)]
        distance = torch.cdist(past[:, -1], self.bank)
        distance[torch.arange(len(row)), row] = torch.inf  # not the query itself
        near = distance.topk(self.num_near, dim=1, largest=False).indices
        num_steps = torch.as_tensor(query["step"] + 1, device=self.device).clamp(max=self.lookback)
        return self.keep_closest(near, self.past_distance(near, past, num_steps))

    def reset(self):
        self.past = []

    @torch.no_grad()
    def observe(self, obs):
        self.past = (self.past + [self.policy.normalize_obs(self.encode_query(obs))])[-self.lookback:]

    @torch.no_grad()
    def select(self, obs, step):
        near = torch.cdist(self.past[-1], self.bank).topk(self.num_near, dim=1, largest=False)
        if len(self.past) == 1:
            return self.keep_closest(near.indices, near.values)
        past, num_steps = torch.stack(self.past, dim=1), torch.tensor([len(self.past)], device=self.device)
        return self.keep_closest(near.indices, self.past_distance(near.indices, past, num_steps))

    def past_distance(self, near, past, num_steps):
        """Weighted distance (B, k) between the past (B, T, D) of each query and of the frames `near` (B, k).

        Only the last `num_steps` (B,) entries of `past` are real. The past of a frame ends where its demonstration
        begins.
        """
        steps = torch.as_tensor(self.frame_step, device=self.device)[near] + 1
        steps = torch.minimum(steps, num_steps[:, None])
        T = int(steps.max())
        ago = torch.arange(T - 1, -1, -1, device=self.device)
        known = ago < steps[..., None]
        difference = (past[:, None, -T:] - self.bank[(near[..., None] - ago).clamp(min=0)]) * known[..., None]
        distance = torch.sqrt(torch.sum(difference * difference, dim=3))
        return torch.sum(distance * self.step_weight[-T:] * known, dim=2)

    def keep_closest(self, near, distance):
        if self.candidates_per_query < self.num_near:
            near = near.gather(1, distance.topk(self.candidates_per_query, dim=1, largest=False).indices)
        row = near.flatten().cpu().numpy()
        return self.frames(self.frame_demo[row], self.frame_step[row])
