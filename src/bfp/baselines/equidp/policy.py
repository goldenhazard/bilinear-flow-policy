"""The EquiDP policy: flow matching with an equivariant velocity network."""
import numpy as np
import torch
import torch.nn.functional as F
from escnn import nn as enn

from ...encoders.images import pixels
from ...policies.base import Policy
from .networks import ResidualMLP, Symmetry, UNet, WristEncoder, image_encoder

FILTERS = {"filter", "matrix", "expanded_bias"}  # what escnn's layers compute from their weights


def select(obs, key):
    """The numbers named by a key: 'goal@0,1' is the first and second entry of obs['goal']."""
    name, index = key.split("@")
    return obs[name][..., [int(i) for i in index.split(",")]]


def single(keys):
    """Keys for one number each: 'goal@2-4' stands for 'goal@2', 'goal@3' and 'goal@4'."""
    out = []
    for key in keys:
        name, index = key.split("@")
        first, last = index.split("-") if "-" in index else (index, index)
        out += [f"{name}@{i}" for i in range(int(first), int(last) + 1)]
    return out


class EquiDPPolicy(Policy):
    """If the scene is mirrored or rotated, the predicted actions are mirrored or rotated with it.

    symmetry: 'mirror' or 'c4', see networks.Symmetry.
    obs_vectors, obs_odd, obs_scalars: the observed numbers that are (x, y) pairs, change sign under the mirror,
        or stay the same, as keys for `select` and `single`. obs_center: the fixed point of the symmetry on the table.
    action_vectors, action_odd: the same for the entries of an action; all others stay the same.
    action_center: fixed points of action entries, where they are not zero.
    image_key: a fixed camera whose image is mirrored or rotated with the scene. None for policies on states.
    wrist_key: a camera on the gripper, whose image stays the same.
    num_candidates: number of action sequences drawn per plan, of which one is used.
    """

    def __init__(self, action_dim, action_horizon, symmetry, obs_vectors, obs_scalars, obs_odd=(), obs_center=(0, 0),
                 action_vectors=(), action_odd=(), action_center=None, image_key=None, wrist_key=None, backbone="mlp",
                 width=128, num_candidates=5, eps=1e-2, delta=1e-2, reselect_every=10, **backbone_options):
        super().__init__(action_dim, action_horizon)
        self.obs_vectors, self.obs_odd, self.obs_scalars = list(obs_vectors), single(obs_odd), single(obs_scalars)
        self.obs_fixed_point = tuple(obs_center)
        self.action_vectors, self.action_odd = [tuple(pair) for pair in action_vectors], list(action_odd)
        moving = [i for pair in self.action_vectors for i in pair] + self.action_odd
        self.action_scalars = [i for i in range(action_dim) if i not in moving]
        self.action_order = moving + self.action_scalars
        if sorted(self.action_order) != list(range(action_dim)):
            raise ValueError("each action entry must appear once in action_vectors or action_odd, or in neither")
        self.action_fixed_points = {int(i): float(x) for i, x in (action_center or {}).items()}
        self.image_key, self.wrist_key, self.num_candidates = image_key, wrist_key, num_candidates
        self.eps, self.delta, self.reselect_every = eps, delta, reselect_every
        self.reset()

        s = Symmetry(symmetry)
        self.group_order = s.order
        self.obs_type = s.fields(regular=width if image_key else 0, vectors=len(self.obs_vectors),
                                 odd=len(self.obs_odd), scalars=len(self.obs_scalars) + (width if wrist_key else 0))
        self.action_type = s.fields(vectors=len(self.action_vectors), odd=len(self.action_odd),
                                    scalars=len(self.action_scalars))
        self.hidden_type = s.fields(regular=width)
        if image_key:
            self.image_type = enn.FieldType(s.images, 3 * [s.images.trivial_repr])
            self.image_encoder = image_encoder(s, width)
        if wrist_key:
            self.wrist_encoder = WristEncoder(width)
        self.obs_in = enn.Linear(self.obs_type, self.hidden_type)
        self.action_in = enn.SequentialModule(
            enn.Linear(self.action_type, self.hidden_type), enn.ReLU(self.hidden_type))
        self.action_out = enn.Linear(self.hidden_type, self.action_type)
        if backbone == "mlp":
            self.net = ResidualMLP(width, action_horizon, **backbone_options)
        elif backbone == "unet":
            self.net = UNet(width, **backbone_options)
        else:
            raise ValueError(f"backbone must be 'mlp' or 'unet', not {backbone!r}")
        obs_size = 2 * len(self.obs_vectors) + len(self.obs_odd) + len(self.obs_scalars)
        for name, size in (("obs", obs_size), ("action", action_dim)):
            self.register_buffer(f"{name}_center", torch.zeros(size))
            self.register_buffer(f"{name}_scale", torch.ones(size))
        self.train()

    def train(self, mode=True):
        """Switch mode. eval() always computes the equivariant filters from the current weights.

        escnn alone does so only when it leaves training mode, so an averaged model that stays in evaluation mode
        while its weights change would keep its first filters. The filters are not part of the state dict.
        """
        super().train(True)
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)  # the filters have no deterministic GPU version
        try:
            super().train(mode)
        finally:
            torch.use_deterministic_algorithms(deterministic)
        for module in self.modules():
            module._non_persistent_buffers_set.update(FILTERS & module._buffers.keys())
        return self

    @property
    def obs_parts(self):
        numbers = [key.split("@")[0] for key in self.obs_vectors + self.obs_odd + self.obs_scalars]
        return list(dict.fromkeys(numbers + [key for key in (self.image_key, self.wrist_key) if key]))

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self.train(self.training)
        return result

    # --- Normalisation --------------------------------------------------------------------------------------

    def fit_normalizer(self, dataset):
        """Centre and scale of every number, from the demonstrations.

        Ordinary statistics would break the symmetry. Only numbers that stay the same are centred at their mean.
        The others are centred at a fixed point of the symmetry, and both entries of a pair share one scale.
        """
        demo, step = dataset.all_steps()
        rows = dataset.first_obs[demo] + step

        def obs(key):
            return np.ascontiguousarray(select(dataset.obs, key)[rows])

        center, scale = [], []
        for key in self.obs_vectors:
            pairs = obs(key) - np.asarray(self.obs_fixed_point, dtype=np.float32)
            center += self.obs_fixed_point
            scale += 2 * [float(pairs.std() + 1e-6)]
        for key in self.obs_odd:
            center.append(0.0)
            scale.append(float(np.abs(obs(key).reshape(-1)).std() + 1e-6))
        for key in self.obs_scalars:
            x = obs(key).reshape(-1)
            center.append(float(x.mean()))
            scale.append(float(x.std() + 1e-6))
        self.obs_center.copy_(torch.tensor(center, dtype=torch.float32))
        self.obs_scale.copy_(torch.tensor(scale, dtype=torch.float32))

        actions = dataset.next_actions(demo, step).reshape(-1, self.action_dim)
        for entries in [*self.action_vectors, *([i] for i in self.action_odd)]:
            fixed = [self.action_fixed_points.get(i, 0.0) for i in entries]
            x = np.concatenate([actions[:, i] - c for i, c in zip(entries, fixed)])
            for i, c in zip(entries, fixed):
                self.action_center[i], self.action_scale[i] = c, float(x.std() + 1e-6)
        for i in self.action_scalars:
            self.action_center[i] = float(actions[:, i].mean())
            self.action_scale[i] = float(actions[:, i].std() + 1e-6)

    # --- Network --------------------------------------------------------------------------------------------

    def prepare_image(self, image):
        """Bytes (B, H, W, 3) -> the central 76 x 76 pixels of an 84 x 84 image, from 0 to 1."""
        image = pixels(image)
        if image.shape[-1] != 84:
            image = F.interpolate(image, size=(84, 84), mode="bilinear", align_corners=False, antialias=True)
        return image[:, :, 4:80, 4:80]

    def encode(self, obs):
        """Condition for the backbone: (B * group order, width)."""
        numbers = [select(obs, key).float() for key in self.obs_vectors + self.obs_odd + self.obs_scalars]
        x = (torch.cat(numbers, dim=-1) - self.obs_center) / self.obs_scale
        if self.image_key:
            image = self.prepare_image(obs[self.image_key])
            x = torch.cat([self.image_encoder(enn.GeometricTensor(image, self.image_type)).tensor.flatten(1), x], dim=1)
        if self.wrist_key:
            x = torch.cat([x, self.wrist_encoder(self.prepare_image(obs[self.wrist_key]))], dim=1)
        x = self.obs_in(enn.GeometricTensor(x, self.obs_type)).tensor
        return x.reshape(len(x), -1, self.group_order).transpose(1, 2).flatten(0, 1)

    def forward(self, x, t, cond):
        """Velocity (B, H, D) at normalised actions x and time t."""
        B, H, D, G = *x.shape, self.group_order
        x = self.action_in(enn.GeometricTensor(x[..., self.action_order].reshape(B * H, D), self.action_type)).tensor
        x = x.reshape(B, H, -1, G).permute(0, 3, 1, 2).flatten(0, 1)
        x = self.net(x, (99 * t).repeat_interleave(G), cond)
        x = x.reshape(B, G, H, -1).permute(0, 2, 3, 1).reshape(B * H, -1)
        x = self.action_out(enn.GeometricTensor(x, self.hidden_type)).tensor.reshape(B, H, D)
        return x[..., np.argsort(self.action_order).tolist()]

    # --- Training and rollout -------------------------------------------------------------------------------

    def loss(self, batch):
        """Flow matching, plus a term that asks for the same velocity at two nearby times."""
        action, cond = (batch["action"] - self.action_center) / self.action_scale, self.encode(batch["obs"])
        noise = torch.randn_like(action)
        t = torch.rand(len(action), device=action.device) * (1 - self.eps) + self.eps
        later = torch.clamp(t + self.delta, max=1.0)

        def velocity(t):
            time = t.view(-1, 1, 1)
            return self(time * action + (1.0 - time) * noise, t, cond)

        v, v_later = velocity(t), torch.nan_to_num(velocity(later))
        flow = F.mse_loss(v_later, action - noise) * self.delta ** 2
        return flow * 2 + ((v - v_later).pow(2) * (1.0 - t.view(-1, 1, 1)) ** 2).mean()

    def reset(self):
        self.num_plans, self.last_first_action = 0, None

    @torch.no_grad()
    def predict_action(self, obs, anchor=None):
        """The next actions (H, D), from one flow step.

        Uses the candidate whose first action is closest to that of the last plan. Every `reselect_every` plans,
        uses a random one.
        """
        cond, n = self.encode(self.prepare(obs)), self.num_candidates
        noise = torch.randn(n, self.action_horizon, self.action_dim, device=cond.device)
        actions = noise + self(noise, torch.full((n,), self.eps, device=cond.device), cond.repeat(n, 1))
        torch.randn_like(noise)  # the authors' code can add noise here; it is off, but the paper's runs drew it
        actions = actions * self.action_scale + self.action_center
        if self.num_plans % self.reselect_every and n > 1:
            chosen = actions[torch.norm(actions[:, 0] - self.last_first_action, dim=1).argmin()]
        else:
            chosen = actions[torch.randint(0, n, (1,), device=cond.device)][0]
        self.num_plans, self.last_first_action = self.num_plans + 1, chosen[0]
        return chosen
