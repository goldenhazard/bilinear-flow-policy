"""Builds everything for one run from its config: encoder, policy, statistics, anchor policy and training data."""
import copy
import importlib

import numpy as np

from .checkpoint import load_checkpoint, load_weights
from .data import use_features
from .encoders import ObsEncoder
from .training import train

# A config can only name classes and functions from here, because it may come with a checkpoint from someone else.
MODULES = ("bfp.policies", "bfp.anchors", "bfp.encoders", "bfp.baselines", "domains.")


def build(block, *args, **options):
    """The object that a block of a config describes: `_target_` names its class, the rest are its arguments."""
    module, name = block["_target_"].rsplit(".", 1)
    target = getattr(importlib.import_module(module), name, None) if module.startswith(MODULES) else None
    if not getattr(target, "__module__", "").startswith(MODULES):
        raise ValueError(f"{block['_target_']} is not a policy, anchor policy, encoder or task of this repository")
    for key, value in block.items():
        if key != "_target_":
            options[key] = build(value) if isinstance(value, dict) and "_target_" in value else copy.deepcopy(value)
    return target(*args, **options)


def check(config):
    """Refuse settings that do not go together. Some of them would have no effect, without any other sign."""
    obs, data, network = config["obs"], config["data"], config["encoder"]["image_model"]
    problems = {
        "this method has its own image network, remove encoder=...": obs is None and network,
        "the image network gets no images, use obs=image": obs and network and not obs["cameras"],
        "obs=image needs an image network, such as encoder=r3m": obs and obs["cameras"] and not network,
        "data.train_on_all is only for CTA, use data.val_share=0": data["train_on_all"] and not config["sampler"],
        "scorer_from needs anchors=learned": config["scorer_from"] and "scorer_seed" not in (config["anchors"] or {}),
        "data.num_demos must be positive": data["num_demos"] is not None and data["num_demos"] < 1,
    }
    for problem, found in problems.items():
        if found:
            raise ValueError(problem)


class Experiment:
    """One run.

    config: a config composed from configs/train.yaml, as plain dicts.
    demos: the demonstrations, with all parts that the policy or the anchor policy reads.
    all_anchors: take anchors also from the demonstrations for validation, as the paper did in rollouts.
    """

    def __init__(self, config, demos, device="cpu", all_anchors=False):
        check(config)
        self.config, self.device = config, device
        data = config["data"]
        self.demos = demos.subset(np.arange(len(demos) if data["num_demos"] is None else data["num_demos"]))
        self.encoder = self.make_encoder() if config["obs"] else None  # EquiDP has its own
        if data["image_size"]:
            self.demos.shrink_images(data["image_size"])
        elif self.encoder and self.encoder.frozen:
            use_features(self.demos, self.encoder, data["features"])
        self.policy = self.make_policy()
        self.policy.image_size = data["image_size"]
        self.demos.parts = self.policy.obs_parts
        self.require(self.demos.parts)
        self.train_set, self.val_set = self.demos.split(data["val_share"])
        if config["normalization"]:
            self.policy.normalizer = self.train_set.fit_normalizer(self.scaling(), last_obs=bool(config["sampler"]))
        else:  # EquiDP
            self.policy.fit_normalizer(self.train_set)
        self.policy.to(device)
        self.anchors = self.make_anchors(self.demos if all_anchors else self.train_set) if config["anchors"] else None

    def require(self, parts):
        missing = [part for part in parts if part not in self.demos.obs]
        if missing:
            raise ValueError(f"the demonstrations have no {missing}, only {list(self.demos.obs)}. The images of a "
                             "camera are in the file <demonstrations>_<camera>.npy, from `bfp-download data <task> "
                             "--images`")

    def make_encoder(self):
        obs, block = self.config["obs"], self.config["encoder"]
        self.require(obs["low_dim"])
        sizes = {part: self.demos.obs[part].shape[1] for part in obs["low_dim"]}
        return ObsEncoder(sizes, obs["cameras"], lambda: build(block["image_model"]), block["frozen"]).to(self.device)

    def make_policy(self):
        block, options = dict(self.config["policy"]), {}
        if self.encoder is not None:
            options["obs_encoder"] = self.encoder
        if block.pop("separate_goal_encoder", False):
            options["goal_encoder"] = self.make_encoder()
        return build(block, self.demos.action_dim, action_horizon=self.demos.action_horizon, **options)

    def scaling(self):
        """How each part of the data is normalised. An entry with the name of a part comes before the general one."""
        modes, obs = self.config["normalization"], self.config["obs"]
        parts = {**{part: modes["low_dim"] for part in obs["low_dim"]}, **{c: modes["cameras"] for c in obs["cameras"]}}
        return {**{f"obs.{part}": modes.get(part, mode) for part, mode in parts.items()}, "action": modes["action"]}

    def make_anchors(self, demos):
        return build(self.config["anchors"], demos, self.policy)

    def make_training_data(self):
        """What `bfp.training.train` draws its batches from."""
        if self.config["sampler"]:
            return build(self.config["sampler"], self.demos if self.config["data"]["train_on_all"] else self.train_set)
        return self.anchors or self.train_set

    def train(self, **options):
        if self.config["scorer_from"]:
            self.anchors.load_state_dict(load_checkpoint(self.config["scorer_from"])["anchors"])
        train(self.policy, self.make_training_data(), **{**self.config["training"], **options})

    def load(self, checkpoint):
        """Copy the weights of a loaded checkpoint."""
        load_weights(checkpoint, self.policy, self.anchors)
