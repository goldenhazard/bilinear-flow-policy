"""Checkpoints: the config of a run, its step, and the weights of the policy and the anchor policy.

They are safetensors files, which cannot contain code. So it is safe to load one from someone else.
"""
import json
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def save_checkpoint(file, config, step, policy, anchors=None):
    """config: dicts, lists, numbers and strings. policy, anchors: state dicts."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    tensors = {f"{part}/{name}": x.detach().cpu().contiguous().clone()
               for part, weights in (("policy", policy), ("anchors", anchors or {})) for name, x in weights.items()}
    partial = file.with_name(f"{file.stem}.{os.getpid()}.partial")  # an interrupted run leaves no damaged checkpoint
    save_file(tensors, partial, metadata={"config": json.dumps(config), "step": str(step)})
    partial.replace(file)


def load_weights(checkpoint, policy, anchors=None):
    """Copy the weights of a loaded checkpoint into a policy and its anchor policy."""
    if checkpoint["anchors"] and anchors is None:
        raise ValueError("this policy was trained with an anchor policy, which has weights, too")
    policy.load_weights(checkpoint["policy"])
    if anchors is not None:
        anchors.load_state_dict(checkpoint["anchors"])


def load_checkpoint(file):
    """The same entries that `save_checkpoint` got: config, step, policy, anchors."""
    if not Path(file).exists():
        raise FileNotFoundError(f"there is no {file}. `bfp-download checkpoints <name>` gets our policies, for example "
                                "push_cube_d1/image/bfp")
    out = {"policy": {}, "anchors": {}}
    with safe_open(str(file), framework="pt") as f:
        out.update(config=json.loads(f.metadata()["config"]), step=int(f.metadata()["step"]))
        for key in f.keys():
            part, name = key.split("/", 1)
            out[part][name] = f.get_tensor(key)
    return out
