"""Files with the weights of a policy and its anchor policy."""
import json
import struct

import numpy as np
import pytest
import torch
import torch.nn as nn
from test_anchors import N, demos, learned, step_obs

pytest.importorskip("safetensors")
from bfp import checkpoint  # noqa: E402
from bfp.anchors import UniformAnchorPolicy  # noqa: E402
from bfp.checkpoint import load_checkpoint, load_weights, save_checkpoint  # noqa: E402
from bfp.data import Normalizer  # noqa: E402
from bfp.encoders import ObsEncoder  # noqa: E402
from bfp.policies import BilinearFlowPolicy  # noqa: E402

CONFIG = {"task": "push", "sizes": [1, 2.5], "nested": {"none": None, "yes": True}}
MODES = {"obs.state": "std", "action": "minmax"}


def make(seed, fit):
    torch.manual_seed(seed)
    policy = BilinearFlowPolicy(6, ObsEncoder({"state": 6}), 1, rank=4, hidden_dim=16, hidden_depth=2)
    policy.normalizer = demos().fit_normalizer(MODES) if fit else Normalizer(MODES)
    return policy


def plan(policy, anchors):
    torch.manual_seed(5)
    obs = step_obs(anchors.dataset, 3, 0)
    anchors.reset()
    anchors.observe(obs)
    anchor = anchors.select(obs, 0)
    return policy.predict_action(obs, anchor), (anchor["demo"][0], anchor["step"][0]), anchors.choice["weight"]


def test_a_policy_and_its_anchor_policy_come_back(tmp_path):
    policy, file = make(0, fit=True), tmp_path / "runs" / "step_10.safetensors"
    anchors = learned(policy, scorer_seed=1)
    save_checkpoint(file, CONFIG, 10, policy.weights(), anchors.state_dict())
    assert [x.name for x in file.parent.iterdir()] == [file.name]
    saved = load_checkpoint(file)
    assert set(saved) == {"config", "step", "policy", "anchors"} and (saved["config"], saved["step"]) == (CONFIG, 10)
    new = make(1, fit=False)  # its statistics come from the file
    new_anchors = learned(make(1, fit=True), scorer_seed=2)
    object.__setattr__(new_anchors, "policy", new)
    load_weights(saved, new, new_anchors)
    (a, frame_a, p_a), (b, frame_b, p_b) = plan(policy, anchors), plan(new, new_anchors)
    assert torch.equal(a, b) and frame_a == frame_b and torch.equal(p_a, p_b)


def test_a_policy_without_an_anchor_policy(tmp_path):
    policy, new, file = make(0, fit=True), make(1, fit=False), tmp_path / "x.safetensors"
    save_checkpoint(file, {}, 1, policy.weights())
    saved = load_checkpoint(file)
    assert saved["anchors"] == {}
    load_weights(saved, new)
    load_weights(saved, new, UniformAnchorPolicy(demos(N), new))  # an anchor policy without weights
    assert all(torch.equal(x, new.state_dict()[name]) for name, x in policy.state_dict().items())
    with pytest.raises(RuntimeError):
        load_weights(saved, new, learned(policy))  # its scorer is missing
    del saved["policy"]["net.anchor_trunk.0.weight"]
    with pytest.raises(RuntimeError, match="anchor_trunk"):
        load_weights(saved, new)


def test_the_file_holds_only_numbers_and_text(tmp_path):
    """The format of safetensors: the size of a header in JSON, the header, and the bytes of the tensors."""
    file = tmp_path / "x.safetensors"
    save_checkpoint(file, CONFIG, 7, {"a.b": torch.arange(3.0)}, {"c": torch.ones(2, 2)})
    raw = file.read_bytes()
    size, = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + size])
    assert json.loads(header.pop("__metadata__")["config"]) == CONFIG
    assert set(header) == {"policy/a.b", "anchors/c"} and header["policy/a.b"]["dtype"] == "F32"
    start, end = header["policy/a.b"]["data_offsets"]
    assert np.frombuffer(raw[8 + size:][start:end], np.float32).tolist() == [0, 1, 2]
    with pytest.raises(TypeError):
        save_checkpoint(file, {"code": print}, 7, {})


def test_parts_of_other_tensors_can_be_saved(tmp_path):
    x = torch.arange(6.0).reshape(2, 3)
    save_checkpoint(tmp_path / "x", {}, 0, {"turned": x.T, "row": x[1], "same": x, "again": x})
    got = load_checkpoint(tmp_path / "x")["policy"]
    assert torch.equal(got["turned"], x.T) and torch.equal(got["row"], x[1]) and torch.equal(got["again"], x)


def test_an_interrupted_run_keeps_the_last_checkpoint(tmp_path, monkeypatch):
    file = tmp_path / "x.safetensors"
    save_checkpoint(file, {}, 1, {"a": torch.ones(1)})

    def stop(tensors, name, metadata):
        with open(name, "wb") as f:
            f.write(b"half")
        raise KeyboardInterrupt
    monkeypatch.setattr(checkpoint, "save_file", stop)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(file, {}, 2, {"a": torch.zeros(1)})
    assert load_checkpoint(file)["step"] == 1


def test_a_frozen_image_network_is_not_saved_again(tmp_path):
    class Image(nn.Module):
        output_dim = 2

        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(3, 2)

    def build(frozen):
        encoder = ObsEncoder({"state": 6}, ["front"], Image, frozen)
        return BilinearFlowPolicy(6, encoder, 1, rank=4, hidden_dim=16, hidden_depth=2)
    for frozen in (True, False):
        policy, new = build(frozen), build(frozen)
        before = new.obs_encoder.image_models["front"].layer.weight.clone()
        save_checkpoint(tmp_path / "x", {}, 0, policy.weights())
        saved = load_checkpoint(tmp_path / "x")
        assert any("image_models" in name for name in saved["policy"]) == (not frozen)
        load_weights(saved, new)
        expected = before if frozen else policy.obs_encoder.image_models["front"].layer.weight
        assert torch.equal(new.obs_encoder.image_models["front"].layer.weight, expected)
