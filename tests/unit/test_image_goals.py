"""Features of images of the goals."""
import numpy as np
import pytest
import torch

pytest.importorskip("torchvision")
from domains.mujoco_based_sim import image_goals  # noqa: E402


class MeanColor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def forward(self, images):
        return self.weight * images.float().mean((1, 2))


def test_features_of_goal_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(image_goals, "goal_network", {"r3m": MeanColor()}.get)
    random = np.random.default_rng(0)
    images = {split: random.integers(0, 256, (n, 4, 4, 3), np.uint8) for split, n in (("demos", 9), ("ood", 2))}
    (tmp_path / "data" / "reach").mkdir(parents=True)
    np.savez(tmp_path / "data" / "reach" / "goal_images.npz", **images)
    image_goals.main("reach", "r3m")
    with np.load(tmp_path / "data" / "reach" / "goal_r3m.npz") as features:
        demos, ood = features["demos"], features["ood"]
    assert demos.shape == (9, 3) and ood.shape == (2, 3) and demos.dtype == np.float32
    assert demos.mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-5) and demos.std() == pytest.approx(1, abs=1e-5)
    colors = images["demos"].mean(axis=(1, 2))
    ratio = (ood - demos[:2]) / (images["ood"].mean(axis=(1, 2)) - colors[:2])  # all are divided by the same number
    assert ratio == pytest.approx(np.full((2, 3), ratio[0, 0]), rel=1e-3)
