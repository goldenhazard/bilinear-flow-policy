"""From an observation to one vector, and the image networks."""
import pytest
import torch
import torch.nn as nn

from bfp.baselines.cta import Impala
from bfp.encoders import ObsEncoder, ResNet, TimmModel
from bfp.encoders.images import pixels


def images(n=2, size=32):
    return torch.randint(0, 256, (n, size, size, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))


class Corner(nn.Module):
    """The colour of the first pixel, after batch normalisation."""
    output_dim = 3

    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm1d(3)

    def forward(self, images):
        return self.norm(pixels(images)[:, :, 0, 0])


def test_places_in_the_vector():
    encoder = ObsEncoder({"proprio": 2, "goal": 1}, ["front", "wrist"], Corner).eval()
    assert encoder.layout == {"front": (0, 3), "wrist": (3, 6), "proprio": (6, 8), "goal": (8, 9)}
    assert encoder.output_dim == 9
    obs = {"goal": torch.randn(2, 1), "proprio": torch.randn(2, 2), "wrist": images(), "front": 255 - images()}
    out = encoder(obs)
    for name in ("proprio", "goal"):
        assert torch.equal(out[:, slice(*encoder.layout[name])], obs[name])
    for name in ("front", "wrist"):
        assert torch.allclose(out[:, slice(*encoder.layout[name])], obs[name][:, 0, 0] / 255.0, atol=1e-4)
    assert torch.equal(encoder({**obs, "front": out[:, :3]}), out)  # features instead of images


def test_a_frozen_network_does_not_change():
    encoder, before = ObsEncoder({}, ["front"], Corner), ObsEncoder({}, ["front"], Corner).state_dict()
    encoder.train()
    encoder({"front": images()})
    assert all(torch.equal(x, before[name]) for name, x in encoder.state_dict().items())
    assert not any(p.requires_grad for p in encoder.parameters())
    trained = ObsEncoder({}, ["front"], Corner, frozen=False)
    trained({"front": images()})
    assert not torch.equal(trained.state_dict()["image_models.front.norm.running_mean"], torch.zeros(3))
    assert all(p.requires_grad for p in trained.parameters())
    trained.eval()
    assert not trained.image_models["front"].training


def test_cameras_share_a_frozen_network_only():
    made = []

    def make():
        made.append(Corner())
        return made[-1]

    assert ObsEncoder({}, ["front", "wrist"], make).output_dim == 6 and len(made) == 1
    ObsEncoder({}, ["front", "wrist"], make, frozen=False)
    assert len(made) == 3
    ObsEncoder({"goal": 1}, [], make)
    assert len(made) == 3


def test_pixels():
    image = images()
    assert pixels(image).shape == (2, 3, 32, 32)
    assert pixels(image)[1, 2, 5, 7].item() == pytest.approx(image[1, 5, 7, 2].item() / 255)
    with pytest.raises(TypeError, match="uint8"):
        pixels(image / 255.0)


@pytest.mark.parametrize("crop", [True, False])
def test_resnet(crop):
    model, seen = ResNet("resnet18", weights=None, crop=crop).eval(), []
    model.convnet.register_forward_pre_hook(lambda _, x: seen.append(x[0]))
    white = torch.full((1, 256, 256, 3), 255, dtype=torch.uint8)
    white[:, :8] = 0  # a black stripe, which the crop cuts off
    assert model(white).shape == (1, model.output_dim) == (1, 512)
    assert seen[0].shape == (1, 3, 224, 224)
    colour = (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])  # as for ImageNet
    assert torch.allclose(seen[0][0, :, 100, 100], colour, atol=1e-4)
    assert (seen[0][0, 0, 0, 100] > 0) == crop
    assert model.name == ("random_resnet18" if crop else "random_resnet18_uncropped")


def test_resnet_with_the_weights_of_r3m(tmp_path, monkeypatch):
    monkeypatch.setenv("BFP_PRETRAINED", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="bfp-download"):
        ResNet("resnet18")
    source = ResNet("resnet18", weights=None)
    weights = {f"module.convnet.{name}": x for name, x in source.convnet.state_dict().items()}
    (tmp_path / "r3m_18").mkdir()
    torch.save({"r3m": {**weights, "module.lang_enc.x": torch.zeros(1)}}, tmp_path / "r3m_18" / "model.pt")
    model = ResNet("resnet18")
    assert torch.equal(model.convnet.conv1.weight, source.convnet.conv1.weight) and model.name == "r3m_resnet18"
    with pytest.raises(ValueError, match="unknown weights"):
        ResNet("resnet18", weights="typo")


def test_timm_model():
    pytest.importorskip("timm")
    model, seen = TimmModel("resnet18", pretrained=False).eval(), []
    model.model.register_forward_pre_hook(lambda _, x: seen.append(x[0]))
    assert model(torch.full((2, 40, 40, 3), 255, dtype=torch.uint8)).shape == (2, model.output_dim)
    assert seen[0].shape == (2, 3, 224, 224)
    assert seen[0][0, 0, 100, 100].item() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_impala():
    model = Impala(image_size=20, output_dim=7)
    x = images(3, 20)
    out = model(x)
    assert out.shape == (3, 7) and (out >= 0).all() and out.std() > 0
    assert torch.allclose(model(x[1:2]), out[1:2], atol=1e-5)
    first = model.stacks[0]
    y = first.pool(first.conv(x.permute(0, 3, 1, 2) / 255.0))
    a, b = first.residual[1], first.residual[3]
    assert torch.allclose(first(x.permute(0, 3, 1, 2) / 255.0), y + b(torch.relu(a(torch.relu(y)))), atol=1e-6)


def test_wrong_sizes_are_refused():
    with pytest.raises(ValueError, match="1 numbers instead of 3"):
        ObsEncoder({"goal": 3})({"goal": torch.zeros(2, 1)})
