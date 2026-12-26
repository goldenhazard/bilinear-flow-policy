"""Demonstrations, their training examples, statistics and files, and the features of their images."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from bfp.data import Demonstrations, Normalizer, use_features
from bfp.data.images import shrink
from bfp.encoders import ObsEncoder
from bfp.encoders.images import pixels

LENGTHS = [5, 3, 4]


def demos(extra=1, lengths=LENGTHS, **options):
    """`x` counts the observations: 100 * demonstration + step. Actions are the same number plus 0.5.

    extra: number of observations after the last action of each demonstration.
    """
    out = []
    for j, n in enumerate(lengths):
        x = 100.0 * j + np.arange(n + extra)
        image = np.random.RandomState(j).randint(0, 255, (n + extra, 8, 8, 3), dtype=np.uint8)
        out.append({"obs": {"x": x[:, None], "goal": np.full((n + extra, 2), j), "front": image},
                    "action": np.stack([x[:n] + 0.5, -x[:n]], axis=1)})
    return Demonstrations.from_list(out, **options)


# --- Demonstrations ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [0, 1])
def test_steps_are_found_with_and_without_a_last_observation(extra):
    dataset = demos(extra, action_horizon=2)
    demo, step = dataset.all_steps()
    assert list(zip(demo, step)) == [(j, t) for j, n in enumerate(LENGTHS) for t in range(n)]
    obs, action = dataset.fetch_obs(demo, step), dataset.fetch_action(demo, step)
    assert obs["x"][:, 0].tolist() == (100 * demo + step).tolist() and obs["goal"][:, 1].tolist() == demo.tolist()
    assert action[:, 0, 0].tolist() == (100 * demo + step + 0.5).tolist()
    assert dataset.obs_lengths.tolist() == [n + extra for n in LENGTHS] and len(dataset) == 3
    assert dataset.obs_of(1)["x"][:, 0].tolist() == [100 + t for t in range(3 + extra)]
    assert set(dataset.obs_of(1, ["goal"])) == {"goal"}


def test_the_last_action_is_repeated_at_the_end():
    dataset = demos(action_horizon=4)
    action = dataset.fetch_action(np.array([0, 1, 1]), np.array([0, 1, 2]))
    assert action[:, :, 0].tolist() == [[0.5, 1.5, 2.5, 3.5], [101.5, 102.5, 102.5, 102.5], [102.5] * 4]
    assert action.shape == (3, 4, 2) and action.dtype == torch.float32


def test_only_the_parts_of_the_policy_are_fetched():
    dataset = demos(parts=["front", "x"])
    obs = dataset.sample(6)["obs"]
    assert set(obs) == {"front", "x"} and obs["front"].dtype == torch.uint8 and obs["x"].dtype == torch.float32
    assert set(dataset.obs_of(0)) == {"front", "x", "goal"}


@pytest.mark.parametrize("lengths", [LENGTHS, [4, 4, 4]])
def test_samples_cover_all_steps(lengths):
    np.random.seed(0)
    dataset = demos(lengths=lengths, action_horizon=2)
    batch = dataset.sample(3000)
    assert set(zip(batch["demo"], batch["step"])) == set(zip(*dataset.all_steps()))
    assert batch["obs"]["x"][:, 0].tolist() == (100 * batch["demo"] + batch["step"]).tolist()
    assert torch.equal(batch["action"], dataset.fetch_action(batch["demo"], batch["step"]))
    share = np.bincount(batch["demo"]) / 3000  # every demonstration counts the same, also the short ones
    assert np.abs(share - 1 / 3).max() < 0.04
    assert set(dataset.sample(300, demos=np.array([0, 2]))["demo"]) == {0, 2}


def test_arrays_must_fit_together():
    x = np.zeros((7, 1))
    Demonstrations([3, 4], x, {"x": np.zeros((9, 1))})
    for lengths, obs in (([3, 3], {"x": x}), ([3, 4], {"x": np.zeros((8, 1))}), ([3, 4], {"x": x, "y": x[1:]})):
        with pytest.raises(ValueError, match="length"):
            Demonstrations(lengths, x, obs)


def test_split_holds_out_the_last_demonstrations():
    dataset = demos(lengths=[3, 5, 4, 6, 3, 4, 5, 3, 4, 6, 5])
    for share, held_out in ((0.0, 0), (0.05, 1), (0.13, 1), (0.14, 2), (0.2, 2), (0.25, 3)):  # round(0.55) = 1
        train, val = dataset.split(share)
        assert (len(train), len(val)) == (11 - held_out, held_out)
        assert [train.obs_of(j)["goal"][0, 0] for j in range(len(train))] == list(range(11 - held_out))
        assert [val.obs_of(j)["goal"][0, 0] for j in range(len(val))] == list(range(11 - held_out, 11))
    assert val.sample(50)["obs"]["x"].min() >= 800 and val.sample(50)["action"][..., 0].min() >= 800
    assert train.sample(200)["obs"]["x"].max() < 800


def test_subset():
    dataset = demos(action_horizon=2)
    part = dataset.subset(np.array([2, 0]))
    assert part.lengths.tolist() == [4, 5] and len(dataset) == 3
    assert part.fetch_obs(np.array([0, 1]), np.array([1, 4]))["x"][:, 0].tolist() == [201, 4]
    assert part.fetch_action(np.array([0, 1]), np.array([3, 3]))[..., 0].tolist() == [[203.5, 203.5], [3.5, 4.5]]


# --- Statistics -------------------------------------------------------------------------------------------------

def test_normalizer():
    x = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
    normalizer = Normalizer({"a": "std", "obs.b": "minmax", "c": "identity"}).fit({"a": x, "obs.b": x})
    a, b = normalizer["a"].normalize(x), normalizer["obs.b"].normalize(x)
    assert torch.allclose(a, torch.tensor([[-2.0, 0], [0, 0], [2, 0]]) / (x[:, 0].std() + 0.01))
    assert torch.allclose(b, torch.tensor([[-1.0, -1], [4 / 4.01 - 1, -1], [8 / 4.01 - 1, -1]]), atol=1e-6)
    assert torch.equal(normalizer["c"].normalize(x), torch.tensor(x).float())
    for part in ("a", "obs.b", "c"):
        back = normalizer[part].unnormalize(normalizer[part].normalize(x))
        assert torch.allclose(back, torch.tensor(x).float(), atol=1e-5)
    with pytest.raises(ValueError, match="unknown normalisation"):
        Normalizer({"a": "typo"})
    with pytest.raises(KeyError, match="no statistics for 'd'"):
        normalizer["d"]


def test_statistics_come_with_the_weights():
    modes = {"obs.x": "std", "action": "minmax"}
    fitted, empty = demos().fit_normalizer(modes), Normalizer(modes)
    empty.load_state_dict(fitted.state_dict())
    x = torch.randn(4, 1)
    assert torch.equal(fitted["obs.x"].normalize(x), empty["obs.x"].normalize(x))
    assert set(fitted.state_dict()) == {"parts.obs|x.mean", "parts.obs|x.std", "parts.action.min", "parts.action.max"}


def test_statistics_of_the_demonstrations():
    modes = {"obs.x": "minmax", "obs.goal": "std", "obs.front": "identity", "action": "std"}
    dataset = demos(action_horizon=3)
    with_last, without = dataset.fit_normalizer(modes, last_obs=True), dataset.fit_normalizer(modes)
    assert (without["obs.x"].min.item(), without["obs.x"].max.item()) == (0, 203)
    assert with_last["obs.x"].max.item() == 204  # the observation after the last action
    assert without["obs.goal"].mean[0].item() == pytest.approx((3 * 1 + 4 * 2) / 12)
    assert with_last["obs.goal"].mean[0].item() == pytest.approx((4 * 1 + 5 * 2) / 15)
    # The actions count as often as they are predicted, so the last one of a demonstration counts more.
    seen = dataset.fetch_action(*dataset.all_steps())[..., 0].numpy()
    for normalizer in (with_last, without):
        assert normalizer["action"].mean[0].item() == pytest.approx(seen.mean(), rel=1e-5)
        assert normalizer["action"].std[0].item() == pytest.approx(seen.std() + 0.01, rel=1e-5)
    assert dataset.split(1 / 3)[0].fit_normalizer(modes)["obs.x"].max.item() == 102  # only its own demonstrations


# --- Files ------------------------------------------------------------------------------------------------------

def test_save_and_load(tmp_path):
    dataset, file = demos(), tmp_path / "new" / "demos.npz"
    dataset.save(file)
    got = Demonstrations.load(file, cameras=["front"], action_horizon=2, parts=["x", "front"])
    assert got.lengths.tolist() == LENGTHS and np.array_equal(got.actions, dataset.actions)
    assert got.obs.keys() == dataset.obs.keys() and (got.action_horizon, got.parts) == (2, ["x", "front"])
    assert all(np.array_equal(got.obs[name], dataset.obs[name]) for name in dataset.obs)
    assert isinstance(got.obs["front"], np.memmap)  # images stay on disk
    demo, step = np.array([2, 0]), np.array([1, 3])
    assert torch.equal(got.fetch_obs(demo, step)["front"], dataset.fetch_obs(demo, step)["front"])
    assert set(Demonstrations.load(file).obs) == {"x", "goal"}
    with pytest.raises(ValueError, match="no images of the cameras"):
        Demonstrations.load(file, cameras=["side"])
    with pytest.raises(ValueError, match="only all"):
        dataset.subset([0, 1]).save(file)


def test_all_demonstrations_have_the_same_kind_of_end():
    a, b = ({"obs": {"x": np.zeros((4 + extra, 1))}, "action": np.zeros((4, 1))} for extra in (0, 2))
    with pytest.raises(ValueError, match="after the last action"):
        Demonstrations.from_list([a, b])


# --- Images -----------------------------------------------------------------------------------------------------

def test_images_are_shrunk_by_averaging():
    pytest.importorskip("cv2")
    image = np.random.RandomState(0).randint(0, 255, (6, 6, 3), dtype=np.uint8)
    blocks = image.reshape(2, 3, 2, 3, 3).mean(axis=(1, 3))
    assert np.abs(shrink(image, 2) - blocks).max() <= 0.5
    assert (shrink(image, 6) == image).all()
    several = shrink(np.stack([[image, 255 - image]] * 3), 2)
    assert several.shape == (3, 2, 2, 2, 3) and np.array_equal(several[2, 0], shrink(image, 2))


def test_shrinking_the_images_of_the_demonstrations():
    pytest.importorskip("cv2")
    dataset = demos()
    before = dataset.obs["front"]
    dataset.shrink_images(4)
    assert dataset.obs["front"].shape == (15, 4, 4, 3) and dataset.obs["x"].shape == (15, 1)
    assert np.array_equal(dataset.obs["front"][7], shrink(before[7], 4))


class Brightness(nn.Module):
    """A small image network that counts the images it sees."""
    output_dim = 3

    def __init__(self, name="brightness"):
        super().__init__()
        self.name, self.seen = name, 0
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, images):
        self.seen += len(images)
        return pixels(images).mean(dim=(2, 3)) * self.scale


def test_features_replace_the_images_and_are_kept(tmp_path):
    encoder = ObsEncoder({"x": 1}, ["front"], Brightness)
    dataset, model = demos(parts=["x", "front"], lengths=[60, 40]), encoder.image_models["front"]
    images, before = dataset.obs["front"], encoder(dataset.sample(1)["obs"])
    model.seen = 0
    use_features(dataset, encoder, tmp_path / "features")
    assert np.allclose(dataset.obs["front"], images.mean(axis=(1, 2)) / 255, atol=1e-6) and model.seen == 102
    assert encoder(dataset.sample(1)["obs"]).shape == before.shape and model.seen == 102
    again = demos(lengths=[60, 40])
    use_features(again, encoder, tmp_path / "features")
    assert np.array_equal(again.obs["front"], dataset.obs["front"]) and model.seen == 102  # from the file
    assert len(list((tmp_path / "features").iterdir())) == 1


def test_features_without_the_images(tmp_path):
    """The released data has the features, and the images only as a separate download."""
    encoder, file = ObsEncoder({}, ["front"], Brightness), tmp_path / "demos.npz"
    demos().save(file)
    (tmp_path / "demos_front.npy").rename(tmp_path / "elsewhere.npy")
    with pytest.raises(FileNotFoundError, match="neither images"):
        use_features(Demonstrations.load(file, cameras=["front"]), encoder, tmp_path)
    use_features(demos(), encoder, tmp_path)
    got = Demonstrations.load(file, cameras=["front"])
    use_features(got, encoder, tmp_path)
    assert got.obs["front"].shape == (15, 3)


def test_features_of_other_images_or_networks_are_not_mixed_up(tmp_path):
    encoder, dataset = ObsEncoder({}, ["front"], Brightness), demos()
    use_features(dataset, encoder, tmp_path)
    images = demos().obs["front"].copy()
    images[7] = 0
    changed = Demonstrations(demos().lengths, demos().actions, {**demos().obs, "front": images})
    use_features(changed, encoder, tmp_path)
    assert (changed.obs["front"][7] == 0).all() and (dataset.obs["front"][7] > 0).all()
    other, dataset = ObsEncoder({}, ["front"], lambda: Brightness("other")), demos()
    use_features(dataset, other, tmp_path)
    assert other.image_models["front"].seen == 15


def test_features_of_other_weights_are_not_mixed_up(tmp_path):
    def features(gain):
        encoder, dataset = ObsEncoder({}, ["front"], Brightness), demos()
        encoder.image_models["front"].register_buffer("gain", torch.tensor(gain))
        use_features(dataset, encoder, tmp_path)
        return encoder.image_models["front"].seen

    assert (features(1.0), features(2.0), features(1.0)) == (15, 15, 0)


def test_features_need_a_network_that_does_not_change(tmp_path):
    with pytest.raises(ValueError, match="being trained"):
        use_features(demos(), ObsEncoder({}, ["front"], Brightness, frozen=False), tmp_path)


@pytest.mark.parametrize("extra", [-1, 2])
def test_a_demonstration_has_as_many_observations_as_actions_or_one_more(extra):
    lengths = [5, 5]
    with pytest.raises(ValueError, match="length"):
        Demonstrations(lengths, np.zeros((10, 1)), {"x": np.zeros((10 + 2 * extra, 1))})


def test_loaded_images_can_be_saved_to_the_same_file(tmp_path):
    images = np.random.default_rng(0).integers(0, 255, (6, 8, 8, 3), dtype=np.uint8)
    demos = Demonstrations([3, 3], np.zeros((6, 1)), {"front": images, "touch": np.ones((6, 1), np.uint8)})
    demos.save(tmp_path / "demos.npz")
    Demonstrations.load(tmp_path / "demos.npz", ["front"]).save(tmp_path / "demos.npz")
    again = Demonstrations.load(tmp_path / "demos.npz", ["front"])
    assert np.array_equal(again.obs["front"], images) and again.obs["touch"].all()  # bytes, but no image


def test_no_examples_without_demonstrations():
    demos = Demonstrations([3, 3], np.zeros((6, 1)), {"x": np.zeros((6, 1))})
    with pytest.raises(ValueError, match="no demonstrations"):
        demos.split(0.0)[1].sample(2)
