"""Changed scenes, with a simulator that is only a set of arrays."""
from types import SimpleNamespace

import numpy as np
import pytest

from domains.mujoco_based_sim.visual_shift import COLORS, VisualShift, multiply, quaternion

ARRAYS = {"object_color": {"geom_matid", "geom_rgba"}, "light_color": {"light_diffuse"},
          "camera_pose": {"cam_pos", "cam_quat"}, "distractors": set()}


def simulator():
    model = SimpleNamespace(geom_name2id=["table", "cube"].index, camera_name2id=["other", "corner"].index, nlight=3,
                            geom_matid=np.array([4, 5]), geom_rgba=np.full((2, 4), 0.3), light_diffuse=np.ones((3, 3)),
                            cam_pos=np.array([[9.0, 9, 9], [1, 2, 3]]), cam_quat=np.eye(4)[:2].copy())
    return SimpleNamespace(model=model, render_callback=None)


def scenes(kind, episodes, seed=0, first=0):
    """(arrays that changed, distractors) of each episode."""
    sim, before = simulator(), vars(simulator().model)
    shift = VisualShift(kind, sim, "cube", "corner", [((0.3, 0.5), (0.3, 0.8)), ((-0.5, -0.3), (0.3, 0.8))], seed)
    for number in range(first, first + episodes):
        shift.start_episode(number)
        yield {name: x.copy() for name, x in vars(sim.model).items()
               if isinstance(x, np.ndarray) and not np.array_equal(x, before[name])}, getattr(shift, "distractors", [])


@pytest.mark.parametrize("kind", ARRAYS)
def test_each_episode_has_another_scene_and_all_policies_have_the_same(kind):
    first, again, other = (repr(list(scenes(kind, 3, seed))) for seed in (0, 0, 1))
    assert first == again != other
    assert repr(list(scenes(kind, 1, first=2))) == repr(list(scenes(kind, 3))[2:])  # also if it is tested alone
    results = list(scenes(kind, 30))
    assert len({repr(x) for x in results}) > 10
    assert set().union(*(arrays for arrays, _ in results)) == ARRAYS[kind]


def test_ranges():
    for arrays, _ in scenes("object_color", 50):
        assert tuple(arrays["geom_rgba"][1, :3]) in COLORS and (arrays["geom_rgba"][0] == 0.3).all()
        assert arrays["geom_matid"].tolist() == [4, -1]
    for arrays, _ in scenes("light_color", 50):
        assert (0 <= arrays["light_diffuse"]).all() and (arrays["light_diffuse"] <= 0.5).all()
    for arrays, _ in scenes("camera_pose", 50):  # relative to the original pose, not to that of the last episode
        assert np.abs(arrays["cam_pos"] - [[9, 9, 9], [1, 2, 3]]).max(axis=1) == pytest.approx([0, 0.05], abs=0.05)
        assert np.linalg.norm(arrays["cam_quat"][1]) == pytest.approx(1)
    for _, (a, b) in scenes("distractors", 50):
        assert np.hypot(*np.subtract(a["pos"], b["pos"])[:2]) >= 0.08
        assert all(0.3 <= abs(x["pos"][0]) <= 0.5 and 0.3 <= x["pos"][1] <= 0.8 and x["pos"][2] == x["size"][0]
                   for x in (a, b))


def test_rotations():
    half = np.sqrt(0.5)
    assert quaternion(np.array([0, 0, np.pi / 2])) == pytest.approx([half, 0, 0, half])
    turn = quaternion(np.array([0.3, 0, 0]))
    assert multiply(turn, turn) == pytest.approx(quaternion(np.array([0.6, 0, 0])))
    x, y = quaternion(np.array([np.pi, 0, 0])), quaternion(np.array([0, np.pi, 0]))
    assert multiply(x, y) == pytest.approx([0, 0, 0, 1])


def test_unknown_kind():
    with pytest.raises(ValueError, match="'weather'.*light_color"):
        next(scenes("weather", 1))
