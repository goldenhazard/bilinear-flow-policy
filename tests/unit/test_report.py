"""The video and the map of an evaluation."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")
from bfp.rollout import save_map, save_video  # noqa: E402


def episode(goal, solved, length=None):
    result = {"obs": {"goal": np.array([goal, goal])}, "success": np.array([True, solved])}
    if length:
        result["video"] = np.stack([np.full((20, 20, 3), 10 * step, np.uint8) for step in range(length)])
    return result


def test_the_video_ends_with_the_success_of_each_episode(tmp_path):
    episodes = {"in_dist": [episode([0.0, 0, 0], True, 9), episode([0.0, 0, 0], False, 5)],
                "ood": [episode([0.0, 0, 0], False, 9), episode([0.0, 0, 0], True)]}  # the last one was not filmed
    save_video(tmp_path / "video.gif", episodes, size=40, every=4, milliseconds=50, hold=10)
    video = Image.open(tmp_path / "video.gif")
    assert video.n_frames == 3 and video.size == (6 + 2 * 46, 2 * 70)  # steps 0, 4 and 8

    def colors(frame):
        """At the border of the three episodes."""
        video.seek(frame)
        pixels = np.asarray(video.convert("RGB")).astype(int)
        return [pixels[y + 1, x + 20] for x, y in ((6, 24), (52, 24), (6, 94))]

    def is_green(color):
        return color[1] > color[0] + 50

    def is_red(color):
        return color[0] > color[1] + 50

    assert not any(is_green(c) or is_red(c) for c in colors(0))
    assert is_red(colors(1)[1]) and not is_green(colors(1)[0])  # the second one is over after 5 images
    first, second, third = colors(2)
    assert is_green(first) and is_red(second) and is_red(third)


@pytest.mark.parametrize("split, num_unseen, size", [("ood", 6, 3), ("ood", 2, 3), ("ood", 6, 1), ("other", 6, 3)])
def test_the_map(tmp_path, split, num_unseen, size):
    """Also with too few episodes for near, middle and far, goals with one number, and another name of a split."""
    random = np.random.default_rng(0)
    episodes = {"in_dist": [episode(random.normal(size=size), i > 0) for i in range(4)],
                split: [episode(5 + random.normal(size=size), i > 2) for i in range(num_unseen)]}
    save_map(tmp_path / "map.png", episodes, random.normal(size=(10, size)), "a title")
    assert len(np.unique(np.asarray(Image.open(tmp_path / "map.png").convert("RGB")).reshape(-1, 3), axis=0)) > 10
