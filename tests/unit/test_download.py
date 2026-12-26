"""The downloads, without the internet."""
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from bfp import download


def test_download_keeps_only_the_expected_file(tmp_path, monkeypatch):
    content = {"id18": b"weights 18", "id34": b"weights 34"}
    asked = []

    def fetch(id, output):
        asked.append(id)
        Path(output).write_bytes(content[id])
    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=fetch))
    monkeypatch.setenv("BFP_PRETRAINED", str(tmp_path))
    monkeypatch.setattr(download, "R3M", {
        "resnet18": ("id18", hashlib.sha256(b"weights 18").hexdigest()),
        "resnet34": ("id34", hashlib.sha256(b"something else").hexdigest())})
    with pytest.raises(ValueError, match="not the expected file"):
        download.download_r3m()
    assert (tmp_path / "r3m_18" / "model.pt").read_bytes() == b"weights 18"
    assert not (tmp_path / "r3m_34" / "model.pt").exists()
    content["id34"] = b"something else"
    download.download_r3m()
    assert (tmp_path / "r3m_34" / "model.pt").read_bytes() == b"something else"
    assert asked == ["id18", "id34", "id34"]  # a file that is there is not downloaded again


def pack(images, file, size):
    parts = [images[i:i + size].copy() for i in range(0, len(images), size)]
    for part in parts:
        part[1:] -= part[:-1].copy()
    np.savez_compressed(file, **{str(i): part for i, part in enumerate(parts)})


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hub with the files of a folder, and the working folder of the user."""
    from fnmatch import fnmatch
    there, loaded = tmp_path / "hub", []

    def snapshot_download(repo, repo_type, local_dir, allow_patterns, ignore_patterns):
        for file in sorted((there / repo_type).rglob("*")):
            name = file.relative_to(there / repo_type).as_posix()
            if file.is_file() and any(fnmatch(name, x) for x in allow_patterns) \
                    and not any(fnmatch(name, x) for x in ignore_patterns):
                (Path(local_dir) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / name).write_bytes(file.read_bytes())
                loaded.append(name)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    return there, loaded


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["bfp-download", *arguments])
    download.main()


@pytest.mark.parametrize("num_images", [1, 4, 5, 12])
def test_download_of_data(hub, monkeypatch, num_images):
    there, loaded = hub
    images = np.random.default_rng(0).integers(0, 256, (num_images, 6, 5, 3), dtype=np.uint8)
    for task in ("push", "push_more"):
        (there / "dataset" / task / "features").mkdir(parents=True)
        (there / "dataset" / task / "demos.npz").write_bytes(b"demos")
        (there / "dataset" / task / "features" / "front.npy").write_bytes(b"features")
        pack(images, there / "dataset" / task / "demos_front.images.npz", 4)
    run(monkeypatch, "data", "push")
    assert loaded == ["push/demos.npz", "push/features/front.npy"]
    run(monkeypatch, "data", "push", "--images")
    got = np.load("data/push/demos_front.npy", mmap_mode="r")
    assert got.dtype == np.uint8 and np.array_equal(got, images)
    assert sorted(x.name for x in Path("data/push").iterdir()) == ["demos.npz", "demos_front.npy", "features"]
    loaded.clear()
    run(monkeypatch, "data", "push", "push_more", "--images")  # the images of the first task are there already
    assert [x for x in loaded if "images" in x] == ["push_more/demos_front.images.npz"]
    with pytest.raises(ValueError, match="no files pull"):
        run(monkeypatch, "data", "pull")


def test_download_of_checkpoints(hub, monkeypatch):
    there, loaded = hub
    for name in ("push/state/bfp_s0", "push/state/bfp_s1", "push/image/bfp_s0"):
        (there / "model" / name).parent.mkdir(parents=True, exist_ok=True)
        (there / "model" / f"{name}.safetensors").write_bytes(b"weights")
    run(monkeypatch, "checkpoints", "push/state")
    assert loaded == ["push/state/bfp_s0.safetensors", "push/state/bfp_s1.safetensors"]
    assert Path("checkpoints/push/state/bfp_s1.safetensors").read_bytes() == b"weights"
    with pytest.raises(ValueError, match="no files push/video"):
        run(monkeypatch, "checkpoints", "push/video")
