"""The command bfp-download."""
import argparse
import hashlib
import os
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from .encoders.images import r3m_path

HUB = "RoboWonsuhk/bilinear-flow-policy"  # on the Hugging Face Hub: a dataset, and a model with the same name
PACKED = ".images.npz"
R3M = {  # weights published by the authors of R3M: id on Google Drive, SHA-256
    "resnet18": ("1A1ic-p4KtYlKXdXHcV2QV0cUzI4kn0u-",
                 "b4dd6f407416889b864c70af974f416daacae0dd360334b5045861120ae336d2"),
    "resnet34": ("15bXD3QRhspIRacOKyWPw5y2HpoWUCEnE",
                 "760a9109594285b244742f629661ed51e70e1f7f6baa000659478399ea18b3c1"),
}


def download_r3m():
    import gdown
    for name, (drive_id, sha256) in R3M.items():
        file = r3m_path(name)
        if not file.exists():
            part = file.with_name(file.name + ".part")
            part.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(id=drive_id, output=str(part))
            check(part, sha256)
            part.replace(file)
        print(f"{name}: {file}")


def check(file, sha256):
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{file} is not the expected file. Delete it and try again")


def download_data(tasks, images=False):
    """To data/<task>/. Images only on request: they are large, and training mostly needs their features only."""
    here = [f"{file.parent.name}/{file.stem}{PACKED}" for file in Path("data").glob("*/demos*.npy")]
    fetch("dataset", "data", [f"{task}/*" for task in tasks], here if images else [f"*{PACKED}"])
    for task in tasks:
        for file in sorted(Path("data", task).glob(f"*{PACKED}")):
            print(unpack(file))


def fetch(kind, folder, patterns, ignore=()):
    """The files on the Hugging Face Hub whose path matches a pattern. Files that are there are not loaded again."""
    from huggingface_hub import snapshot_download
    snapshot_download(HUB, repo_type=kind, local_dir=folder, allow_patterns=patterns, ignore_patterns=list(ignore))
    files = [file.relative_to(folder).as_posix() for file in Path(folder).rglob("*") if file.is_file()]
    for pattern in patterns:
        if not any(fnmatch(file, pattern) for file in files):
            page = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{HUB}"
            raise ValueError(f"there are no files {pattern} on {page}")


def unpack(file):
    """<name>.images.npz -> <name>.npy, which can be read image by image. The packed file is deleted.

    The images are in parts "0", "1", ... The first image of a part is complete, the others are the change (modulo 256)
    from the image before. Most of a picture stays the same, so this needs a tenth of the space and loses nothing.
    """
    target = file.with_name(file.name[:-len(PACKED)] + ".npy")
    partial = target.with_suffix(f".{os.getpid()}.npy")
    with np.load(file) as parts:
        names = [str(i) for i in range(len(parts.files))]
        first, last = parts[names[0]], parts[names[-1]]
        size = len(first) * (len(names) - 1) + len(last)
        images = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(size, *first.shape[1:]))
        for i, name in enumerate(names):
            part = parts[name]
            images[i * len(first):][:len(part)] = np.cumsum(part, axis=0, dtype=np.uint8)
        images.flush()
    partial.replace(target)
    file.unlink()
    return target


def main():
    parser = argparse.ArgumentParser(description="Downloads files that are not part of this repository.")
    commands = parser.add_subparsers(dest="what", required=True)
    commands.add_parser("r3m", help="the pretrained image encoder, to ~/.r3m or $BFP_PRETRAINED")
    data = commands.add_parser("data", help="demonstrations and test episodes, to data/")
    data.add_argument("tasks", nargs="+", help="for example push_cube_d1")
    data.add_argument("--images", action="store_true", help="also the images of the demonstrations")
    checkpoints = commands.add_parser("checkpoints", help="policies of the paper, to checkpoints/")
    checkpoints.add_argument("names", nargs="+", help="beginning of the names, for example push_cube_d1/state/bfp")
    options = parser.parse_args()
    if options.what == "r3m":
        download_r3m()
    elif options.what == "data":
        download_data(options.tasks, options.images)
    else:
        fetch("model", "checkpoints", [f"{name}*" for name in options.names])
