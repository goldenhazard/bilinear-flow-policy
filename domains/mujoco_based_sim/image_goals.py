"""Goals given as images (Tables 15 and 16): the policy sees features of the last image of an expert's demonstration.

    python -m domains.mujoco_based_sim.image_goals push_cube_d1 r3m

reads data/<task>/goal_images.npz with the images `demos` (one for each demonstration for the training), `in_dist` and
`ood` (one for each test episode), and writes their features to data/<task>/goal_<network>.npz. A policy gets them with
data.goal_features=<file>.
"""
import sys

import numpy as np
import torch
import torchvision.transforms as T

from bfp.data.features import encode
from bfp.encoders import ResNet, TimmModel


def goal_network(name):
    """Like the networks for observations, but they see the whole image, because the goal may be close to its border."""
    if name == "r3m":
        return ResNet("resnet18", crop=False).eval()
    if name != "dino":
        raise ValueError(f"the network is r3m or dino, not {name}")
    network = TimmModel("vit_base_patch16_dinov3")
    *_, normalize = network.transform.transforms
    network.transform = T.Compose([T.Resize((224, 224), antialias=True), normalize])
    return network.eval()


def scale(features):
    """Centre the features, and divide all by the same number, so that they have variance 1 for the demonstrations."""
    features = {split: x.astype(np.float64) for split, x in features.items()}
    mean = features["demos"].mean(axis=0)
    std = np.sqrt((features["demos"] - mean).var() + 1e-8)
    return {split: ((x - mean) / std).astype(np.float32) for split, x in features.items()}


def main(task, name):
    network = goal_network(name).to("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(f"data/{task}/goal_images.npz") as images:
        features = {split: encode(network, images[split]) for split in images.files}
    np.savez(f"data/{task}/goal_{name}.npz", **scale(features))
    print(f"wrote data/{task}/goal_{name}.npz")


if __name__ == "__main__":
    main(*sys.argv[1:])
