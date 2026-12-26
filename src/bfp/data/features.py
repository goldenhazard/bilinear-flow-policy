"""Features of the demonstrations' images. They are computed only once, because a pretrained network does not change."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch


def use_features(dataset, encoder, folder):
    """Replace the images of a dataset by their features. They are kept in `folder` for the next run."""
    if not encoder.frozen:
        raise ValueError("the image networks are being trained, so the features of the images change")
    for camera in encoder.cameras:
        model = encoder.image_models[camera]
        file = Path(folder) / f"{camera}_{model.name}_{fingerprint(model, dataset.image_ids[camera])}.npy"
        if not file.exists():
            if camera not in dataset.obs:
                raise FileNotFoundError(f"there are neither images of the camera {camera} nor their features, {file}")
            file.parent.mkdir(parents=True, exist_ok=True)
            partial = file.with_suffix(f".{os.getpid()}.npy")  # another run may look for the file at the same time
            np.save(partial, encode(model, dataset.obs[camera]))
            partial.rename(file)
        dataset.obs = {**dataset.obs, camera: np.load(file)}


@torch.no_grad()
def encode(model, images, batch_size=64):
    device = next(model.parameters()).device
    batches = (np.array(images[i:i + batch_size]) for i in range(0, len(images), batch_size))
    return np.concatenate([model(torch.from_numpy(batch).to(device)).cpu().numpy() for batch in batches])


def fingerprint(model, image_id):
    digest = hashlib.sha256(image_id.encode())
    for weights in model.state_dict().values():
        digest.update(weights.cpu().numpy())
    return digest.hexdigest()[:12]
