"""Images as NumPy arrays."""
import hashlib

import numpy as np


def image_id(images, num_samples=64):
    """Depends on the number of images, on their size, and on some of the images."""
    digest = hashlib.sha256(str(images.shape).encode())
    for i in np.linspace(0, len(images) - 1, num_samples).astype(int):
        digest.update(np.ascontiguousarray(images[i]))
    return digest.hexdigest()


def shrink(images, size):
    """Shrink images (..., H, W, 3) of bytes to (..., size, size, 3)."""
    import cv2

    if images.shape[-3:-1] == (size, size):
        return images
    flat = images.reshape(-1, *images.shape[-3:])
    small = np.stack([cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) for image in flat])
    return small.reshape(*images.shape[:-3], size, size, 3)
