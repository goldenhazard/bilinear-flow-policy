"""Networks that turn camera images, bytes in the shape (B, H, W, 3), into features (B, output_dim)."""
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

SIZE = 224  # height and width of the images that the pretrained networks were trained on


def pixels(images):
    """Bytes (B, H, W, 3) -> numbers from 0 to 1 (B, 3, H, W)."""
    if images.dtype != torch.uint8:
        raise TypeError(f"images must have pixel values from 0 to 255 as uint8, not {images.dtype}")
    return images.permute(0, 3, 1, 2).float() / 255.0


class ResNet(nn.Module):
    """A ResNet without its last layer.

    weights: "r3m" for the weights of R3M (https://github.com/facebookresearch/r3m), None for random ones.
    crop: enlarge the image a little and cut off its border, as usual for ImageNet, instead of using all of it.
    """

    def __init__(self, name="resnet34", weights="r3m", crop=True):
        super().__init__()
        self.convnet = getattr(torchvision.models, name)(weights=None)
        self.output_dim = self.convnet.fc.in_features
        self.convnet.fc = nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.resize = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(SIZE)] if crop else
                                [T.Resize((SIZE, SIZE), antialias=True)])
        self.name = f"{weights or 'random'}_{name}" + ("" if crop else "_uncropped")  # names the cached features
        if weights == "r3m":
            start = "module.convnet."
            saved = torch.load(r3m_file(name), map_location="cpu")["r3m"]
            self.convnet.load_state_dict({k[len(start):]: v for k, v in saved.items() if k.startswith(start)})
        elif weights is not None:
            raise ValueError(f"unknown weights: {weights}")

    def forward(self, images):
        # R3M's own code takes pixel values up to 255. The two factors cancel, but they decide the last digit.
        x = self.resize(pixels(images).contiguous()) * 255.0 / 255.0
        return self.convnet((x.contiguous(memory_format=torch.channels_last) - self.mean) / self.std)


def r3m_path(name):
    folder = Path(os.environ.get("BFP_PRETRAINED", Path.home() / ".r3m"))
    return folder / f"r3m_{name.replace('resnet', '')}" / "model.pt"


def r3m_file(name):
    file = r3m_path(name)
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing. Get it with: bfp-download r3m")
    return file


class TimmModel(nn.Module):
    """A pretrained network of the timm library, for example DINOv3 (vit_base_patch16_dinov3)."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        import timm
        self.model = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.output_dim, self.name = self.model.num_features, name
        config = timm.data.resolve_data_config(self.model.pretrained_cfg)
        self.transform = timm.data.create_transform(**config, is_training=False)

    def forward(self, images):
        return self.model(self.transform(pixels(images).contiguous()).contiguous(memory_format=torch.channels_last))
