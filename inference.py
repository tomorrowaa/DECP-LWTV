"""Preprocessing and inference for the DECP-LWTV checkpoint."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import LightweightLLIE


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "DECP_LOLv1.pth"
DEVICE_CHOICES = ("auto", "cpu", "cuda")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    images = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"No supported images found in {directory}")
    return images


def read_image(path):
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def rgb_tensor(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(image_rgb).permute(2, 0, 1)


def preprocess(image_bgr):
    low = rgb_tensor(image_bgr)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    value = hsv[:, :, 2] / 255.0
    hsv[:, :, 2] = (1.0 - np.exp(-4.0 * value)) * 255.0
    hsv_rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    exposure = torch.from_numpy(hsv_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    contrast = rgb_tensor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

    return torch.cat((exposure, low, contrast), dim=0).unsqueeze(0)


def load_model(weights, requested_device):
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or --device auto.")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(requested_device)
    model = LightweightLLIE(in_channels=9, f1=32, num_blocks=3)
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), device


@torch.inference_mode()
def predict(model, image_bgr, device):
    inputs = preprocess(image_bgr).to(device)
    height, width = inputs.shape[-2:]
    pad_height, pad_width = (-height) % 16, (-width) % 16
    if pad_height or pad_width:
        mode = "reflect" if pad_height < height and pad_width < width else "replicate"
        inputs = F.pad(inputs, (0, pad_width, 0, pad_height), mode=mode)
    return model(inputs)[:, :, :height, :width]
