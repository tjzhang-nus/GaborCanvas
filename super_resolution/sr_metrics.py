"""Image helpers and metrics for the Set14 super-resolution experiments."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch


ROOT = Path(os.environ.get('GABORCANVAS_ROOT', Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get('GABORCANVAS_SET14_ROOT', ROOT / 'data'))


def rgb_to_y(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float32) / 255.0
    return 16.0 / 255.0 + (
        65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]
    ) / 255.0


def restore_rgb(lr_image: Image.Image, y_limited: np.ndarray) -> np.ndarray:
    bicubic_rgb = np.asarray(lr_image.resize((y_limited.shape[1], y_limited.shape[0]), Image.Resampling.BICUBIC), dtype=np.uint8)
    y_full = np.clip(np.rint((y_limited.astype(np.float32) - 16.0) * 255.0 / 219.0), 0, 255).astype(np.uint8)
    ycbcr = np.asarray(Image.fromarray(bicubic_rgb).convert('YCbCr'), dtype=np.uint8).copy()
    ycbcr[..., 0] = y_full
    return np.asarray(Image.fromarray(ycbcr, mode='YCbCr').convert('RGB'), dtype=np.uint8)


def tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float()[None].to(device) / 127.5 - 1.0


def score(reference_y: np.ndarray, prediction_y: np.ndarray, scale: int) -> tuple[float, float]:
    height = min(reference_y.shape[0], prediction_y.shape[0])
    width = min(reference_y.shape[1], prediction_y.shape[1])
    if min(height, width) <= 2 * scale:
        raise ValueError(f'Image too small at scale {scale}')
    hr = reference_y[:height, :width][scale:-scale, scale:-scale]
    pred = prediction_y[:height, :width][scale:-scale, scale:-scale]
    mse = np.mean((hr.astype(np.float64) - pred.astype(np.float64)) ** 2)
    return -10.0 * math.log10(max(mse, 1e-16)), float(structural_similarity(hr, pred, data_range=1.0))
