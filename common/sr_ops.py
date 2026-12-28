"""Resizing, patch and back-projection helpers for super-resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F



def resize(image: torch.Tensor, size: tuple[int, int], antialias: bool) -> torch.Tensor:
    return F.interpolate(
        image,
        size=size,
        mode="bicubic",
        align_corners=False,
        antialias=antialias,
    )


def save_image(image: torch.Tensor, path: Path) -> None:
    array = (image.squeeze().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def extract_patches(image: torch.Tensor, patch_size: int, stride: int) -> torch.Tensor:
    return F.unfold(image, patch_size, stride=stride).squeeze(0).T


def fold_patches(
    patches: torch.Tensor,
    height: int,
    width: int,
    patch_size: int,
    stride: int,
) -> torch.Tensor:
    columns = patches.T.unsqueeze(0)
    summed = F.fold(columns, (height, width), patch_size, stride=stride)
    weights = F.fold(torch.ones_like(columns), (height, width), patch_size, stride=stride)
    return summed / weights.clamp_min(1e-8)


def back_project(
    estimate: torch.Tensor,
    observation: torch.Tensor,
    iterations: int,
    step: float,
) -> torch.Tensor:
    for _ in range(iterations):
        measured = resize(estimate, observation.shape[-2:], antialias=True)
        correction = resize(
            observation - measured, estimate.shape[-2:], antialias=False
        )
        estimate = estimate + step * correction
    return estimate
