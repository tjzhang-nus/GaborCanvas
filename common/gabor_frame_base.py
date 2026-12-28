"""Patch extraction, overlap averaging and PSNR."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def image_to_patches(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    return F.unfold(image, kernel_size=patch_size, stride=1).squeeze(0).T


def patches_to_image(patches: torch.Tensor, height: int, width: int, patch_size: int) -> torch.Tensor:
    columns = patches.T.unsqueeze(0)
    image_sum = F.fold(columns, (height, width), kernel_size=patch_size, stride=1)
    weights = F.fold(torch.ones_like(columns), (height, width), kernel_size=patch_size, stride=1)
    return image_sum / weights.clamp_min(1e-12)


def psnr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    mse = (reference - estimate).square().mean().item()
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)
