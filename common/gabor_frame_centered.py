"""Centered, shared-sigma patch Gabor frame and finite canonical dual."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_for_patches(x: torch.Tensor, patch: int, stride: int) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = x.shape[-2:]
    padded_height = max(patch, math.ceil((height - patch) / stride) * stride + patch)
    padded_width = max(patch, math.ceil((width - patch) / stride) * stride + patch)
    padding = (0, padded_width - width, 0, padded_height - height)
    return F.pad(x, padding, mode="reflect"), (padded_height, padded_width)


def unfold(x: torch.Tensor, patch: int, stride: int) -> tuple[torch.Tensor, tuple[int, int]]:
    padded, padded_size = pad_for_patches(x, patch, stride)
    columns = F.unfold(padded, patch, stride=stride).squeeze(0).T
    return columns.reshape(-1, x.shape[1], patch * patch), padded_size


def fold(
    patches: torch.Tensor,
    padded_size: tuple[int, int],
    output_size: tuple[int, int],
    patch: int,
    stride: int,
) -> torch.Tensor:
    columns = patches.reshape(patches.shape[0], -1).T.unsqueeze(0)
    numerator = F.fold(columns, padded_size, patch, stride=stride)
    denominator = F.fold(torch.ones_like(columns), padded_size, patch, stride=stride)
    return (numerator / denominator.clamp_min(1e-8))[..., : output_size[0], : output_size[1]]


class AdaptiveGaborFrame(nn.Module):
    """One fixed center and one adaptive sigma per patch for all detail atoms."""

    def __init__(
        self,
        patch: int,
        atoms: int,
        seed: int,
        atom_family: str = "gabor",
    ) -> None:
        super().__init__()
        if atom_family not in {"gabor", "gaussian"}:
            raise ValueError(f"Unsupported atom family: {atom_family}")
        self.patch = patch
        self.atoms = atoms
        self.atom_family = atom_family
        generator = torch.Generator().manual_seed(seed)
        self.angle_raw = nn.Parameter(torch.linspace(0, math.pi, atoms + 1)[:-1])
        self.sigma_raw = nn.Parameter(torch.tensor(0.2))
        self.frequency_raw = nn.Parameter(torch.randn(atoms, generator=generator) * 0.8)
        self.phase_raw = nn.Parameter(torch.linspace(0, 2 * math.pi, atoms + 1)[:-1])

        self.descriptor = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.offset_head = nn.Linear(48, atoms * 3)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        self.sigma_head = nn.Linear(48, 1)
        nn.init.zeros_(self.sigma_head.weight)
        nn.init.zeros_(self.sigma_head.bias)

        coordinates = torch.linspace(-1.0, 1.0, patch)
        vv, uu = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("grid", torch.stack((uu, vv), dim=-1).reshape(-1, 2))
        constant = torch.ones(1, patch * patch)
        lowpass = torch.exp(-(uu.square() + vv.square()) / (2.0 * 0.60**2)).reshape(1, -1)
        self.register_buffer("constant", constant / constant.norm(dim=-1, keepdim=True))
        self.register_buffer("lowpass", lowpass / lowpass.norm(dim=-1, keepdim=True))

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        context_values: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor_values = values if context_values is None else context_values
        descriptor_mask = mask if context_mask is None else context_mask
        context_size = int(math.sqrt(descriptor_values.shape[-1]))
        luminance = (
            0.299 * descriptor_values[:, 0]
            + 0.587 * descriptor_values[:, 1]
            + 0.114 * descriptor_values[:, 2]
        )
        context = torch.stack((luminance * descriptor_mask, descriptor_mask), dim=1)
        features = self.descriptor(context.reshape(-1, 2, context_size, context_size))
        offsets = torch.tanh(self.offset_head(features).reshape(-1, self.atoms, 3))
        sigma_offset = torch.tanh(self.sigma_head(features))

        angle = self.angle_raw.unsqueeze(0) + (math.pi / 4.0) * offsets[..., 0]
        sigma = (0.10 + 0.90 * torch.sigmoid(self.sigma_raw)) * torch.exp(0.30 * sigma_offset)
        frequency = (0.20 + 3.80 * torch.sigmoid(self.frequency_raw)).unsqueeze(0)
        frequency = (frequency * torch.exp(0.25 * offsets[..., 1])).clamp(0.15, 4.5)
        phase = self.phase_raw.unsqueeze(0) + math.pi * offsets[..., 2]

        shifted = self.grid.view(1, 1, -1, 2)
        cosine, sine = torch.cos(angle).unsqueeze(-1), torch.sin(angle).unsqueeze(-1)
        z1 = cosine * shifted[..., 0] + sine * shifted[..., 1]
        z2 = -sine * shifted[..., 0] + cosine * shifted[..., 1]
        envelope = torch.exp(-0.5 * (z1.square() + z2.square()) / sigma[:, None, :].square())
        detail_atoms = envelope
        if self.atom_family == "gabor":
            detail_atoms = detail_atoms * torch.cos(
                2.0 * math.pi * frequency.unsqueeze(-1) * z1 + phase.unsqueeze(-1)
            )
        detail_atoms = detail_atoms / detail_atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        constant = self.constant.unsqueeze(0).expand(values.shape[0], -1, -1)
        lowpass = self.lowpass.unsqueeze(0).expand(values.shape[0], -1, -1)
        return torch.cat((constant, lowpass, detail_atoms), dim=1), torch.cat(
            (offsets.reshape(values.shape[0], -1), sigma_offset), dim=1
        )


def metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    from skimage.metrics import structural_similarity

    mse = float(np.mean((reference - estimate) ** 2))
    return {
        "psnr_rgb": -10.0 * math.log10(max(mse, 1e-16)),
        "ssim_rgb": float(structural_similarity(reference, estimate, channel_axis=2, data_range=1.0)),
    }


def save_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)).save(path)
