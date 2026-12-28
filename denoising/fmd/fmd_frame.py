"""Patch-adaptive 2-D Gabor frame with a fixed center and one shared width.

Every atom in a patch uses the same isotropic Gaussian envelope.  The width is
learned from the noisy image through a global scalar and a patch-conditioned
network output.  Orientations, frequencies, and phases remain atom-specific.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn



class PatchAdaptiveGaborFrame(nn.Module):
    def __init__(
        self,
        patch_size: int,
        num_atoms: int,
        lowpass_scale: float,
        shared_checkpoint: Path | None,
        initialization_seed: int = 42,
        atom_family: str = "gabor",
        initial_width: float = 0.8,
        initial_frequency_spread: float = 1.6,
    ) -> None:
        super().__init__()
        if shared_checkpoint is not None:
            raise ValueError("The centered shared-width model cannot load an old atom checkpoint")
        if atom_family != "gabor":
            raise ValueError("This experiment uses real Gabor atoms")
        if not 0.10 < initial_width < 1.0:
            raise ValueError("initial_width must be inside (0.10, 1.0)")
        self.patch_size = patch_size
        self.num_atoms = num_atoms
        self.atom_family = atom_family

        generator = torch.Generator().manual_seed(initialization_seed)
        self.angle_raw = nn.Parameter(torch.linspace(0, math.pi, num_atoms + 1)[:-1])
        width_fraction = (initial_width - 0.10) / 0.90
        self.scale_raw = nn.Parameter(torch.logit(torch.tensor(width_fraction)))
        self.frequency_raw = nn.Parameter(
            torch.randn(num_atoms, generator=generator) * initial_frequency_spread
        )
        self.phase_raw = nn.Parameter(torch.linspace(0, 2 * math.pi, num_atoms + 1)[:-1])

        self.descriptor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # One patch-wide log-width offset, then angle/frequency/phase per atom.
        self.offset_head = nn.Linear(64, 1 + 3 * num_atoms)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

        axis = torch.linspace(-1.0, 1.0, patch_size)
        vv, uu = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid", torch.stack((uu, vv), dim=-1).reshape(-1, 2))
        lowpass = torch.exp(-(uu.square() + vv.square()) / (2.0 * lowpass_scale**2))
        lowpass = lowpass.reshape(1, -1)
        self.register_buffer("lowpass", lowpass / lowpass.norm(dim=1, keepdim=True))
        constant = torch.ones(1, patch_size**2)
        self.register_buffer("constant", constant / constant.norm(dim=1, keepdim=True))
        differences = torch.eye(patch_size**2)[:, :-1] - torch.eye(patch_size**2)[:, -1:]
        zero_mean_basis, _ = torch.linalg.qr(differences, mode="reduced")
        self.register_buffer("zero_mean_basis", zero_mean_basis)

    def atom_parameters(self, patches: torch.Tensor) -> tuple[torch.Tensor, ...]:
        context = self.descriptor(
            patches.reshape(-1, 1, self.patch_size, self.patch_size)
        )
        predicted = torch.tanh(self.offset_head(context))
        width_offset = predicted[:, :1]
        atom_offsets = predicted[:, 1:].reshape(-1, self.num_atoms, 3)
        base_width = 0.10 + 0.90 * torch.sigmoid(self.scale_raw)
        width = base_width * torch.exp(0.35 * width_offset)
        angle = self.angle_raw.unsqueeze(0) + (math.pi / 4.0) * atom_offsets[..., 0]
        base_frequency = 0.20 + 3.80 * torch.sigmoid(self.frequency_raw)
        frequency = (
            base_frequency.unsqueeze(0) * torch.exp(0.30 * atom_offsets[..., 1])
        ).clamp(0.15, 4.5)
        phase = self.phase_raw.unsqueeze(0) + math.pi * atom_offsets[..., 2]
        offsets = torch.cat(
            (width_offset.unsqueeze(-1).expand(-1, self.num_atoms, -1), atom_offsets),
            dim=-1,
        )
        return width, angle, frequency, phase, offsets

    def forward(
        self, patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        width, angle, frequency, phase, offsets = self.atom_parameters(patches)
        grid = self.grid.view(1, 1, -1, 2)
        cosine = torch.cos(angle).unsqueeze(-1)
        sine = torch.sin(angle).unsqueeze(-1)
        z1 = cosine * grid[..., 0] + sine * grid[..., 1]
        # The shared envelope is isotropic; orientation acts on the carrier.
        radius_squared = grid[..., 0].square() + grid[..., 1].square()
        envelope = torch.exp(-0.5 * radius_squared / width[:, :, None].square())
        raw_atoms = envelope * torch.cos(
            2.0 * math.pi * frequency.unsqueeze(-1) * z1 + phase.unsqueeze(-1)
        )
        raw_atoms = raw_atoms / raw_atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lowpass = self.lowpass.unsqueeze(0).expand(patches.shape[0], -1, -1)
        correction = raw_atoms.sum(dim=-1, keepdim=True) / lowpass.sum(
            dim=-1, keepdim=True
        )
        analysis_generators = raw_atoms - correction * lowpass
        constant = self.constant.unsqueeze(0).expand(patches.shape[0], -1, -1)
        synthesis_basis = torch.cat((constant, lowpass, raw_atoms), dim=1)
        return synthesis_basis, offsets, analysis_generators, correction.squeeze(-1)
