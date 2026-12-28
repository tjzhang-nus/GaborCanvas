"""Patch-adaptive 2D Gabor frames and their canonical duals."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn



def centered_fourier_carriers(patch_size: int) -> list[tuple[float, float, float]]:
    """A real Fourier spanning set, expressed as centered Gabor carriers."""
    seen: set[tuple[int, int]] = set()
    carriers = []
    for ky in range(patch_size):
        for kx in range(patch_size):
            key = (kx, ky)
            if key == (0, 0) or key in seen:
                continue
            conjugate = ((-kx) % patch_size, (-ky) % patch_size)
            seen.update((key, conjugate))
            signed_x = kx if kx <= patch_size // 2 else kx - patch_size
            signed_y = ky if ky <= patch_size // 2 else ky - patch_size
            omega_x = signed_x * (patch_size - 1) / (2 * patch_size)
            omega_y = signed_y * (patch_size - 1) / (2 * patch_size)
            angle = math.atan2(omega_y, omega_x)
            frequency = math.hypot(omega_x, omega_y)
            phase = 2 * math.pi * (omega_x + omega_y)
            carriers.append((angle, frequency, phase))
            if key != conjugate:
                carriers.append((angle, frequency, phase - math.pi / 2))
    assert len(carriers) == patch_size**2 - 1
    return carriers


class PatchAdaptiveGaborFrame(nn.Module):
    def __init__(
        self,
        patch_size: int,
        num_atoms: int,
        lowpass_scale: float,
        shared_checkpoint: Path | None,
        initialization_seed: int = 42,
        atom_family: str = "gabor",
        geometry: str = "legacy",
    ) -> None:
        super().__init__()
        if atom_family not in {"gabor", "gaussian"}:
            raise ValueError("atom_family must be 'gabor' or 'gaussian'")
        centered_geometries = {"centered_shared_sigma", "centered_shared_ellipse"}
        if geometry not in {"legacy", *centered_geometries}:
            raise ValueError(
                "geometry must be 'legacy', 'centered_shared_sigma', or "
                "'centered_shared_ellipse'"
            )
        if geometry in centered_geometries and atom_family != "gabor":
            raise ValueError("centered geometries need oscillatory Gabor atoms to span a patch")
        if geometry in centered_geometries and shared_checkpoint is not None:
            raise ValueError("shared_checkpoint is unsupported for centered geometries")
        if geometry in centered_geometries and num_atoms < patch_size**2 - 1:
            raise ValueError("centered geometries need at least patch_size**2 - 1 atoms")
        self.patch_size = patch_size
        self.num_atoms = num_atoms
        self.atom_family = atom_family
        self.geometry = geometry
        if shared_checkpoint is not None:
            checkpoint = torch.load(
                shared_checkpoint, map_location="cpu", weights_only=True
            )["model"]
            center_raw = checkpoint["center_raw"].clone()
            angle_raw = checkpoint["angle_raw"].clone()
            scale_raw = checkpoint["scale_raw"].clone()
            frequency_raw = checkpoint["frequency_raw"].clone()
            phase_raw = checkpoint["phase_raw"].clone()
        else:
            generator = torch.Generator().manual_seed(initialization_seed)
            if geometry == "legacy" and atom_family == "gaussian":
                side = math.ceil(math.sqrt(min(num_atoms, patch_size**2)))
                axis = torch.linspace(-0.85, 0.85, side)
                vv, uu = torch.meshgrid(axis, axis, indexing="ij")
                centers = torch.stack((uu, vv), dim=-1).reshape(-1, 2)
                repeats = math.ceil(num_atoms / centers.shape[0])
                centers = centers.repeat(repeats, 1)[:num_atoms]
                center_raw = torch.atanh((centers / 0.95).clamp(-0.999, 0.999))

                level = torch.arange(num_atoms) // centers.shape[0]
                scale_x = 0.18 + 0.12 * (level % 3)
                scale_y = 0.30 - 0.06 * (level % 3)
                scales = torch.stack((scale_x, scale_y), dim=-1).clamp(0.11, 0.99)
                unit_scales = (scales - 0.10) / 0.90
                scale_raw = torch.logit(unit_scales.clamp(1e-4, 1.0 - 1e-4))
            elif geometry == "legacy":
                center_raw = torch.randn(num_atoms, 2, generator=generator) * 0.7
                scale_raw = torch.randn(num_atoms, 2, generator=generator) * 0.4
            angle_raw = torch.linspace(0, math.pi, num_atoms + 1)[:-1]
            frequency_raw = torch.randn(num_atoms, generator=generator) * 0.8
            phase_raw = torch.linspace(0, 2 * math.pi, num_atoms + 1)[:-1]
            if geometry in centered_geometries:
                for index, (angle, frequency, phase) in enumerate(
                    centered_fourier_carriers(patch_size)
                ):
                    angle_raw[index] = angle
                    frequency_raw[index] = torch.logit(
                        torch.tensor((frequency - 0.20) / 3.80).clamp(1e-5, 1.0 - 1e-5)
                    )
                    phase_raw[index] = phase
        if geometry == "legacy":
            self.center_raw = nn.Parameter(center_raw)
            self.scale_raw = nn.Parameter(scale_raw)
        elif geometry == "centered_shared_sigma":
            self.register_buffer("reference_sigma", torch.tensor(float(lowpass_scale)))
            self.shared_sigma_raw = nn.Parameter(torch.zeros(()))
            self.shared_sigma_head = nn.Linear(64, 1)
            nn.init.zeros_(self.shared_sigma_head.weight)
            nn.init.zeros_(self.shared_sigma_head.bias)
        else:
            self.register_buffer("reference_sigma", torch.tensor(float(lowpass_scale)))
            self.shared_log_scale_raw = nn.Parameter(torch.zeros(()))
            # A mild nonzero anisotropy makes the ellipse orientation identifiable
            # from the first update while remaining close to an isotropic envelope.
            self.shared_anisotropy_raw = nn.Parameter(torch.tensor(0.05))
            self.shared_ellipse_head = nn.Linear(64, 3)
            nn.init.zeros_(self.shared_ellipse_head.weight)
            nn.init.zeros_(self.shared_ellipse_head.bias)
        self.angle_raw = nn.Parameter(angle_raw)
        self.frequency_raw = nn.Parameter(frequency_raw)
        self.phase_raw = nn.Parameter(phase_raw)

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
        self.offset_head = nn.Linear(64, num_atoms * (7 if geometry == "legacy" else 3))
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

        grid = torch.linspace(-1.0, 1.0, patch_size)
        vv, uu = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("grid", torch.stack((uu, vv), dim=-1).reshape(-1, 2))
        lowpass = torch.exp(-(uu.square() + vv.square()) / (2.0 * lowpass_scale**2))
        lowpass = lowpass.reshape(1, -1)
        self.register_buffer("lowpass", lowpass / lowpass.norm(dim=1, keepdim=True))
        constant = torch.ones(1, patch_size**2)
        self.register_buffer("constant", constant / constant.norm(dim=1, keepdim=True))
        differences = torch.eye(patch_size**2)[:, :-1] - torch.eye(patch_size**2)[:, -1:]
        zero_mean_basis, _ = torch.linalg.qr(differences, mode="reduced")
        self.register_buffer("zero_mean_basis", zero_mean_basis)

    def forward(
        self, patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.descriptor(patches.reshape(-1, 1, self.patch_size, self.patch_size))
        if self.geometry in {"centered_shared_sigma", "centered_shared_ellipse"}:
            offsets = torch.tanh(self.offset_head(context).reshape(-1, self.num_atoms, 3))
            angle = self.angle_raw.unsqueeze(0) + (math.pi / 4.0) * offsets[..., 0]
            shifted = self.grid.view(1, 1, -1, 2)
            if self.geometry == "centered_shared_sigma":
                sigma = self.shared_sigma_from_context(context)
                envelope = torch.exp(
                    -0.5 * shifted.square().sum(dim=-1) / sigma.square()
                )
            else:
                scales, ellipse_angle = self.shared_ellipse_from_context(context)
                ellipse_cosine = torch.cos(ellipse_angle)
                ellipse_sine = torch.sin(ellipse_angle)
                ellipse_x = (
                    ellipse_cosine * shifted[..., 0]
                    + ellipse_sine * shifted[..., 1]
                )
                ellipse_y = (
                    -ellipse_sine * shifted[..., 0]
                    + ellipse_cosine * shifted[..., 1]
                )
                envelope = torch.exp(
                    -0.5
                    * (
                        ellipse_x.square() / scales[..., :1].square()
                        + ellipse_y.square() / scales[..., 1:].square()
                    )
                )
            frequency_offset = offsets[..., 1]
            phase_offset = offsets[..., 2]
        else:
            offsets = torch.tanh(self.offset_head(context).reshape(-1, self.num_atoms, 7))
            center = 0.95 * torch.tanh(self.center_raw).unsqueeze(0) + 0.20 * offsets[..., :2]
            center = center.clamp(-0.98, 0.98)
            angle = self.angle_raw.unsqueeze(0) + (math.pi / 4.0) * offsets[..., 2]
            base_scale = 0.10 + 0.90 * torch.sigmoid(self.scale_raw)
            scale = base_scale.unsqueeze(0) * torch.exp(0.35 * offsets[..., 3:5])
            shifted = self.grid.view(1, 1, -1, 2) - center.unsqueeze(2)
            frequency_offset = offsets[..., 5]
            phase_offset = offsets[..., 6]
        base_frequency = 0.20 + 3.80 * torch.sigmoid(self.frequency_raw)
        frequency = base_frequency.unsqueeze(0) * torch.exp(0.30 * frequency_offset)
        frequency = frequency.clamp(0.15, 4.5)
        phase = self.phase_raw.unsqueeze(0) + math.pi * phase_offset

        cosine = torch.cos(angle).unsqueeze(-1)
        sine = torch.sin(angle).unsqueeze(-1)
        z1 = cosine * shifted[..., 0] + sine * shifted[..., 1]
        if self.geometry == "legacy":
            z2 = -sine * shifted[..., 0] + cosine * shifted[..., 1]
            envelope = torch.exp(
                -0.5
                * (
                    z1.square() / scale[..., :1].square()
                    + z2.square() / scale[..., 1:].square()
                )
            )
        if self.atom_family == "gabor":
            raw_atoms = envelope * torch.cos(
                2.0 * math.pi * frequency.unsqueeze(-1) * z1 + phase.unsqueeze(-1)
            )
        else:
            raw_atoms = envelope
        raw_atoms = raw_atoms / raw_atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lowpass = self.lowpass.unsqueeze(0).expand(patches.shape[0], -1, -1)
        correction = raw_atoms.sum(dim=-1, keepdim=True) / lowpass.sum(dim=-1, keepdim=True)
        analysis_generators = raw_atoms - correction * lowpass
        constant = self.constant.unsqueeze(0).expand(patches.shape[0], -1, -1)
        synthesis_basis = torch.cat((constant, lowpass, raw_atoms), dim=1)
        return synthesis_basis, offsets, analysis_generators, correction.squeeze(-1)

    def shared_sigma_from_context(self, context: torch.Tensor) -> torch.Tensor:
        if self.geometry != "centered_shared_sigma":
            raise RuntimeError("shared sigma is only defined for centered_shared_sigma geometry")
        return (
            self.reference_sigma
            * torch.exp(
                0.10 * torch.tanh(self.shared_sigma_raw + self.shared_sigma_head(context))
            )
        ).reshape(-1, 1, 1)

    def shared_ellipse_from_context(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one positive anisotropic scale pair and angle per patch."""
        if self.geometry != "centered_shared_ellipse":
            raise RuntimeError(
                "shared ellipse is only defined for centered_shared_ellipse geometry"
            )
        adjustment = self.shared_ellipse_head(context)
        common_scale = self.reference_sigma * torch.exp(
            0.10 * torch.tanh(self.shared_log_scale_raw + adjustment[:, :1])
        )
        anisotropy = 0.35 * torch.tanh(
            self.shared_anisotropy_raw + adjustment[:, 1:2]
        )
        scales = common_scale * torch.cat(
            (torch.exp(anisotropy), torch.exp(-anisotropy)), dim=-1
        )
        angle = (math.pi / 2.0) * torch.tanh(adjustment[:, 2:3])
        return scales.reshape(-1, 1, 2), angle.reshape(-1, 1, 1)


def canonical_dual_batch(basis: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    frame_operator = basis.transpose(1, 2) @ basis
    identity = torch.eye(
        frame_operator.shape[-1], device=basis.device, dtype=basis.dtype
    ).unsqueeze(0)
    dual = torch.linalg.solve(frame_operator + ridge * identity, basis.transpose(1, 2)).transpose(1, 2)
    return dual, frame_operator
