"""Single-image AWGN denoising with a shared elliptical Gabor frame.

The model uses a patch-conditioned
Gabor analysis frame, noise-normalized adaptive soft thresholds, and the
corresponding local canonical dual for synthesis.  Clean images are used only
to compute the reported metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch
from torch import nn
from torch.nn import functional as F


class SharedEllipseGaborFrame(nn.Module):
    """Centered Gabor atoms with one content-adaptive ellipse per patch."""

    def __init__(self, patch_size: int, num_atoms: int, lowpass_scale: float = 0.6,
                 initial_width: float = 0.8, initialization_seed: int = 42) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_atoms = num_atoms
        generator = torch.Generator().manual_seed(initialization_seed)
        self.angle_raw = nn.Parameter(torch.linspace(0, math.pi, num_atoms + 1)[:-1])
        initial_scales = torch.tensor([initial_width, max(0.11, 0.75 * initial_width)])
        fractions = (initial_scales - 0.10) / 0.90
        self.scale_raw = nn.Parameter(torch.logit(fractions))
        self.window_angle_raw = nn.Parameter(torch.zeros(()))
        self.frequency_raw = nn.Parameter(
            torch.randn(num_atoms, generator=generator) * 1.6)
        self.phase_raw = nn.Parameter(
            torch.linspace(0, 2 * math.pi, num_atoms + 1)[:-1])

        self.descriptor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        # Shared ellipse: two scales and one orientation.  Each atom predicts
        # its carrier orientation, frequency, and phase.
        self.offset_head = nn.Linear(64, 3 + 3 * num_atoms)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

        axis = torch.linspace(-1.0, 1.0, patch_size)
        vv, uu = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid", torch.stack((uu, vv), dim=-1).reshape(-1, 2))
        lowpass = torch.exp(
            -(uu.square() + vv.square()) / (2 * lowpass_scale**2)).reshape(1, -1)
        self.register_buffer("lowpass", lowpass / lowpass.norm(dim=1, keepdim=True))

    def atom_parameters(self, patches: torch.Tensor):
        context = self.descriptor(
            patches.reshape(-1, 1, self.patch_size, self.patch_size))
        predicted = torch.tanh(self.offset_head(context))
        shared_offsets = predicted[:, :3]
        atom_offsets = predicted[:, 3:].reshape(-1, self.num_atoms, 3)
        base_scales = 0.10 + 0.90 * torch.sigmoid(self.scale_raw)
        scales = base_scales[None] * torch.exp(0.35 * shared_offsets[:, :2])
        window_angle = self.window_angle_raw + (math.pi / 4) * shared_offsets[:, 2]
        angle = self.angle_raw[None] + (math.pi / 4) * atom_offsets[..., 0]
        base_frequency = 0.20 + 3.80 * torch.sigmoid(self.frequency_raw)
        frequency = (base_frequency[None] * torch.exp(
            0.30 * atom_offsets[..., 1])).clamp(0.15, 4.5)
        phase = self.phase_raw[None] + math.pi * atom_offsets[..., 2]
        offsets = torch.cat(
            (shared_offsets[:, None].expand(-1, self.num_atoms, -1), atom_offsets),
            dim=-1)
        return scales, window_angle, angle, frequency, phase, offsets

    def forward(self, patches: torch.Tensor):
        scales, beta, angle, frequency, phase, offsets = self.atom_parameters(patches)
        grid = self.grid.view(1, 1, -1, 2)
        cb, sb = torch.cos(beta)[:, None, None], torch.sin(beta)[:, None, None]
        axis1 = cb * grid[..., 0] + sb * grid[..., 1]
        axis2 = -sb * grid[..., 0] + cb * grid[..., 1]
        envelope = torch.exp(-0.5 * (
            axis1.square() / scales[:, 0, None, None].square()
            + axis2.square() / scales[:, 1, None, None].square()))
        carrier = (torch.cos(angle).unsqueeze(-1) * grid[..., 0]
                   + torch.sin(angle).unsqueeze(-1) * grid[..., 1])
        atoms = envelope * torch.cos(
            2 * math.pi * frequency.unsqueeze(-1) * carrier + phase.unsqueeze(-1))
        atoms = atoms / atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lowpass = self.lowpass.unsqueeze(0).expand(patches.shape[0], -1, -1)
        correction = atoms.sum(dim=-1, keepdim=True) / lowpass.sum(dim=-1, keepdim=True)
        zero_dc_atoms = atoms - correction * lowpass
        analysis = torch.cat((lowpass, zero_dc_atoms), dim=1)
        return analysis, offsets


def canonical_dual(analysis: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    operator = analysis.transpose(1, 2) @ analysis
    identity = torch.eye(operator.shape[-1], device=operator.device,
                         dtype=operator.dtype).unsqueeze(0)
    dual = torch.linalg.solve(
        operator + ridge * identity, analysis.transpose(1, 2)).transpose(1, 2)
    return dual, operator


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.1 * self.body(value)


class MultiscaleThresholdPredictor(nn.Module):
    """Predict nonnegative thresholds from the normalized coefficient field."""

    def __init__(self, num_atoms: int, width: int) -> None:
        super().__init__()
        channels = 3 * num_atoms
        self.num_atoms = num_atoms
        self.entry = nn.Conv2d(channels, width, 1)
        self.fine = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.down = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)
        self.coarse = nn.Sequential(
            ResidualBlock(2 * width), ResidualBlock(2 * width))
        self.merge = nn.Conv2d(3 * width, width, 1)
        self.exit = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.exit.weight)
        nn.init.constant_(self.exit.bias, math.log(math.expm1(1.0)))

    def forward(self, normalized: torch.Tensor, gh: int, gw: int):
        field = normalized.permute(1, 2, 0).reshape(
            1, 3 * self.num_atoms, gh, gw)
        fine = self.fine(F.silu(self.entry(field)))
        coarse = self.coarse(F.silu(self.down(fine)))
        coarse = F.interpolate(
            coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        fused = F.silu(self.merge(torch.cat((fine, coarse), dim=1)))
        tau = F.softplus(self.exit(fused))
        tau = tau.reshape(3, self.num_atoms, gh * gw).permute(2, 0, 1)
        return tau, None


class AWGNGaborCanvas(nn.Module):
    def __init__(self, num_atoms: int = 96, patch_size: int = 8,
                 threshold_width: int = 48) -> None:
        super().__init__()
        self.num_atoms = num_atoms
        self.patch_size = patch_size
        self.frame = SharedEllipseGaborFrame(patch_size, num_atoms)
        self.threshold = MultiscaleThresholdPredictor(num_atoms, threshold_width)
        self.register_buffer("opponent", torch.tensor([
            [1 / math.sqrt(3)] * 3,
            [1 / math.sqrt(2), -1 / math.sqrt(2), 0],
            [1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6)],
        ]))

    def _patches(self, image: torch.Tensor):
        # For an even patch size, asymmetric reflection padding keeps one
        # patch centered at every output pixel.
        before = (self.patch_size - 1) // 2
        after = self.patch_size - 1 - before
        padded = F.pad(image.float(), (before, after, before, after), mode="reflect")
        height, width = image.shape[-2:]
        patches = F.unfold(padded, self.patch_size).squeeze(0).T
        return (patches.reshape(-1, 3, self.patch_size**2), height, width,
                padded.shape[-2:], before)

    def forward(self, image: torch.Tensor, sigma: float, ridge: float = 1e-4,
                chunk_size: int = 512, compute_spectrum: bool = False):
        if image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("Expected one RGB image")
        patches, gh, gw, padded_shape, crop_start = self._patches(image)
        luminance = patches.mean(dim=1)
        coefficients, standard_deviations, offsets = [], [], []
        for start in range(0, patches.shape[0], chunk_size):
            stop = min(start + chunk_size, patches.shape[0])
            analysis, patch_offsets = self.frame(luminance[start:stop])
            coefficients.append(torch.einsum(
                "lkd,lcd->lck", analysis, patches[start:stop]))
            standard_deviations.append(
                sigma * analysis[:, 1:].norm(dim=-1))
            offsets.append(patch_offsets)
        coefficient = torch.cat(coefficients)
        coefficient_std = torch.cat(standard_deviations)
        opponent_coefficient = torch.einsum("oc,lck->lok", self.opponent, coefficient)
        detail = opponent_coefficient[:, :, 1:]
        normalized = detail / coefficient_std[:, None].clamp_min(1e-8)
        tau, _ = self.threshold(normalized, gh, gw)
        retained_normalized = normalized.sign() * F.relu(normalized.abs() - tau)
        retained_opponent_detail = retained_normalized * coefficient_std[:, None]
        retained_opponent = torch.cat(
            (opponent_coefficient[:, :, :1], retained_opponent_detail), dim=-1)
        retained = torch.einsum("co,lok->lck", self.opponent.T, retained_opponent)

        reconstructed = []
        min_lower = None
        max_upper = None
        for start in range(0, patches.shape[0], chunk_size):
            stop = min(start + chunk_size, patches.shape[0])
            analysis, _ = self.frame(luminance[start:stop])
            dual, operator = canonical_dual(analysis, ridge)
            reconstructed.append(torch.einsum(
                "lck,lkd->lcd", retained[start:stop], dual))
            if compute_spectrum:
                eigenvalues = torch.linalg.eigvalsh(operator.double())
                lower = float(eigenvalues[:, 0].min().item())
                upper = float(eigenvalues[:, -1].max().item())
                min_lower = lower if min_lower is None else min(min_lower, lower)
                max_upper = upper if max_upper is None else max(max_upper, upper)
        reconstructed = torch.cat(reconstructed)
        columns = reconstructed.permute(1, 2, 0).reshape(
            1, 3 * self.patch_size**2, -1)
        summed = F.fold(columns, padded_shape, self.patch_size)
        weights = F.fold(torch.ones_like(columns), padded_shape, self.patch_size)
        padded_estimate = summed / weights.clamp_min(1e-12)
        estimate = padded_estimate[..., crop_start:crop_start + gh,
                                   crop_start:crop_start + gw]
        diagnostics = {
            "offset_penalty": torch.cat(offsets).square().mean(),
            "threshold_mean": tau.mean(),
            "threshold_min": tau.min(),
            "threshold_max": tau.max(),
            "retained_fraction": (retained_normalized.abs() > 1e-8).float().mean(),
            "frame_lower_min": min_lower,
            "frame_upper_max": max_upper,
        }
        return estimate, diagnostics


def score(clean: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    estimate = estimate.clip(0, 1)
    mse = np.mean((clean.astype(np.float64) - estimate.astype(np.float64)) ** 2)
    return {
        "psnr": -10 * math.log10(max(mse, 1e-30)),
        "ssim": float(structural_similarity(
            clean, estimate, channel_axis=-1, data_range=1.0)),
    }


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(parameter.numel() for parameter in model.parameters()
                         if parameter.requires_grad),
        "frame": sum(parameter.numel() for parameter in model.frame.parameters()),
        "threshold": sum(parameter.numel() for parameter in model.threshold.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigma8", type=int, required=True)
    parser.add_argument("--dataset", default="Kodak24")
    parser.add_argument("--image-index", type=int, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--num-atoms", type=int, default=96)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--threshold-width", type=int, default=48)
    parser.add_argument("--crop-size", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--r2r-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--r2r-seed", type=int, default=27182)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    clean = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32) / 255
    sigma = args.sigma8 / 255
    noise = np.stack([
        np.random.RandomState(2009 + 1000 * args.image_index + 100 * channel)
        .normal(0, sigma, clean.shape[:2]).astype(np.float32)
        for channel in range(3)
    ], axis=-1)
    noisy = torch.from_numpy((clean + noise).transpose(2, 0, 1)[None]).to(device)
    model = AWGNGaborCanvas(
        args.num_atoms, args.patch_size, args.threshold_width).to(device)
    groups = [{"params": model.frame.parameters(), "lr": 2e-5},
              {"params": model.threshold.parameters(), "lr": 2e-3}]
    optimizer = torch.optim.Adam(groups)
    generator = torch.Generator(device=device).manual_seed(args.r2r_seed)
    sigma_input = sigma * math.sqrt(1 + args.r2r_alpha**2)
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        top = int(torch.randint(noisy.shape[-2] - args.crop_size + 1, (),
                                generator=generator, device=device).item())
        left = int(torch.randint(noisy.shape[-1] - args.crop_size + 1, (),
                                 generator=generator, device=device).item())
        crop = noisy[:, :, top:top + args.crop_size, left:left + args.crop_size]
        epsilon = torch.randn(crop.shape, generator=generator, device=device)
        input_crop = crop + args.r2r_alpha * sigma * epsilon
        target_crop = crop - sigma / args.r2r_alpha * epsilon
        estimate, diagnostics = model(
            input_crop, sigma_input, ridge=1e-4, chunk_size=args.chunk_size)
        r2r_loss = (estimate - target_crop).square().mean()
        loss = r2r_loss + 1e-5 * diagnostics["offset_penalty"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite R2R loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.frame.parameters(), 5.0,
                                       error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            row = {
                "step": step,
                "r2r": float(r2r_loss.item()),
                "tau_mean": float(diagnostics["threshold_mean"].item()),
                "retained_fraction": float(diagnostics["retained_fraction"].item()),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    with torch.no_grad():
        final, diagnostics = model(noisy, sigma, ridge=0.0,
                                   chunk_size=args.chunk_size)
    prediction = final.squeeze(0).permute(1, 2, 0).cpu().numpy()
    np.save(args.out / "prediction.npy", prediction)
    torch.save({"model": model.state_dict(), "arguments": vars(args)},
               args.out / "model.pt")
    result = {
        "dataset": args.dataset,
        "image_index": args.image_index,
        "sigma8": args.sigma8,
        "mechanism": "shared elliptical Gabor frame + normalized soft threshold + canonical dual",
        "steps": args.steps,
        "num_atoms": args.num_atoms,
        "patch_size": args.patch_size,
        "threshold_width": args.threshold_width,
        "r2r_alpha": args.r2r_alpha,
        "noise_seeds": [2009 + 1000 * args.image_index + 100 * channel
                        for channel in range(3)],
        "parameters": parameter_counts(model),
        "score": score(clean, prediction),
        "diagnostics": {
            key: (float(value.item()) if torch.is_tensor(value) else value)
            for key, value in diagnostics.items()
        },
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
