"""Single-image R2R denoising of an FMD image with a patch-adaptive Gabor frame.

The frame predictor and a monotone piecewise-linear shrinkage gain are fitted
to the noisy image alone. The clean reference is used only to report PSNR.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from fmd_frame import PatchAdaptiveGaborFrame
from gabor_frame_adaptive import canonical_dual_batch
from gabor_frame_base import image_to_patches, patches_to_image, psnr

CROP_SIZE = 48
CHUNK_SIZE = 512
LOWPASS_SCALE = 0.60
TRAINING_RIDGE = 1e-4
OFFSET_WEIGHT = 1e-5
R2R_ALPHA = 0.5
R2R_SEED = 27182
SEED = 42
KNOTS = [0.0, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0]


def monotone_shrink(
    values: torch.Tensor,
    noise_std: torch.Tensor,
    grid_height: int,
    grid_width: int,
    window: int,
    knots: torch.Tensor,
    increment_logits: torch.Tensor,
    group_assignment: torch.Tensor,
) -> torch.Tensor:
    """Scale each coefficient by a monotone gain of its local normalized amplitude."""
    coefficient_maps = values.T.reshape(1, values.shape[1], grid_height, grid_width)
    local_power = F.avg_pool2d(
        coefficient_maps.square(), window, stride=1, padding=window // 2
    )
    noise_variance = noise_std.T.reshape(
        1, noise_std.shape[1], grid_height, grid_width
    ).square()
    normalized_amplitude = torch.sqrt(
        local_power / noise_variance.clamp_min(1e-16)
    )
    increments = F.softmax(increment_logits, dim=-1)
    group_knot_gains = torch.cat(
        (increments.new_zeros(increments.shape[0], 1), increments.cumsum(dim=-1)),
        dim=-1,
    )
    knot_gains = group_knot_gains[group_assignment]
    interval = torch.searchsorted(knots[1:-1], normalized_amplitude.detach())
    left_x = knots[interval]
    right_x = knots[interval + 1]
    fraction = ((normalized_amplitude - left_x) / (right_x - left_x)).clamp(0.0, 1.0)
    channel_index = torch.arange(
        values.shape[1], device=values.device
    ).view(1, -1, 1, 1).expand_as(interval)
    left_gain = knot_gains[channel_index, interval]
    right_gain = knot_gains[channel_index, interval + 1]
    gains = left_gain + fraction * (right_gain - left_gain)
    return (coefficient_maps * gains).reshape(values.shape[1], -1).T


def frequency_groups(model: PatchAdaptiveGaborFrame, group_count: int) -> torch.Tensor:
    """Assign the atoms to groups of similar initial frequency."""
    frequencies = 0.20 + 3.80 * torch.sigmoid(model.frequency_raw.detach())
    assignment = torch.empty(model.num_atoms, dtype=torch.long, device=frequencies.device)
    for index, group in enumerate(torch.tensor_split(torch.argsort(frequencies), group_count)):
        assignment[group] = index
    return assignment


def build_frame(
    model: PatchAdaptiveGaborFrame, patches: torch.Tensor, ridge: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the low-pass/zero-DC analysis frame, its canonical dual, and the offsets."""
    original_basis, offsets, zero_dc_gabors, _ = model(patches)
    analysis = torch.cat((original_basis[:, 1:2], zero_dc_gabors), dim=1)
    synthesis, _ = canonical_dual_batch(analysis, ridge)
    return analysis, synthesis, offsets


def denoise_crop(model, crop, sigma, patch_size, window, knots, logits, groups):
    patches = image_to_patches(crop, patch_size)
    analysis, synthesis, offsets = build_frame(model, patches, TRAINING_RIDGE)
    coefficients = torch.einsum("bkd,bd->bk", analysis, patches)
    retained_highpass = monotone_shrink(
        coefficients[:, 1:],
        sigma * analysis[:, 1:].norm(dim=-1),
        crop.shape[-2] - patch_size + 1,
        crop.shape[-1] - patch_size + 1,
        window, knots, logits, groups,
    )
    retained = torch.cat((coefficients[:, :1], retained_highpass), dim=1)
    reconstructed = torch.einsum("bk,bkd->bd", retained, synthesis)
    estimate = patches_to_image(reconstructed, crop.shape[-2], crop.shape[-1], patch_size)
    return estimate, offsets


@torch.no_grad()
def denoise_image(model, image, sigma, patch_size, window, knots, logits, groups):
    patches = image_to_patches(image, patch_size)
    coefficients, noise_std = [], []
    for start in range(0, patches.shape[0], CHUNK_SIZE):
        chunk = patches[start : start + CHUNK_SIZE]
        analysis, _, _ = build_frame(model, chunk, 0.0)
        coefficients.append(torch.einsum("bkd,bd->bk", analysis, chunk))
        noise_std.append(sigma * analysis[:, 1:].norm(dim=-1))
    retained = torch.cat(coefficients).clone()
    retained[:, 1:] = monotone_shrink(
        retained[:, 1:],
        torch.cat(noise_std),
        image.shape[-2] - patch_size + 1,
        image.shape[-1] - patch_size + 1,
        window, knots, logits, groups,
    )
    outputs = []
    for start in range(0, patches.shape[0], CHUNK_SIZE):
        chunk = patches[start : start + CHUNK_SIZE]
        _, synthesis, _ = build_frame(model, chunk, 0.0)
        outputs.append(torch.einsum(
            "bk,bkd->bd", retained[start : start + CHUNK_SIZE], synthesis))
    return patches_to_image(
        torch.cat(outputs).double(), image.shape[-2], image.shape[-1], patch_size)


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="clean image, used only to report PSNR")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--noise_scale", type=float, default=1.0)
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--num_atoms", type=int, default=128)
    parser.add_argument("--initial_width", type=float, default=0.8)
    parser.add_argument("--initial_frequency_spread", type=float, default=1.6)
    parser.add_argument("--group_count", type=int, default=32)
    parser.add_argument("--local_window", type=int, default=7)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--threshold_learning_rate", type=float, default=2e-3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(SEED)
    device = torch.device(args.device)

    # Noise level: MAD of the diagonal second difference of the noisy image.
    observed = load_gray(args.noisy)
    diagonal = (observed[1:, 1:] - observed[:-1, 1:] - observed[1:, :-1] + observed[:-1, :-1]) / 2
    sigma = args.noise_scale * max(
        float(np.median(np.abs(diagonal - np.median(diagonal))) / 0.67448975), 1e-5)
    noisy = torch.from_numpy(observed).to(device)[None, None]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = PatchAdaptiveGaborFrame(
        args.patch_size, args.num_atoms, LOWPASS_SCALE, None,
        atom_family="gabor",
        initial_width=args.initial_width,
        initial_frequency_spread=args.initial_frequency_spread,
    ).to(device)
    groups = frequency_groups(model, args.group_count)
    knots = torch.tensor(KNOTS, device=device)
    initial_gains = (
        (knots.square() - 2.0).clamp_min(0.0) / (knots.square() - 1.0).clamp_min(1e-6)
    ).clamp(0.0, 1.0)
    initial_gains[-1] = 1.0
    logits = nn.Parameter(
        torch.log(torch.diff(initial_gains).clamp_min(1e-4))
        .unsqueeze(0).repeat(args.group_count, 1))

    model_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam([
        {"params": model_parameters, "lr": args.learning_rate},
        {"params": [logits], "lr": args.threshold_learning_rate},
    ])
    generator = torch.Generator(device=device).manual_seed(R2R_SEED)
    max_top = noisy.shape[-2] - CROP_SIZE
    max_left = noisy.shape[-1] - CROP_SIZE
    input_sigma = sigma * math.sqrt(1.0 + R2R_ALPHA**2)

    for step in range(1, args.steps + 1):
        top = int(torch.randint(max_top + 1, (), generator=generator, device=device).item())
        left = int(torch.randint(max_left + 1, (), generator=generator, device=device).item())
        crop = noisy[:, :, top : top + CROP_SIZE, left : left + CROP_SIZE]
        epsilon = torch.randn(crop.shape, generator=generator, device=device)
        r2r_input = crop + R2R_ALPHA * sigma * epsilon
        r2r_target = crop - (sigma / R2R_ALPHA) * epsilon
        estimate, offsets = denoise_crop(
            model, r2r_input, input_sigma, args.patch_size, args.local_window,
            knots, logits, groups)
        r2r_loss = (estimate - r2r_target).square().mean()
        loss = r2r_loss + OFFSET_WEIGHT * offsets.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite R2R objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_parameters, 5.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step={step}/{args.steps} r2r={r2r_loss.item():.6e}", flush=True)

    model.eval()
    estimate = denoise_image(
        model, noisy, sigma, args.patch_size, args.local_window, knots, logits, groups)
    clean = torch.from_numpy(load_gray(args.reference)).to(device)[None, None]
    if clean.shape != noisy.shape:
        raise ValueError("Mismatched reference shape")
    metrics = {
        "sigma_used": sigma,
        "steps": args.steps,
        "noisy_psnr_db": psnr(clean.double(), noisy.double()),
        "psnr_db": psnr(clean.double(), estimate),
        "elapsed_seconds": time.monotonic() - started,
    }
    array = np.clip(estimate.squeeze().detach().cpu().numpy() * 255.0, 0, 255)
    Image.fromarray(array.round().astype(np.uint8)).save(args.out_dir / "denoised.png")
    np.save(args.out_dir / "prediction.npy", estimate.detach().cpu().squeeze().numpy())
    torch.save({"model": model.state_dict(), "spline_knots": knots.cpu(),
                "raw_spline_increments": logits.detach().cpu()},
               args.out_dir / "model.pt")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
