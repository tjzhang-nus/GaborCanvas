#!/usr/bin/env python3
"""Set14 SR: Gabor analysis, dual synthesis, and LR-consistent fitting.

Every coefficient is an inner product with an actual Gabor analysis atom. The
frame is refreshed from the current image between outer iterations. No network
predicts or directly edits coefficients.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from sr_metrics import DATA, restore_rgb, rgb_to_y, score, tensor
from sr_ops import back_project, extract_patches, fold_patches, resize, save_image
from gabor_frame_adaptive import PatchAdaptiveGaborFrame, canonical_dual_batch

ROOT = Path(os.environ.get('GABORCANVAS_ROOT', Path(__file__).resolve().parents[1]))
CHECKPOINT = None
SCALE = 4
PATCH = 5
ATOMS = 96
STRIDE = 4
LOWPASS = 0.45
BP_STEPS = 12
BP_STEP = 0.45
INTERNAL_SCALE = 4


class BoundedFrame(PatchAdaptiveGaborFrame):
    """Gabor analysis atoms with a fixed center and shared bounded patch sigma."""

    def __init__(self, frozen):
        super().__init__(PATCH, ATOMS, LOWPASS, None, geometry='centered_shared_sigma')
        state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        self.load_state_dict({key.removeprefix('frame.'): value for key, value in state.items()
                              if key.startswith('frame.')})
        self.frozen = frozen
        for parameter in (self.angle_raw, self.frequency_raw, self.phase_raw):
            parameter.requires_grad_(False)
        if frozen:
            for parameter in self.parameters():
                parameter.requires_grad_(False)

    def forward(self, patches):
        batch = patches.shape[0]
        if self.frozen:
            offsets = patches.new_zeros(batch, ATOMS, 3)
            sigma = self.reference_sigma.expand(batch, 1, 1)
        else:
            context = self.descriptor(patches.reshape(-1, 1, PATCH, PATCH))
            offsets = torch.tanh(self.offset_head(context).reshape(-1, ATOMS, 3))
            sigma = self.reference_sigma * torch.exp(
                0.05 * torch.tanh(self.shared_sigma_raw + self.shared_sigma_head(context))
            ).reshape(-1, 1, 1)
        angle = self.angle_raw[None] + 0.04 * offsets[..., 0]
        base_frequency = 0.20 + 3.80 * torch.sigmoid(self.frequency_raw)
        frequency = base_frequency[None] + 0.02 * offsets[..., 1]
        phase = self.phase_raw[None] + 0.10 * offsets[..., 2]
        grid = self.grid.view(1, 1, PATCH * PATCH, 2)
        envelope = torch.exp(-0.5 * grid.square().sum(dim=-1) / sigma.square())
        direction = torch.cos(angle)[..., None] * grid[..., 0] + torch.sin(angle)[..., None] * grid[..., 1]
        raw = envelope * torch.cos(2 * math.pi * frequency[..., None] * direction + phase[..., None])
        raw = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lowpass = self.lowpass.expand(batch, -1, -1)
        correction = raw.sum(dim=-1, keepdim=True) / lowpass.sum(dim=-1, keepdim=True)
        zero_dc = raw - correction * lowpass
        synthesis_basis = torch.cat((self.constant.expand(batch, -1, -1), lowpass, raw), dim=1)
        return synthesis_basis, offsets, zero_dc, correction.squeeze(-1)


def padded(image, stride=None):
    if stride is None:
        stride = STRIDE
    h, w = image.shape[-2:]
    pb = (stride - (h - PATCH) % stride) % stride
    pr = (stride - (w - PATCH) % stride) % stride
    return torch.nn.functional.pad(image, (0, pr, 0, pb), mode='reflect'), (h, w)


def frame_cache(frame, reference, with_dual=False, chunk_size=None):
    if chunk_size is None:
        chunk_size = 32 if PATCH >= 10 else 512
    image_pad, shape = padded(reference, STRIDE)
    patches = extract_patches(image_pad, PATCH, STRIDE)
    analyses, duals = [], []
    smin = float('inf'); smax = 0.0; identity_error = 0.0
    sigma_min = float('inf'); sigma_max = 0.0
    with torch.no_grad():
        for start in range(0, len(patches), chunk_size):
            p = patches[start:start + chunk_size]
            basis, _, zero_dc, _ = frame(p)
            analysis = torch.cat((basis[:, 1:2], zero_dc), dim=1)
            analyses.append(analysis.detach())
            if with_dual:
                dual, _ = canonical_dual_batch(analysis, 0.0)
                duals.append(dual.detach())
                eye = torch.eye(PATCH * PATCH, device=p.device)
                identity_error = max(identity_error, float((analysis.transpose(1, 2) @ dual - eye).abs().max().item()))
            if start % (chunk_size * 20) == 0:
                operator = analysis.transpose(1, 2) @ analysis
                eigenvalues = torch.linalg.eigvalsh(operator.float())
                smin = min(smin, float(eigenvalues[:, 0].clamp_min(0).sqrt().min().item()))
                smax = max(smax, float(eigenvalues[:, -1].sqrt().max().item()))
            if not frame.frozen:
                context = frame.descriptor(p.reshape(-1, 1, PATCH, PATCH))
                # Same bounded formula as BoundedFrame.forward.
                sigma = frame.reference_sigma * torch.exp(
                    0.05 * torch.tanh(frame.shared_sigma_raw + frame.shared_sigma_head(context))
                )
                sigma_min = min(sigma_min, float(sigma.min().item()))
                sigma_max = max(sigma_max, float(sigma.max().item()))
    if frame.frozen:
        sigma_min = sigma_max = float(frame.reference_sigma.item())
    return {'analysis': torch.cat(analyses),
            'dual': torch.cat(duals) if with_dual else None,
            'padded_size': image_pad.shape[-2:], 'shape': shape,
            'smin': smin, 'smax': smax, 'identity_error': identity_error,
            'sigma_min': sigma_min, 'sigma_max': sigma_max}


def analyze(image, cache):
    image_pad, _ = padded(image, STRIDE)
    patches = extract_patches(image_pad, PATCH, STRIDE)
    return torch.einsum('bkd,bd->bk', cache['analysis'], patches)


def synthesize(coefficients, cache):
    patches = torch.einsum('bkd,bk->bd', cache['dual'], coefficients)
    image = fold_patches(patches, *cache['padded_size'], PATCH, STRIDE)
    h, w = cache['shape']
    return image[..., :h, :w]


def optimize(observation, initial, frame, strength, rounds=3, steps=40):
    current = initial.detach().clone()
    trace = []
    for outer in range(rounds):
        # The atom geometry is inferred from the latest HR estimate, then held
        # fixed during the inner image update. This avoids differentiating
        # through thousands of patchwise frame inverses in every pixel step.
        cache = frame_cache(frame, current)
        image = nn.Parameter(current.clone())
        optimizer = torch.optim.Adam([image], lr=0.003)
        for step in range(steps):
            measured = resize(image, observation.shape[-2:], True)
            c = analyze(image, cache)
            data = (measured - observation).square().mean()
            # Smooth analysis L1 prior on true Gabor inner products.  The
            # Gaussian low-pass coefficient is deliberately excluded.
            sparsity = torch.sqrt(c[:, 1:].square() + 1e-6).mean()
            anchor = (image - initial).square().mean()
            loss = data + strength * sparsity + 0.08 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                image.clamp_(0, 1)
            if step in (0, steps - 1):
                trace.append({'outer': outer + 1, 'step': step + 1,
                              'data': float(data.item()),
                              'gabor_analysis_sparsity': float(sparsity.item()),
                              'anchor': float(anchor.item()),
                              'sigma_min': cache['sigma_min'],
                              'sigma_max': cache['sigma_max']})
        current = image.detach().clone()
    cache = frame_cache(frame, current, with_dual=True)
    with torch.no_grad():
        final_coeff = analyze(current, cache)
        output = synthesize(final_coeff, cache).clamp(0, 1)
        identity = float((output - current).abs().max().item())
        measurement = float((resize(output, observation.shape[-2:], True) - observation).square().mean().sqrt().item())
    audit = {key: cache[key] for key in ('smin', 'smax', 'identity_error', 'sigma_min', 'sigma_max')}
    return output, trace, identity, measurement, audit


def main():
    global CHECKPOINT, SCALE, PATCH, ATOMS, STRIDE, LOWPASS, BP_STEPS, BP_STEP, INTERNAL_SCALE
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', type=int, choices=(2, 4), required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--mode', choices=('adaptive', 'frozen'), default='adaptive')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--steps_per_round', type=int, default=40)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out_dir', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device(args.device)
    SCALE = args.scale
    PATCH, ATOMS, STRIDE, LOWPASS, BP_STEPS, BP_STEP, INTERNAL_SCALE = {
        2: (12, 384, 8, 0.80, 6, 0.80, 2),
        4: (5, 96, 4, 0.45, 12, 0.45, 4),
    }[SCALE]
    data = DATA / 'Set14'
    CHECKPOINT = (args.checkpoint if args.checkpoint is not None else
                  ROOT / f'checkpoints/sr_x{SCALE}/{args.image}/model.pt')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    out = (args.out_dir if args.out_dir is not None else
           ROOT / 'outputs/sr_main' / f'x{SCALE}' / args.mode / args.image)
    out.mkdir(parents=True, exist_ok=True)
    low_pil = Image.open(data / f'LR_bicubic/X{SCALE}/{args.image}x{SCALE}.png').convert('RGB')
    low = torch.from_numpy(rgb_to_y(np.asarray(low_pil)))[None, None].to(device)
    base_pil = low_pil.resize((low_pil.width * SCALE, low_pil.height * SCALE), Image.Resampling.BICUBIC)
    base = torch.from_numpy(rgb_to_y(np.asarray(base_pil)))[None, None].to(device)
    h = low.shape[-2] // INTERNAL_SCALE * INTERNAL_SCALE
    w = low.shape[-1] // INTERNAL_SCALE * INTERNAL_SCALE
    internal_target = low[..., :h, :w]
    internal_low = resize(internal_target, (h // INTERNAL_SCALE, w // INTERNAL_SCALE), True)
    internal_base = resize(internal_low, (h, w), False)
    frame = BoundedFrame(args.mode == 'frozen').to(device).eval()
    internal_bp = back_project(internal_base.clone(), internal_low, BP_STEPS, BP_STEP).clamp(0, 1)
    row_start = int(h * 0.75)
    bp_val = float((internal_bp[..., row_start:, :] - internal_target[..., row_start:, :]).square().mean().item())
    scale_cache = frame_cache(frame, internal_bp)
    with torch.no_grad():
        c0 = analyze(internal_bp, scale_cache)
        prior_at_start = torch.sqrt(c0[:, 1:].square() + 1e-6).mean().item()
        data_at_start = (resize(internal_bp, internal_low.shape[-2:], True) - internal_low).square().mean().item()
    unit = max(data_at_start, 1e-6) / max(prior_at_start, 1e-8)
    candidates = []
    for multiplier in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0):
        strength = unit * multiplier
        estimate, trace, _, rmse, _ = optimize(
            internal_low, internal_bp, frame, strength, args.rounds, args.steps_per_round)
        val = float((estimate[..., row_start:, :] - internal_target[..., row_start:, :]).square().mean().item())
        item = {'strength': strength, 'multiplier': multiplier,
                'val_mse': val, 'measurement_rmse': rmse, 'trace': trace}
        candidates.append(item)
        print('INTERNAL', json.dumps(item), flush=True)
    chosen = min(candidates, key=lambda row: row['val_mse'])
    print('SELECTED', json.dumps(chosen), 'bp_val', bp_val, flush=True)

    bp = back_project(base.clone(), low, BP_STEPS, BP_STEP).clamp(0, 1)
    control, control_trace, _, control_rmse, _ = optimize(
        low, bp, frame, 0.0, args.rounds, args.steps_per_round)
    final, final_trace, identity, measurement, audit = optimize(
        low, bp, frame, chosen['strength'], args.rounds, args.steps_per_round)
    predictions = {'bicubic': base, 'bp_only': bp,
                   'observation_solver_only': control, 'gabor_analysis_dual_fit': final}
    for label, image in predictions.items():
        save_image(image, out / f'{label}_y.png')

    # HR enters only for scoring the already saved methods and selections.
    import lpips
    hr_rgb = np.asarray(Image.open(data / f'HR/{args.image}.png').convert('RGB'), dtype=np.uint8)
    hr_y = rgb_to_y(hr_rgb)
    metric = lpips.LPIPS(net='vgg').to(device).eval()
    results = []
    for label in predictions:
        path = out / f'{label}_y.png'
        pred_u8 = np.asarray(Image.open(path).convert('L'), dtype=np.uint8)
        psnr_y, ssim_y = score(hr_y, pred_u8.astype(np.float32) / 255, SCALE)
        pred_rgb = restore_rgb(low_pil, pred_u8)
        hh = min(hr_rgb.shape[0], pred_rgb.shape[0]); ww = min(hr_rgb.shape[1], pred_rgb.shape[1])
        with torch.no_grad():
            perceptual = float(metric(tensor(hr_rgb[:hh, :ww], device), tensor(pred_rgb[:hh, :ww], device)).item())
        results.append({'method': label, 'psnr_y': psnr_y, 'ssim_y': ssim_y,
                        'lpips_vgg': perceptual, 'path': str(path)})
        print('EVAL', json.dumps(results[-1]), flush=True)
    report = {'image': args.image, 'scale': SCALE, 'mode': args.mode,
              'data_root': str(data), 'checkpoint': str(CHECKPOINT),
              'patch_size': PATCH, 'num_atoms': ATOMS, 'stride': STRIDE,
              'lowpass_scale': LOWPASS, 'bp_steps': BP_STEPS,
              'bp_step': BP_STEP, 'internal_scale': INTERNAL_SCALE,
              'frame': 'fixed patch center; shared bounded sigma per patch; bounded local angle, frequency, phase',
              'coefficient_definition': 'c = <x_patch, Gabor analysis atom>; recomputed at every solver step',
              'synthesis_definition': 'overlap-added sum c_k * canonical dual atom_k',
              'coefficient_prior': 'smooth L1 sparsity on Gabor detail analysis inner products; low-pass excluded; no coefficient predictor',
              'atom_update': 'atom geometry refreshed from current image between outer rounds',
              'hr_use': 'evaluation only, after choice and predictions',
              'bp_val_mse': bp_val,
              'internal_data_at_start': data_at_start, 'internal_prior_at_start': prior_at_start,
              'strength_unit': unit, 'rounds': args.rounds,
              'steps_per_round': args.steps_per_round,
              'candidates': candidates, 'selected': chosen,
              'control_trace': control_trace, 'control_measurement_rmse': control_rmse,
              'final_trace': final_trace, 'final_identity_error': identity,
              'final_measurement_rmse': measurement,
              'frame_singular_min_sampled': audit['smin'],
              'frame_singular_max_sampled': audit['smax'],
              'frame_identity_error': audit['identity_error'],
              'sigma_min': audit['sigma_min'], 'sigma_max': audit['sigma_max'],
              'results': results}
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
