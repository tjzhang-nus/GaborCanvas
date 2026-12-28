#!/usr/bin/env python3
"""Per-image internal-pyramid training for the Gabor coefficient-prior SR solver.

The loss updates the atom network through a differentiable unroll of the
same observation/coefficient-prior image objective used at inference.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import sr_reconstruct as sr
from sr_ops import back_project, extract_patches, resize
from gabor_frame_adaptive import PatchAdaptiveGaborFrame


class TrainableFrame(sr.BoundedFrame):
    def __init__(self):
        PatchAdaptiveGaborFrame.__init__(
            self, sr.PATCH, sr.ATOMS, sr.LOWPASS, None,
            initialization_seed=42, geometry='centered_shared_sigma')
        self.frozen = False


def analysis_from_image(frame: TrainableFrame, image: torch.Tensor):
    padded, _ = sr.padded(image)
    patches = extract_patches(padded, sr.PATCH, sr.STRIDE)
    basis, offsets, zero_dc, _ = frame(patches)
    return torch.cat((basis[:, 1:2], zero_dc), dim=1), offsets


def analyze(image: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    padded, _ = sr.padded(image)
    patches = extract_patches(padded, sr.PATCH, sr.STRIDE)
    return torch.einsum('bkd,bd->bk', atoms, patches)


def make_pseudo_pair(target: torch.Tensor):
    size = (target.shape[-2] // sr.INTERNAL_SCALE, target.shape[-1] // sr.INTERNAL_SCALE)
    observation = resize(target, size, True)
    bicubic = resize(observation, target.shape[-2:], False)
    bp = back_project(bicubic, observation, sr.BP_STEPS, sr.BP_STEP).clamp(0, 1)
    return observation, bp


def unroll(
    frame: TrainableFrame,
    observation: torch.Tensor,
    initial: torch.Tensor,
    strength: float,
    rounds: int,
    steps: int,
    higher_order: bool,
):
    current = initial
    offsets_penalty = initial.new_zeros(())
    for outer in range(rounds):
        # Detach only the conditioning image. The atoms still depend on the
        # trainable network, and the pixel updates retain their meta-gradient.
        if higher_order:
            atoms, offsets = analysis_from_image(frame, current.detach())
        else:
            with torch.no_grad():
                atoms, offsets = analysis_from_image(frame, current.detach())
            atoms = atoms.detach()
        offsets_penalty = offsets_penalty + offsets.square().mean()
        first = torch.zeros_like(current)
        second = torch.zeros_like(current)
        for step in range(1, steps + 1):
            current = current.requires_grad_(True)
            coefficients = analyze(current, atoms)
            data = (resize(current, observation.shape[-2:], True) - observation).square().mean()
            sparsity = torch.sqrt(coefficients[:, 1:].square() + 1e-6).mean()
            anchor = (current - initial).square().mean()
            loss = data + strength * sparsity + 0.08 * anchor
            gradient = torch.autograd.grad(loss, current, create_graph=higher_order)[0]
            first = 0.9 * first + 0.1 * gradient
            second = 0.999 * second + 0.001 * gradient.square()
            corrected_first = first / (1 - 0.9 ** step)
            corrected_second = second / (1 - 0.999 ** step)
            # The higher-order derivative of sqrt(0) is undefined.  Keep the
            # differentiable unroll finite when a pixel has zero moment.
            current = (current - 0.003 * corrected_first / ((corrected_second + 1e-24).sqrt() + 1e-8)).clamp(0, 1)
            if not higher_order:
                current = current.detach()
    return current, offsets_penalty / rounds


def crop(image: torch.Tensor, size: int, generator: torch.Generator, lower: bool):
    height, width = image.shape[-2:]
    divider = (height * 3 // 4) // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
    lo = divider if lower else 0
    hi = height if lower else divider
    if hi - lo < size or width < size:
        raise ValueError(f'Cannot take {size} crop from {height}x{width}, lower={lower}')
    top = lo + int(torch.randint(hi - lo - size + 1, (1,), generator=generator).item())
    left = int(torch.randint(width - size + 1, (1,), generator=generator).item())
    return image[..., top:top + size, left:left + size]


def calibrate_strength(frame: TrainableFrame, observed: torch.Tensor, multiplier: float):
    h = observed.shape[-2] // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
    w = observed.shape[-1] // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
    target = observed[..., :h, :w]
    observation, bp = make_pseudo_pair(target)
    with torch.no_grad():
        atoms, _ = analysis_from_image(frame, bp)
        coefficients = analyze(bp, atoms)
        prior0 = torch.sqrt(coefficients[:, 1:].square() + 1e-6).mean().item()
        data0 = (resize(bp, observation.shape[-2:], True) - observation).square().mean().item()
    return multiplier * max(data0, 1e-6) / max(prior0, 1e-8)


def configure(scale: int):
    sr.SCALE = scale
    sr.PATCH, sr.ATOMS, sr.STRIDE, sr.LOWPASS, sr.BP_STEPS, sr.BP_STEP, sr.INTERNAL_SCALE = {
        2: (12, 384, 8, 0.80, 6, 0.80, 2),
        4: (5, 96, 4, 0.45, 12, 0.45, 4),
    }[scale]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', type=int, choices=(2, 4), required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--crop', type=int, default=24)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--inner_steps', type=int, default=40)
    parser.add_argument('--multiplier', default='auto',
                        help='Nonnegative prior multiplier or auto to select on the LR validation region')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--whole_region', action='store_true',
                        help='Train on the complete upper image region and validate on the lower region')
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--validate_every', type=int, default=25)
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    configure(args.scale)
    if args.crop % sr.INTERNAL_SCALE != 0 or args.crop < sr.PATCH:
        raise ValueError('crop must be divisible by the internal scale and larger than the patch')
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    device = torch.device(args.device)
    data = sr.DATA / 'Set14'
    image = Image.open(data / f'LR_bicubic/X{args.scale}/{args.image}x{args.scale}.png').convert('RGB')
    observed = torch.from_numpy(sr.rgb_to_y(np.asarray(image)))[None, None].to(device)
    divider = (observed.shape[-2] * 3 // 4) // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
    valid_width = observed.shape[-1] // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
    if args.whole_region:
        train_targets = [observed[..., :divider, :valid_width]]
        val_height = (observed.shape[-2] - divider) // sr.INTERNAL_SCALE * sr.INTERNAL_SCALE
        validation_targets = [observed[..., divider:divider + val_height, :valid_width]]
        if min(validation_targets[0].shape[-2:]) < sr.PATCH:
            raise ValueError('Validation region is smaller than patch')
    else:
        validation_generator = torch.Generator().manual_seed(2718)
        validation_targets = [crop(observed, args.crop, validation_generator, lower=True)
                              for _ in range(4)]
    frame = TrainableFrame().to(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(frame.parameters(), lr=args.learning_rate)
    best = float('inf')
    history = []
    initial_state = {f'frame.{key}': value.detach().cpu().clone() for key, value in frame.state_dict().items()}
    torch.save(initial_state, args.out_dir / 'scratch_initial.pt')
    unit = calibrate_strength(frame, observed, 1.0)
    candidates = []
    if args.multiplier == 'auto':
        for multiplier in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0):
            validation_mse = []
            for val_target in validation_targets:
                val_low, val_bp = make_pseudo_pair(val_target)
                with torch.enable_grad():
                    val_pred, _ = unroll(frame, val_low, val_bp,
                                         unit * multiplier, args.rounds,
                                         args.inner_steps, higher_order=False)
                validation_mse.append((val_pred - val_target).square().mean().item())
            candidates.append({'multiplier': multiplier,
                               'val_mse': float(np.mean(validation_mse))})
        multiplier = min(candidates, key=lambda row: row['val_mse'])['multiplier']
    else:
        multiplier = float(args.multiplier)
        if multiplier < 0:
            raise ValueError('multiplier must be nonnegative')
    strength = unit * multiplier
    (args.out_dir / 'training_config.json').write_text(json.dumps({
        'scale': args.scale, 'image': args.image, 'steps': args.steps,
        'crop': args.crop, 'whole_region': args.whole_region,
        'rounds': args.rounds, 'inner_steps': args.inner_steps,
        'batch_size': args.batch_size,
        'effective_batch_size': 1 if args.whole_region else args.batch_size,
        'multiplier': multiplier, 'strength_unit': unit,
        'strength': strength, 'candidate_validation': candidates,
        'initialization': 'centered Fourier Gabor frame',
        'selection': 'lowest internal lower-quarter validation MSE'}, indent=2) + '\n')
    print('CALIBRATED', json.dumps({'multiplier': multiplier,
                                     'strength': strength,
                                     'candidate_validation': candidates}), flush=True)
    if multiplier == 0:
        torch.save(initial_state, args.out_dir / 'model.pt')
        (args.out_dir / 'best.json').write_text(json.dumps({
            'step': 0, 'val_mse': min(candidates, key=lambda row: row['val_mse'])['val_mse'],
            'control_val_mse': min(candidates, key=lambda row: row['val_mse'])['val_mse'],
            'reason': 'LR validation selected zero Gabor prior; atom training has no identifiable gradient',
        }, indent=2) + '\n')
        (args.out_dir / 'history.json').write_text('[]\n')
        print('COMPLETE', json.dumps({'skipped': True,
                                      'reason': 'zero prior selected on LR validation'}), flush=True)
        return
    for training_step in range(1, args.steps + 1):
        frame.train()
        examples = []
        penalties = []
        for batch_index in range(1 if args.whole_region else args.batch_size):
            target = (train_targets[0] if args.whole_region else
                      crop(observed, args.crop, generator, lower=False))
            low, bp = make_pseudo_pair(target)
            prediction, offset_penalty = unroll(
                frame, low, bp, strength, args.rounds,
                args.inner_steps, higher_order=True)
            examples.append((prediction - target).square().mean())
            penalties.append(offset_penalty)
        meta_mse = torch.stack(examples).mean()
        loss = meta_mse + 1e-5 * torch.stack(penalties).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(frame.parameters(), 1.0).item())
        if not math.isfinite(grad_norm) or grad_norm <= 1e-12:
            raise RuntimeError(f'Nonfinite or zero atom gradient at step {training_step}: {grad_norm}')
        optimizer.step()
        if training_step == 1 or training_step % args.validate_every == 0 or training_step == args.steps:
            frame.eval()
            val_mse = []
            control_mse = []
            for val_target in validation_targets:
                val_low, val_bp = make_pseudo_pair(val_target)
                with torch.enable_grad():
                    val_pred, _ = unroll(frame, val_low, val_bp,
                                         strength, args.rounds,
                                         args.inner_steps, higher_order=False)
                    control_pred, _ = unroll(frame, val_low, val_bp,
                                             0.0, args.rounds,
                                             args.inner_steps, higher_order=False)
                val_mse.append((val_pred - val_target).square().mean().item())
                control_mse.append((control_pred - val_target).square().mean().item())
            value = float(np.mean(val_mse))
            control = float(np.mean(control_mse))
            row = {'step': training_step, 'train_mse': float(meta_mse.item()),
                   'val_mse': value, 'control_val_mse': control,
                   'gradient_norm': grad_norm}
            history.append(row)
            print('META', json.dumps(row), flush=True)
            if value < best:
                best = value
                state = {f'frame.{key}': tensor.detach().cpu().clone()
                         for key, tensor in frame.state_dict().items()}
                torch.save(state, args.out_dir / 'model.pt')
                (args.out_dir / 'best.json').write_text(json.dumps(row, indent=2) + '\n')
        (args.out_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    last_state = {f'frame.{key}': tensor.detach().cpu().clone()
                  for key, tensor in frame.state_dict().items()}
    torch.save(last_state, args.out_dir / 'last_model.pt')
    print('COMPLETE', json.dumps({'best_val_mse': best, 'train_steps': args.steps,
                                  'output': str(args.out_dir / 'model.pt')}), flush=True)


if __name__ == '__main__':
    main()
