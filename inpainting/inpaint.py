"""Self-supervised inpainting: Gabor analysis prior, canonical-dual synthesis.

The adaptive frame and a single prior strength are fitted from
additional holdouts of measured pixels. Missing values are then optimized
under a Gabor-analysis group-sparsity prior and the observed-pixel constraint.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.restoration import inpaint
import torch
import torch.nn as nn
import torch.nn.functional as F

from gabor_frame_centered import (
    AdaptiveGaborFrame,
    fold,
    metrics,
    save_image,
    unfold,
)


def image_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(values.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)


def filled_image(reference: np.ndarray, known: np.ndarray) -> np.ndarray:
    observed = reference.copy()
    observed[~known] = 0.0
    return inpaint.inpaint_biharmonic(
        observed, ~known, channel_axis=-1
    ).astype(np.float32)


def unfold_context(
    tensor: torch.Tensor,
    padded_size: tuple[int, int],
    patch: int,
    stride: int,
    context: int,
) -> torch.Tensor:
    pad = (context - patch) // 2
    right = context - patch - pad
    padded = F.pad(tensor, (pad, right, pad, right), mode="reflect")
    extra_h = padded_size[0] - tensor.shape[-2]
    extra_w = padded_size[1] - tensor.shape[-1]
    if extra_h or extra_w:
        padded = F.pad(padded, (0, extra_w, 0, extra_h), mode="reflect")
    columns = F.unfold(padded, context, stride=stride).squeeze(0).T
    return columns.reshape(-1, tensor.shape[1], context * context)


def analysis_atoms(basis: torch.Tensor) -> torch.Tensor:
    constant, lowpass, gabors = basis[:, :1], basis[:, 1:2], basis[:, 2:]
    correction = torch.einsum("bkd,bld->bkl", gabors, constant)
    correction = correction / torch.einsum(
        "bkd,bld->bkl", lowpass, constant
    ).clamp_min(1e-6)
    zero_dc = gabors - correction * lowpass
    zero_dc = zero_dc / zero_dc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat((lowpass, zero_dc), dim=1)


def variational_steps(
    base: torch.Tensor,
    observed: torch.Tensor,
    mask: torch.Tensor,
    analysis: torch.Tensor,
    strength: torch.Tensor,
    steps: int,
    step_size: float,
) -> torch.Tensor:
    """Projected analytic gradient steps on a Gabor-analysis sparsity energy."""
    current = base
    missing = 1.0 - mask.unsqueeze(1)
    observed = observed * mask.unsqueeze(1)
    count = analysis.shape[1] - 1
    dimensions = 3 * base.shape[-1]
    for _ in range(steps):
        coefficients = torch.einsum("bkd,bcd->bkc", analysis, current)
        detail = coefficients[:, 1:]
        normalized = detail / torch.sqrt(detail.square().sum(dim=-1, keepdim=True) + 1e-6)
        prior_gradient = torch.einsum(
            "bkd,bkc->bcd", analysis[:, 1:], normalized
        ) / count
        anchor_gradient = (current - base) / dimensions
        proposal = current - step_size * (anchor_gradient + strength * prior_gradient)
        current = (observed + proposal * missing).clamp(0.0, 1.0)
    return current


def prepare_patches(
    reference: np.ndarray,
    original_known: np.ndarray,
    variants: int,
    holdout_fraction: float,
    seed: int,
    patch: int,
    stride: int,
    context: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    random = np.random.RandomState(seed)
    observed_original = reference.copy()
    observed_original[~original_known] = 0
    original_tensor = image_tensor(observed_original, device)
    bases, values, masks, holdouts, contexts, context_masks = [], [], [], [], [], []
    for _ in range(variants):
        holdout = original_known & (random.rand(*original_known.shape) < holdout_fraction)
        known = original_known & ~holdout
        initial = filled_image(reference, known)
        base_tensor = image_tensor(initial, device)
        mask_tensor = image_tensor(known[..., None].astype(np.float32), device)
        holdout_tensor = image_tensor(holdout[..., None].astype(np.float32), device)
        base_patches, padded_size = unfold(base_tensor, patch, stride)
        value_patches, _ = unfold(original_tensor, patch, stride)
        mask_patches, _ = unfold(mask_tensor, patch, stride)
        holdout_patches, _ = unfold(holdout_tensor, patch, stride)
        context_patches = unfold_context(base_tensor, padded_size, patch, stride, context)
        context_masks_patches = unfold_context(mask_tensor, padded_size, patch, stride, context)
        eligible = holdout_patches[:, 0].sum(dim=-1) > 0
        bases.append(base_patches[eligible])
        values.append(value_patches[eligible])
        masks.append(mask_patches[eligible, 0])
        holdouts.append(holdout_patches[eligible, 0])
        contexts.append(context_patches[eligible])
        context_masks.append(context_masks_patches[eligible, 0])
    return tuple(torch.cat(part) for part in (
        bases, values, masks, holdouts, contexts, context_masks
    ))


def predict_patches(
    model: AdaptiveGaborFrame,
    base: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    strength: torch.Tensor,
    steps: int,
    step_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    basis, _ = model(base, mask, context, context_mask)
    analysis = analysis_atoms(basis)
    estimate = variational_steps(base, values, mask, analysis, strength, steps, step_size)
    frame_operator = analysis.transpose(1, 2) @ analysis
    return estimate, analysis, frame_operator


def holdout_mse(prediction: torch.Tensor, target: torch.Tensor, holdout: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).square() * holdout.unsqueeze(1)).sum() / (
        holdout.sum().clamp_min(1.0) * 3
    )


def validate(
    model: AdaptiveGaborFrame,
    log_strength: torch.Tensor,
    data: tuple[torch.Tensor, ...],
    steps: int,
    step_size: float,
    batch_size: int,
) -> float:
    bases, values, masks, holdouts, contexts, context_masks = data
    numerator, denominator = 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(bases), batch_size):
            end = start + batch_size
            estimate, _, _ = predict_patches(
                model, bases[start:end], values[start:end], masks[start:end],
                contexts[start:end], context_masks[start:end],
                log_strength.exp(), steps, step_size,
            )
            holdout = holdouts[start:end]
            numerator += float(((estimate - values[start:end]).square() * holdout.unsqueeze(1)).sum().item())
            denominator += float(holdout.sum().item()) * 3
    return numerator / max(denominator, 1.0)


def dual_readout(
    completed: torch.Tensor,
    analysis: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    atoms = analysis.double()
    values = completed.double()
    operator = atoms.transpose(1, 2) @ atoms
    dual = torch.linalg.solve(operator, atoms.transpose(1, 2)).transpose(1, 2)
    coefficients = torch.einsum("bkd,bcd->bkc", atoms, values)
    reconstructed = torch.einsum("bkc,bkd->bcd", coefficients, dual)
    identity = atoms.transpose(1, 2) @ dual
    eye = torch.eye(identity.shape[-1], device=identity.device, dtype=identity.dtype)
    return reconstructed.float(), float((identity - eye).abs().max().item())


def evaluate_image(
    model: AdaptiveGaborFrame,
    log_strength: torch.Tensor,
    observed: torch.Tensor,
    mask: torch.Tensor,
    initial: torch.Tensor,
    patch: int,
    stride: int,
    context: int,
    steps: int,
    step_size: float,
    chunk: int,
) -> tuple[torch.Tensor, float, float]:
    base_patches, padded_size = unfold(initial, patch, stride)
    value_patches, _ = unfold(observed, patch, stride)
    mask_patches, _ = unfold(mask, patch, stride)
    context_patches = unfold_context(initial, padded_size, patch, stride, context)
    context_masks = unfold_context(mask, padded_size, patch, stride, context)
    outputs = []
    identity_error = 0.0
    min_eigenvalue = float("inf")
    with torch.no_grad():
        for start in range(0, len(base_patches), chunk):
            end = start + chunk
            estimate, analysis, operator = predict_patches(
                model, base_patches[start:end], value_patches[start:end],
                mask_patches[start:end, 0], context_patches[start:end],
                context_masks[start:end, 0], log_strength.exp(), steps, step_size,
            )
            reconstructed, error = dual_readout(estimate, analysis)
            outputs.append(reconstructed)
            identity_error = max(identity_error, error)
            eigenvalue = torch.linalg.eigvalsh(operator).amin().item()
            min_eigenvalue = min(min_eigenvalue, float(eigenvalue))
    image = fold(torch.cat(outputs), padded_size, observed.shape[-2:], patch, stride)
    return image.clamp(0.0, 1.0), identity_error, min_eigenvalue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--masked_fraction", type=float, required=True)
    parser.add_argument("--mask_seed", type=int, default=2026)
    parser.add_argument("--patch", type=int, default=8)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--atoms", type=int, default=128)
    parser.add_argument("--train_variants", type=int, default=8)
    parser.add_argument("--val_variants", type=int, default=2)
    parser.add_argument("--holdout_fraction", type=float, default=0.08)
    parser.add_argument("--train_steps", type=int, default=600)
    parser.add_argument("--train_batch", type=int, default=64)
    parser.add_argument("--inner_steps", type=int, default=8)
    parser.add_argument("--eval_steps", type=int, default=8)
    parser.add_argument("--step_size", type=float, default=15.0)
    parser.add_argument("--learning_rate", type=float, default=8e-5)
    parser.add_argument("--strength_learning_rate", type=float, default=2e-3)
    parser.add_argument("--initial_strength", type=float, default=0.1)
    parser.add_argument("--frame_weight", type=float, default=1e-4)
    parser.add_argument("--val_interval", type=int, default=50)
    parser.add_argument("--val_patches", type=int, default=512)
    parser.add_argument("--eval_chunk", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    reference_np = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32) / 255.0
    random = np.random.RandomState(args.mask_seed)
    known = random.rand(*reference_np.shape[:2]) >= args.masked_fraction
    observed_np = reference_np.copy()
    observed_np[~known] = 0.0
    initial_np = filled_image(reference_np, known)
    observed = image_tensor(observed_np, device)
    mask = image_tensor(known[..., None].astype(np.float32), device)
    initial = image_tensor(initial_np, device)

    print("preparing observed-only training holdouts", flush=True)
    train = prepare_patches(
        reference_np, known, args.train_variants, args.holdout_fraction,
        args.seed + 1009, args.patch, args.stride, args.context, device,
    )
    val = prepare_patches(
        reference_np, known, args.val_variants, args.holdout_fraction,
        args.seed + 6007, args.patch, args.stride, args.context, device,
    )
    val_generator = torch.Generator(device=device).manual_seed(args.seed + 75)
    val_count = min(args.val_patches, len(val[0]))
    val_indices = torch.randperm(len(val[0]), generator=val_generator, device=device)[:val_count]
    val = tuple(part[val_indices] for part in val)
    train_baseline = float(holdout_mse(train[0], train[1], train[3]).item())
    val_baseline = float(holdout_mse(val[0], val[1], val[3]).item())
    print(f"train_patches={len(train[0])} val_patches={len(val[0])} validation_baseline={val_baseline:.7e}", flush=True)

    model = AdaptiveGaborFrame(args.patch, args.atoms, args.seed, atom_family="gabor").to(device)
    log_strength = nn.Parameter(torch.tensor(math.log(args.initial_strength), device=device))
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": args.learning_rate},
        {"params": [log_strength], "lr": args.strength_learning_rate},
    ])
    batch_generator = torch.Generator(device=device).manual_seed(args.seed + 2718)
    best_val = float("inf")
    best_state = None
    for step in range(1, args.train_steps + 1):
        indices = torch.randint(len(train[0]), (args.train_batch,), generator=batch_generator, device=device)
        bases, values, masks, holdouts, contexts, context_masks = (part[indices] for part in train)
        prediction, analysis, operator = predict_patches(
            model, bases, values, masks, contexts, context_masks,
            log_strength.exp(), args.inner_steps, args.step_size,
        )
        prediction_loss = holdout_mse(prediction, values, holdouts)
        diagonal_scale = operator.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        eye = torch.eye(operator.shape[-1], device=device).unsqueeze(0)
        conditioning_loss = ((operator / diagonal_scale.clamp_min(1e-8) - eye).square()).mean()
        loss = prediction_loss + args.frame_weight * conditioning_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [log_strength], 5.0)
        optimizer.step()
        with torch.no_grad():
            log_strength.clamp_(math.log(1e-4), math.log(5.0))
        if step == 1 or step % args.val_interval == 0 or step == args.train_steps:
            validation_loss = validate(
                model, log_strength, val, args.inner_steps,
                args.step_size, args.train_batch,
            )
            if validation_loss < best_val:
                best_val = validation_loss
                best_state = {
                    "model": copy.deepcopy(model.state_dict()),
                    "log_strength": log_strength.detach().clone(),
                    "step": step,
                }
            print(
                f"step={step}/{args.train_steps} train={float(prediction_loss.item()):.7e} "
                f"val={validation_loss:.7e} best={best_val:.7e} "
                f"strength={float(log_strength.exp().item()):.5f}",
                flush=True,
            )

    model.load_state_dict(best_state["model"])
    log_strength.data.copy_(best_state["log_strength"])
    model.eval()
    print("Gabor analysis and canonical-dual synthesis on full image", flush=True)
    estimate, identity_error, min_eigenvalue = evaluate_image(
        model, log_strength, observed, mask, initial,
        args.patch, args.stride, args.context,
        args.eval_steps, args.step_size, args.eval_chunk,
    )
    estimate_np = estimate.squeeze(0).permute(1, 2, 0).cpu().numpy()
    result = {
        "method": "Fresh self-supervised Gabor frame with analysis-coefficient sparsity prior and canonical-dual synthesis",
        "gain_module_used_in_training_or_evaluation": False,
        "pretrained_checkpoint_used": False,
        "coefficients": "Gabor analysis inner products of fitted patch",
        "synthesis": "unmodified canonical dual of realized Gabor patch frame",
        "atom_geometry": "fixed_patch_center_shared_adaptive_sigma",
        "training_objective": "additional holdouts of observed pixels",
        "masked_fraction": args.masked_fraction,
        "mask_seed": args.mask_seed,
        "train_steps": args.train_steps,
        "inner_steps": args.inner_steps,
        "eval_steps": args.eval_steps,
        "best_step": best_state["step"],
        "best_validation_mse": best_val,
        "validation_biharmonic_mse": val_baseline,
        "training_biharmonic_mse": train_baseline,
        "learned_strength": float(log_strength.exp().item()),
        "trainable_parameters": sum(p.numel() for p in model.parameters()) + 1,
        "known_pixel_max_abs_error_before_any_projection": float(((estimate - observed) * mask).abs().max().item()),
        "dual_identity_max_abs_error": identity_error,
        "min_patch_frame_eigenvalue": min_eigenvalue,
        "initializer_metrics": metrics(reference_np, initial_np),
        "ours": metrics(reference_np, estimate_np),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_image(observed_np, args.out_dir / "masked.png")
    save_image(initial_np, args.out_dir / "initial_biharmonic.png")
    save_image(estimate_np, args.out_dir / "estimate.png")
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "log_strength": log_strength.detach().cpu()}, args.out_dir / "model.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
