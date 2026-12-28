"""Resumable SIDD R2R training with centered Gabor frames and multiscale shrinkage.

Uses the precomputed RAW-domain R2R input/target pairs. The fitted frame is
shared across RGB within each patch. A multiscale network predicts nonnegative
soft thresholds for the detail coefficients. Reconstruction uses local
canonical duals followed by overlap averaging.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from gabor_frame_adaptive import PatchAdaptiveGaborFrame, canonical_dual_batch


def variance_from_input(image: torch.Tensor) -> torch.Tensor:
    diagonal = (image[:, :, 1:, 1:] - image[:, :, :-1, 1:]
                - image[:, :, 1:, :-1] + image[:, :, :-1, :-1]) / 2
    samples = diagonal.flatten(2)
    center = samples.median(-1, keepdim=True).values
    sigma = (samples - center).abs().median(-1).values / 0.6745
    return sigma.clamp(0.002, 0.12).square()[:, :, None, None].expand_as(image)


def box_filter(image: torch.Tensor, radius: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(image, (radius,) * 4, mode='reflect'),
                        kernel_size=2 * radius + 1, stride=1)


def guide_chroma(image: torch.Tensor, radius: int = 4, eps: float = 1e-3) -> torch.Tensor:
    transform = image.new_tensor([[1/math.sqrt(3)]*3,
                                  [1/math.sqrt(2), -1/math.sqrt(2), 0],
                                  [1/math.sqrt(6), 1/math.sqrt(6), -2/math.sqrt(6)]])
    components = torch.einsum('oc,bchw->bohw', transform, image)
    guide = components[:, :1]
    guide_mean = box_filter(guide, radius)
    guide_var = box_filter(guide.square(), radius) - guide_mean.square()
    filtered = [guide]
    for channel in (1, 2):
        target = components[:, channel:channel+1]
        target_mean = box_filter(target, radius)
        covariance = box_filter(guide * target, radius) - guide_mean * target_mean
        slope = covariance / (guide_var + eps)
        intercept = target_mean - slope * guide_mean
        filtered.append(box_filter(slope, radius) * guide + box_filter(intercept, radius))
    return torch.einsum('co,bohw->bchw', transform.T, torch.cat(filtered, 1))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.1 * self.body(value)


class MultiscaleThresholdPredictor(nn.Module):
    """Predict one nonnegative shrinkage threshold per detail coefficient."""

    def __init__(self, coefficient_channels: int, width: int) -> None:
        super().__init__()
        self.entry = nn.Conv2d(coefficient_channels, width, 1)
        self.fine = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.down = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)
        self.coarse = nn.Sequential(
            ResidualBlock(2 * width), ResidualBlock(2 * width))
        self.merge = nn.Conv2d(3 * width, width, 1)
        self.exit = nn.Conv2d(width, coefficient_channels, 1)
        nn.init.zeros_(self.exit.weight)
        # softplus(0.5413) is approximately one, matching the previous
        # shrinkage initialization in normalized coefficient units.
        nn.init.constant_(self.exit.bias, math.log(math.expm1(1.0)))

    def forward(self, normalized: torch.Tensor) -> torch.Tensor:
        fine = self.fine(F.silu(self.entry(normalized)))
        coarse = self.coarse(F.silu(self.down(fine)))
        coarse = F.interpolate(
            coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)
        fused = F.silu(self.merge(torch.cat((fine, coarse), dim=1)))
        return F.softplus(self.exit(fused))


class SIDDGabor(nn.Module):
    def __init__(self, atoms: int = 96, patch: int = 8, width: int = 48):
        super().__init__()
        self.patch = patch
        self.atoms = atoms
        self.frame = PatchAdaptiveGaborFrame(
            patch, atoms, 0.6, None, geometry='centered_shared_ellipse')
        channels = 3 * atoms
        self.threshold = MultiscaleThresholdPredictor(channels, width)
        self.color_blend_raw = nn.Parameter(torch.tensor(-1.0))
        self.threshold_scale = 1.0

    def forward(self, image: torch.Tensor, variance: torch.Tensor,
                ridge: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
        if image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError('Expected one RGB crop per GPU')
        patch = self.patch
        height, width = image.shape[-2:]
        gh, gw = height - patch + 1, width - patch + 1
        locations = gh * gw
        data = F.unfold(image, patch).squeeze(0).T.reshape(locations, 3, patch*patch)
        var = F.unfold(variance, patch).squeeze(0).T.reshape_as(data)
        luminance = data.mean(1)
        _, offsets, detail, _ = self.frame(luminance)
        lowpass = self.frame.lowpass.unsqueeze(0).expand(locations, -1, -1)
        analysis = torch.cat((lowpass, detail), dim=1)
        dual, _ = canonical_dual_batch(analysis, ridge)
        coefficients = torch.einsum('lkd,lcd->lck', analysis, data)
        coeff_variance = torch.einsum('lkd,lcd->lck', analysis.square(), var)
        std = coeff_variance[:, :, 1:].clamp_min(1e-12).sqrt()
        normalized = coefficients[:, :, 1:] / std.clamp_min(1e-6)
        field = normalized.permute(1, 2, 0).reshape(1, 3*self.atoms, gh, gw)
        tau = self.threshold(field) * self.threshold_scale
        shrunk = field.sign() * F.relu(field.abs() - tau)
        shrunk = shrunk.reshape(3, self.atoms, locations).permute(2, 0, 1) * std
        kept = torch.cat((coefficients[:, :, :1], shrunk), dim=-1)
        reconstructed = torch.einsum('lck,lkd->lcd', kept, dual)
        columns = reconstructed.permute(1, 2, 0).reshape(1, 3*patch*patch, locations)
        summed = F.fold(columns, (height, width), patch)
        weights = F.fold(torch.ones_like(columns), (height, width), patch)
        local = summed / weights.clamp_min(1e-12)
        colored = guide_chroma(local)
        blend = torch.sigmoid(self.color_blend_raw)
        output = (1-blend)*local + blend*colored
        return output, offsets.square().mean()


def read_pair(paths: list[Path], step: int, rank: int, seed: int, crop: int,
              device: torch.device, d4_augment: bool):
    rng = random.Random(seed + 1000003*step + 9176*rank)
    path = paths[rng.randrange(len(paths))]
    other = path.with_name(path.name.replace('_input.png', '_output.png'))
    with Image.open(path) as im:
        positive = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
    with Image.open(other) as im:
        negative = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
    h, w = positive.shape[:2]
    top, left = rng.randrange(h-crop+1), rng.randrange(w-crop+1)
    region = (slice(top, top+crop), slice(left, left+crop))
    positive = torch.from_numpy(positive[region].copy()).permute(2,0,1)[None].to(device)
    negative = torch.from_numpy(negative[region].copy()).permute(2,0,1)[None].to(device)
    if d4_augment:
        # The two R2R views must undergo the same geometric transform.
        turns = rng.randrange(4)
        positive = positive.rot90(turns, (-2, -1))
        negative = negative.rot90(turns, (-2, -1))
        if rng.randrange(2):
            positive = positive.flip(-1)
            negative = negative.flip(-1)
    return positive, negative


def atomic_save(path: Path, state: dict):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).with_name('sidd_train.yaml'))
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    rank = int(os.environ.get('RANK','0'))
    world = int(os.environ.get('WORLD_SIZE','1'))
    local_rank = int(os.environ.get('LOCAL_RANK','0'))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    dist.init_process_group('nccl')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg['seed'])
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        paths = sorted(args.pairs.glob('*_r2r_input.png'))
        if len(paths) != 272748:
            raise RuntimeError(f'Expected 272748 training pairs, found {len(paths)}')
        model = SIDDGabor(cfg['atoms'], width=cfg['width']).to(device)
        if rank == 0:
            print('MODEL '+json.dumps({
                'parameters':sum(p.numel() for p in model.parameters()),
                'frame_parameters':sum(p.numel() for p in model.frame.parameters()),
                'width':cfg['width'],
                'shrinkage':'multiscale-predicted nonnegative soft threshold',
            }),flush=True)
        last_path = args.out/'last.pt'
        optimizer = torch.optim.Adam([
            {'params':model.frame.parameters(), 'lr':cfg['frame_lr']},
            {'params':list(model.threshold.parameters())+[model.color_blend_raw],
             'lr':cfg['threshold_lr']}])
        config = dict(cfg, pairs=str(args.pairs))
        start_step = 1
        if last_path.exists():
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
            if checkpoint['config'] != config:
                raise RuntimeError('Resume configuration differs from saved run')
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_step = checkpoint['step']+1
            print(json.dumps({'rank':rank,'resume_at':start_step}),flush=True)
        else:
            if rank==0:
                (args.out/'config.json').write_text(json.dumps(dict(config,world=world),indent=2)+'\n')
        ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False)
        started = time.monotonic()
        for step in range(start_step,cfg['steps']+1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for micro in range(cfg['accumulate']):
                sample_step = (step-1)*cfg['accumulate'] + micro + 1
                positive, negative = read_pair(
                    paths,sample_step,rank,cfg['seed'],cfg['crop'],device,False)
                synchronization = ddp.no_sync() if micro+1 < cfg['accumulate'] else nullcontext()
                with synchronization:
                    estimate, offset_penalty = ddp(
                        positive,variance_from_input(positive),1e-4)
                    pred = estimate.clamp_min(0).pow(cfg['gamma'])
                    truth = negative.pow(cfg['gamma'])
                    micro_loss = ((pred-truth).square().mean()
                                  + 1e-5*offset_penalty) / cfg['accumulate']
                    if not torch.isfinite(micro_loss):
                        raise FloatingPointError('Nonfinite training loss')
                    micro_loss.backward()
                    loss_sum += float(micro_loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
            optimizer.step()
            if rank==0 and (step==start_step or step%20==0):
                print(json.dumps({'step':step,'loss':loss_sum,
                    'grad_norm':float(norm),'elapsed_sec':round(time.monotonic()-started,1),
                    'max_memory_gb':round(torch.cuda.max_memory_allocated()/1e9,2)}),flush=True)
            if step%cfg['save_every']==0 or step==cfg['steps']:
                if rank==0:
                    atomic_save(last_path,dict(step=step,model=model.state_dict(),
                                               optimizer=optimizer.state_dict(),config=config))
                dist.barrier()
            if step==cfg['checkpoint_step']:
                if rank==0:
                    atomic_save(args.out/'model.pt',dict(step=step,model=model.state_dict(),
                                                         config=config))
                dist.barrier()
        if rank==0: (args.out/'DONE.txt').write_text('completed\n')
    except Exception:
        if rank==0: (args.out/'FAILED.txt').write_text(traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()

if __name__=='__main__': main()
