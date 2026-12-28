"""Evaluate the SIDD model on the validation blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from skimage.metrics import structural_similarity
import torch

from sidd_train import SIDDGabor, variance_from_input
from test_time_averaging import residual_antithetic


REPO = Path(os.environ.get("GABORCANVAS_ROOT", Path(__file__).resolve().parents[2]))
TRAIN = Path(os.environ.get("GABORCANVAS_SIDD_TRAIN_ROOT", REPO / "checkpoints/sidd"))
ROOT = Path(os.environ.get("GABORCANVAS_SIDD_VAL_OUTPUT", REPO / "outputs/sidd_validation"))
VAL = Path(os.environ.get("GABORCANVAS_SIDD_ROOT", REPO / "data/SIDD"))
WORLD = 3


CONFIG = dict(ridge=2e-5, threshold_scale=1.0, alphas=[0.15, 0.30], w0=0.0, forwards=40)


def save_json(path: Path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def build_model():
    checkpoint_path = TRAIN / "model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SIDDGabor(atoms=96, width=48).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    return model, dict(
        checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        selected_step=int(checkpoint["step"]),
    )


@torch.inference_mode()
def tiled(model, image, ridge, tile=48, overlap=8):
    h, w = image.shape[-2:]
    stride = tile - overlap
    tops = list(range(0, max(h-tile, 0)+1, stride))
    lefts = list(range(0, max(w-tile, 0)+1, stride))
    if not tops or tops[-1] != h-tile: tops.append(max(0, h-tile))
    if not lefts or lefts[-1] != w-tile: lefts.append(max(0, w-tile))
    result, weight = torch.zeros_like(image), torch.zeros_like(image)
    for top in tops:
        for left in lefts:
            region = (..., slice(top, top+tile), slice(left, left+tile))
            sample = image[region]
            result[region] += model(sample, variance_from_input(sample), ridge)[0]
            weight[region] += 1
    return result / weight.clamp_min(1)


@torch.inference_mode()
def operator(model, image, config):
    model.threshold_scale = config["threshold_scale"]
    base = lambda x: tiled(model, x, config["ridge"])
    total = torch.zeros_like(image)
    for flip in (False, True):
        for turns in range(4):
            x = image.flip(-1) if flip else image
            x = x.rot90(turns, (-2, -1))
            z = residual_antithetic(
                base, x, alphas=config["alphas"], w0=config["w0"],
                domain="srgb", clip=True,
            )
            z = z.rot90((4-turns) % 4, (-2, -1))
            z = z.flip(-1) if flip else z
            total += z
    return total / 8


def arrays():
    noisy = sio.loadmat(VAL/"ValidationNoisyBlocksSrgb.mat")["ValidationNoisyBlocksSrgb"].reshape(-1,256,256,3)
    clean = sio.loadmat(VAL/"ValidationGtBlocksSrgb.mat")["ValidationGtBlocksSrgb"].reshape(-1,256,256,3)
    return noisy, clean


def full_worker(rank):
    torch.set_num_threads(2);model,base=build_model();config=CONFIG
    protocol=dict(**base,config=config,
                  metric="mean per-block full-RGB PSNR before clipping and clipped SSIM")
    path=ROOT/f"full_shard_{rank}.json"
    if path.exists():
        state=json.loads(path.read_text())
        if state["protocol"] != protocol: raise RuntimeError("Full resume mismatch")
        rows=state["rows"]
    else: rows=[];save_json(path,dict(protocol=protocol,rows=rows))
    done={r["index"] for r in rows};noisy,clean=arrays()
    for index in range(rank,1280,WORLD):
        if index in done: continue
        y=torch.from_numpy(noisy[index].astype(np.float32)/255).permute(2,0,1)[None].cuda()
        target=torch.from_numpy(clean[index].astype(np.float32)/255).permute(2,0,1)[None].cuda()
        start=time.monotonic();pred=operator(model,y,config);clipped=pred.clamp(0,1)
        mse=(pred.double()-target.double()).square().mean().clamp_min(1e-30)
        psnr=float(-10*torch.log10(mse))
        ssim=float(structural_similarity(target[0].permute(1,2,0).cpu().numpy(),clipped[0].permute(1,2,0).cpu().numpy(),channel_axis=-1,data_range=1.0))
        rows.append(dict(index=index,psnr_db=psnr,ssim=ssim,seconds=time.monotonic()-start))
        save_json(path,dict(protocol=protocol,rows=rows));print(json.dumps(dict(rank=rank,index=index,psnr_db=psnr,ssim=ssim)),flush=True)
    (ROOT/f"FULL_DONE_rank{rank}.txt").write_text("completed\n")


def full_summarize():
    shards=[json.loads((ROOT/f"full_shard_{r}.json").read_text()) for r in range(WORLD)]
    if len({json.dumps(s["protocol"],sort_keys=True) for s in shards}) != 1: raise RuntimeError("Protocol mismatch")
    rows=sorted((x for s in shards for x in s["rows"]),key=lambda x:x["index"])
    if [x["index"] for x in rows] != list(range(1280)):raise RuntimeError("Incomplete indices")
    if not all(math.isfinite(x[k]) for x in rows for k in ("psnr_db","ssim")):raise RuntimeError("Nonfinite metric")
    summary=dict(count=1280,protocol=shards[0]["protocol"],means={k:float(np.mean([x[k] for x in rows])) for k in ("psnr_db","ssim")},rows=rows)
    save_json(ROOT/"full_summary.json",summary);(ROOT/"DONE.txt").write_text("verified\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="rows"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("full","full-summary"));p.add_argument("--rank",type=int);a=p.parse_args()
    if a.mode=="full": full_worker(a.rank)
    else: full_summarize()
