#!/usr/bin/env python3
"""Average PSNR, SSIM and LPIPS of the Set14 inpainting results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image


def image_tensor(path: Path, device) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return (2.0 * torch.from_numpy(array).permute(2, 0, 1)[None] - 1.0).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path,
        default=Path(__file__).resolve().parents[1] / "data/Set14/image_SRF_4",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    metric = lpips.LPIPS(net="vgg").to(args.device).eval()
    summary = {}
    for fraction in (30, 50):
        rows = []
        for index in range(1, 15):
            directory = args.root / "ours" / f"img_{index:03d}_m{fraction:02d}"
            item = json.loads((directory / "metrics.json").read_text())
            reference = image_tensor(args.data / f"img_{index:03d}_SRF_4_HR.png", args.device)
            estimate = image_tensor(directory / "estimate.png", args.device)
            with torch.no_grad():
                perceptual = float(metric(estimate, reference).item())
            rows.append((item["ours"]["psnr_rgb"], item["ours"]["ssim_rgb"], perceptual))
        psnr, ssim, perceptual = np.mean(rows, axis=0)
        summary[f"missing_{fraction}"] = {
            "n": len(rows), "psnr_rgb": float(psnr), "ssim_rgb": float(ssim),
            "lpips_vgg": float(perceptual)}

    text = json.dumps(summary, indent=2) + "\n"
    (args.root / "summary.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
