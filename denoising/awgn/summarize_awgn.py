#!/usr/bin/env python3
"""Average PSNR and SSIM over each dataset and noise level."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


EXPECTED_COUNTS = {"Kodak24": 24, "McMaster18": 18}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/awgn_main"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summary = {}
    for dataset, count in EXPECTED_COUNTS.items():
        for sigma in (10, 25):
            files = sorted((args.root / f"{dataset}_s{sigma}").glob("*/metrics.json"))
            if len(files) != count:
                raise RuntimeError(f"Expected {count} results for {dataset} sigma={sigma}, found {len(files)}")
            rows = [json.loads(path.read_text())["score"] for path in files]
            summary[f"{dataset}_sigma{sigma}"] = {
                "n": count,
                "psnr": mean(row["psnr"] for row in rows),
                "ssim": mean(row["ssim"] for row in rows),
            }

    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
