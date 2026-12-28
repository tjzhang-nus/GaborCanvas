#!/usr/bin/env python3
"""Average the Set14 x2/x4 super-resolution metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


IMAGES = "baboon barbara bridge coastguard comic face flowers foreman lenna man monarch pepper ppt3 zebra".split()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/sr_main"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summary = {}
    for scale in (2, 4):
        rows = []
        for image in IMAGES:
            path = args.root / f"x{scale}" / "adaptive" / image / "results.json"
            payload = json.loads(path.read_text())
            rows.append(next(row for row in payload["results"] if row["method"] == "gabor_analysis_dual_fit"))
        summary[f"x{scale}"] = {
            "n": len(rows),
            "psnr_y": mean(row["psnr_y"] for row in rows),
            "ssim_y": mean(row["ssim_y"] for row in rows),
            "lpips_vgg": mean(row["lpips_vgg"] for row in rows),
        }

    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
