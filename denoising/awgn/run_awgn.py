"""Run AWGN denoising on Kodak24 and McMaster18, split across GPU lanes."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(os.environ.get("GABORCANVAS_ROOT", Path(__file__).resolve().parents[2]))
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
SCRIPT = Path(__file__).with_name("awgn_denoise.py")
ROOT = Path(os.environ.get("GABORCANVAS_OUTPUT_ROOT", REPO / "outputs")) / "awgn_main"
DATA = {
    "Kodak24": (Path(os.environ.get("GABORCANVAS_KODAK24", REPO / "data/Kodak24")), ".png", 24),
    "McMaster18": (Path(os.environ.get("GABORCANVAS_MCMASTER18", REPO / "data/McMaster18")), ".tif", 18),
}


def cases(datasets: list[str], sigmas: list[int]):
    for index in range(1, 25):
        for dataset, sigma8 in (("Kodak24", 10), ("Kodak24", 25),
                                ("McMaster18", 10), ("McMaster18", 25)):
            if (dataset in datasets and sigma8 in sigmas
                    and index <= DATA[dataset][2]):
                yield dataset, sigma8, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATA),
                        default=list(DATA))
    parser.add_argument("--sigmas", nargs="+", type=int, choices=(10, 25),
                        default=[10, 25])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--num-atoms", type=int, default=96)
    args = parser.parse_args()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu,
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    selected = [case for number, case in enumerate(
        cases(args.datasets, args.sigmas))
                if number % args.lanes == args.lane]
    print(json.dumps({"lane": args.lane, "gpu": args.gpu,
                      "count": len(selected), "started": time.time()}), flush=True)
    for dataset, sigma8, index in selected:
        image_dir, extension, _ = DATA[dataset]
        output = ROOT / f"{dataset}_s{sigma8}" / str(index)
        output.mkdir(parents=True, exist_ok=True)
        metrics = output / "metrics.json"
        if metrics.exists() and (output / "prediction.npy").exists() \
                and (output / "model.pt").exists():
            print(json.dumps({"cached": [dataset, sigma8, index]}), flush=True)
            continue
        command = [str(PYTHON), "-u", str(SCRIPT),
                   "--image", str(image_dir / f"{index}{extension}"),
                   "--out", str(output), "--image-index", str(index),
                   "--dataset", dataset, "--sigma8", str(sigma8),
                   "--steps", str(args.steps),
                   "--num-atoms", str(args.num_atoms)]
        print(json.dumps({"starting": [dataset, sigma8, index],
                          "time": time.time()}), flush=True)
        with (output / "console.log").open("w") as log:
            subprocess.run(command, cwd=SCRIPT.parent, env=environment,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(metrics.read_text())
        print(json.dumps({"complete": [dataset, sigma8, index],
                          "score": result["score"],
                          "elapsed": result["elapsed_seconds"],
                          "time": time.time()}), flush=True)
    print(json.dumps({"lane": args.lane, "finished": time.time()}), flush=True)


if __name__ == "__main__":
    main()
