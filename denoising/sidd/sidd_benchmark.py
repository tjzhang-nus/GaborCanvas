"""Resumable SIDD sRGB benchmark inference."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import scipy.io as sio
import torch

from sidd_evaluate import (
    build_model as build_validated_model, operator, CONFIG,
)


REPO = Path(os.environ.get('GABORCANVAS_ROOT', Path(__file__).resolve().parents[2]))
INPUT = Path(os.environ.get('GABORCANVAS_SIDD_BENCHMARK', REPO / 'data/SIDD/BenchmarkNoisyBlocksSrgb.mat'))
CHECKPOINT = Path(os.environ.get('GABORCANVAS_SIDD_CHECKPOINT', REPO / 'checkpoints/sidd/model.pt'))
OUT = Path(os.environ.get('GABORCANVAS_SIDD_BENCHMARK_OUTPUT', REPO / 'outputs/sidd_benchmark'))
WORLD = 3


def save_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


def build_model():
    model, metadata = build_validated_model()
    config = CONFIG
    protocol = {
        'checkpoint': str(CHECKPOINT),
        'checkpoint_sha256': metadata['checkpoint_sha256'],
        'selected_step': metadata['selected_step'],
        'input': str(INPUT),
        'input_key': 'BenchmarkNoisyBlocksSrgb',
        'tile': 48,
        'operator': 'D4 mean of residual_antithetic(tiled_multiscale_threshold_Gabor)',
        'config': config,
        'domain': 'srgb',
        'clip_residual_inputs': True,
        'forwards_per_block': config['forwards'],
        'world': WORLD,
        'output_dtype': 'uint8',
        'output_key': 'DenoisedBlocksSrgb',
    }
    return model, protocol


def read_blocks() -> np.ndarray:
    raw = sio.loadmat(INPUT)['BenchmarkNoisyBlocksSrgb']
    if raw.shape != (40, 32, 256, 256, 3) or raw.dtype != np.uint8:
        raise ValueError(f'Unexpected SIDD benchmark array: {raw.shape}, {raw.dtype}')
    return raw.reshape(1280, 256, 256, 3)


@torch.inference_mode()
def infer_block(model, block: np.ndarray, config: dict) -> np.ndarray:
    y = torch.from_numpy(block.astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
    pred = operator(model, y, config)
    if pred.shape != y.shape or not torch.isfinite(pred).all():
        raise RuntimeError('Invalid inference result')
    return (pred.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def worker(rank: int, smoke_index: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, protocol = build_model()
    blocks = read_blocks()
    if smoke_index is not None:
        start = time.monotonic()
        output = infer_block(model, blocks[smoke_index], protocol['config'])
        path = OUT / f'smoke_{smoke_index:04d}.png'
        Image.fromarray(output).save(path)
        save_json(OUT / f'smoke_{smoke_index:04d}.json', {
            'protocol': protocol, 'index': smoke_index, 'shape': list(output.shape),
            'min': int(output.min()), 'max': int(output.max()),
            'seconds': time.monotonic() - start, 'image': str(path)})
        print(json.dumps({'smoke_index': smoke_index, 'seconds': time.monotonic()-start,
                          'image': str(path)}), flush=True)
        return

    indices = list(range(rank, 1280, WORLD))
    data_path = OUT / f'shard_{rank}.npy'
    progress_path = OUT / f'shard_{rank}.json'
    if data_path.exists() != progress_path.exists():
        raise RuntimeError(f'Incomplete shard state for rank {rank}')
    if data_path.exists():
        data = np.lib.format.open_memmap(data_path, mode='r+')
        progress = json.loads(progress_path.read_text())
        if progress['protocol'] != protocol or progress['indices'] != indices:
            raise RuntimeError(f'Resume protocol mismatch for rank {rank}')
        if data.shape != (len(indices), 256, 256, 3) or data.dtype != np.uint8:
            raise RuntimeError(f'Invalid shard array for rank {rank}')
        completed = set(progress['completed'])
    else:
        data = np.lib.format.open_memmap(data_path, mode='w+', dtype=np.uint8,
                                         shape=(len(indices), 256, 256, 3))
        data.flush()
        completed = set()
        save_json(progress_path, {'protocol': protocol, 'indices': indices,
                                  'completed': []})
    if not completed.issubset(indices):
        raise RuntimeError(f'Invalid completed indices for rank {rank}')

    for position, index in enumerate(indices):
        if index in completed:
            continue
        start = time.monotonic()
        data[position] = infer_block(model, blocks[index], protocol['config'])
        data.flush()
        completed.add(index)
        save_json(progress_path, {'protocol': protocol, 'indices': indices,
                                  'completed': sorted(completed)})
        print(json.dumps({'rank': rank, 'completed': len(completed),
                          'expected': len(indices), 'index': index,
                          'seconds': round(time.monotonic()-start, 2)}), flush=True)
    (OUT / f'DONE_rank{rank}.txt').write_text('completed\n')


def summarize() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, protocol = build_model()
    output = np.empty((1280, 256, 256, 3), dtype=np.uint8)
    seen = set()
    for rank in range(WORLD):
        progress = json.loads((OUT / f'shard_{rank}.json').read_text())
        indices = list(range(rank, 1280, WORLD))
        if progress['protocol'] != protocol or progress['indices'] != indices:
            raise RuntimeError(f'Protocol mismatch for shard {rank}')
        if progress['completed'] != indices or not (OUT / f'DONE_rank{rank}.txt').exists():
            raise RuntimeError(f'Incomplete shard {rank}')
        data = np.load(OUT / f'shard_{rank}.npy', mmap_mode='r')
        if data.shape != (len(indices), 256, 256, 3) or data.dtype != np.uint8:
            raise RuntimeError(f'Invalid shard {rank}')
        for position, index in enumerate(indices):
            output[index] = data[position]
            seen.add(index)
    if seen != set(range(1280)):
        raise RuntimeError('Incomplete benchmark output')

    mat_path = OUT / 'BenchmarkDenoisedBlocksSrgb.mat'
    csv_path = OUT / 'SubmitSrgb.csv'
    sio.savemat(mat_path, {'DenoisedBlocksSrgb': output.reshape(40, 32, 256, 256, 3)},
                do_compression=True)
    with csv_path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ID', 'BLOCK'])
        for index, block in enumerate(output):
            writer.writerow([index, base64.b64encode(block.tobytes()).decode('utf-8')])
    save_json(OUT / 'summary.json', {'count': 1280, 'protocol': protocol,
              'mat': str(mat_path), 'csv': str(csv_path), 'shape': [40, 32, 256, 256, 3]})
    (OUT / 'DONE.txt').write_text('SIDD benchmark inference verified\n')
    print(json.dumps({'count': 1280, 'mat': str(mat_path), 'csv': str(csv_path)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, choices=range(WORLD))
    parser.add_argument('--smoke-index', type=int, choices=range(1280))
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        if args.rank is None:
            parser.error('--rank is required for inference')
        worker(args.rank, args.smoke_index)
