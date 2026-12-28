"""Denoise all 48 FMD images with one fixed setting per microscope modality."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get('GABORCANVAS_ROOT', Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get('GABORCANVAS_FMD_ROOT', REPO / 'data/FMD'))
CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('GABORCANVAS_FMD_OUTPUT', REPO / 'outputs/fmd_main'))
MODES = ('Confocal', 'TwoPhoton', 'WideField')
COUNTS = {'Confocal': 20, 'TwoPhoton': 16, 'WideField': 12}

# Settings used for the paper, fixed per modality.
SETTINGS = {
    'Confocal': {'steps': 1500, 'config': {
        'group_count': 32, 'initial_frequency_spread': 1.6, 'initial_width': 0.8,
        'learning_rate': 2e-05, 'local_window': 7, 'noise_scale': 4.0,
        'num_atoms': 96, 'patch_size': 6, 'threshold_learning_rate': 0.002}},
    'TwoPhoton': {'steps': 500, 'config': {
        'group_count': 32, 'initial_frequency_spread': 1.6, 'initial_width': 0.6,
        'learning_rate': 0.0001, 'local_window': 11, 'noise_scale': 2.0,
        'num_atoms': 128, 'patch_size': 8, 'threshold_learning_rate': 0.002}},
    'WideField': {'steps': 200, 'config': {
        'group_count': 32, 'initial_frequency_spread': 1.6, 'initial_width': 0.95,
        'learning_rate': 2e-05, 'local_window': 7, 'noise_scale': 8.0,
        'num_atoms': 192, 'patch_size': 10, 'threshold_learning_rate': 0.002}},
}


def run(mode: str, name: str) -> None:
    config, steps = SETTINGS[mode]['config'], SETTINGS[mode]['steps']
    out = ROOT / 'runs' / Path(name).stem
    if (out / 'metrics.json').exists():
        print(json.dumps({'event': 'cached', 'image': name}), flush=True)
        return
    if out.exists():
        raise RuntimeError(f'Incomplete run needs inspection: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, '-u', str(CODE / 'fmd_denoise.py'),
            '--noisy', str(DATA / 'RN' / name),
            '--reference', str(DATA / 'CL' / name),
            '--out_dir', str(out), '--steps', str(steps)]
    for key, value in config.items():
        args.extend(['--' + key, str(value)])
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    print(json.dumps({'event': 'start', 'image': name, 'steps': steps}), flush=True)
    with (out.parent / (Path(name).stem + '.log')).open('w') as log:
        subprocess.run(args, cwd=CODE, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print(json.dumps({'event': 'complete', 'image': name}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=MODES, nargs='+', default=list(MODES))
    args = parser.parse_args()
    for mode in args.mode:
        names = sorted(path.name for path in (DATA / 'RN').glob(mode + '_*.png'))
        assert len(names) == COUNTS[mode], (mode, len(names))
        for name in names:
            run(mode, name)


if __name__ == '__main__':
    main()
