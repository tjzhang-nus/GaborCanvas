"""PSNR and SSIM of the FMD results, averaged over all 48 images."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

REPO = Path(os.environ.get('GABORCANVAS_ROOT', Path(__file__).resolve().parents[2]))
ROOT = Path(os.environ.get('GABORCANVAS_FMD_OUTPUT', REPO / 'outputs/fmd_main'))
DATA = Path(os.environ.get('GABORCANVAS_FMD_ROOT', REPO / 'data/FMD'))
MODES = ('Confocal', 'TwoPhoton', 'WideField')


def mean(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def main() -> None:
    rows = []
    for mode in MODES:
        for path in sorted((DATA / 'RN').glob(mode + '_*.png')):
            name = path.name
            source = ROOT / 'runs' / path.stem
            prediction = np.load(source / 'prediction.npy').astype(np.float64)
            clean = np.asarray(Image.open(DATA / 'CL' / name).convert('L'),
                               dtype=np.float64) / 255
            noisy = np.asarray(Image.open(path).convert('L'), dtype=np.float64) / 255
            assert prediction.shape == clean.shape == noisy.shape
            metrics = json.loads((source / 'metrics.json').read_text())
            rows.append({
                'image': name, 'mode': mode,
                'psnr': -10 * math.log10(np.square(prediction - clean).mean()),
                'ssim': structural_similarity(clean, np.clip(prediction, 0, 1),
                                              data_range=1.0),
                'noisy_psnr': -10 * math.log10(np.square(noisy - clean).mean()),
                'sigma_used': metrics['sigma_used']})
    assert len(rows) == 48 and len({row['image'] for row in rows}) == 48
    result = {
        'count': len(rows),
        'overall': {key: mean(rows, key) for key in ('psnr', 'ssim')},
        'by_mode': {mode: {'count': sum(r['mode'] == mode for r in rows),
                           **{key: mean([r for r in rows if r['mode'] == mode], key)
                              for key in ('psnr', 'ssim')}} for mode in MODES},
        'rows': rows,
        'metric': 'PSNR on float prediction; SSIM on prediction clipped to [0,1], data_range=1',
    }
    (ROOT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    with (ROOT / 'per_image.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
