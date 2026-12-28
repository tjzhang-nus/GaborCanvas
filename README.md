# GaborCanvas

Code for *Learning Image-Adaptive Gabor Frames for Self-supervised Image Restoration* (ICLR 2027), covering image denoising, single-image super-resolution, and inpainting. Datasets are not included.

## Environment

Tested with PyTorch 2.6.0 and CUDA 12.4. Small floating-point differences are possible across GPUs and library versions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GABORCANVAS_ROOT="$PWD"
```

## Data

Place or link the datasets under `data/`, or set the corresponding environment variable:

```text
data/
  Kodak24/                 # 1.png ... 24.png            GABORCANVAS_KODAK24
  McMaster18/              # 1.tif ... 18.tif            GABORCANVAS_MCMASTER18
  Set14/                   # standard benchmark layout   GABORCANVAS_SET14_ROOT, GABORCANVAS_SET14_HR
  SIDD/                    # validation MAT files and BenchmarkNoisyBlocksSrgb.mat
                           #                             GABORCANVAS_SIDD_ROOT, GABORCANVAS_SIDD_BENCHMARK
  FMD/CL and FMD/RN/       # clean and noisy images      GABORCANVAS_FMD_ROOT
```

## Denoising

### Gaussian noise (Kodak24, McMaster18)

With four GPUs:

```bash
for lane in 0 1 2 3; do
  python denoising/awgn/run_awgn.py --lane "$lane" --lanes 4 --gpu "$lane" &
done
wait
python denoising/awgn/summarize_awgn.py --output outputs/awgn_main/summary.json
```

### SIDD

```bash
bash denoising/sidd/run_sidd_evaluate.sh     # SIDD validation
bash denoising/sidd/run_sidd_benchmark.sh    # writes the SIDD benchmark submission
```

The benchmark score is returned by the SIDD benchmark server.

### FMD

```bash
bash denoising/fmd/run_fmd.sh
```

Results are written to `outputs/fmd_main/summary.json`.

## Super-resolution

Set14 at x2 and x4:

```bash
bash super_resolution/run_sr_train.sh    # per-image training; skips images already trained
bash super_resolution/run_sr.sh          # reconstruction and evaluation
python super_resolution/summarize_sr.py --output outputs/sr_main/summary.json
```

## Inpainting

Set14 with 30% and 50% of the pixels missing:

```bash
bash inpainting/run_inpaint.sh
```

## Citation

```bibtex
@inproceedings{zhang2027gaborcanvas,
  title     = {Learning Image-Adaptive Gabor Frames for Self-supervised Image Restoration},
  author    = {Zhang, Tianjing and Guo, Qilong and Shen, Zuowei and Ji, Hui},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
