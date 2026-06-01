# Parameters

## Main 2D Auto Script

These parameters apply to `run_n2m_auto_2d.py`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--input-dir` | PATH | `test_data` | Directory of input TIFF files |
| `--output-dir` | PATH | auto | Output directory |
| `--model-name` | STR | `n2m_auto_2d` | Name for the trained CARE model |
| `--scale` | INT | `2` | Block size for N2M downsampling |
| `--epochs` | INT | `10` | Training epochs |
| `--steps-per-epoch` | INT | `400` | Training steps per epoch |
| `--batch-size` | INT | `8` | Training batch size |
| `--patch-size` | INT INT | `64 64` | Training patch dimensions |
| `--n-patches-per-image` | INT | `100` | Patches extracted per training pair |
| `--n-pairs-per-image` | INT | `10` | Random source/target pairs per input image |
| `--target-mode` | `mean` or `sum` | `mean` | Target pixel value |
| `--seed` | INT | `42` | Random seed for pair generation |
| `--gpu` | STR | `-1` | CUDA_VISIBLE_DEVICES, use `-1` for CPU |
| `--gpu-memory-mb` | INT | `24576` | TensorFlow GPU memory limit |
| `--pattern` | REGEX | `.*\.tif{1,2}$` | Filename pattern for input TIFFs |
| `--validation-split` | FLOAT | `0.05` | Fraction of patches for validation |
| `--inference-passes` | INT | `2` | Sequential inference passes |
| `--n-tiles` | INT INT | None | Tile count for tiled prediction `(Y X)` |
| `--slice-3d-as-2d` | FLAG | False | Treat ZYX stacks as independent 2D slices |
| `--prepare-only` | FLAG | False | Stop after pair/patch extraction |
| `--skip-prediction` | FLAG | False | Train only, skip inference |

## Main 2D Prediction Script

These parameters apply to `predict_n2m_2d.py`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--input-dir` | PATH | `test_data` | Directory of input TIFF files |
| `--model-dir` | PATH | script setting | CSBDeep model folder |
| `--output-dir` | PATH | auto | Output directory for predictions |
| `--n-tiles` | INT INT | None | Tile count for tiled prediction `(Y X)` |
| `--inference-passes` | INT | `2` | Sequential inference passes |
| `--pattern` | REGEX | `.*\.tif{1,2}$` | Filename pattern |
| `--gpu` | STR | `-1` | CUDA_VISIBLE_DEVICES |
| `--slice-3d-as-2d` | FLAG | False | Restore ZYX stacks slice-by-slice |

`--model-dir` must point to a CSBDeep model folder containing `config.json`
and `weights_best.h5`.

## Experimental Full 3D Scripts

The full 3D CARE U-Net interface is in `experimental/`.

| Script | Purpose |
|--------|---------|
| `experimental/run_n2m_auto_3d.py` | Train and infer with a full 3D CARE model |
| `experimental/predict_n2m_3d.py` | Infer with an existing full 3D CARE model |
| `experimental/default_3d.yaml` | Reference 3D defaults |

Experimental 3D defaults:

| Parameter | Default |
|-----------|---------|
| Epochs | `80` |
| Steps per epoch | `400` |
| Batch size | `1` |
| Patch size | `16 64 64` |
| Pairs per image | `10` |
| Patches per image | `100` |
| Validation split | `0.05` |
| Inference passes | `2` |
| Prediction tiles | `1 4 4` |

## Tuning Tips

- **Faster training:** reduce `--epochs`, `--steps-per-epoch`, or
  `--n-patches-per-image`.
- **Better quality:** increase `--epochs` and inspect validation loss.
- **Memory errors:** reduce `--batch-size`, reduce `--patch-size`, or use
  tiled prediction with `--n-tiles`.
- **Large 2D images:** try `--n-tiles 2 2` or `--n-tiles 4 4` for prediction.
