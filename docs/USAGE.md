# Usage

## Workflow Overview

The main N2M release workflow has three stages:

1. **Pair generation** -- create random source/target TIFF pairs from noisy
   inputs.
2. **Training** -- fit a 2D CSBDeep CARE U-Net on those pairs.
3. **Prediction** -- apply the trained model to denoise images.

The primary workflow is 2D. ZYX TIFF stacks can be processed by the same 2D
network slice-by-slice with `--slice-3d-as-2d`.

## Simple Script Mode

Each main script has a `User settings` block near the top. For routine use,
edit only that block and run the script:

```python
INPUT_DIR = r"path\to\tiffs"
USE_GPU = True
GPU_ID = "0"
EPOCHS = 10
```

Command-line options remain available and override those values.

## 2D Denoising

### Full auto pipeline

```bash
python run_n2m_auto_2d.py --input-dir path/to/2d_tiffs
```

This generates pairs, trains a model, and predicts denoised images in one
command. Outputs are written to a timestamped directory under the input
directory unless `--output-dir` is provided.

### Pair generation only

```bash
python run_n2m_auto_2d.py --input-dir path/to/2d_tiffs --prepare-only
```

### Train only

```bash
python run_n2m_auto_2d.py --input-dir path/to/2d_tiffs --skip-prediction
```

### Predict with an existing 2D model

```bash
python predict_n2m_2d.py \
    --input-dir path/to/new_tiffs \
    --model-dir path/to/models/n2m_auto_2d
```

The model directory must point to a CSBDeep model folder containing
`config.json` and `weights_best.h5`.

## 3D Stacks With a 2D Network

Use this mode when your files are ZYX stacks but you want the released 2D N2M
workflow to train and restore every Z slice independently:

```bash
python run_n2m_auto_2d.py \
    --input-dir path/to/3d_tiffs \
    --slice-3d-as-2d
```

For prediction with an existing 2D model:

```bash
python predict_n2m_2d.py \
    --input-dir path/to/3d_tiffs \
    --model-dir path/to/models/n2m_auto_2d \
    --slice-3d-as-2d
```

The output TIFF is rebuilt as a ZYX stack after each slice is restored.

## Experimental Full 3D Network

The full 3D CARE U-Net interface is kept under `experimental/`:

```bash
python experimental/run_n2m_auto_3d.py --input-dir path/to/3d_tiffs
```

For prediction with an existing 3D model:

```bash
python experimental/predict_n2m_3d.py \
    --input-dir path/to/new_volumes \
    --model-dir path/to/models/n2m_auto_3d
```

This interface is experimental in this release, and no 3D test data are
included. See `experimental/README_3D.md`.

## GPU Selection

All scripts accept `--gpu` to set `CUDA_VISIBLE_DEVICES`:

- `--gpu 0` -- use the first GPU
- `--gpu -1` -- CPU only

On native Windows, if an older system CUDA folder is first on `Path`, set the
active conda environment paths first for the current terminal session:

```powershell
$env:Path = "<workspace>\envs\n2m-tf2-gpu\Library\bin;<workspace>\envs\n2m-tf2-gpu\Scripts;<workspace>\envs\n2m-tf2-gpu;" + $env:Path
```

## Safety Checks

N2M validates inputs before training or prediction:

- 2D scripts reject 3D stacks unless `--slice-3d-as-2d` is set.
- Mixed 2D/3D folders are rejected.
- Prediction scripts require `config.json` and `weights_best.h5`.
- Prediction scripts reject a 2D/3D model mismatch.

## Reproducibility

Use `--seed` (default `42`) to fix the random state for pair generation.
Training reproducibility also depends on TensorFlow and GPU backend behavior.
