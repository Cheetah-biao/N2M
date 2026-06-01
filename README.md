# N2M -- Neighbor2Mean

Self-supervised denoising for fluorescence microscopy via Neighbor2Mean.
N2M trains a CSBDeep CARE U-Net on synthetic source/target pairs generated
from noisy images alone, so no clean ground truth is required for training.

Repository: [Cheetah-biao/N2M](https://github.com/Cheetah-biao/N2M)

## Overview

Neighbor2Mean converts a noisy fluorescence microscopy image into a denoised
image by training a neural network on pairs created from the noisy input
itself. For each `scale x scale` block, one pixel is randomly selected as the
source and the block mean is used as the pseudo-target. A CARE U-Net then
learns to map the noisy source image to the local mean target.

This release focuses on the **2D N2M workflow**. 3D TIFF stacks are supported
in the main workflow by treating each Z slice as an independent 2D image with
`--slice-3d-as-2d`. A full 3D network interface is also provided under
`experimental/`, but 3D test data are not distributed with this release.

## Installation

Python 3.9 or later is recommended. On Windows, use conda environments,
especially for GPU use:

```bash
# CPU-only
conda env create --prefix <workspace>\envs\n2m-tf2-cpu -f envs/environment-windows-cpu.yml
conda activate <workspace>\envs\n2m-tf2-cpu

# GPU on native Windows
conda env create --prefix <workspace>\envs\n2m-tf2-gpu -f envs/environment-windows-gpu.yml
conda activate <workspace>\envs\n2m-tf2-gpu
```

Install N2M:

```bash
cd N2M
pip install -e .
```

CSBDeep is installed automatically as a dependency and is not vendored in this
repository. See [docs/INSTALL.md](docs/INSTALL.md) for detailed CPU/GPU setup
and Windows cuDNN troubleshooting.

## Test Data

The 2D test data for this release are hosted separately:

[N2M 2D test data on Google Drive](https://drive.google.com/drive/folders/1G8sKuY27msobNYazTyie-gdipM5bx9QJ?usp=sharing)

Download the TIFF files and place them in a local folder such as `test_data/`.
Large microscopy data are intentionally not committed to the GitHub repository.

## Quick Start

Generate small synthetic demo data and run a CPU smoke test:

```bash
python examples/make_demo_data.py
python run_n2m_auto_2d.py --input-dir demo_data_2d --epochs 5 --gpu -1
```

Run the default 2D workflow on your own TIFF folder:

```bash
python run_n2m_auto_2d.py \
    --input-dir path/to/2d_tiffs \
    --gpu 0
```

The default 2D parameters are:

| Parameter | Value |
|-----------|-------|
| Patch size | `64 x 64` |
| Batch size | `8` |
| Epochs | `10` |
| Steps per epoch | `400` |
| Pairs per image | `10` |
| Patches per image | `100` |
| Target mode | `mean` |
| Inference passes | `2` |

## Windows GPU Note

If TensorFlow can see the GPU but fails at the first convolution with a cuDNN
message, make sure the active conda environment's DLL directory is first on
`Path` before running N2M. In PowerShell:

```powershell
$env:Path = "<workspace>\envs\n2m-tf2-gpu\Library\bin;<workspace>\envs\n2m-tf2-gpu\Scripts;<workspace>\envs\n2m-tf2-gpu;" + $env:Path
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

For example, if the environment is `<workspace>\envs\n2m-tf2-gpu`, use:

```powershell
$env:Path = "<workspace>\envs\n2m-tf2-gpu\Library\bin;<workspace>\envs\n2m-tf2-gpu\Scripts;<workspace>\envs\n2m-tf2-gpu;" + $env:Path
```

The first result of `where cudnn64_8.dll` should be inside the active conda
environment.

## 2D Auto Training and Inference

`run_n2m_auto_2d.py` performs the full workflow:

1. Generate N2M training pairs.
2. Extract training patches.
3. Train a CSBDeep CARE model.
4. Run denoising inference.

```bash
python run_n2m_auto_2d.py \
    --input-dir path/to/2d_tiffs \
    --scale 2 \
    --epochs 10 \
    --steps-per-epoch 400 \
    --batch-size 8 \
    --gpu 0
```

Use `--prepare-only` to stop after pair generation and patch extraction.
Use `--skip-prediction` to train without running inference.

## 3D Stacks With the 2D Workflow

To train and apply a 2D network slice-by-slice on ZYX TIFF stacks:

```bash
python run_n2m_auto_2d.py \
    --input-dir path/to/3d_tiffs \
    --slice-3d-as-2d \
    --gpu 0
```

Each Z slice is treated as an independent 2D image during training and
prediction. The output TIFF is rebuilt as a 3D stack.

## Predict With a Trained 2D Model

```bash
python predict_n2m_2d.py \
    --input-dir path/to/new_tiffs \
    --model-dir path/to/models/n2m_auto_2d \
    --gpu 0
```

For 3D stacks restored slice-by-slice with a trained 2D model:

```bash
python predict_n2m_2d.py \
    --input-dir path/to/3d_tiffs \
    --model-dir path/to/models/n2m_auto_2d \
    --slice-3d-as-2d \
    --gpu 0
```

`--model-dir` must point to the CSBDeep model folder containing `config.json`
and `weights_best.h5`.

## Experimental 3D Network

The full 3D CARE U-Net workflow is available in [experimental/](experimental/).
It is kept as an experimental interface and uses `80` epochs by default in the
reference configuration. No 3D test data are included in this release.

## Data Format

Input files must be single-channel TIFF images:

- **2D:** `(H, W)` uint16 or float32
- **3D stack for slice-wise 2D mode:** `(Z, Y, X)` uint16 or float32

Folders should contain either all 2D files or all 3D files. Mixed folders are
rejected.

## Outputs

Each auto run creates an output directory containing:

```text
n2m_auto_2d_YYYYMMDD_HHMMSS/
  training_pairs/
  models/
  predictions/
  run_summary.txt
```

## Citation

If you use N2M in your research, please cite the software and its
dependencies. See [CITATION.cff](CITATION.cff).

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
