# Experimental 3D N2M Interface

This directory contains the experimental full 3D CARE U-Net workflow for N2M.
The main repository workflow is the 2D N2M pipeline; 3D stacks are supported
there by training and applying a 2D network slice-by-slice with
`--slice-3d-as-2d`.

The scripts here are kept as an experimental interface for users who want to
train a full 3D network on ZYX TIFF volumes. Test 3D data are not distributed
with this release.

## Files

- `run_n2m_auto_3d.py` -- generate 3D N2M training pairs, train a 3D CARE
  model, and run inference.
- `predict_n2m_3d.py` -- apply an existing trained 3D CARE model.
- `default_3d.yaml` -- reference 3D parameter settings.

## Default 3D Parameters

| Parameter | Value |
|-----------|-------|
| Patch size | `16 x 64 x 64` |
| Batch size | `1` |
| Epochs | `80` |
| Steps per epoch | `400` |
| Pairs per image | `10` |
| Patches per image | `100` |
| Target mode | `mean` |
| Inference passes | `2` |
| Prediction tiles | `1 4 4` |

## Example

From the repository root:

```bash
python experimental/run_n2m_auto_3d.py \
    --input-dir path/to/3d_tiffs \
    --epochs 80 \
    --batch-size 1 \
    --n-tiles 1 4 4 \
    --gpu 0
```

For inference with an existing 3D model:

```bash
python experimental/predict_n2m_3d.py \
    --input-dir path/to/3d_tiffs \
    --model-dir path/to/models/n2m_auto_3d \
    --n-tiles 1 4 4 \
    --gpu 0
```
