# Data Format

## Input Images

N2M expects **single-channel TIFF files**:

| Dimension | Shape     | dtype            |
|-----------|-----------|------------------|
| 2D        | (H, W)    | uint16 or float32 |
| 3D        | (Z, Y, X) | uint16 or float32 |

For 3D data, each TIFF file should contain one single-channel ZYX volume.
Multi-page or ImageJ-style stack TIFFs are supported when they load as a
single `(Z, Y, X)` array.  Folders should not mix 2D images and 3D volumes.

## Demo Data

Synthetic demo data can be generated with:

```bash
python examples/make_demo_data.py
```

This creates two directories:

- `demo_data_2d/` -- small 2D single-channel TIFFs with synthetic structures
  and Poisson-like noise
- `demo_data_3d/` -- small 3D single-channel TIFF volumes with the same

The demo images are reproducible (seeded RNG) and require only `numpy` and
`tifffile`.

## Test Data

Large microscopy test datasets are not committed to this repository. The 2D
test data for this release are hosted separately:

[N2M 2D test data on Google Drive](https://drive.google.com/drive/folders/1G8sKuY27msobNYazTyie-gdipM5bx9QJ?usp=sharing)

Download the TIFF files and place them under a local directory such as
`test_data/`; that path is ignored by git. 3D test data are not distributed
with this release. ZYX TIFF stacks can still be processed with the 2D workflow
by passing `--slice-3d-as-2d`.

## Training Pairs

During an auto run, N2M generates training pairs and stores them under
`training_pairs/`:

```
training_pairs/
  sub_2/       # source images (scale x scale block random pixels)
  gt_sub_2/    # target images (block mean or sum)
```

These are intermediate TIFF files.  After patch extraction they are no
longer needed and can be deleted to save space.
