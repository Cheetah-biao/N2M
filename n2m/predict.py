"""Prediction helpers for trained CARE models."""

from pathlib import Path

import numpy as np
import tifffile


def predict_2d(model, input_files, prediction_dir, n_tiles=None,
               inference_passes=2, slice_3d_as_2d=False):
    """Run 2D CARE prediction and save ImageJ-compatible TIFFs.

    Parameters
    ----------
    model : CARE
        Trained CSBDeep CARE model.
    input_files : list of Path
        Input TIFF file paths.
    prediction_dir : Path
        Output directory.
    n_tiles : tuple of int or None
        Tiling for prediction.
    inference_passes : int
        Sequential inference passes. Pass 1 uses the raw image;
        subsequent passes use the previous output.

    Returns
    -------
    outputs : list of Path
    """
    from csbdeep.io import save_tiff_imagej_compatible

    prediction_dir = Path(prediction_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for image_path in input_files:
        kwargs = {}
        if n_tiles is not None:
            kwargs["n_tiles"] = tuple(n_tiles)
        image = tifffile.imread(str(image_path))
        if image.ndim == 3 and image.shape[0] == 1:
            image = image.squeeze(axis=0)
        if image.ndim == 3:
            if not slice_3d_as_2d:
                raise ValueError(
                    "{}: 2D prediction found a 3D stack. Set "
                    "SLICE_3D_AS_2D = True / pass --slice-3d-as-2d, "
                    "or use experimental/predict_n2m_3d.py with a 3D model.".format(
                        image_path
                    )
                )
            slices = []
            for z in range(image.shape[0]):
                result = image[z].astype(np.float32)
                for _ in range(inference_passes):
                    result = model.predict(result, "YX", **kwargs).clip(
                        0, 65535
                    )
                slices.append(result.astype(np.uint16, copy=False))
            result = np.stack(slices, axis=0)
            axes = "ZYX"
        elif image.ndim == 2:
            result = image.astype(np.float32)
            for _ in range(inference_passes):
                result = model.predict(result, "YX", **kwargs).clip(0, 65535)
            result = result.astype(np.uint16, copy=False)
            axes = "YX"
        else:
            raise ValueError(
                "{}: unsupported image shape {}".format(image_path, image.shape)
            )
        out_path = prediction_dir / Path(image_path).name
        save_tiff_imagej_compatible(str(out_path), result, axes)
        outputs.append(out_path)
    return outputs


def predict_3d(model, input_files, prediction_dir, n_tiles=None,
               inference_passes=2):
    """Run 3D CARE prediction and save ImageJ-compatible TIFFs.

    Parameters
    ----------
    model : CARE
        Trained CSBDeep 3D CARE model.
    input_files : list of Path
        Input TIFF file paths (ZYX volumes).
    prediction_dir : Path
        Output directory.
    n_tiles : tuple of int or None
        Tiling for prediction (Z, Y, X).
    inference_passes : int
        Sequential inference passes.

    Returns
    -------
    outputs : list of Path
    """
    from csbdeep.io import save_tiff_imagej_compatible

    prediction_dir = Path(prediction_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for image_path in input_files:
        image = tifffile.imread(str(image_path))
        kwargs = {}
        if n_tiles is not None:
            kwargs["n_tiles"] = tuple(n_tiles)
        result = image.astype(np.float32)
        for _ in range(inference_passes):
            result = model.predict(result, "ZYX", **kwargs).clip(0, 65535)
        out_path = prediction_dir / Path(image_path).name
        result = result.astype(np.uint16, copy=False)
        save_tiff_imagej_compatible(str(out_path), result, "ZYX")
        outputs.append(out_path)
    return outputs
