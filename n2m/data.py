"""Data loading utilities."""

import datetime
import json
import re
from pathlib import Path

import numpy as np
import tifffile


def list_tiffs(input_dir, pattern=r".*\.tif{1,2}$"):
    """List TIFF files in *input_dir* matching *pattern*."""
    input_dir = Path(input_dir)
    regex = re.compile(pattern, re.IGNORECASE)
    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and regex.search(p.name)
    ]
    if not files:
        raise FileNotFoundError(
            "No TIFF files found in {}".format(input_dir)
        )
    return files


def image_kind(image):
    """Classify an image array as '2d' or '3d' for N2M workflows."""
    return shape_kind(image.shape)


def shape_kind(shape):
    """Classify a TIFF shape as '2d', '3d', or 'unsupported'."""
    if len(shape) == 2:
        return "2d"
    if len(shape) == 3 and shape[0] == 1:
        return "2d"
    if len(shape) == 3:
        return "3d"
    return "unsupported"


def inspect_tiff_inputs(input_files):
    """Return a list of dictionaries describing TIFF dimensions."""
    info = []
    for path in input_files:
        with tifffile.TiffFile(str(path)) as tif:
            shape = tuple(tif.series[0].shape)
        info.append({
            "path": Path(path),
            "shape": shape,
            "kind": shape_kind(shape),
        })
    return info


def validate_tiff_inputs(input_files, expected_kind, allow_3d_as_2d=False):
    """Validate TIFF dimensionality before training or prediction.

    expected_kind is '2d' or '3d'.  When allow_3d_as_2d is True, the 2D
    workflow may accept all-3D inputs for explicit slice-wise processing.
    Mixed 2D/3D folders are rejected.
    """
    info = inspect_tiff_inputs(input_files)
    kinds = sorted(set(item["kind"] for item in info))
    if "unsupported" in kinds:
        bad = [item for item in info if item["kind"] == "unsupported"][0]
        raise ValueError(
            "{}: unsupported TIFF shape {}. N2M expects 2D (YX) images "
            "or 3D (ZYX) stacks.".format(bad["path"], bad["shape"])
        )
    if len(kinds) > 1:
        lines = [
            "{}: {}".format(item["path"].name, item["shape"])
            for item in info
        ]
        raise ValueError(
            "Input folder mixes 2D and 3D TIFF files. Please separate them "
            "before running N2M:\n{}".format("\n".join(lines))
        )
    actual = kinds[0]
    if expected_kind == "2d":
        if actual == "2d":
            return info, actual
        if actual == "3d" and allow_3d_as_2d:
            return info, actual
        raise ValueError(
            "The 2D script found 3D stack input. Set "
            "SLICE_3D_AS_2D = True / pass --slice-3d-as-2d to train a "
            "2D network on Z slices. The full 3D network interface is "
            "available under experimental/."
        )
    if expected_kind == "3d":
        if actual == "3d":
            return info, actual
        raise ValueError(
            "The 3D script found 2D image input. Use run_n2m_auto_2d.py "
            "or predict_n2m_2d.py for 2D data."
        )
    raise ValueError("expected_kind must be '2d' or '3d'")


def model_spatial_ndim(model_dir):
    """Read a CSBDeep config.json and return 2 or 3 from its axes."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            "config.json not found in model directory: {}".format(model_dir)
        )
    with open(str(config_path), "r", encoding="utf-8") as f:
        config = json.load(f)
    axes = config.get("axes")
    if not axes:
        raise ValueError("Model config has no axes field: {}".format(config_path))
    return 3 if "Z" in axes.upper() else 2


def validate_model_dimension(model_dir, expected_ndim):
    """Raise a clear error if a CSBDeep model is 2D/3D mismatched."""
    actual = model_spatial_ndim(model_dir)
    if actual != expected_ndim:
        raise ValueError(
            "Model dimension mismatch: expected a {}D model, but {} is a "
            "{}D CSBDeep model.".format(expected_ndim, model_dir, actual)
        )
    return actual


def ensure_2d(image, path=None):
    """Return a 2D image, squeezing a leading singleton dimension if present."""
    if image.ndim == 3 and image.shape[0] == 1:
        image = image.squeeze(axis=0)
    if image.ndim != 2:
        msg = "Expected 2D image, got shape {}".format(image.shape)
        if path is not None:
            msg = "{}: {}".format(path, msg)
        raise ValueError(msg)
    return image


def ensure_3d(image, path=None):
    """Return a validated 3D volume."""
    if image.ndim != 3:
        msg = "Expected 3D image, got shape {}".format(image.shape)
        if path is not None:
            msg = "{}: {}".format(path, msg)
        raise ValueError(msg)
    return image


def make_output_dir(base_dir, output_dir=None, prefix="n2m_outputs"):
    """Create and return a timestamped output directory."""
    base_dir = Path(base_dir)
    if output_dir is not None:
        out = base_dir / output_dir
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = base_dir / "{}_{}".format(prefix, ts)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_lines(path, lines):
    """Write *lines* (iterable of str) to *path*, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
