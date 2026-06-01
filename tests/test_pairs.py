"""Lightweight unit tests for N2M pair generation.

Does NOT import TensorFlow or CSBDeep -- tests only the pure-numpy
pair-generation functions in n2m.pairs.
"""

import sys
from pathlib import Path
import json

import numpy as np
import tifffile

_RELEASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_RELEASE))

from n2m.pairs import generate_pairs_2d, generate_pairs_3d
from n2m.data import validate_model_dimension, validate_tiff_inputs


def test_2d_target_mean():
    """Target should be the block mean, not the block sum."""
    rng = np.random.RandomState(42)
    image = rng.uniform(0, 1000, (128, 128)).astype(np.float32)

    pairs = generate_pairs_2d(image, scale=2, n_pairs=5,
                              target_mode="mean", seed=99)
    for source, target in pairs:
        assert source.shape == (64, 64), "source shape mismatch"
        assert target.shape == (64, 64), "target shape mismatch"
        assert source.dtype == np.float32
        assert target.dtype == np.float32

    # Verify target mean is close to image mean (preserved by averaging)
    image_mean = image.mean()
    target_means = [t.mean() for _, t in pairs]
    avg_target_mean = np.mean(target_means)
    rel_diff = abs(avg_target_mean - image_mean) / max(image_mean, 1e-6)
    assert rel_diff < 0.15, (
        "target mean {:.2f} too far from image mean {:.2f}".format(
            avg_target_mean, image_mean
        )
    )


def test_2d_target_sum():
    """In sum mode, target values are scale^2 times the mean."""
    image = np.ones((64, 64), dtype=np.float32) * 100.0
    pairs = generate_pairs_2d(image, scale=2, n_pairs=3,
                              target_mode="sum", seed=42)
    for _, target in pairs:
        assert target.shape == (32, 32)
        assert abs(target.mean() - 400.0) < 1.0, (
            "with constant input, sum target should be scale^2 * input"
        )


def test_3d_z_preserved():
    """3D downsampling preserves Z, downsamples YX by scale."""
    rng = np.random.RandomState(7)
    volume = rng.uniform(0, 500, (16, 64, 64)).astype(np.float32)

    pairs = generate_pairs_3d(volume, scale=2, n_pairs=3,
                              target_mode="mean", seed=123)
    for source, target in pairs:
        assert source.shape == (16, 32, 32), (
            "Z preserved, YX halved: expected (16,32,32) got {}".format(
                source.shape
            )
        )
        assert target.shape == (16, 32, 32), (
            "target shape mismatch: {}".format(target.shape)
        )
        assert source.dtype == np.float32
        assert target.dtype == np.float32


def test_3d_z_preserved_scale_4():
    """Scale-4 3D: Z preserved, YX quartered."""
    volume = np.zeros((8, 64, 64), dtype=np.float32)
    volume[:, 16:48, 16:48] = 200.0

    pairs = generate_pairs_3d(volume, scale=4, n_pairs=2,
                              target_mode="mean", seed=1)
    for source, target in pairs:
        assert source.shape == (8, 16, 16), (
            "expected (8,16,16) got {}".format(source.shape)
        )
        assert target.shape == (8, 16, 16)


def test_invalid_ndim():
    """2D function rejects 3D input and vice versa."""
    rng = np.random.RandomState(0)
    img2d = rng.uniform(0, 1, (32, 32)).astype(np.float32)
    vol3d = rng.uniform(0, 1, (4, 32, 32)).astype(np.float32)

    try:
        generate_pairs_2d(vol3d, n_pairs=1)
        assert False, "should have raised ValueError"
    except ValueError:
        pass

    try:
        generate_pairs_3d(img2d, n_pairs=1)
        assert False, "should have raised ValueError"
    except ValueError:
        pass


def test_validate_tiff_inputs_rejects_mixed_2d_3d(tmp_path):
    tifffile.imwrite(str(tmp_path / "img2d.tif"), np.zeros((16, 16), np.uint16))
    tifffile.imwrite(
        str(tmp_path / "vol3d.tif"), np.zeros((3, 16, 16), np.uint16)
    )
    files = sorted(tmp_path.glob("*.tif"))
    try:
        validate_tiff_inputs(files, "2d")
        assert False, "mixed 2D/3D folder should fail"
    except ValueError as exc:
        assert "mixes 2D and 3D" in str(exc)


def test_validate_tiff_inputs_allows_3d_as_2d_when_explicit(tmp_path):
    tifffile.imwrite(
        str(tmp_path / "vol3d.tif"), np.zeros((3, 16, 16), np.uint16)
    )
    files = sorted(tmp_path.glob("*.tif"))
    _, kind = validate_tiff_inputs(files, "2d", allow_3d_as_2d=True)
    assert kind == "3d"


def test_validate_tiff_inputs_2d_rejects_3d_by_default(tmp_path):
    tifffile.imwrite(
        str(tmp_path / "vol3d.tif"), np.zeros((3, 16, 16), np.uint16)
    )
    files = sorted(tmp_path.glob("*.tif"))
    try:
        validate_tiff_inputs(files, "2d")
        assert False, "3D input should fail in normal 2D mode"
    except ValueError as exc:
        assert "SLICE_3D_AS_2D" in str(exc)


def test_validate_model_dimension_rejects_mismatch(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "weights_best.h5").write_bytes(b"placeholder")
    with open(str(model_dir / "config.json"), "w", encoding="utf-8") as f:
        json.dump({"axes": "ZYXC"}, f)
    try:
        validate_model_dimension(model_dir, 2)
        assert False, "2D prediction should reject a 3D model"
    except ValueError as exc:
        assert "Model dimension mismatch" in str(exc)
