"""Generate small synthetic 2D/3D TIFF files for demo and testing.

Creates reproducible single-channel images with synthetic structures and
Poisson-like noise.  Requires only numpy and tifffile -- no TensorFlow or
CSBDeep needed.

Usage:
    python examples/make_demo_data.py
"""

import os
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_RELEASE_DIR = _SCRIPT_DIR.parent
_OUTPUT_2D = _RELEASE_DIR / "demo_data_2d"
_OUTPUT_3D = _RELEASE_DIR / "demo_data_3d"

_SEED = 42
_2D_SHAPE = (256, 256)
_3D_SHAPE = (16, 128, 128)
_PEAK = 2000.0
_BG = 100.0


def _add_structures(canvas, rng):
    """Add synthetic blob and line structures to a 2D or 3D canvas."""
    from scipy.ndimage import gaussian_filter

    if canvas.ndim == 2:
        # blobs
        for _ in range(8):
            cy = rng.randint(10, canvas.shape[0] - 10)
            cx = rng.randint(10, canvas.shape[1] - 10)
            rr = rng.randint(5, 25)
            y0 = max(0, cy - rr)
            y1 = min(canvas.shape[0], cy + rr)
            x0 = max(0, cx - rr)
            x1 = min(canvas.shape[1], cx + rr)
            Y, X = np.ogrid[y0:y1, x0:x1]
            d2 = ((Y - cy) ** 2 + (X - cx) ** 2) / float(rr * rr)
            mask = d2 <= 1.0
            canvas[y0:y1, x0:x1][mask] += _PEAK * (1.0 - d2[mask])

        # lines
        for _ in range(4):
            y0 = rng.randint(0, canvas.shape[0] - 40)
            x0 = rng.randint(0, canvas.shape[1] - 40)
            length = rng.randint(30, 100)
            angle = rng.uniform(0, 2 * np.pi)
            dy = int(length * np.sin(angle))
            dx = int(length * np.cos(angle))
            y1 = min(canvas.shape[0] - 1, max(0, y0 + dy))
            x1 = min(canvas.shape[1] - 1, max(0, x0 + dx))
            rr_d, cc_d = _bresenham_line(y0, x0, y1, x1)
            canvas[rr_d, cc_d] += _PEAK * 0.6

    else:  # 3D
        for _ in range(8):
            cz = rng.randint(2, canvas.shape[0] - 2)
            cy = rng.randint(10, canvas.shape[1] - 10)
            cx = rng.randint(10, canvas.shape[2] - 10)
            rr = rng.randint(5, 20)
            y0 = max(0, cy - rr)
            y1 = min(canvas.shape[1], cy + rr)
            x0 = max(0, cx - rr)
            x1 = min(canvas.shape[2], cx + rr)
            Y2, X2 = np.ogrid[y0:y1, x0:x1]
            d2_2d = ((Y2 - cy) ** 2 + (X2 - cx) ** 2) / float(rr * rr)
            mask_2d = d2_2d <= 1.0
            for zi in range(max(0, cz - 2), min(canvas.shape[0], cz + 3)):
                dz = abs(zi - cz) / 3.0
                if dz > 1:
                    continue
                canvas[zi, y0:y1, x0:x1][mask_2d] += (
                    _PEAK * (1.0 - d2_2d[mask_2d]) * (1.0 - dz)
                )
    return canvas


def _bresenham_line(y0, x0, y1, x1):
    """Return (row_indices, col_indices) for a Bresenham line."""
    length = max(abs(y1 - y0), abs(x1 - x0))
    if length == 0:
        return np.array([y0]), np.array([x0])
    yy = np.linspace(y0, y1, length + 1).round().astype(int)
    xx = np.linspace(x0, x1, length + 1).round().astype(int)
    return yy, xx


def _apply_noise(clean, rng):
    """Add Poisson-like shot noise and read noise."""
    noisy = rng.poisson(np.maximum(clean, 0.1)).astype(np.float32)
    noisy += rng.normal(scale=2.0, size=noisy.shape).astype(np.float32)
    return np.maximum(noisy, 0.0)


def _save_tiff(path, image):
    """Save a float32 image as uint16 TIFF."""
    import tifffile

    clipped = np.clip(image, 0, 65535).astype(np.uint16)
    tifffile.imwrite(str(path), clipped)


def generate_2d_demo(output_dir, seed=_SEED):
    """Generate synthetic 2D demo TIFF files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    for i in range(3):
        canvas = np.full(_2D_SHAPE, _BG, dtype=np.float32)
        _add_structures(canvas, rng)
        clean = canvas.copy()
        noisy = _apply_noise(clean, rng)
        _save_tiff(output_dir / "demo_2d_{:02d}.tif".format(i), noisy)
        print(
            "  demo_2d_{:02d}.tif  shape={}  min={:.0f}  max={:.0f}  "
            "mean={:.1f}".format(
                i, noisy.shape, noisy.min(), noisy.max(), noisy.mean()
            )
        )

    print("2D demo data written to {}".format(output_dir))


def generate_3d_demo(output_dir, seed=_SEED):
    """Generate synthetic 3D demo TIFF volumes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    for i in range(3):
        canvas = np.full(_3D_SHAPE, _BG, dtype=np.float32)
        _add_structures(canvas, rng)
        clean = canvas.copy()
        noisy = _apply_noise(clean, rng)
        _save_tiff(output_dir / "demo_3d_{:02d}.tif".format(i), noisy)
        print(
            "  demo_3d_{:02d}.tif  shape={}  min={:.0f}  max={:.0f}  "
            "mean={:.1f}".format(
                i, noisy.shape, noisy.min(), noisy.max(), noisy.mean()
            )
        )

    print("3D demo data written to {}".format(output_dir))


def main():
    print("Generating N2M synthetic demo data (seed={})".format(_SEED))
    generate_2d_demo(_OUTPUT_2D)
    generate_3d_demo(_OUTPUT_3D)
    print("Done.")


if __name__ == "__main__":
    main()
