"""Neighbor2Mean pair generation -- core algorithm.

2D: non-overlapping scale x scale blocks, random source pixel per block,
    mean/sum target.
3D: preserve Z, block/randomize/downsample in YX per Z plane.
"""

import numpy as np


def _validate_params(scale, n_pairs, target_mode):
    """Validate pair generation parameters."""
    if scale < 2:
        raise ValueError("scale must be >= 2, got {}".format(scale))
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1, got {}".format(n_pairs))
    if target_mode not in ("mean", "sum"):
        raise ValueError(
            "target_mode must be 'mean' or 'sum', got '{}'".format(target_mode)
        )


def _generate_single_2d(image, scale, rng, target_mode):
    """Generate a single source/target pair from a 2D image."""
    height, width = image.shape
    out_height = height // scale
    out_width = width // scale
    if out_height < 1 or out_width < 1:
        raise ValueError(
            "Image {} is smaller than scale {}".format(image.shape, scale)
        )

    cropped = image[: out_height * scale, : out_width * scale]
    blocks = cropped.reshape(out_height, scale, out_width, scale).transpose(
        0, 2, 1, 3
    )

    rr = rng.randint(0, scale, size=(out_height, out_width))
    cc = rng.randint(0, scale, size=(out_height, out_width))
    source = blocks[
        np.arange(out_height)[:, None],
        np.arange(out_width)[None, :],
        rr,
        cc,
    ]

    block_sum = blocks.astype(np.float32).sum(axis=(2, 3))
    if target_mode == "mean":
        target = block_sum / float(scale * scale)
    else:
        target = block_sum

    return source.astype(np.float32), target.astype(np.float32)


def _generate_single_3d(volume, scale, rng, target_mode):
    """Generate a single source/target pair from a 3D volume."""
    depth, height, width = volume.shape
    out_height = height // scale
    out_width = width // scale
    if out_height < 1 or out_width < 1:
        raise ValueError(
            "Volume {} is smaller than scale {}".format(volume.shape, scale)
        )

    cropped = volume[:, : out_height * scale, : out_width * scale]
    blocks = (
        cropped
        .reshape(depth, out_height, scale, out_width, scale)
        .transpose(0, 1, 3, 2, 4)
    )

    rr = rng.randint(0, scale, size=(depth, out_height, out_width))
    cc = rng.randint(0, scale, size=(depth, out_height, out_width))
    source = blocks[
        np.arange(depth)[:, None, None],
        np.arange(out_height)[None, :, None],
        np.arange(out_width)[None, None, :],
        rr,
        cc,
    ]

    block_sum = blocks.astype(np.float32).sum(axis=(3, 4))
    if target_mode == "mean":
        target = block_sum / float(scale * scale)
    else:
        target = block_sum

    return source.astype(np.float32), target.astype(np.float32)


def generate_pairs_2d(image, scale=2, n_pairs=10, target_mode="mean", seed=42):
    """Generate source/target pairs from a 2D image.

    Parameters
    ----------
    image : np.ndarray
        2D input image (H, W).
    scale : int
        Block size for downsampling.
    n_pairs : int
        Number of random pairs to generate.
    target_mode : str
        "mean" or "sum" for the target pixel value.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pairs : list of (source, target) tuples
        Each array is float32.
    """
    if image.ndim != 2:
        raise ValueError(
            "Only 2D images are supported, got shape {}".format(image.shape)
        )
    _validate_params(scale, n_pairs, target_mode)
    rng = np.random.RandomState(seed)
    pairs = []
    for _ in range(n_pairs):
        pairs.append(_generate_single_2d(image, scale, rng, target_mode))
    return pairs


def generate_pairs_3d(volume, scale=2, n_pairs=10, target_mode="mean", seed=42):
    """Generate source/target pairs from a 3D volume.

    Scale is applied to YX only; Z is preserved.

    Parameters
    ----------
    volume : np.ndarray
        3D input volume (Z, Y, X).
    scale : int
        Block size for YX downsampling.
    n_pairs : int
        Number of random pairs to generate.
    target_mode : str
        "mean" or "sum".
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pairs : list of (source, target) tuples
        Each array is float32.
    """
    if volume.ndim != 3:
        raise ValueError(
            "Only 3D volumes are supported, got shape {}".format(volume.shape)
        )
    _validate_params(scale, n_pairs, target_mode)
    rng = np.random.RandomState(seed)
    pairs = []
    for _ in range(n_pairs):
        pairs.append(_generate_single_3d(volume, scale, rng, target_mode))
    return pairs


def save_pair_tiffs(input_files, pair_root, ndim, scale, n_pairs,
                    target_mode="mean", seed=42):
    """Generate and save training pairs as TIFF files.

    Parameters
    ----------
    input_files : list of Path
        Input TIFF file paths.
    pair_root : str or Path
        Root directory for output pairs.
    ndim : int
        2 or 3.
    scale : int
        Block size for downsampling.
    n_pairs : int
        Number of random pairs per input file.
    target_mode : str
        "mean" or "sum".
    seed : int
        Random seed.

    Returns
    -------
    source_dir, target_dir, written : Path, Path, list
    """
    from pathlib import Path

    import tifffile

    _validate_params(scale, n_pairs, target_mode)
    if ndim not in (2, 3):
        raise ValueError("ndim must be 2 or 3, got {}".format(ndim))

    pair_root = Path(pair_root)
    source_dir = pair_root / "sub_{}".format(scale)
    target_dir = pair_root / "gt_sub_{}".format(scale)
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    pair_fn = _generate_single_2d if ndim == 2 else _generate_single_3d
    rng = np.random.RandomState(seed)
    written = []

    for image_path in input_files:
        image = tifffile.imread(str(image_path))
        if ndim == 2 and image.ndim == 3 and image.shape[0] == 1:
            image = image.squeeze(axis=0)
        if image.ndim != ndim:
            raise ValueError(
                "{}: expected {}D TIFF data, got shape {}".format(
                    image_path, ndim, image.shape
                )
            )
        for rep in range(n_pairs):
            source, target = pair_fn(
                image, scale=scale, rng=rng, target_mode=target_mode
            )
            out_name = "{:02d}_{}".format(rep, Path(image_path).name)
            tifffile.imwrite(str(source_dir / out_name), source)
            tifffile.imwrite(str(target_dir / out_name), target)
            written.append(out_name)

    return source_dir, target_dir, written


def save_pair_tiffs_3d_slices_as_2d(input_files, pair_root, scale, n_pairs,
                                    target_mode="mean", seed=42):
    """Generate 2D training pairs from every Z slice of 3D TIFF stacks.

    This supports using a 2D CARE network on 3D data.  Z is not part of the
    network input; each slice is treated as an independent 2D training image.
    """
    from pathlib import Path

    import tifffile

    _validate_params(scale, n_pairs, target_mode)

    pair_root = Path(pair_root)
    source_dir = pair_root / "sub_{}".format(scale)
    target_dir = pair_root / "gt_sub_{}".format(scale)
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed)
    written = []

    for image_path in input_files:
        volume = tifffile.imread(str(image_path))
        if volume.ndim != 3 or volume.shape[0] == 1:
            raise ValueError(
                "{}: expected a 3D stack (Z,Y,X), got shape {}".format(
                    image_path, volume.shape
                )
            )
        for z in range(volume.shape[0]):
            image = volume[z]
            for rep in range(n_pairs):
                source, target = _generate_single_2d(
                    image, scale=scale, rng=rng, target_mode=target_mode
                )
                out_name = "{:02d}_z{:04d}_{}".format(
                    rep, z, Path(image_path).name
                )
                tifffile.imwrite(str(source_dir / out_name), source)
                tifffile.imwrite(str(target_dir / out_name), target)
                written.append(out_name)

    return source_dir, target_dir, written
