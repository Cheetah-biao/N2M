"""Patch extraction using CSBDeep."""


def prepare_training_npz(
    pair_root, source_dir, target_dir, axes, patch_size, n_patches
):
    """Extract training patches from paired TIFFs and save as NPZ.

    Parameters
    ----------
    pair_root : Path
    source_dir : Path
    target_dir : Path
    axes : str
        Image axes string, e.g. "YX" or "ZYX".
    patch_size : tuple of int
    n_patches : int

    Returns
    -------
    save_file, x_shape, y_shape, axes
    """
    from csbdeep.data import RawData, create_patches, no_background_patches

    raw_data = RawData.from_folder(
        basepath=str(pair_root),
        source_dirs=[source_dir.name],
        target_dir=target_dir.name,
        axes=axes,
    )
    save_file = pair_root / "training_data.npz"
    X, Y, axes_out = create_patches(
        raw_data=raw_data,
        patch_size=tuple(patch_size),
        patch_filter=no_background_patches(threshold=0.4, percentile=99.9),
        n_patches_per_image=n_patches,
        save_file=str(save_file),
    )
    return save_file, X.shape, Y.shape, axes_out
