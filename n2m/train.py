"""Training helpers for CSBDeep CARE models."""

import numpy as np


def train_model(
    training_npz,
    model_dir,
    model_name,
    epochs,
    steps_per_epoch,
    batch_size,
    validation_split=0.05,
):
    """Train a CARE model from an NPZ training data file.

    Returns (model, history_dict).
    """
    from csbdeep.io import load_training_data
    from csbdeep.models import CARE, Config
    from csbdeep.utils import axes_dict

    with np.load(str(training_npz)) as data:
        n_images = int(data["X"].shape[0])
    if n_images < 2:
        raise ValueError(
            "Need at least two patches for train/validation split."
        )

    n_val = int(round(n_images * validation_split))
    if n_val < 1:
        validation_split = 1.0 / n_images
    elif n_val >= n_images:
        validation_split = float(n_images - 1) / n_images

    (X, Y), (X_val, Y_val), axes = load_training_data(
        str(training_npz), validation_split=validation_split, verbose=True
    )
    channel = axes_dict(axes)["C"]
    n_channel_in = X.shape[channel]
    n_channel_out = Y.shape[channel]
    config = Config(
        axes,
        n_channel_in,
        n_channel_out,
        unet_kern_size=3,
        train_batch_size=batch_size,
        train_epochs=epochs,
        train_steps_per_epoch=steps_per_epoch,
    )
    model = CARE(config, model_name, basedir=str(model_dir))
    history = model.train(X, Y, validation_data=(X_val, Y_val))
    return model, history.history
