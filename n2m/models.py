"""Model creation and loading via CSBDeep CARE."""


def create_model(
    axes,
    n_channel_in,
    n_channel_out,
    model_dir,
    model_name,
    epochs,
    steps_per_epoch,
    batch_size,
    unet_kern_size=3,
):
    """Create a CSBDeep CARE model with the given config.

    Returns
    -------
    model : CARE
    """
    from csbdeep.models import CARE, Config

    config = Config(
        axes,
        n_channel_in,
        n_channel_out,
        unet_kern_size=unet_kern_size,
        train_batch_size=batch_size,
        train_epochs=epochs,
        train_steps_per_epoch=steps_per_epoch,
    )
    model = CARE(config, model_name, basedir=str(model_dir))
    return model


def load_model(model_dir, model_name):
    """Load a trained CARE model from disk."""
    from csbdeep.models import CARE

    return CARE(config=None, name=model_name, basedir=str(model_dir))
