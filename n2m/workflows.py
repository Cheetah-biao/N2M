"""Top-level workflows: auto train/predict and direct predict for 2D/3D."""

import datetime
import time
from pathlib import Path

import numpy as np
import tifffile

from .data import (
    list_tiffs,
    make_output_dir,
    validate_model_dimension,
    validate_tiff_inputs,
    write_lines,
)
from .models import load_model
from .pairs import save_pair_tiffs, save_pair_tiffs_3d_slices_as_2d
from .patches import prepare_training_npz
from .predict import predict_2d, predict_3d
from .train import train_model


def _require_existing_model(model_dir, model_name):
    """Verify a trained CARE model exists on disk."""
    model_path = Path(model_dir) / model_name
    required = ["config.json", "weights_best.h5"]
    missing = [n for n in required if not (model_path / n).exists()]
    if not model_path.exists() or missing:
        detail = ", missing: {}".format(", ".join(missing)) if missing else ""
        raise FileNotFoundError(
            "Model not found or incomplete: {}{}".format(model_path, detail)
        )


def _write_run_summary(output_dir, lines, extra=None):
    """Write run_summary.txt to *output_dir*."""
    if extra:
        lines = list(lines)
        lines.extend(extra)
    write_lines(output_dir / "run_summary.txt", lines)


def run_auto_2d(
    input_dir,
    output_dir=None,
    model_name=None,
    scale=2,
    epochs=10,
    steps_per_epoch=400,
    batch_size=8,
    patch_size=(64, 64),
    n_patches_per_image=100,
    n_pairs_per_image=10,
    target_mode="mean",
    seed=42,
    pattern=r".*\.tif{1,2}$",
    n_tiles=None,
    prepare_only=False,
    skip_prediction=False,
    validation_split=0.05,
    inference_passes=2,
    gpu_memory_mb=24 * 1024,
    slice_3d_as_2d=False,
):
    """Run the full N2M 2D automatic pipeline.

    1. Generate N2M training pair TIFFs
    2. Create training_data.npz
    3. Train a CSBDeep CARE model
    4. Predict input images with the trained model (unless skipped)
    5. Write run_summary.txt
    """
    from csbdeep.utils.tf import limit_gpu_memory

    limit_gpu_memory(None, allow_growth=True, total_memory=gpu_memory_mb)

    input_dir = Path(input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    model_name = model_name or "n2m_auto_2d"
    output_dir = make_output_dir(input_dir, output_dir, prefix="n2m_auto_2d")
    pair_root = output_dir / "training_pairs"
    model_dir = output_dir / "models"
    prediction_dir = output_dir / "predictions"

    input_files = list_tiffs(input_dir, pattern)
    _, input_kind = validate_tiff_inputs(
        input_files, "2d", allow_3d_as_2d=slice_3d_as_2d
    )
    print("Found {} input TIFF(s).".format(len(input_files)))
    print("Input mode: {}".format(
        "3D stacks sliced as 2D" if input_kind == "3d" else "2D images"
    ))
    print("Output directory: {}".format(output_dir))

    if input_kind == "3d":
        source_dir, target_dir, pair_names = save_pair_tiffs_3d_slices_as_2d(
            input_files=input_files,
            pair_root=pair_root,
            scale=scale,
            n_pairs=n_pairs_per_image,
            target_mode=target_mode,
            seed=seed,
        )
    else:
        source_dir, target_dir, pair_names = save_pair_tiffs(
            input_files=input_files,
            pair_root=pair_root,
            ndim=2,
            scale=scale,
            n_pairs=n_pairs_per_image,
            target_mode=target_mode,
            seed=seed,
        )
    print("Generated {} training pair(s).".format(len(pair_names)))

    training_npz, x_shape, y_shape, axes = prepare_training_npz(
        pair_root=pair_root,
        source_dir=source_dir,
        target_dir=target_dir,
        axes="YX",
        patch_size=patch_size,
        n_patches=n_patches_per_image,
    )
    print("Saved training data: {}".format(training_npz))
    print("X shape: {}, Y shape: {}, axes: {}".format(x_shape, y_shape, axes))

    prediction_outputs = []
    history_keys = None
    if prepare_only:
        print("Prepare-only mode: skipping training and prediction.")
    else:
        model, history = train_model(
            training_npz=training_npz,
            model_dir=model_dir,
            model_name=model_name,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            batch_size=batch_size,
            validation_split=validation_split,
        )
        history_keys = history.keys()
        if not skip_prediction:
            model = load_model(model_dir, model_name)
            prediction_outputs = predict_2d(
                model=model,
                input_files=input_files,
                prediction_dir=prediction_dir,
                n_tiles=n_tiles,
                inference_passes=inference_passes,
                slice_3d_as_2d=slice_3d_as_2d,
            )
            print("Saved {} prediction(s).".format(len(prediction_outputs)))

    summary_lines = [
        "N2M 2D automatic run",
        "input_dir: {}".format(input_dir),
        "scale: {}".format(scale),
        "target_mode: {}".format(target_mode),
        "patch_size: {}".format(tuple(patch_size)),
        "epochs: {}".format(epochs),
        "steps_per_epoch: {}".format(steps_per_epoch),
        "batch_size: {}".format(batch_size),
        "n_pairs_per_image: {}".format(n_pairs_per_image),
        "n_patches_per_image: {}".format(n_patches_per_image),
        "inference_passes: {}".format(inference_passes),
        "slice_3d_as_2d: {}".format(slice_3d_as_2d),
    ]
    extra = []
    if prepare_only:
        extra.append("training_pairs: {}".format(len(pair_names)))
        extra.append("training_npz: {}".format(training_npz))
        extra.append("predictions: N/A (prepare-only)")
    else:
        extra.append("training_pairs: {}".format(len(pair_names)))
        extra.append("training_npz: {}".format(training_npz))
        extra.append("predictions: {}".format(len(prediction_outputs)))
        if history_keys:
            extra.append(
                "history_keys: {}".format(", ".join(sorted(history_keys)))
            )
    _write_run_summary(output_dir, summary_lines, extra)
    print("Run summary: {}".format(output_dir / "run_summary.txt"))


def run_auto_3d(
    input_dir,
    output_dir=None,
    model_name=None,
    scale=2,
    epochs=10,
    steps_per_epoch=400,
    batch_size=1,
    patch_size=(16, 64, 64),
    n_patches_per_image=100,
    n_pairs_per_image=10,
    target_mode="mean",
    seed=42,
    pattern=r".*\.tif{1,2}$",
    n_tiles=(1, 4, 4),
    predict_only=False,
    prepare_only=False,
    skip_prediction=False,
    validation_split=0.05,
    inference_passes=2,
    gpu_memory_mb=24 * 1024,
):
    """Run the full N2M 3D automatic pipeline.

    1. Generate N2M training pair TIFFs (YX-only downsampling, Z preserved)
    2. Create training_data.npz
    3. Train a CSBDeep CARE 3D model
    4. Predict input volumes with the trained model (unless skipped)
    5. Write run_summary.txt

    Supports --predict-only: load existing model from
    *output_dir*/models/<model-name> and predict into
    *output_dir*/predictions.
    """
    from csbdeep.utils.tf import limit_gpu_memory

    limit_gpu_memory(None, allow_growth=True, total_memory=gpu_memory_mb)

    input_dir = Path(input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    model_name = model_name or "n2m_auto_3d"

    if predict_only:
        if output_dir is None:
            raise ValueError(
                "--output-dir is required when --predict-only is set"
            )
        output_dir = Path(output_dir).resolve()
        if not output_dir.exists():
            raise FileNotFoundError(output_dir)
        model_dir = output_dir / "models"
        prediction_dir = output_dir / "predictions"

        input_files = list_tiffs(input_dir, pattern)
        validate_tiff_inputs(input_files, "3d")
        print("Found {} input TIFF(s).".format(len(input_files)))
        print("Predict-only mode: loading model from {}".format(
            model_dir / model_name
        ))
        _require_existing_model(model_dir, model_name)
        validate_model_dimension(model_dir / model_name, 3)
        model = load_model(model_dir, model_name)
        prediction_outputs = predict_3d(
            model=model,
            input_files=input_files,
            prediction_dir=prediction_dir,
            n_tiles=n_tiles,
            inference_passes=inference_passes,
        )
        print("Saved {} prediction(s).".format(len(prediction_outputs)))

        summary_lines = [
            "N2M 3D automatic run (predict-only)",
            "input_dir: {}".format(input_dir),
            "scale: {}".format(scale),
            "target_mode: {}".format(target_mode),
            "patch_size: {}".format(tuple(patch_size)),
            "epochs: {}".format(epochs),
            "steps_per_epoch: {}".format(steps_per_epoch),
            "batch_size: {}".format(batch_size),
            "n_pairs_per_image: {}".format(n_pairs_per_image),
            "n_patches_per_image: {}".format(n_patches_per_image),
            "inference_passes: {}".format(inference_passes),
            "n_tiles: {}".format(tuple(n_tiles)),
        ]
        extra = [
            "training_pairs: N/A (predict-only)",
            "training_npz: N/A (predict-only)",
            "predictions: {}".format(len(prediction_outputs)),
        ]
        _write_run_summary(output_dir, summary_lines, extra)
        print("Run summary: {}".format(output_dir / "run_summary.txt"))
        return

    output_dir = make_output_dir(input_dir, output_dir, prefix="n2m_auto_3d")
    pair_root = output_dir / "training_pairs"
    model_dir = output_dir / "models"
    prediction_dir = output_dir / "predictions"

    input_files = list_tiffs(input_dir, pattern)
    validate_tiff_inputs(input_files, "3d")
    print("Found {} input TIFF(s).".format(len(input_files)))
    print("Output directory: {}".format(output_dir))

    source_dir, target_dir, pair_names = save_pair_tiffs(
        input_files=input_files,
        pair_root=pair_root,
        ndim=3,
        scale=scale,
        n_pairs=n_pairs_per_image,
        target_mode=target_mode,
        seed=seed,
    )
    print("Generated {} training pair(s).".format(len(pair_names)))

    training_npz, x_shape, y_shape, axes = prepare_training_npz(
        pair_root=pair_root,
        source_dir=source_dir,
        target_dir=target_dir,
        axes="ZYX",
        patch_size=patch_size,
        n_patches=n_patches_per_image,
    )
    print("Saved training data: {}".format(training_npz))
    print("X shape: {}, Y shape: {}, axes: {}".format(x_shape, y_shape, axes))

    prediction_outputs = []
    history_keys = None
    if prepare_only:
        print("Prepare-only mode: skipping training and prediction.")
    else:
        model, history = train_model(
            training_npz=training_npz,
            model_dir=model_dir,
            model_name=model_name,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            batch_size=batch_size,
            validation_split=validation_split,
        )
        history_keys = history.keys()
        if not skip_prediction:
            model = load_model(model_dir, model_name)
            prediction_outputs = predict_3d(
                model=model,
                input_files=input_files,
                prediction_dir=prediction_dir,
                n_tiles=n_tiles,
                inference_passes=inference_passes,
            )
            print("Saved {} prediction(s).".format(len(prediction_outputs)))

    summary_lines = [
        "N2M 3D automatic run",
        "input_dir: {}".format(input_dir),
        "scale: {}".format(scale),
        "target_mode: {}".format(target_mode),
        "patch_size: {}".format(tuple(patch_size)),
        "epochs: {}".format(epochs),
        "steps_per_epoch: {}".format(steps_per_epoch),
        "batch_size: {}".format(batch_size),
        "n_pairs_per_image: {}".format(n_pairs_per_image),
        "n_patches_per_image: {}".format(n_patches_per_image),
        "inference_passes: {}".format(inference_passes),
        "n_tiles: {}".format(tuple(n_tiles)),
    ]
    extra = []
    if prepare_only:
        extra.append("training_pairs: {}".format(len(pair_names)))
        extra.append("training_npz: {}".format(training_npz))
        extra.append("predictions: N/A (prepare-only)")
    else:
        extra.append("training_pairs: {}".format(len(pair_names)))
        extra.append("training_npz: {}".format(training_npz))
        extra.append("predictions: {}".format(len(prediction_outputs)))
        if history_keys:
            extra.append(
                "history_keys: {}".format(", ".join(sorted(history_keys)))
            )
    _write_run_summary(output_dir, summary_lines, extra)
    print("Run summary: {}".format(output_dir / "run_summary.txt"))


def run_predict_2d(
    input_dir,
    model_dir,
    output_dir=None,
    n_tiles=None,
    inference_passes=2,
    pattern=r".*\.tif{1,2}$",
    slice_3d_as_2d=False,
):
    """Load a trained 2D CARE model and predict all TIFFs in *input_dir*.

    *model_dir* points directly to the CSBDeep model folder containing
    config.json and weights.  The model name and basedir are inferred.
    """
    model_dir = Path(model_dir).resolve()
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            "config.json not found in model-dir: {}".format(model_dir)
        )
    model_name = model_dir.name
    basedir = model_dir.parent

    input_dir = Path(input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    if output_dir is None:
        output_dir = input_dir / "n2m_predict_2d"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = list_tiffs(input_dir, pattern)
    _, input_kind = validate_tiff_inputs(
        input_files, "2d", allow_3d_as_2d=slice_3d_as_2d
    )
    print("Found {} input TIFF(s).".format(len(input_files)))
    print("Input mode: {}".format(
        "3D stacks sliced as 2D" if input_kind == "3d" else "2D images"
    ))
    print("Model: {}".format(model_dir))
    print("Output directory: {}".format(output_dir))

    _require_existing_model(basedir, model_name)
    validate_model_dimension(model_dir, 2)
    model = load_model(basedir, model_name)

    outputs = predict_2d(
        model=model,
        input_files=input_files,
        prediction_dir=output_dir,
        n_tiles=n_tiles,
        inference_passes=inference_passes,
        slice_3d_as_2d=slice_3d_as_2d,
    )
    print("Saved {} prediction(s).".format(len(outputs)))

    summary_lines = [
        "N2M 2D prediction run",
        "input_dir: {}".format(input_dir),
        "model_dir: {}".format(model_dir),
        "n_tiles: {}".format(tuple(n_tiles) if n_tiles else "None"),
        "inference_passes: {}".format(inference_passes),
        "slice_3d_as_2d: {}".format(slice_3d_as_2d),
        "predictions: {}".format(len(outputs)),
    ]
    _write_run_summary(output_dir, summary_lines)
    print("Run summary: {}".format(output_dir / "run_summary.txt"))


def run_predict_3d(
    input_dir,
    model_dir,
    output_dir=None,
    n_tiles=(1, 4, 4),
    inference_passes=2,
    pattern=r".*\.tif{1,2}$",
):
    """Load a trained 3D CARE model and predict all TIFFs in *input_dir*.

    *model_dir* points directly to the CSBDeep model folder containing
    config.json and weights.  The model name and basedir are inferred.
    """
    model_dir = Path(model_dir).resolve()
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            "config.json not found in model-dir: {}".format(model_dir)
        )
    model_name = model_dir.name
    basedir = model_dir.parent

    input_dir = Path(input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    if output_dir is None:
        output_dir = input_dir / "n2m_predict_3d"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = list_tiffs(input_dir, pattern)
    validate_tiff_inputs(input_files, "3d")
    print("Found {} input TIFF(s).".format(len(input_files)))
    print("Model: {}".format(model_dir))
    print("Output directory: {}".format(output_dir))

    _require_existing_model(basedir, model_name)
    validate_model_dimension(model_dir, 3)
    model = load_model(basedir, model_name)

    outputs = predict_3d(
        model=model,
        input_files=input_files,
        prediction_dir=output_dir,
        n_tiles=n_tiles,
        inference_passes=inference_passes,
    )
    print("Saved {} prediction(s).".format(len(outputs)))

    summary_lines = [
        "N2M 3D prediction run",
        "input_dir: {}".format(input_dir),
        "model_dir: {}".format(model_dir),
        "n_tiles: {}".format(tuple(n_tiles)),
        "inference_passes: {}".format(inference_passes),
        "predictions: {}".format(len(outputs)),
    ]
    _write_run_summary(output_dir, summary_lines)
    print("Run summary: {}".format(output_dir / "run_summary.txt"))
