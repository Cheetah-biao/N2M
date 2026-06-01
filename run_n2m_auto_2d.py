"""Generate 2D N2M training pairs, train CARE, and run inference."""

import argparse
import os
from pathlib import Path

# ===== User settings =====
# Edit these values and run this script directly for the simple workflow.
INPUT_DIR = r"test_data"
OUTPUT_DIR = None
MODEL_NAME = None
USE_GPU = False
GPU_ID = "0"
GPU_MEMORY_MB = 24 * 1024
SLICE_3D_AS_2D = False

EPOCHS = 10
STEPS_PER_EPOCH = 400
BATCH_SIZE = 8
PATCH_SIZE = (64, 64)
N_PAIRS_PER_IMAGE = 10
N_PATCHES_PER_IMAGE = 100
TARGET_MODE = "mean"
INFERENCE_PASSES = 2
N_TILES = None
SEED = 42
SKIP_PREDICTION = False
PREPARE_ONLY = False
VALIDATION_SPLIT = 0.05
PATTERN = r".*\.tif{1,2}$"
# =========================

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate 2D Neighbor2Mean training pairs, train a "
                    "CSBDeep CARE model, and run full-resolution inference."
    )
    default_gpu = GPU_ID if USE_GPU else "-1"
    p.add_argument("--input-dir", type=Path, default=Path(INPUT_DIR),
                   help="Directory of input TIFF files.")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--model-name", default=MODEL_NAME)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--patch-size", type=int, nargs=2, default=PATCH_SIZE)
    p.add_argument("--n-patches-per-image", type=int,
                   default=N_PATCHES_PER_IMAGE)
    p.add_argument("--n-pairs-per-image", type=int,
                   default=N_PAIRS_PER_IMAGE)
    p.add_argument("--target-mode", choices=("mean", "sum"),
                   default=TARGET_MODE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--gpu", default=default_gpu,
                   help="CUDA_VISIBLE_DEVICES value (-1 for CPU).")
    p.add_argument("--gpu-memory-mb", type=int, default=GPU_MEMORY_MB)
    p.add_argument("--pattern", default=PATTERN)
    p.add_argument("--n-tiles", type=int, nargs=2, default=N_TILES)
    p.add_argument("--prepare-only", action="store_true",
                   default=PREPARE_ONLY)
    p.add_argument("--skip-prediction", action="store_true",
                   default=SKIP_PREDICTION)
    p.add_argument("--validation-split", type=float, default=VALIDATION_SPLIT)
    p.add_argument("--inference-passes", type=int, default=INFERENCE_PASSES)
    p.add_argument("--slice-3d-as-2d", action="store_true",
                   default=SLICE_3D_AS_2D,
                   help="Treat ZYX stacks as Z independent 2D slices.")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from n2m.workflows import run_auto_2d

    run_auto_2d(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        scale=args.scale,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        patch_size=tuple(args.patch_size),
        n_patches_per_image=args.n_patches_per_image,
        n_pairs_per_image=args.n_pairs_per_image,
        target_mode=args.target_mode,
        seed=args.seed,
        pattern=args.pattern,
        n_tiles=tuple(args.n_tiles) if args.n_tiles else None,
        prepare_only=args.prepare_only,
        skip_prediction=args.skip_prediction,
        validation_split=args.validation_split,
        inference_passes=args.inference_passes,
        gpu_memory_mb=args.gpu_memory_mb,
        slice_3d_as_2d=args.slice_3d_as_2d,
    )


if __name__ == "__main__":
    main()
