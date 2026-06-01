"""Generate 3D N2M training pairs, train CARE, and run inference."""

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ===== User settings =====
# Edit these values and run this script directly for the simple workflow.
INPUT_DIR = r"test_data_3D"
OUTPUT_DIR = None
MODEL_NAME = None
USE_GPU = False
GPU_ID = "0"
GPU_MEMORY_MB = 24 * 1024

EPOCHS = 80
STEPS_PER_EPOCH = 400
BATCH_SIZE = 1
PATCH_SIZE = (16, 64, 64)
N_PAIRS_PER_IMAGE = 10
N_PATCHES_PER_IMAGE = 100
TARGET_MODE = "mean"
INFERENCE_PASSES = 2
N_TILES = (1, 4, 4)
SEED = 42
PREDICT_ONLY = False
SKIP_PREDICTION = False
PREPARE_ONLY = False
VALIDATION_SPLIT = 0.05
PATTERN = r".*\.tif{1,2}$"
# =========================

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate 3D Neighbor2Mean training pairs "
                    "(YX-only downsampling, Z preserved), train a "
                    "CSBDeep 3D CARE model, and run full-resolution "
                    "3D inference."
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
    p.add_argument("--patch-size", type=int, nargs=3, default=PATCH_SIZE)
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
    p.add_argument("--n-tiles", type=int, nargs=3, default=N_TILES)
    p.add_argument("--predict-only", action="store_true",
                   default=PREDICT_ONLY)
    p.add_argument("--prepare-only", action="store_true",
                   default=PREPARE_ONLY)
    p.add_argument("--skip-prediction", action="store_true",
                   default=SKIP_PREDICTION)
    p.add_argument("--validation-split", type=float, default=VALIDATION_SPLIT)
    p.add_argument("--inference-passes", type=int, default=INFERENCE_PASSES)
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from n2m.workflows import run_auto_3d

    run_auto_3d(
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
        n_tiles=tuple(args.n_tiles),
        predict_only=args.predict_only,
        prepare_only=args.prepare_only,
        skip_prediction=args.skip_prediction,
        validation_split=args.validation_split,
        inference_passes=args.inference_passes,
        gpu_memory_mb=args.gpu_memory_mb,
    )


if __name__ == "__main__":
    main()
