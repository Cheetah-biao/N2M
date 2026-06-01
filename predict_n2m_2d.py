"""Load a trained 2D CARE model and predict input TIFFs."""

import argparse
import os
from pathlib import Path

# ===== User settings =====
# Edit these values and run this script directly for simple prediction.
INPUT_DIR = r"test_data"
MODEL_DIR = r""
OUTPUT_DIR = None
USE_GPU = False
GPU_ID = "0"
N_TILES = None
INFERENCE_PASSES = 2
SLICE_3D_AS_2D = False
PATTERN = r".*\.tif{1,2}$"
# =========================


def parse_args():
    p = argparse.ArgumentParser(
        description="Load a trained 2D CSBDeep CARE model and run "
                    "prediction on input TIFF images."
    )
    default_gpu = GPU_ID if USE_GPU else "-1"
    p.add_argument("--input-dir", type=Path, default=Path(INPUT_DIR),
                   help="Directory of input TIFF files.")
    p.add_argument("--model-dir", type=Path,
                   default=Path(MODEL_DIR) if MODEL_DIR else None,
                   help="Path to the CSBDeep model folder containing "
                        "config.json and weights.")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                   help="Output directory for predictions.")
    p.add_argument("--n-tiles", type=int, nargs=2, default=N_TILES,
                   help="Tile count for tiled prediction (Y X).")
    p.add_argument("--inference-passes", type=int, default=INFERENCE_PASSES)
    p.add_argument("--pattern", default=PATTERN)
    p.add_argument("--gpu", default=default_gpu,
                   help="CUDA_VISIBLE_DEVICES value (-1 for CPU).")
    p.add_argument("--slice-3d-as-2d", action="store_true",
                   default=SLICE_3D_AS_2D,
                   help="Restore ZYX stacks slice-by-slice with a 2D model.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.model_dir is None:
        raise SystemExit(
            "MODEL_DIR is empty. Set MODEL_DIR at the top of this script "
            "or pass --model-dir."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from n2m.workflows import run_predict_2d

    run_predict_2d(
        input_dir=args.input_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        n_tiles=tuple(args.n_tiles) if args.n_tiles else None,
        inference_passes=args.inference_passes,
        pattern=args.pattern,
        slice_3d_as_2d=args.slice_3d_as_2d,
    )


if __name__ == "__main__":
    main()
