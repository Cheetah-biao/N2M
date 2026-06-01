"""Verify --predict-only and --model-dir CLI arguments.

Does not import TensorFlow or CSBDeep -- inspects argparse registrations
and help text via subprocess.
"""

import subprocess
import sys
from pathlib import Path

_RELEASE = Path(__file__).resolve().parent.parent


def _get_help_text(script_name):
    """Return help text for a script."""
    script = _RELEASE / script_name
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(_RELEASE),
    )
    return result.stdout


def test_3d_auto_has_predict_only():
    """run_n2m_auto_3d.py exposes --predict-only."""
    help_text = _get_help_text("experimental/run_n2m_auto_3d.py")
    assert "--predict-only" in help_text, (
        "3D auto script missing --predict-only"
    )


def test_2d_auto_lacks_predict_only():
    """run_n2m_auto_2d.py should NOT expose --predict-only."""
    help_text = _get_help_text("run_n2m_auto_2d.py")
    assert "--predict-only" not in help_text, (
        "2D auto script should not have --predict-only"
    )


def test_2d_scripts_expose_slice_3d_as_2d():
    """2D auto/direct prediction expose explicit stack slicing mode."""
    auto_help = _get_help_text("run_n2m_auto_2d.py")
    predict_help = _get_help_text("predict_n2m_2d.py")
    assert "--slice-3d-as-2d" in auto_help
    assert "--slice-3d-as-2d" in predict_help


def test_predict_2d_requires_model_dir():
    """predict_n2m_2d.py --help shows --model-dir as required."""
    help_text = _get_help_text("predict_n2m_2d.py")
    assert "--model-dir" in help_text, (
        "predict_2d missing --model-dir in help"
    )


def test_predict_3d_requires_model_dir():
    """predict_n2m_3d.py --help shows --model-dir as required."""
    help_text = _get_help_text("experimental/predict_n2m_3d.py")
    assert "--model-dir" in help_text, (
        "predict_3d missing --model-dir in help"
    )


def test_predict_2d_rejects_missing_model_dir():
    """predict_n2m_2d.py errors when --model-dir/default MODEL_DIR is missing."""
    script = _RELEASE / "predict_n2m_2d.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input-dir", "."],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(_RELEASE),
    )
    # Should fail because --model-dir/default MODEL_DIR is required.
    assert result.returncode != 0, (
        "expected non-zero exit without --model-dir"
    )
    combined = (result.stderr + result.stdout).lower()
    assert "model" in combined, (
        "error should mention model"
    )


def test_predict_3d_rejects_missing_model_dir():
    """predict_n2m_3d.py errors when --model-dir/default MODEL_DIR is missing."""
    script = _RELEASE / "experimental" / "predict_n2m_3d.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input-dir", "."],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(_RELEASE),
    )
    assert result.returncode != 0, (
        "expected non-zero exit without --model-dir"
    )
    combined = (result.stderr + result.stdout).lower()
    assert "model" in combined, (
        "error should mention model"
    )
