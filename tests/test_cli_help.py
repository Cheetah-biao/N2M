"""Verify release and experimental scripts respond to --help.

Uses subprocess -- does not import TensorFlow or CSBDeep.
"""

import subprocess
import sys
from pathlib import Path

_RELEASE = Path(__file__).resolve().parent.parent
_SCRIPTS = [
    "run_n2m_auto_2d.py",
    "predict_n2m_2d.py",
    "experimental/run_n2m_auto_3d.py",
    "experimental/predict_n2m_3d.py",
]


def _run_help(script_name):
    """Run `python <script> --help` and return (returncode, stdout, stderr)."""
    script_path = _RELEASE / script_name
    if not script_path.exists():
        raise FileNotFoundError(str(script_path))
    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(_RELEASE),
    )
    return result.returncode, result.stdout, result.stderr


def test_help_run_n2m_auto_2d():
    code, stdout, stderr = _run_help("run_n2m_auto_2d.py")
    assert code == 0, "exit={} stderr={}".format(code, stderr)
    assert "--input-dir" in stdout, "missing --input-dir in help output"


def test_help_run_n2m_auto_3d():
    code, stdout, stderr = _run_help("experimental/run_n2m_auto_3d.py")
    assert code == 0, "exit={} stderr={}".format(code, stderr)
    assert "--input-dir" in stdout, "missing --input-dir in help output"


def test_help_predict_n2m_2d():
    code, stdout, stderr = _run_help("predict_n2m_2d.py")
    assert code == 0, "exit={} stderr={}".format(code, stderr)
    assert "--model-dir" in stdout, "missing --model-dir in help output"


def test_help_predict_n2m_3d():
    code, stdout, stderr = _run_help("experimental/predict_n2m_3d.py")
    assert code == 0, "exit={} stderr={}".format(code, stderr)
    assert "--model-dir" in stdout, "missing --model-dir in help output"
