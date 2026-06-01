# Installation

N2M runs on **Windows**, Linux, and macOS.  These instructions focus on
Windows; the steps are similar on other platforms.

## Prerequisites

- Python 3.9 or later
- conda (Miniconda or Anaconda) recommended
- A CUDA-capable GPU is optional -- CPU-only training works for small datasets

## Step 1: Create a conda environment

Use `--prefix` to place the environment outside the C drive if disk space is
limited.  The prefix path is an example only -- choose any location you prefer.

### CPU-only

```bash
conda env create --prefix <workspace>\envs\n2m-tf2-cpu -f envs/environment-windows-cpu.yml
conda activate <workspace>\envs\n2m-tf2-cpu
```

### GPU (native Windows, NVIDIA CUDA)

```bash
conda env create --prefix <workspace>\envs\n2m-tf2-gpu -f envs/environment-windows-gpu.yml
conda activate <workspace>\envs\n2m-tf2-gpu
```

If conda or pip reports proxy/SSL errors on Windows even though the browser can
open websites, run the same commands from `cmd.exe` with proxy auto-detection
disabled for that command:

```bat
set NO_PROXY=*
conda env create --prefix <workspace>\envs\n2m-tf2-cpu -f envs\environment-windows-cpu.yml
```

For native Windows GPU, use the TensorFlow 2.10.x line.  The GPU environment
file installs the matching CUDA/cuDNN runtime from conda-forge so those DLLs
are loaded from the active conda environment before older system CUDA folders
on PATH:

- CUDA Toolkit 11.2
- cuDNN 8.1
- A recent NVIDIA driver that supports your GPU

This matters because TensorFlow can list the GPU while still failing at the
first convolution if Windows loads an older `cudnn64_8.dll`.  A typical error is:

```text
Loaded runtime CuDNN library: 8.0.4 but source was compiled with: 8.1.0
DNN library is not found.
```

If you see this, activate the `n2m-tf2-gpu` environment and check which cuDNN is
found first:

```bat
where cudnn64_8.dll
```

The first result should be inside the active conda environment, for example
`<workspace>\envs\n2m-tf2-gpu\Library\bin\cudnn64_8.dll`, not an old system CUDA
directory.

If you run from PowerShell without fully activating conda, prepend the active
environment paths for the current terminal session:

```powershell
$env:Path = "<workspace>\envs\n2m-tf2-gpu\Library\bin;<workspace>\envs\n2m-tf2-gpu\Scripts;<workspace>\envs\n2m-tf2-gpu;" + $env:Path
```

Verify your GPU is visible:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## Step 2: Install N2M

```bash
cd N2M
pip install -e .
```

This installs N2M and all its dependencies, including CSBDeep.  CSBDeep is
a pip dependency and is **not** vendored in this repository.

## Step 3: Verify

```bash
python -c "import n2m; print('N2M', n2m.__version__)"
```

## Optional: install test dependencies

```bash
pip install -e ".[test]"
```

## Troubleshooting

**`CondaHTTPError`, `SSLEOFError`, or pip `check_hostname requires server_hostname`:**
Temporarily set `NO_PROXY=*` before running conda or pip.  This avoids a broken
Windows proxy auto-detection path while leaving your system proxy settings
unchanged.

**PowerShell prints an old conda path every time it starts:**
Open `$PROFILE` and remove or update the stale conda hook.  You can still
activate Anaconda from `cmd.exe` by calling the `activate.bat` inside your
Anaconda or Miniconda installation:

```bat
call <anaconda_root>\Scripts\activate.bat <anaconda_root>
```

**`DLL load failed` on Windows:**
Install the Microsoft Visual C++ Redistributable (vc_redist.x64.exe).

**`Could not load dynamic library 'cudnn64_8.dll'`:**
Activate the GPU conda environment and run `where cudnn64_8.dll`.  The first
result should be inside `...\n2m-tf2-gpu\Library\bin`.  If an old system CUDA
folder appears first, recreate the environment from
`envs\environment-windows-gpu.yml` or move the environment's `Library\bin`
earlier on PATH for that session.

**Out of GPU memory:**
Reduce `--batch-size` and `--patch-size`, or use `--gpu-memory-mb` to
limit TensorFlow GPU memory growth.
