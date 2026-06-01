# Third-Party Notices

N2M depends on the following open-source packages.  Their licenses are
included with each package installation.

## Core Dependencies

| Package | Version | License | URL |
|---------|---------|---------|-----|
| CSBDeep | >=0.8,<0.9 | BSD-3-Clause | https://github.com/CSBDeep/CSBDeep |
| TensorFlow | Windows: 2.10.x; other platforms: >=2.10,<2.16 | Apache-2.0 | https://www.tensorflow.org |
| NumPy | * | BSD-3-Clause | https://numpy.org |
| SciPy | * | BSD-3-Clause | https://scipy.org |
| scikit-image | * | BSD-3-Clause | https://scikit-image.org |
| tifffile | * | BSD-3-Clause | https://github.com/cgohlke/tifffile |
| imageio | * | BSD-2-Clause | https://imageio.github.io |
| PyYAML | * | MIT | https://pyyaml.org |

## Optional GPU Runtime

The Windows GPU conda environment installs these NVIDIA runtime packages from
conda-forge so TensorFlow 2.10 loads a compatible CUDA/cuDNN stack from the
active environment.

| Package | Version | License | URL |
|---------|---------|---------|-----|
| cudatoolkit | 11.2.x | NVIDIA End User License Agreement | https://docs.nvidia.com/cuda/eula/index.html |
| cudnn | 8.1.x | NVIDIA cuDNN Software License Agreement | https://docs.nvidia.com/deeplearning/cudnn/sla/index.html |

## Optional Dependencies

| Package | Version | License | URL |
|---------|---------|---------|-----|
| pytest | * | MIT | https://pytest.org |

## CSBDeep

CSBDeep is a deep-learning library for content-aware image restoration.
It provides the CARE U-Net backbone used by N2M.  CSBDeep is installed
automatically as a pip dependency and is **not** vendored or modified in
this repository.

## License

N2M itself is released under the BSD 3-Clause License.  See [LICENSE](../LICENSE).

---

*This file lists the direct dependencies of N2M as declared in pyproject.toml.
Transitive dependencies (packages required by the above) are not enumerated
here; refer to each package's documentation for its own dependency tree.*
