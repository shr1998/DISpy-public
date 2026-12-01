# DISpy

DISpy is a PyQt5 desktop application for ambient-noise cross-correlation, surface-wave dispersion imaging, automatic dispersion picking, and shear-wave velocity inversion. The software is designed for DAS / dense-array surface-wave processing workflows and supports GPU acceleration for several computation steps.

Reference data: [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.1).

## Quick Start on a New Windows PC

### 1. Prepare the system

The tested profile requires **Windows x64, 64-bit CPython 3.10, a compatible
NVIDIA GPU and driver, and CUDA Toolkit 12.8**. Check your GPU against the
[compatibility guide](docs/setup/windows-gpu-py310.md#check-gpu-and-cuda-compatibility)
and follow the [Toolkit setup steps](docs/setup/windows-gpu-py310.md#install-cuda-toolkit-128)
if it is not installed. The installer does not install the driver or Toolkit.

```powershell
nvidia-smi
nvcc --version
```

`nvidia-smi` should list your GPU; `nvcc` should report `release 12.8`.
The CUDA version shown by `nvidia-smi` is not the installed Toolkit version.
For **CPU-only** (no NVIDIA GPU / no CUDA) or **Linux x64** setups, use the validated Conda environments (`environment.yml`) or `Dockerfile` documented below.

### 2. Install and launch DISpy

#### Option A: One-command Windows venv installer (CUDA 12.8 GPU)

[Download and extract the release branch ZIP](https://github.com/shr1998/DISpy-public/archive/refs/heads/srl-reproducibility.zip)
or clone it with Git:

```powershell
git clone --branch srl-reproducibility https://github.com/shr1998/DISpy-public.git
cd DISpy-public
```

In PowerShell, from the folder containing `main.py`, run:

```powershell
.\setup-windows.ps1
```

The script creates `.venv`, installs the Python dependencies, and runs
self-checks. Allow for an initial PyTorch download of about 3.3 GB. Once
the script prints `Setup passed`, launch the app:

```powershell
.\.venv\Scripts\python.exe main.py
```

See the [Windows installation guide](docs/setup/windows-gpu-py310.md) for
manual installation and troubleshooting.

#### Option B: Validated Conda environments (Windows / Linux x64, CPU-Only & CUDA 12.x GPU)

Both Conda environments below have been created from scratch and validated in clean Windows x64 Python 3.10 environments (`pip check` and full `unittest` suite passing):

```bash
# 1) CPU-only + PyQt5 GUI + CLI (no NVIDIA GPU / CUDA required; includes PyTorch CPU):
conda env create -f environment.yml
conda activate dispy-py310
python -m unittest discover -s . -p "test_*.py" -v

# 2) CUDA 12.x GPU + PyQt5 GUI + CLI (CuPy 13.x + PyTorch 2.7.1+cu128):
conda env create -f environment-gpu-cu12.yml
conda activate dispy-py310-cu12
python -m unittest discover -s . -p "test_*.py" -v
```

#### Option C: Reproducible Docker image (Linux x64, CPU-Only / Headless or CUDA 12.x)

```bash
# CPU-only / headless image (runs unit tests at build time):
docker build -t dispy:cpu .
docker run --rm -e QT_QPA_PLATFORM=offscreen dispy:cpu python -m unittest discover -s /app -p "test_*.py" -v

# Optional CUDA 12.x runtime base image:
docker build --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 -t dispy:cu12 .
```

### Supported Operating Systems & CPU-Only Functionalities

- **Windows 10/11 x64**: Full PyQt5 desktop GUI, CLI workflows, CUDA 12.x GPU acceleration (primary tested desktop platform: Python 3.10, CUDA 12.8 runtime/toolkit, NVIDIA Driver `>=527.41`, tested with Driver `610.88` on RTX 5060 Ti), and automatic CPU-only fallback.
- **Linux x64** (native Conda or Docker via `Dockerfile`): Full CLI workflows, unit tests, CUDA 12.x GPU workflows (`>=525.60` driver), and headless (`QT_QPA_PLATFORM=offscreen`) or X11 GUI execution.
- **CPU-Only Mode**: When no NVIDIA GPU, CUDA driver, or CuPy installation is available, DISpy automatically falls back to NumPy and PyTorch-CPU across the entire workflow—including HDF5/TDMS/SAC data loading, ambient-noise cross-correlation (`utillis_new_gpu.py`), dispersion imaging (Phase-Shift, F-J, MFJ, and $f\text{-}k$ in `disp_cal.py`), manual and U-Net dispersion picking, and 1D/2D inversion (`ls_inv.py` and `SDI.py`).

### 3. Load a YAML file and process data

Copy [`example.yaml`](example.yaml) and set the HDF5 path, file duration,
raw and working sample rates, channel spacing, and channel range for your
data. Relative HDF5 input paths are resolved from the YAML file's directory.

1. Click **Browse** to select the YAML, then **Paraload** to apply it.
2. Click **Run CC** to calculate cross-correlation, or **cc_load** to open existing results.
3. In the dispersion panel, click **Para load**, then **Run DISP**.
4. Pick the dispersion curve, run inversion, and save the results. Manual
   picking needs no model weights; [automatic picking](#automatic-picking)
   requires a compatible U-Net checkpoint.

See the [parameter-file guide](docs/setup/windows-gpu-py310.md#run-from-a-parameter-file)
for input details. To try DISpy with public data, follow the
[15-minute Hefei reproduction](docs/setup/windows-gpu-py310.md#reproduce-with-public-hefei-data).
You only need one HDF5 file to produce a new NCF and phase-shift image,
without U-Net weights.

## Features

- Cross-correlation data loading and visualization
- Dispersion imaging with PhaseShift, FK, and CCFJ workflows
- Automatic dispersion energy-band picking using a UNet model
- Centerline extraction from picked energy bands to generate dispersion curves
- Interactive manual editing of picked dispersion points
- Surface-wave inversion and velocity profile visualization
- Import / export of picked points, dispersion images, and inversion results
- PyInstaller packaging support for Windows executable builds

## Project Structure

```text
main.py                     Main PyQt5 application entry
main_window.py              Main UI module
pick_window.py              Automatic picking window UI module
inv_window.py               Inversion window UI module
utillis_new_gpu.py          GPU correlation and data-processing routines
disp_cal.py                 Dispersion calculation routines
SDI.py / ls_inv.py          Inversion-related algorithms
unet.py                     UNet model definition
dispersion_centerline.py    Centerline extraction for picked energy bands
dispersion_params.py        Parameter precedence and metadata handling
h5_auto.py                  HDF5 structure and parameter discovery
models/                     Local automatic-picking model directory
example.yaml                Example parameter file
setup-windows.ps1           Windows environment setup and self-check
requirements.txt            Pinned Windows x64 / Python 3.10 / CUDA 12.8 wheel recipe (used by setup-windows.ps1)
requirements-cpu.txt        Cross-platform Python 3.10+ CPU-only base dependencies
requirements-gpu-cu12.txt   Cross-platform CUDA 12.x GPU add-on (CuPy 13.x)
environment.yml             Validated Conda environment (CPU-only + GUI + PyTorch CPU)
environment-gpu-cu12.yml    Validated Conda environment (CUDA 12.x GPU + GUI + CuPy + PyTorch cu128)
Dockerfile                  Reproducible Linux x64 container (CPU-only headless or CUDA 12.x)
DISpy.spec                  PyInstaller build spec
```

> **Which dependency file should I use?** Use `setup-windows.ps1` (which installs `requirements.txt`) on Windows x64 with CUDA 12.8; for Conda or cross-platform CPU-only/Linux setups, use `environment.yml`, `environment-gpu-cu12.yml`, or `Dockerfile` instead of running `pip install -r requirements.txt` directly.

## Parameter File

The YAML file contains three main sections:

- `cc`: cross-correlation and data-loading parameters
- `disp`: dispersion imaging parameters
- `inv_para`: inversion parameters

Example:

```yaml
disp:
  fmin: 0.01
  fmax: 8
  vmin: 100
  vmax: 1000
  method: Phaseshift

inv_para:
  optimizer: Adam
  iter_max: 100
  inv_object: vs
  device: cuda
```

## Automatic Picking

The automatic picker uses a trained UNet model to segment dispersion energy
bands. Model weights are not stored in Git. Place a compatible checkpoint at:

```text
models/unet1.pth
```

Alternatively, select a `.pth` or `.pt` file in the picking window. The
checkpoint must be a PyTorch `state_dict` compatible with `UNet(6)` in
`unet.py`. The tested local checkpoint is approximately 151 MB and has this
SHA-256 checksum:

```text
DEFC4349BF5374331CAB3ECC069DFE2CD1617B61FBC85290EB35A93B4A787EBE
```

After segmentation, `dispersion_centerline.py` extracts the centerline of each
connected energy band and converts it into dispersion points:

```text
frequency, phase velocity
```

These points are passed back to the main workflow and can be saved, edited, or used directly for inversion.

## Build EXE

On Windows, install PyInstaller separately in the build environment, then run:

```bash
pyinstaller DISpy.spec --distpath pyi_dist --workpath pyi_build
```

The executable will be generated under:

```text
pyi_dist/DISpy/
```

## Notes

- Windows CI checks installation and regressions on a hosted VM without
  an NVIDIA GPU. Run the field-data check on a GPU-equipped computer to
  verify the actual processing chain.
- Large datasets, model weights, and generated results are not recommended for Git tracking.
- TDMS files are read through the `nptdms` dependency; no separate TDMS reader source is bundled.
- Some workflows require CUDA, CuPy, and a compatible NVIDIA driver.
- ObsPy warnings about version detection usually do not affect normal use if the software runs correctly.

## License

DISpy source code is available under the MIT License, except for third-party
material identified in source headers and `THIRD_PARTY_NOTICES.md`. See
`LICENSE` for details.
