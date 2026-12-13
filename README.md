# DISpy

DISpy is a PyQt5 desktop application for ambient-noise cross-correlation, surface-wave dispersion imaging, automatic dispersion picking, and shear-wave velocity inversion. The software is designed for DAS / dense-array surface-wave processing workflows and supports GPU acceleration for several computation steps.

Reference data: [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.2).

## Quick Start on a New Windows PC

### 1. Prepare the system

The tested profile requires **Windows x64, 64-bit CPython 3.10, a compatible
NVIDIA GPU and driver, and CUDA Toolkit 12.8**. For a standalone Python
installation, choose the
[64-bit Windows build of Python 3.10](https://www.python.org/downloads/release/python-31011/).
Open a new PowerShell window and confirm that `py -3.10 --version` reports
`Python 3.10.x`. If you use Conda for Python, follow the
[Conda Python setup steps](docs/setup/windows-gpu-py310.md#prepare-python-310).

Check your GPU against the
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

In PowerShell, from the folder containing `main.py`, run the installer if
`py -3.10 --version` succeeded:

```powershell
.\setup-windows.ps1
```

To use a specific 64-bit Python 3.10 interpreter, pass its full path instead:

```powershell
.\setup-windows.ps1 -Python 'C:\Path\To\Python310\python.exe'
```

The script creates `.venv`, installs the Python dependencies, and runs
self-checks. Allow for an initial PyTorch download of about 3.3 GB. Once
the script prints `Setup passed`, launch the app:

```powershell
.\.venv\Scripts\python.exe main.py
```

In PyCharm, select the new project's `.venv\Scripts\python.exe` as the
project interpreter, then run the root `main.py`.

See the [Windows installation guide](docs/setup/windows-gpu-py310.md) for
manual installation and troubleshooting.

#### Option B: Validated Conda environments (Windows / Linux x64, CPU-Only & CUDA 12.x GPU)

Both Conda environments below have been created from scratch and validated in clean Windows x64 Python 3.10 environments (`pip check` and full `unittest` suite passing):

```bash
# 1) CPU-only + PyQt5 GUI + CLI (no NVIDIA GPU / CUDA required; includes PyTorch CPU):
conda env create -f environment.yml
conda activate dispy-py310
python -m unittest discover -s tests -v

# 2) CUDA 12.x GPU + PyQt5 GUI + CLI (CuPy 13.x + PyTorch 2.7.1+cu128):
conda env create -f environment-gpu-cu12.yml
conda activate dispy-py310-cu12
python -m unittest discover -s tests -v
```

#### Option C: Reproducible Docker image (Linux x64, CPU-Only / Headless or CUDA 12.x)

```bash
# CPU-only / headless image (runs unit tests at build time):
docker build -t dispy:cpu .
docker run --rm -e QT_QPA_PLATFORM=offscreen dispy:cpu python -m unittest discover -s /app/tests -v

# Optional CUDA 12.x runtime base image:
docker build --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 -t dispy:cu12 .
```

### Supported Operating Systems & CPU-Only Functionalities

- **Windows 10/11 x64**: Full PyQt5 desktop GUI, CLI workflows, CUDA 12.x GPU acceleration (primary tested desktop platform: Python 3.10, CUDA 12.8 runtime/toolkit, NVIDIA Driver `>=527.41`, tested with Driver `610.88` on RTX 5060 Ti), and automatic CPU-only fallback.
- **Linux x64** (native Conda or Docker via `Dockerfile`): Full CLI workflows, unit tests, CUDA 12.x GPU workflows (`>=525.60` driver), and headless (`QT_QPA_PLATFORM=offscreen`) or X11 GUI execution.
- **CPU-Only Mode**: When no NVIDIA GPU, CUDA driver, or CuPy installation is available, DISpy automatically falls back to NumPy and PyTorch-CPU across the entire workflow—including HDF5/TDMS/SAC data loading, ambient-noise cross-correlation (`dispy/utillis_new_gpu.py`), dispersion imaging (Phase-Shift, F-J, MFJ, and $f\text{-}k$ in `dispy/disp_cal.py`), manual and U-Net dispersion picking, and 1D/2D inversion (`dispy/ls_inv.py` and `dispy/SDI.py`).

## Quick Start on Linux (x64)

### 1. Install system libraries (Ubuntu / Debian)

For PyQt5 desktop GUI and OpenGL rendering on Linux, install the required XCB/GL system libraries:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    libgl1 libegl1 libglib2.0-0 libfontconfig1 libfreetype6 \
    libx11-xcb1 libxrender1 libxext6 libsm6 libxkbcommon-x11-0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
    libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 \
    libdbus-1-3 fonts-dejavu-core
```

For CUDA 12.x GPU acceleration, verify that an NVIDIA driver (`>=525.60`) is installed (`nvidia-smi`). If no NVIDIA GPU is present, DISpy automatically runs in CPU-only mode.

### 2. Clone and install Python dependencies

```bash
git clone --branch srl-reproducibility https://github.com/shr1998/DISpy-public.git
cd DISpy-public
```

- **Option A — Conda (recommended, Python 3.10):**
  ```bash
  # CPU-only (no NVIDIA GPU / CUDA required):
  conda env create -f environment.yml
  conda activate dispy-py310

  # OR CUDA 12.x GPU (CuPy 13.x + PyTorch 2.7.1+cu128):
  conda env create -f environment-gpu-cu12.yml
  conda activate dispy-py310-cu12
  ```

- **Option B — Python `venv` + `pip` (Python 3.10):**
  ```bash
  python3.10 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip

  # CPU-only:
  pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements-cpu.txt torch==2.7.1+cpu torchvision==0.22.1+cpu

  # OR CUDA 12.x GPU:
  pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
      -r requirements-gpu-cu12.txt torch==2.7.1+cu128 torchvision==0.22.1+cu128
  ```

- **Option C — Docker (reproducible Linux container):**
  ```bash
  docker build -t dispy:cpu .
  docker run --rm -e QT_QPA_PLATFORM=offscreen dispy:cpu python -m unittest discover -s /app/tests -v
  ```

### 3. Verify and launch DISpy on Linux

```bash
# Run unit tests (works on both desktop and headless servers):
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v

# Launch GUI on a Linux desktop (X11 / Wayland):
python main.py

# Run CLI / headless server without a display:
QT_QPA_PLATFORM=offscreen python tools/manual_tests/run_hefei_public_15min.py
```

If you connect over SSH and need the GUI window, use X11 forwarding (`ssh -X`) or `xvfb-run -a python main.py`.

### 3. Reproducible Hefei Workflows (3 Tracks)

Reference dataset (`DISpy_NCF_28x121x3000.h5`, raw 15-min HDF5 blocks, `unet1.pth`): [Mendeley Data (`doi:10.17632/6stx9wytt9.2`)](https://doi.org/10.17632/6stx9wytt9.2)  
Release weight (`unet1.pth`, ~151 MB): [GitHub Release `v1.0.0`](https://github.com/shr1998/DISpy-public/releases/tag/v1.0.0)

#### Track 1 — Zero-Download 2D Inversion Demo (~25 s, bundled in repo)
No external files required. Uses the bundled 24-subarray fundamental-mode picks [`data/demo/hefei_24subarrays_picks.pkl`](data/demo/hefei_24subarrays_picks.pkl) and the Figure 9 inversion presets [`configs/hefei_24subarrays_ls.yaml`](configs/hefei_24subarrays_ls.yaml) / [`configs/hefei_24subarrays_ad.yaml`](configs/hefei_24subarrays_ad.yaml):

```bash
# CLI end-to-end LS vs AD 2D inversion comparison (generates output/hefei-2d-demo/vs_2d_ls_vs_ad.png):
python tools/manual_tests/run_hefei_2d_inversion_demo.py
```

Or in the GUI (`python main.py`): select `configs/hefei_24subarrays_ls.yaml` (or `_ad.yaml`) → click **Paraload** → **disp_load** (choose `data/demo/hefei_24subarrays_picks.pkl` on the first prompt, click **Cancel** on the dispersion-image prompt) → **inv** → **run inversion**.

#### Track 2 — Precomputed 28-Subarray NCF → Dispersion → U-Net Picking → 2D Inversion (~220 MB download)
1. Download `unet1.pth` (~151 MB, into `models/`) from [GitHub Release `v1.0.0`](https://github.com/shr1998/DISpy-public/releases/tag/v1.0.0) or [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.2), and download `DISpy_NCF_28x121x3000.h5` (~78 MB, into `data/`) from [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.2).
2. Launch `python main.py`, load `configs/hefei_24subarrays_ls.yaml` (**Paraload**), then **cc_load** → `data/DISpy_NCF_28x121x3000.h5` (parameters auto-load from HDF5 metadata) → **Run DISP** (channels `400..670`) → **pick_ML** → **Model Load** (`models/unet1.pth`) → **PICK** → **inv** → **run inversion**.

#### Track 3 — Raw HDF5 Cross-Correlation → Dispersion (84 MB single block or 8 GB full day)
- **Single 15-min block (84 MB)**: Download [`DISpy_DAS_20220325_0000_0015.h5`](https://data.mendeley.com/public-files/datasets/6stx9wytt9/files/4a3e1d91-4ffc-4262-bf8e-7273b735eb5a/file_downloaded) into `data/`. Root [`example.yaml`](example.yaml) is ready to use without editing:
  ```bash
  python tools/manual_tests/run_hefei_public_15min.py
  ```
  Or in the GUI: **Paraload** (`example.yaml`) → **Run CC** → **Para load** (Disp Params) → select **Phaseshift** → **Run DISP**.
- **Full 24-hour 96 files (8 GB)**: Place all 96 `DISpy_DAS_20220325_*.h5` files in `data/full_day_15min/` and select [`configs/hefei_full_day_96files.yaml`](configs/hefei_full_day_96files.yaml) (**Paraload** → **Run CC** → **Run DISP** → **pick_ML** → **inv**).

For custom datasets, see the [Hefei reproduction guide](docs/setup/windows-gpu-py310.md#reproduce-with-public-hefei-data) and [parameter-file guide](docs/setup/windows-gpu-py310.md#run-from-a-parameter-file).

### 4. Computational Benchmarks

Portable stage-workflow (Figure 10 protocol) and channel-scalability benchmark scripts are provided under [`tools/benchmarks/`](tools/benchmarks/README.md):

```bash
# Quick zero-download 5-stage benchmark (synthetic data, GPU with automatic CPU fallback):
python tools/benchmarks/run_stage_workflow_benchmark.py --synthetic --channels 64 --duration-s 90 --max-offset 20 --shots 4

# Channel scalability & bounded PyTorch GPU allocation benchmark calling dispy.utillis_new_gpu.corrs_cor:
python tools/benchmarks/run_channel_scalability_benchmark.py --synthetic --channels 64 128 256 --duration-s 180
```

See [`tools/benchmarks/README.md`](tools/benchmarks/README.md) for running both benchmarks on the public Mendeley Data v2 Hefei HDF5 file.

### Windows Path Troubleshooting

- **Non-ASCII / Chinese Windows username (`qt.qpa.plugin: Could not find the Qt platform plugin "windows"`)**: DISpy now automatically detects non-ASCII `PyQt5/Qt5/plugins/platforms` paths at startup and binds an ASCII 8.3 short path or mirrors `platforms/` into `C:\ProgramData\DISpy\qt5_plugins\`. For best performance and to avoid Conda cache issues, creating environments under an ASCII prefix (e.g. `conda env create -p D:\envs\dispy-py310-cu12 -f environment-gpu-cu12.yml`) is still recommended.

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
dispy/                      GUI, data loading, cross-correlation, dispersion, and inversion
tests/                      Automated regression tests
tools/                      Data inspection, reproducibility, and benchmark scripts
configs/                    Ready-to-run Hefei presets (96-file full day, 24-subarray LS/AD)
data/demo/                  Bundled 24-subarray demo dispersion picks (hefei_24subarrays_picks.pkl)
docs/                       Installation and user guides
models/                     Automatic-picking model instructions and local weights
packaging/windows/          Windows executable build spec and PyInstaller hook
main.py                     GUI launcher: python main.py
example.yaml                Example parameter file
setup-windows.ps1            Windows environment setup and self-check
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
[`dispy/unet.py`](dispy/unet.py). The tested local checkpoint is approximately 151 MB and has this
SHA-256 checksum:

```text
DEFC4349BF5374331CAB3ECC069DFE2CD1617B61FBC85290EB35A93B4A787EBE
```

After segmentation, [`dispy/dispersion_centerline.py`](dispy/dispersion_centerline.py) extracts the centerline of each
connected energy band and converts it into dispersion points:

```text
frequency, phase velocity
```

These points are passed back to the main workflow and can be saved, edited, or used directly for inversion.

## Build EXE

On Windows, install PyInstaller separately in the build environment, then run:

```bash
pyinstaller packaging/windows/DISpy.spec --distpath pyi_dist --workpath pyi_build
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
