# DISpy

DISpy is a PyQt5 desktop application for ambient-noise cross-correlation, surface-wave dispersion imaging, automatic dispersion picking, and shear-wave velocity inversion. The software is designed for DAS / dense-array surface-wave processing workflows and supports GPU acceleration for several computation steps.

Reference data: [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.1).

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
requirements.txt            Windows x64 / Python 3.10 / CUDA 12.8 dependencies
DISpy.spec                  PyInstaller build spec
```

## Installation

For the SRL reproducibility version, clone the `srl-reproducibility` branch:

```powershell
git clone --branch srl-reproducibility https://github.com/shr1998/DISpy-public.git
cd DISpy-public
```

With 64-bit CPython 3.10 and a compatible NVIDIA driver and CUDA 12.8
Toolkit already installed, run in PowerShell. If you do not have the Toolkit,
follow the [CUDA Toolkit setup steps](docs/setup/windows-gpu-py310.md#install-cuda-toolkit-128)
first; neither pip nor the script installs it.

```powershell
.\setup-windows.ps1
```

The installer creates `.venv`, installs the root `requirements.txt`, and
runs smoke checks. See the [Windows installation guide](docs/setup/windows-gpu-py310.md)
to check GPU compatibility or install the Python dependencies manually.
Do not pick a CUDA version based only on the version reported by
`nvidia-smi`. CPU-only and Linux installations are not covered.

The Windows CI job checks installation and regressions on a hosted VM without
an NVIDIA GPU. Use the field-data check in the installation guide on a
separate GPU-equipped computer to verify the actual processing chain.

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

The included [`example.yaml`](example.yaml) is a template, not a dataset.
Make a copy and update it for your data. Relative HDF5 input paths are
resolved from the YAML file's directory. See the
[parameter-file steps](docs/setup/windows-gpu-py310.md#run-from-a-parameter-file)
in the guide for the settings to check before processing.

1. Select the YAML with **Browse**, then click **Paraload** to apply it.
2. Use **Run CC** to calculate cross-correlation, or **cc_load** to open existing results.
3. Load the dispersion settings with **Para load**, then use **Run DISP** or open existing dispersion images.
4. Pick the dispersion curve and run inversion. Manual picking does not need U-Net weights.
5. Save the picked curves and inversion results.

For an end-to-end test with the Hefei sample, see the
[field-data check](docs/setup/windows-gpu-py310.md#verified-field-data-check).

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

- Large datasets, model weights, and generated results are not recommended for Git tracking.
- TDMS files are read through the `nptdms` dependency; no separate TDMS reader source is bundled.
- Some workflows require CUDA, CuPy, and a compatible NVIDIA driver.
- ObsPy warnings about version detection usually do not affect normal use if the software runs correctly.

## License

DISpy source code is available under the MIT License, except for third-party
material identified in source headers and `THIRD_PARTY_NOTICES.md`. See
`LICENSE` for details.
