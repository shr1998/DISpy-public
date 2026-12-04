# Windows GPU installation (Python 3.10)

This Windows x64 configuration passed the clean-environment functional
check for the SRL revision. The tested host used Python 3.10.18,
an RTX 5060 Ti with NVIDIA driver
610.88, CUDA Toolkit 12.8 (`nvcc` 12.8.61), CuPy 13.4.1, and PyTorch 2.7.1+cu128. These are
reference versions, not minimum requirements. Keep the CUDA 12.8 toolkit
available for the CuPy and Numba CUDA paths in this configuration.

## Check GPU and CUDA compatibility

Check your GPU model first. The GPU architecture, NVIDIA driver, CUDA
Toolkit, and CUDA-enabled PyTorch wheel must work together. This repository
provides one tested installation profile: **CUDA Toolkit 12.8** with
**PyTorch 2.7.1+cu128** on Windows x64. It does not select a different
profile automatically for older or newer GPUs.

```powershell
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
```

The `CUDA Version` shown in the standard `nvidia-smi` output describes
driver support, not which Toolkit you installed. Use `nvcc --version`
and, when multiple toolkits are installed, check that `CUDA_PATH` points
to the intended 12.8 installation. Consult the
[NVIDIA CUDA GPU list](https://developer.nvidia.com/cuda-gpus),
[CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html),
and [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)
before selecting a different combination. Other combinations have not
been verified for this DISpy release.

## Install CUDA Toolkit 12.8

The NVIDIA driver, the system Toolkit, and the Python packages are separate.
Even if `nvidia-smi` works or you already installed a PyTorch CUDA wheel,
you may still need the Toolkit for the CuPy and Numba paths used by DISpy.

1. If `nvidia-smi` cannot find the GPU, check its model in Windows Device
   Manager and install a compatible [NVIDIA driver](https://www.nvidia.com/Download/index.aspx).
2. If Toolkit 12.8 is missing, use the
   [NVIDIA CUDA Toolkit 12.8 download](https://developer.nvidia.com/cuda-12-8-0-download-archive).
   Select **Windows**, **x86_64**, and your Windows version, then run the
   NVIDIA installer. See the [NVIDIA Windows installation guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-microsoft-windows/index.html)
   for platform requirements and installation details.
3. Open a new PowerShell window. Run `nvcc --version` and confirm that it
   reports `release 12.8`. If another Toolkit is selected, point
   `CUDA_PATH` and `PATH` to the installed 12.8 Toolkit for this session:

   ```powershell
   $env:CUDA_PATH = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
   $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
   nvcc --version
   ```

   If you installed it in a custom location, use that directory instead.

## Get the reproducibility version

In PowerShell, clone the tested branch and enter the repository:

```powershell
git clone --branch srl-reproducibility https://github.com/shr1998/DISpy-public.git
cd DISpy-public
```

Alternatively, select `srl-reproducibility` on the GitHub branch menu and
use **Code > Download ZIP**. Extract it and open PowerShell in the folder
containing `main.py`.

## Prepare Python 3.10

Choose one of the following:

1. **Standalone Python:** Install the
   [64-bit Windows build of Python 3.10](https://www.python.org/downloads/release/python-31011/).
   Open a new PowerShell window and run `py -3.10 --version`. If it reports
   `Python 3.10.x`, use `.\setup-windows.ps1` from the repository root.
   To select a specific installation, replace the example path below with
   the full path to its `python.exe`:

   ```powershell
   .\setup-windows.ps1 -Python 'C:\Path\To\Python310\python.exe'
   ```

2. **Conda as the Python provider:** From the repository root, create a new
   Python 3.10 environment and pass its interpreter to the Windows installer:

   ```powershell
   conda create -n dispy-python310 python=3.10 -y
   $python310 = conda run -n dispy-python310 python -c "import sys; print(sys.executable)" |
       Where-Object { $_.Trim() } | Select-Object -First 1
   $python310 = $python310.Trim()
   & $python310 --version
   .\setup-windows.ps1 -Python $python310
   ```

   Use an unused Conda environment name. This Conda environment supplies
   Python only; the installer installs DISpy into the project's `.venv`.

## Install and verify

Run the installation command from the previous section. Once it prints
`Setup passed`, start DISpy from PowerShell:

```powershell
.\.venv\Scripts\python.exe main.py
```

In PyCharm, open the repository folder, add `.venv\Scripts\python.exe` as
an existing project interpreter, and run the root `main.py`.

The script checks the GPU and Toolkit,
installs dependencies into a new environment, checks CUDA execution in
PyTorch and device transfers in CuPy, and runs regression tests. It does
not install or change system drivers or the Toolkit. The first installation
downloads a PyTorch wheel of about 3.3 GB, in addition to the other packages.
If the destination already exists, use `-EnvironmentPath` to choose another.
The CI-only `-SkipGpuCheck` switch skips hardware checks; it does not make
DISpy a CPU-only installation.

If Windows blocks the script because it came from a downloaded ZIP,
review it and run `Unblock-File -LiteralPath .\setup-windows.ps1`
before retrying, provided your organization's policy allows it.

For a manual installation, use a fresh, active Windows x64 Python 3.10
environment:

```powershell
python -m pip install --upgrade "pip==26.3"
python -m pip install -r requirements.txt
python -m pip check
```

The root requirements include the CUDA 12.8 PyTorch and TorchVision wheels.
This command installs Python packages only; it does not check GPU
compatibility or install the driver, Toolkit, data, or model weights.

## Run from a parameter file

For the paper's Hefei example, follow [Reproduce with public Hefei data](#reproduce-with-public-hefei-data)
without editing the YAML. For another recording:

1. Copy [`example.yaml`](../../example.yaml) and set `cc.data_path` to your
   HDF5 file or data directory. For a directory of files, set
   `cc.files_jug: mul` and `cc.shape` to the filename pattern. Use forward
   slashes in Windows paths in YAML, for example `D:/data/recording.h5`.
2. Before running, verify the file duration (`cc.time_len`), waveform and
   working sample rates (`cc.samplerate`, `cc.samplerate_in_use`), channel
   spacing (`cc.dr`), channel range, and correlation window settings.
   The template's values are examples, not defaults for every dataset.
3. In the GUI, select the YAML using **Browse** and click **Paraload**.
   Loading applies the settings; click **Run CC** to start processing.
   Use **Para load** in the dispersion panel to apply its own settings
   before clicking **Run DISP**.

## HDF5 and units

The cross-correlation, dispersion, and inversion parameter tables show a
read-only **Unit** column. Enter only values, with no appended unit symbols.
The units are also annotated in [example.yaml](../../example.yaml). Blank
unit cells apply to flags, names, paths, or parameters without a displayed
physical unit. The labels do not convert values.

- `cc.data_path` can be an HDF5 file or a directory. In multi-file mode,
  `cc.shape` is the filename pattern inside the directory. Relative
  HDF5 input paths are resolved from the YAML directory in the GUI and
  the cross-correlation CLI. The waveform matrix for this test is
  stored as time samples by channels.
- `cc.samplerate` is the waveform sample rate in Hz, not the
  interrogator clock; `cc.samplerate_in_use` is the working rate in Hz.
  Automatic recognition checks normalized attribute names on the selected
  waveform dataset, its ancestors and the file root. For rate and spacing,
  supported units may be attached to the name or value (for example,
  `Waveform Sampling Rate [kHz]` and `Channel_Spacing_mm`).
  `daq_fs` and gauge length are not waveform rate or channel spacing,
  even when their values appear plausible.
- Automatic rate candidates are screened to 0.001–100,000 Hz and
  spacing candidates to 0.001–1,000 m. These are application screening
  limits, not instrument specifications. When usable start and end
  timestamps are present, rate candidates must also agree with the
  waveform sample count within 1% or one sample, whichever is larger.
  Ambiguous valid candidates are not selected automatically; supply
  verified values in YAML. Numeric timestamps without a known epoch
  are not guessed. Each HDF5 file is checked before its waveform is read.
  Fixed-length correlation reports incompatible file lengths rather
  than guessing a downsampling factor or silently padding a partial file.
  To inspect the fields DISpy would use without loading the waveform:
  `python tools/data_processing/inspect_h5_metadata.py path/to/recording.h5`.
- `cc.time_len` (duration per file), `cc_len`, `time_step`, `time_range`
  and `disp.dt` are in seconds. Frequencies and `disp.df` are in Hz.
  `dr` is in meters; `c_range` and `step` are counts in channels, not meters.
  Use `b_ch` and `e_ch` for the input channel bounds (`e_ch` is exclusive).
  For a waveform group with `OriginalChannelStart`, use the original channel
  numbers; otherwise, use zero-based file indices. `disp.range` is relative
  to the first computed source. `smooth_N` is measured in FFT bins.
- Dispersion phase velocity, `vmin`, `vmax`, and `dv` are in m/s.
  `inv_para.init_model_depth` is in meters. The inversion layer table
  uses thickness in km, Vs in m/s, and density in g/cm³. The forward
  and Brocher calculations use Vs and Vp in km/s and density in g/cm³.
  The inversion `fmin` and `fmax` are in Hz, and its `vmin` and `vmax`
  are in m/s. `vsrange` holds dimensionless multipliers on the initial Vs.

## Reproduce with public Hefei data

After installing DISpy, download
[`DISpy_DAS_20220325_0000_0015.h5`](https://data.mendeley.com/public-files/datasets/6stx9wytt9/files/4a3e1d91-4ffc-4262-bf8e-7273b735eb5a/file_downloaded)
from [Mendeley Data v2](https://data.mendeley.com/datasets/6stx9wytt9/2)
and place it in `data/` at the repository root. Only this file (84 MB) is
needed; do not download the full day for this check.

**GUI:** Launch `main.py` from the repository root, load the root
[`example.yaml`](../../example.yaml), and click **Paraload** and **Run CC**.
Enter `620` and click **Plot** to see the CCF gather. Click **Para load**
in the dispersion panel, select **Phaseshift**, and click **Run DISP**.
Enter `620` in the dispersion panel and click **Plot**. No YAML edits are
needed when the file is in the expected location.

**Command line:** From the repository root, run:

```powershell
.\.venv\Scripts\python.exe tools/manual_tests/run_hefei_public_15min.py
```

Use `--data-file "C:/path/to/DISpy_DAS_20220325_0000_0015.h5"`
if the file is stored elsewhere. If you installed manually, use the
Python executable for that environment instead.

The script verifies the published SHA-256, dimensions and acquisition
metadata. It processes the entire 00:00-00:15 UTC record on 25 March
2022 at its deposited rate of 100 Hz, without decimating it again.
Both routes use `example.yaml`: 2 m channel spacing, 30 non-overlapping
30 s windows, 2-40 Hz processing, running absolute-mean spectral
normalization (RMA), and phase-weighted stacking. The example uses one
240 m subarray (channels 620-740) with the paper's configured 20 m source
step. Phase-shift imaging uses positive lags up to 15 s, 2-40 Hz, and
nominal phase velocities of 150-800 m/s in 5 m/s increments. The original
waveforms were sampled at 200 Hz; the published HDF5 already uses the
100 Hz processing rate.

The default output directory, `output/hefei-public-15min/`, contains:

| File | Expected result |
| --- | --- |
| `report.json` | Input, cross-correlation and phase shift pass; `overall` is `pass`. |
| `NCF/cc2.h5` | Reopened NCF with shape `(1, 121, 3000)`: source, offset, lag sample. |
| `phase_shift.npz` | Energy with shape `(1, 130, 571)`, plus velocity and frequency axes. |
| `phase_shift.png` | A preview of the computed dispersion image. |

No U-Net checkpoint, proprietary source, or original 200 Hz waveform is
needed. This verifies the public HDF5-to-dispersion chain under the Windows
GPU installation profile. It does not reproduce the full-day section,
verify inversion, or benchmark GPU speed.

The correlation log reports **PyTorch CUDA** when the repeated FFTs and
phase-weighted stacks run on an available GPU, or **NumPy CPU** when CUDA
is unavailable to PyTorch.
