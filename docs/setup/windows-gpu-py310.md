# Windows GPU installation (Python 3.10)

This Windows x64 configuration passed the clean-environment functional
check for the SRL revision. The tested host used Python 3.10.18,
an RTX 5060 Ti with NVIDIA driver
610.88, CUDA runtime 12.8, CuPy 13.4.1, and PyTorch 2.7.1+cu128. These are
reference versions, not minimum requirements. Keep the CUDA 12.8 toolkit
available for the CuPy and Numba CUDA paths in this configuration.

## Get the reproducibility version

In PowerShell, clone the tested branch and enter the repository:

```powershell
git clone --branch srl-reproducibility https://github.com/shr1998/DISpy-public.git
cd DISpy-public
```

Alternatively, select `srl-reproducibility` on the GitHub branch menu and
use **Code > Download ZIP**. Extract it and open PowerShell in the folder
containing `main.py`.

## Install and verify

From that directory, with Conda available in PowerShell:

```powershell
conda create -n dispy-srl python=3.10 pip
conda activate dispy-srl
python -m pip install --upgrade "pip==26.3"
python -m pip install --only-binary=:all: -r packaging/requirements-win-gpu-py310.txt
python -m pip install --only-binary=:all: "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp310-cp310-win_amd64.whl" "https://download.pytorch.org/whl/cu128/torchvision-0.22.1%2Bcu128-cp310-cp310-win_amd64.whl"
python -m pip check
python -c "import cupy, torch; print(cupy.asarray([1, 2, 3]).get(), torch.cuda.is_available())"
python -m unittest -v test_h5_auto test_gui_input test_dispersion_params test_dispersion_centerline test_dispersion_methods
python main.py
```

Do not install the legacy root requirements alongside this configuration.
The full GUI imports CUDA dependencies at startup; this guide does not
claim a CPU-only or Linux release.

## Run from a parameter file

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
  `dr` is in meters; channel indices, `c_range` and `step` are in channels.
- Dispersion phase velocity, `vmin`, `vmax`, and `dv` are in m/s.
  `inv_para.init_model_depth` is in meters. The inversion layer table
  uses thickness in km, Vs in m/s, and density in g/cm³. The forward
  and Brocher calculations use Vs and Vp in km/s and density in g/cm³.

## Verified field-data check

From the same environment, supply the original one-minute Hefei HDF5
sample and the matching U-Net weights. The research data are referenced
at [Mendeley Data](https://doi.org/10.17632/6stx9wytt9.1). Git does not
bundle the sample or the checkpoint. See [models/README.md](../../models/README.md)
for the expected checkpoint; the manual workflow does not require it.
The script uses the [Hefei smoke-test configuration](../../configs/manual/shuju_end_to_end_smoke.yaml).

```powershell
python tools/manual_tests/run_shuju_end_to_end.py --data-file "path/to/HFtel-gl4-8km-2m-2k-200_UTC_202203250000.h5" --weights "path/to/unet1.pth" --report-dir "output/hefei-verification"
```

The local check used the 2022-03-25 00:00–00:01 UTC file, read
401 channels at 200 Hz, and processed a 16-channel subset at 100 Hz.
It verified saved NCF readback, four dispersion methods, CUDA U-Net
picking, inversion fed with the resulting picks, CSV outputs, and
opening the three Qt windows offscreen. The JSON report identifies the
interpreter and records every stage. With the command above, find it at
`output/hefei-verification/smoke_report.json`. The local clean virtual environment
excluded system and user site packages, and the old Conda paths were
removed from the test process's PATH.

This is a functional check, not the paper benchmark or a validation of
the picked mode or the inverted model. The RTX 5060 Ti run used the
application's NumPy cross-correlation compatibility backend; it does not
verify native CuPy cross-correlation performance on this card.
