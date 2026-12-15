"""Reproduce NCF and phase-shift dispersion from the first public Hefei block."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SHA256 = "cc5a82216b0c2f50a538dd333cee0e44e357a4a02e198767ff54313304a82e6d"
DATASET = "Acquisition/Raw[0]/RawData"
RECORD = "DISpy_DAS_20220325_0000_0015.h5"
DOI = "10.17632/6stx9wytt9.2"
CONFIG = ROOT / "example.yaml"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    import yaml
    from dispy.h5_auto import resolve_h5_config_paths

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    params = config["cc"]
    resolve_h5_config_paths(params, CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=Path(params["data_path"]))
    parser.add_argument("--output-dir", type=Path, default=ROOT / params["outputdir"])
    args = parser.parse_args()
    report = {"doi": DOI, "record": RECORD, "python_version": sys.version.split()[0],
              "overall": "fail", "stages": {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir.resolve()
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output / ".numba-cache"))
    stage = "input"
    started = time.perf_counter()

    def passed(**details):
        report["stages"][stage] = {
            "status": "pass", "seconds": round(time.perf_counter() - started, 3), **details
        }
        print(f"[PASS] {stage}: {details}", flush=True)

    try:
        require(args.data_file.is_file(), f"Download {RECORD} from Mendeley Data ({DOI}).")
        digest = hashlib.sha256()
        with args.data_file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == SHA256, f"SHA-256 mismatch. Use the Mendeley v2 file {RECORD}.")

        import h5py
        import numpy as np
        from dispy.h5_auto import find_data_struct, read_h5_params

        require(find_data_struct(args.data_file) == DATASET, "Unexpected waveform dataset.")
        with h5py.File(args.data_file) as handle:
            shape = handle[DATASET].shape
            require(shape == (90000, 401) and handle[DATASET].dtype == np.float32,
                    "Unexpected waveform shape or dtype.")
        meta = read_h5_params(args.data_file, data_struct=DATASET)
        require(meta.get("samplerate") == 100 and meta.get("dr") == 2 and meta.get("time_len") == 900,
                f"Unexpected waveform metadata: {meta}")
        passed(sha256=SHA256, shape=list(shape), samplerate_hz=100, channel_spacing_m=2,
               duration_s=900, start_utc=str(meta.get("starttime")), end_utc=str(meta.get("endtime")))

        stage, started = "cross_correlation", time.perf_counter()
        import torch
        from dispy import utillis_new_gpu as cc

        params.update(data_path=str(args.data_file.resolve()), outputdir=str(output))
        messages, outputs = [], []
        cuda = torch.cuda.is_available()
        report["device"] = torch.cuda.get_device_name() if cuda else "CPU"

        def log_message(message):
            messages.append(message)
            print(message, flush=True)

        cc.cut_cal_data(params, lambda _: None, outputs.append, log_message,
                        lambda *_: None, lambda *_: None, lambda: True)
        require(len(outputs) == 1, f"Expected one NCF output; messages: {messages}")
        ncf, _ = cc.read_single_h5(str(output / "NCF/cc2.h5"))
        require(ncf.shape == (1, 121, 3000) and np.isfinite(ncf).all() and np.any(ncf),
                "NCF is empty or has an unexpected shape.")
        np.testing.assert_array_equal(ncf, outputs[0])
        passed(shape=list(ncf.shape), correlation_windows=30, source_channel=params["b_ch"],
               backend="PyTorch CUDA" if cuda else "NumPy CPU",
               hdf5="NCF/cc2.h5")

        stage, started = "phase_shift", time.perf_counter()
        from dispy import disp_cal
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        disp = config["disp"]
        images = []
        disp_cal.cal(disp, ncf, lambda _: None, images.append, lambda _: None)
        require(len(images) == 1, "No phase-shift result was returned.")
        energy, extent = images[0]
        # The v1.0.0 phase-shift grid includes both velocity bounds for this preset.
        n_vel = 1 + round((disp["vmax"] - disp["vmin"]) / disp["dv"])
        require(energy.shape == (1, n_vel, 571) and np.isfinite(energy).all() and np.ptp(energy) > 0,
                f"Invalid phase-shift energy array: {energy.shape}")
        f0, f1, v0, v1 = extent
        np.testing.assert_allclose([f0, f1, v0, v1],
                                   [disp["fmin"], disp["fmax"], disp["vmin"], disp["vmax"]])
        frequencies = np.linspace(f0, f1, energy.shape[-1])
        velocities = np.linspace(v0, v1, energy.shape[-2])
        np.testing.assert_allclose(np.diff(velocities), disp["dv"])
        np.savez_compressed(output / "phase_shift.npz", energy=energy, frequency_hz=frequencies,
                            phase_velocity_mps=velocities)
        fig = Figure(figsize=(7.5, 4.5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        image = ax.pcolormesh(frequencies, velocities, energy[0], shading="auto", cmap="viridis")
        ax.set(xlabel="Frequency (Hz)", ylabel="Phase velocity (m/s)", title="Hefei DAS | Channel 620")
        fig.colorbar(image, ax=ax, label="Normalized dispersion energy")
        fig.savefig(output / "phase_shift.png", dpi=160)
        passed(shape=list(energy.shape), frequency_hz=[float(f0), float(f1)],
               phase_velocity_mps=[float(velocities[0]), float(velocities[-1])],
               array="phase_shift.npz", preview="phase_shift.png")
        report["overall"] = "pass"
    except Exception as exc:
        report["stages"][stage] = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
