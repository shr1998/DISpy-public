import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(os.environ.get("TEMP", ROOT)) / "dispy_smoke_numba"))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as torch_f
import yaml
from PyQt5.QtWidgets import QApplication
from scipy import signal

import disp_cal
import utillis_new_gpu as cc_runtime
from dispersion_centerline import combine_centerlines, extract_dispersion_centerlines
from h5_auto import read_data_compat
from ls_inv import forward, invert_surf96_adaptive_mc
from main import InteractiveFreePlot, MainWindow, inv_Window, pick_Window
from unet import UNet
from utillis_new_gpu import beamforming_analysis_gpu, cut_cal_data


CONFIG = ROOT / "configs" / "manual" / "shuju_end_to_end_smoke.yaml"
REPORT_DIR = ROOT / "output" / "hefei-verification"


def _json_value(value):
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description="Run the Hefei field-data end-to-end check.")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--data-file", type=Path, required=True, help="Path to the original one-minute Hefei HDF5 sample")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "unet1.pth")
    args = parser.parse_args()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "smoke_report.json"
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    report = {
        "config": str(CONFIG),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "python_prefix": sys.prefix,
        "cupy": cp.__version__,
        "torch": torch.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "gpu": props["name"].decode(),
        "torch_cuda": torch.cuda.is_available(),
        "stages": {},
    }

    def run_stage(name, func):
        started = time.perf_counter()
        try:
            detail = func() or {}
            report["stages"][name] = {
                "status": "pass",
                "seconds": round(time.perf_counter() - started, 3),
                "detail": detail,
            }
            print(f"[PASS] {name}: {detail}")
            return detail
        except Exception as exc:
            report["stages"][name] = {
                "status": "fail",
                "seconds": round(time.perf_counter() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            return None
        finally:
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_value), encoding="utf-8")

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cc_params = dict(config["cc"])
    if args.data_file:
        cc_params["example_path"] = cc_params["data_path"] = str(args.data_file.resolve())
    cc_params["outputdir"] = str(report_dir)
    weights = args.weights.resolve()
    report["waveform_file"] = cc_params["example_path"]
    report["picker_weights"] = str(weights)
    disp_params = dict(config["disp"])
    inv_params = dict(config["inv_para"])
    state = {}

    def raw_read():
        data, metadata = read_data_compat(cc_params["example_path"], para=True, data_temp=True)
        state["raw"] = data
        state["metadata"] = metadata
        assert data.shape == (401, 12000)
        assert np.isfinite(data).all()
        assert abs(float(metadata["samplerate"]) - 200.0) < 1.0e-6
        assert abs(float(metadata["dr"]) - 2.0) < 1.0e-6
        return {"shape": list(data.shape), "samplerate": metadata["samplerate"], "dr": metadata["dr"]}

    run_stage("raw_h5_read", raw_read)

    def cross_correlation():
        outputs = []
        progress = []
        messages = []
        params = dict(cc_params)
        cut_cal_data(
            params,
            progress.append,
            outputs.append,
            messages.append,
            lambda *_: None,
            lambda *_: None,
            lambda: True,
        )
        assert outputs
        cc = np.asarray(outputs[-1])
        assert cc.ndim == 3 and cc.shape[0] > 0 and cc.shape[1] > 2
        assert np.isfinite(cc).all() and np.any(cc)
        assert progress and progress[-1] == 100
        saved_path = report_dir / "NCF" / "cc2.h5"
        saved, _ = cc_runtime.read_single_h5(str(saved_path))
        np.testing.assert_array_equal(saved, cc)
        state["cc"] = saved
        return {
            "shape": list(cc.shape),
            "reopened_hdf5": str(saved_path),
            "progress_final": progress[-1],
            "messages": messages,
            "backend": "NumPy compatibility" if props["major"] >= 12 else "CuPy",
        }

    run_stage("cross_correlation", cross_correlation)

    def dispersion_method(label, method):
        cc = state["cc"]
        params = dict(disp_params)
        params["range"] = [0, int(cc.shape[0] * params["step"])]
        received = []
        method(params, cc, lambda value: None, received.append, lambda value: None)
        assert len(received) == 1
        image, extent = received[0]
        image = np.asarray(image)
        assert image.ndim == 3 and image.shape[0] == cc.shape[0]
        assert np.isfinite(image).all() and np.ptp(image) > 0
        state[f"disp_{label}"] = image
        state[f"extent_{label}"] = list(map(float, extent))
        return {"shape": list(image.shape), "extent": list(map(float, extent))}

    run_stage("dispersion_phaseshift", lambda: dispersion_method("phaseshift", disp_cal.cal))
    run_stage("dispersion_fk", lambda: dispersion_method("fk", disp_cal.cal_fk))
    run_stage("dispersion_ccfj", lambda: dispersion_method("ccfj", disp_cal.cc_fj))
    run_stage("dispersion_local_mfj", lambda: dispersion_method("mfj", disp_cal.MFJ_cal))

    def machine_learning_picker():
        images = state["disp_phaseshift"].astype(np.float32)
        image = images[:1]
        min_value = image.min(axis=(1, 2), keepdims=True)
        max_value = image.max(axis=(1, 2), keepdims=True)
        normalized = np.clip((image - min_value) / (max_value - min_value + 1.0e-8), 0.0, 1.0)
        rgb = plt.get_cmap("viridis")(normalized)[..., :3]
        tensor = torch.tensor(rgb, dtype=torch.float32).permute(0, 3, 2, 1)
        tensor = torch_f.interpolate(tensor, size=(256, 256), mode="bilinear", align_corners=False)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        network = UNet(6).to(device)
        payload = torch.load(weights, map_location=device)
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        network.load_state_dict(payload)
        network.eval()
        with torch.no_grad():
            probabilities = torch.softmax(network(tensor.to(device)), dim=1)
        foreground = probabilities[:, 1:, :, :].sum(dim=1)[0].cpu().numpy().T
        fmin, fmax, vmin, vmax = state["extent_phaseshift"]
        curves, mask = extract_dispersion_centerlines(
            foreground,
            (vmin, vmax, fmin, fmax),
            threshold=0.45,
            min_area=60,
            min_width=16,
            max_gap=4,
            smooth_sigma=1.5,
            sample_step=2,
        )
        points = combine_centerlines([curve[:, [1, 0]] for curve in curves])
        state["picked_points"] = points
        state["picked_curves"] = [curve[:, [1, 0]] for curve in curves]
        state["picker_probability"] = foreground
        state["picker_mask"] = mask
        return {
            "device": device,
            "probability_shape": list(foreground.shape),
            "mask_pixels": int(mask.sum()),
            "curve_count": len(curves),
            "point_count": int(len(points)),
        }

    run_stage("machine_learning_picker", machine_learning_picker)

    def inversion():
        thickness = np.full(4, 0.015, dtype=float)
        true_vs = np.array([0.25, 0.34, 0.45, 0.58], dtype=float)
        periods = np.linspace(0.08, 0.35, 10)
        period_dict = {0: periods}
        obs_dict = forward(true_vs, thickness, period_dict)
        initial = true_vs * np.array([0.92, 1.08, 0.94, 1.06])
        best = invert_surf96_adaptive_mc(
            initial,
            thickness,
            period_dict,
            obs_dict,
            true_vs * 0.7,
            true_vs * 1.3,
            lambda *_: None,
            lambda *_: None,
            0,
            nstart=1,
            n_round=1,
            init_scale=0.05,
            scale_decay=0.8,
            inv_object="vs",
        )
        model = np.asarray(best["model"], dtype=float)
        assert model.shape == true_vs.shape and np.isfinite(model).all()
        state["inversion_model"] = model
        return {"layers": len(model), "loss": float(best["loss"]), "model": model.tolist()}

    run_stage("inversion_short", inversion)

    def inversion_from_field_picks():
        # The longest branch is treated as mode 0 only for this integration test.
        points = max(state["picked_curves"], key=len)
        valid = np.isfinite(points).all(axis=1) & (points > 0).all(axis=1)
        freq, idx = np.unique(points[valid, 0], return_index=True)
        velocity = points[valid, 1][idx]
        if len(freq) < 6:
            raise ValueError("The field curve has fewer than six valid frequencies.")
        selected = np.unique(np.linspace(0, len(freq) - 1, min(16, len(freq)), dtype=int))
        freq = freq[selected][::-1]
        velocity = velocity[selected][::-1]
        thickness = np.array([0.006, 0.010, 0.018, 0.026])
        scale = float(np.median(velocity) / 1000)
        initial = scale * np.array([0.70, 0.90, 1.10, 1.30])
        periods = {0: 1.0 / freq}
        observed = {0: velocity / 1000}
        best = invert_surf96_adaptive_mc(
            initial, thickness, periods, observed, initial * 0.5, initial * 2,
            lambda *_: None, lambda *_: None, 0, nstart=1, n_round=1, inv_object="vs",
        )
        model = np.asarray(best["model"], dtype=float)
        predicted = forward(model, thickness, periods)[0]
        if model.shape != thickness.shape or not np.isfinite(model).all() or not np.isfinite(predicted).all() or not np.isfinite(best["loss"]):
            raise RuntimeError("No finite field-pick inversion result was produced.")
        fit_path = report_dir / "field_pick_inversion_fit.csv"
        model_path = report_dir / "field_pick_vs_model.csv"
        np.savetxt(fit_path, np.column_stack((freq, velocity, predicted * 1000)), delimiter=",",
                   header="frequency_hz,picked_velocity_m_per_s,predicted_velocity_m_per_s", comments="")
        np.savetxt(model_path, np.column_stack((thickness * 1000, model * 1000)), delimiter=",",
                   header="layer_thickness_m,vs_m_per_s", comments="")
        return {"points": len(freq), "layers": len(model), "loss": float(best["loss"]),
                "fit": str(fit_path), "model": str(model_path), "mode_assignment": "integration test only"}

    run_stage("inversion_from_field_picks", inversion_from_field_picks)

    app = QApplication.instance() or QApplication([])

    def sensitivity_kernel():
        widget = InteractiveFreePlot()
        kernel = widget._srfker96_local(
            "vs",
            np.full(4, 0.015),
            np.array([0.45, 0.60, 0.78, 0.98]),
            np.array([0.25, 0.34, 0.45, 0.58]),
            np.array([1.9, 2.0, 2.1, 2.2]),
            period=0.2,
            mode=0,
        )
        widget.close()
        assert kernel.shape == (4,) and np.isfinite(kernel).all()
        return {"shape": list(kernel.shape), "min": float(kernel.min()), "max": float(kernel.max())}

    run_stage("sensitivity_kernel", sensitivity_kernel)

    def beamforming():
        raw = state["raw"][:12, :2048]
        x = np.arange(raw.shape[0], dtype=float) * 2.0
        y = np.zeros_like(x)
        result = beamforming_analysis_gpu(
            raw,
            x,
            y,
            200.0,
            win_len=1024,
            n_windows=1,
            azimuth_step=30,
            slowness_min=0.05,
            slowness_max=0.5,
            slowness_points=8,
        )
        detected, power, slowness, azimuth, _ = result
        assert len(detected) == 1 and power[0].shape == (len(slowness), len(azimuth))
        state["beam_power"] = power[0]
        state["beam_slowness"] = slowness
        state["beam_azimuth"] = azimuth
        return {"detected_azimuth": float(detected[0]), "power_shape": list(power[0].shape)}

    run_stage("beamforming_gpu", beamforming)

    def gui_windows():
        windows = []
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        try:
            main_window = MainWindow()
            windows.append(main_window)
            main_window.show()
            if "disp_phaseshift" in state:
                picker = pick_Window(
                    {**disp_params, "picker_model_path": str(weights)},
                    [],
                    [state["disp_phaseshift"], state["extent_phaseshift"]],
                    lambda *_: None,
                )
                windows.append(picker)
                picker.show()
            field_curve = max(state["picked_curves"], key=len)
            inversion_window = inv_Window(
                {**disp_params, **inv_params},
                {0: field_curve[:, [1, 0]]},
                lambda *_: None,
                lambda *_: None,
            )
            windows.append(inversion_window)
            inversion_window.show()
            app.processEvents()
            titles = [window.windowTitle() for window in windows]
            for window in windows:
                window.close()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
        return {"window_count": len(windows), "titles": titles}

    run_stage("gui_window_construction", gui_windows)

    def summary_figure():
        figure = plt.figure(figsize=(11, 8), constrained_layout=True)
        grid = figure.add_gridspec(2, 2)

        cc_axis = figure.add_subplot(grid[0, 0])
        cc_image = state["cc"][0]
        cc_limit = np.percentile(np.abs(cc_image), 98)
        cc_axis.imshow(
            cc_image,
            extent=(-cc_params["cc_len"] / 2, cc_params["cc_len"] / 2,
                    (cc_image.shape[0] - 1) * cc_params["dr"], 0),
            aspect="auto",
            cmap="seismic",
            vmin=-cc_limit,
            vmax=cc_limit,
        )
        cc_axis.set(title="Cross-correlation", xlabel="Lag time (s)", ylabel="Offset (m)")

        dispersion_axis = figure.add_subplot(grid[0, 1])
        fmin, fmax, vmin, vmax = state["extent_phaseshift"]
        dispersion_axis.imshow(
            state["disp_phaseshift"][0].T,
            extent=(fmin, fmax, vmin, vmax),
            origin="lower",
            aspect="auto",
            cmap="viridis",
        )
        dispersion_axis.set(
            title="Phase-shift dispersion",
            xlabel="Frequency (Hz)",
            ylabel="Velocity (m/s)",
        )

        picker_axis = figure.add_subplot(grid[1, 0])
        picker_axis.imshow(
            state["picker_probability"].T,
            extent=(fmin, fmax, vmin, vmax),
            origin="lower",
            aspect="auto",
            cmap="magma",
        )
        points = state["picked_points"]
        if len(points):
            picker_axis.scatter(
                points[:, 0], points[:, 1], s=8, c="cyan", edgecolors="none"
            )
        picker_axis.set(
            title="ML picking",
            xlabel="Frequency (Hz)",
            ylabel="Velocity (m/s)",
        )

        beam_axis = figure.add_subplot(grid[1, 1], projection="polar")
        beam_power = np.asarray(state["beam_power"])
        normalized_power = 10 * np.log10(
            np.maximum(beam_power, np.finfo(float).eps) / np.max(beam_power)
        )
        beam_axis.contourf(
            np.deg2rad(np.concatenate((state["beam_azimuth"], [360.0]))),
            state["beam_slowness"],
            np.concatenate((normalized_power, normalized_power[:, :1]), axis=1),
            levels=30,
            cmap="viridis",
        )
        beam_axis.set_theta_zero_location("N")
        beam_axis.set_theta_direction(-1)
        beam_axis.set_title("Beamforming")

        output = report_dir / "shuju_smoke_summary.png"
        figure.savefig(output, dpi=180)
        plt.close(figure)
        return {"path": str(output), "bytes": output.stat().st_size}

    run_stage("summary_figure", summary_figure)
    report["overall"] = "pass" if all(item["status"] == "pass" for item in report["stages"].values()) else "fail"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_value), encoding="utf-8")
    print(f"REPORT={report_path}")
    return 0 if report["overall"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
