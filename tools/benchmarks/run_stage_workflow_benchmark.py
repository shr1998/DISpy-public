"""Portable 5-stage workflow benchmark (Figure 10 protocol) for DISpy.

Compares the conventional SAC/CPU workflow against DISpy's direct HDF5 /
vectorized GPU-accelerated workflow across five stages:
  1. H5-to-SAC conversion (conventional only; not needed by DISpy)
  2. Data loading (ObsPy SAC multi-file read vs. direct HDF5 read)
  3. Preprocessing (trace-by-trace loop vs. vectorized array demean/detrend/taper)
  4. CCF/PWS (multi-worker CPU vs. chunk-bounded PyTorch CUDA)
  5. Phase-shift dispersion imaging (`dispy.disp_cal.cal` CPU vs. CuPy CUDA)

Supports the public Mendeley Data v1 Hefei HDF5 file
(`data/DISpy_DAS_20220325_0000_0015.h5`, DOI: 10.17632/6stx9wytt9.1) or
`--synthetic` mode for zero-download smoke verification on Windows and Linux.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

import h5py
import numpy as np
from scipy import signal

try:
    import psutil  # noqa: F401
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dispy import disp_cal  # noqa: E402
from dispy.h5_auto import find_data_struct, read_h5_params  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-file",
        type=Path,
        default=ROOT / "data" / "DISpy_DAS_20220325_0000_0015.h5",
        help="Input HDF5 DAS file (default: Mendeley v1 Hefei 15-min block).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic multichannel DAS data instead of reading --data-file.",
    )
    parser.add_argument("--channels", type=int, default=256, help="Number of channels (default: 256).")
    parser.add_argument("--channel-start", type=int, default=0, help="Starting channel index (default: 0).")
    parser.add_argument("--duration-s", type=float, default=600.0, help="Duration in seconds (default: 600).")
    parser.add_argument("--target-rate", type=float, default=50.0, help="Working sampling rate in Hz (default: 50).")
    parser.add_argument("--cc-len", type=float, default=30.0, help="CCF window length in seconds (default: 30).")
    parser.add_argument("--step", type=float, default=15.0, help="Window step in seconds (default: 15).")
    parser.add_argument("--max-offset", type=int, default=60, help="Max channel-pair offset (default: 60).")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU thread workers for SAC/CCF stages.",
    )
    parser.add_argument("--shots", type=int, default=28, help="Subarray gathers for dispersion stage (default: 28).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "benchmarks" / "stage_workflow",
        help="Directory for benchmark CSV and JSON outputs.",
    )
    return parser.parse_args()


def _timed(records: list[dict], workflow: str, stage: str, fn, **meta):
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    rec = {"workflow": workflow, "stage": stage, "elapsed_seconds": round(dt, 6), "status": "ok", **meta}
    records.append(rec)
    print(f"{workflow:30s} | {stage:24s} | {dt:8.4f} s", flush=True)
    return res, dt


def _make_synthetic_waveform(n_ch: int, duration_s: float, fs: float, seed: int = 42) -> np.ndarray:
    """Create a synthetic (n_samples, n_channels) Rayleigh-wave + ambient-noise block."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs))
    t = np.arange(n_samples, dtype=np.float32) / np.float32(fs)
    data = rng.normal(0.0, 0.4, size=(n_samples, n_ch)).astype(np.float32)
    dr = 2.0
    for f0, c0 in ((4.0, 420.0), (8.0, 310.0), (14.0, 260.0)):
        phase_shift = (2.0 * np.pi * f0 * np.arange(n_ch, dtype=np.float32) * dr / c0)[None, :]
        wave = np.sin(2.0 * np.pi * f0 * t[:, None] - phase_shift).astype(np.float32)
        data += 0.35 * wave
    return data


def _prepare_source_h5(args: argparse.Namespace, work_tmp: Path) -> tuple[Path, str, float, int, int, float]:
    """Return (h5_path, dataset_name, input_rate_hz, ch_start, ch_count, used_duration_s)."""
    if not args.synthetic and args.data_file.is_file():
        ds_name = find_data_struct(args.data_file)
        if not ds_name:
            raise RuntimeError(f"Could not detect 2D numeric dataset inside {args.data_file}")
        meta = read_h5_params(args.data_file, data_struct=ds_name)
        fs_in = float(meta.get("samplerate") or 100.0)
        with h5py.File(args.data_file, "r") as f:
            n_t, n_c = f[ds_name].shape
        ch_start = max(0, min(args.channel_start, max(0, n_c - 1)))
        ch_count = min(args.channels, n_c - ch_start)
        used_dur = min(args.duration_s, n_t / fs_in)
        return args.data_file, ds_name, fs_in, ch_start, ch_count, used_dur

    if not args.synthetic and not args.data_file.is_file():
        print(
            f"[INFO] {args.data_file} not found; falling back to synthetic waveform data "
            "(pass --data-file to benchmark an HDF5 recording).",
            flush=True,
        )

    fs_in = 100.0
    synth_h5 = work_tmp / "synthetic_das.h5"
    ds_name = "Acquisition/Raw[0]/RawData"
    arr = _make_synthetic_waveform(args.channels, args.duration_s, fs_in)
    with h5py.File(synth_h5, "w") as f:
        grp = f.create_group("Acquisition/Raw[0]")
        grp.create_dataset("RawData", data=arr, dtype=np.float32)
        grp["RawData"].attrs["SamplingFrequency[Hz]"] = fs_in
        grp["RawData"].attrs["ChannelSpacing[m]"] = 2.0
    return synth_h5, ds_name, fs_in, 0, args.channels, args.duration_s


def _make_windows(traces: np.ndarray, fs: float, cc_len: float, step: float) -> np.ndarray:
    npts = int(round(cc_len * fs))
    step_pts = max(1, int(round(step * fs)))
    if traces.shape[1] < npts:
        raise ValueError(f"Trace length ({traces.shape[1]}) is shorter than window length ({npts}).")
    win = np.lib.stride_tricks.sliding_window_view(traces, npts, axis=1)[:, ::step_pts, :]
    return np.ascontiguousarray(win, dtype=np.float32)


def _cpu_preprocess_loop(windows: np.ndarray) -> np.ndarray:
    """Trace-by-trace demean, detrend, and Hann taper (conventional CPU loop)."""
    n_ch, n_win, npts = windows.shape
    out = np.empty_like(windows, dtype=np.float32)
    taper = np.hanning(npts).astype(np.float32)
    for c in range(n_ch):
        for w in range(n_win):
            tr = windows[c, w].astype(np.float64)
            tr = tr - np.mean(tr)
            tr = signal.detrend(tr, type="linear")
            out[c, w] = tr.astype(np.float32) * taper
    return out


def _vectorized_preprocess(windows: np.ndarray) -> np.ndarray:
    """Vectorized batch demean, detrend, and Hann taper."""
    x = windows.astype(np.float32, copy=True)
    x -= np.mean(x, axis=-1, keepdims=True)
    x = signal.detrend(x, axis=-1, type="linear").astype(np.float32, copy=False)
    taper = np.hanning(x.shape[-1]).astype(np.float32)
    x *= taper
    return np.ascontiguousarray(x)


def _prepare_whitened_spectra(windows: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute per-channel unit-phase whitened FFT spectra (shared step before CPU/GPU timing)."""
    nfft = windows.shape[-1]
    spec = np.fft.rfft(windows.astype(np.float64), n=nfft, axis=-1)
    amp = np.abs(spec)
    unit = np.divide(spec, amp, out=np.zeros_like(spec), where=amp > 1e-12)
    return np.ascontiguousarray(unit, dtype=np.complex64), nfft


def _build_pairs(n_ch: int, max_offset: int) -> tuple[np.ndarray, np.ndarray]:
    src, dst = [], []
    for i in range(n_ch):
        j_end = min(n_ch, i + max_offset + 1)
        for j in range(i + 1, j_end):
            src.append(i)
            dst.append(j)
    return np.asarray(src, dtype=np.int32), np.asarray(dst, dtype=np.int32)


def _cpu_ccf_pws(spec: np.ndarray, nfft: int, src: np.ndarray, dst: np.ndarray, workers: int) -> np.ndarray:
    n_pairs = len(src)
    n_win = spec.shape[1]
    out = np.empty((n_pairs, nfft), dtype=np.float32)

    def _run_chunk(pair_range):
        for p_idx in pair_range:
            s_i, d_i = src[p_idx], dst[p_idx]
            cross = np.conj(spec[s_i]) * spec[d_i]
            tcorr = np.fft.irfft(cross, n=nfft, axis=-1)
            tcorr = np.fft.fftshift(tcorr, axes=-1)
            analytic = signal.hilbert(tcorr, axis=-1)
            coh = np.abs(np.mean(np.exp(1j * np.angle(analytic)), axis=0)) ** 2
            out[p_idx] = (np.mean(tcorr, axis=0) * coh).astype(np.float32)

    chunks = np.array_split(np.arange(n_pairs), max(1, workers))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_run_chunk, [c for c in chunks if len(c) > 0]))
    return out


def _gpu_ccf_pws(spec: np.ndarray, nfft: int, src: np.ndarray, dst: np.ndarray, batch_pairs: int = 1024) -> np.ndarray:
    import torch

    device = torch.device("cuda")
    spec_dev = torch.as_tensor(spec, device=device)
    src_t = torch.as_tensor(src, dtype=torch.long, device=device)
    dst_t = torch.as_tensor(dst, dtype=torch.long, device=device)
    n_pairs = len(src)
    out_dev = torch.empty((n_pairs, nfft), dtype=torch.float32, device=device)
    half = nfft // 2

    for b0 in range(0, n_pairs, batch_pairs):
        b1 = min(n_pairs, b0 + batch_pairs)
        s_idx = src_t[b0:b1]
        d_idx = dst_t[b0:b1]
        cross = torch.conj(spec_dev[s_idx]) * spec_dev[d_idx]

        # Exact analytic signal in full-FFT space matching scipy.signal.hilbert(irfft(cross))
        full = torch.zeros((b1 - b0, cross.shape[1], nfft), dtype=torch.complex64, device=device)
        full[..., : cross.shape[-1]] = cross
        if nfft % 2 == 0:
            full[..., 1:half] *= 2.0
        else:
            full[..., 1 : half + 1] *= 2.0
        analytic = torch.fft.ifft(full, n=nfft, dim=-1)
        analytic = torch.fft.fftshift(analytic, dim=-1)

        phase = torch.angle(analytic)
        coh = torch.polar(torch.ones_like(phase), phase).mean(dim=1).abs().square()
        out_dev[b0:b1] = analytic.real.mean(dim=1) * coh

    torch.cuda.synchronize()
    return out_dev.cpu().numpy()


def _rel_rms_pct(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(np.square(b, dtype=np.float64))))
    if denom <= 1e-12:
        return 0.0
    diff = float(np.sqrt(np.mean(np.square(a.astype(np.float64) - b.astype(np.float64)))))
    return 100.0 * diff / denom


def _build_shot_cube(ncf_pairs: np.ndarray, src: np.ndarray, dst: np.ndarray, n_shots: int, max_off: int) -> np.ndarray:
    """Assemble (n_shots, c_range + 1, n_lags) gather cube for `dispy.disp_cal.cal`."""
    n_lag = ncf_pairs.shape[1]
    lookup = {(int(s), int(d)): ncf_pairs[k] for k, (s, d) in enumerate(zip(src, dst))}
    max_start = max(1, int(src.max()) - max_off)
    shots = min(n_shots, max_start)
    cube = np.zeros((shots, max_off + 1, n_lag), dtype=np.float32)
    for sh in range(shots):
        for off in range(1, max_off + 1):
            tr = lookup.get((sh, sh + off))
            if tr is not None:
                cube[sh, off] = tr
        cube[sh, 0] = cube[sh, 1]
    return cube


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
        torch_ver = torch.__version__
    except Exception:
        has_cuda = False
        gpu_name = None
        torch_ver = "not installed"

    has_cupy_gpu = bool(disp_cal._cupy_cuda_ready())
    print(f"[ENV] Python {platform.python_version()} | CUDA(torch)={has_cuda} ({gpu_name}) | CuPy CUDA={has_cupy_gpu}")

    with tempfile.TemporaryDirectory(prefix="dispy_stage_bench_") as tmp_str:
        work_tmp = Path(tmp_str)
        sac_dir = work_tmp / "sac"
        h5_path, ds_name, fs_in, ch_start, ch_count, used_dur = _prepare_source_h5(args, work_tmp)
        n_samples_in = int(round(used_dur * fs_in))
        decim = max(1, int(round(fs_in / args.target_rate)))
        fs_work = fs_in / decim

        # Stage 1: H5 -> SAC (conventional only)
        def _stage1_h5_to_sac():
            from obspy import Trace
            sac_dir.mkdir(parents=True, exist_ok=True)
            with h5py.File(h5_path, "r") as f:
                raw = np.asarray(f[ds_name][:n_samples_in, ch_start : ch_start + ch_count], dtype=np.float32).T
            for ch in range(raw.shape[0]):
                tr = Trace(data=raw[ch])
                tr.stats.sampling_rate = fs_in
                tr.stats.station = f"C{ch:04d}"
                tr.write(str(sac_dir / f"C{ch:04d}.sac"), format="SAC")
            return raw.shape[0]

        _timed(records, "SAC/CPU workflow", "H5-to-SAC conversion", _stage1_h5_to_sac, channels=ch_count)
        records.append(
            {
                "workflow": "DISpy HDF5/vectorized workflow",
                "stage": "H5-to-SAC conversion",
                "elapsed_seconds": None,
                "status": "not_required",
                "channels": ch_count,
            }
        )

        # Stage 2: Data loading
        def _stage2_sac_load():
            from obspy import read
            st = read(str(sac_dir / "*.sac"))
            return np.asarray([tr.data for tr in st], dtype=np.float32)

        def _stage2_h5_load():
            with h5py.File(h5_path, "r") as f:
                ds = find_data_struct(f) or ds_name
                return np.asarray(f[ds][:n_samples_in, ch_start : ch_start + ch_count], dtype=np.float32).T

        _timed(records, "SAC/CPU workflow", "Data loading", _stage2_sac_load)
        traces, _ = _timed(records, "DISpy HDF5/vectorized workflow", "Data loading", _stage2_h5_load)

        # Downsample cleanly once with anti-aliasing filter before windowing
        if decim > 1:
            traces = signal.decimate(traces, decim, axis=1, ftype="iir", zero_phase=True).astype(np.float32)
        windows = _make_windows(traces, fs_work, args.cc_len, args.step)

        # Stage 3: Preprocessing
        _timed(records, "SAC/CPU workflow", "Preprocessing", lambda: _cpu_preprocess_loop(windows))
        prep, _ = _timed(records, "DISpy HDF5/vectorized workflow", "Preprocessing", lambda: _vectorized_preprocess(windows))

        # Shared spectral whitening before paired CCF/PWS backend comparison
        spec, nfft = _prepare_whitened_spectra(prep)
        src, dst = _build_pairs(ch_count, args.max_offset)
        n_win = prep.shape[1]
        n_pairs = len(src)
        n_pair_windows = n_win * n_pairs
        assert n_win * n_pairs == n_pair_windows

        # Stage 4: CCF / PWS
        ncf_cpu, t_ccf_cpu = _timed(
            records,
            "SAC/CPU workflow",
            "CCF/PWS",
            lambda: _cpu_ccf_pws(spec, nfft, src, dst, args.workers),
            window_count=n_win,
            pair_count=n_pairs,
            pair_window_count=n_pair_windows,
        )
        ccf_rel_rms = None
        t_ccf_gpu = None
        if has_cuda:
            # One-time warmup before timing GPU CCF/PWS
            _ = _gpu_ccf_pws(spec[:, :, :], nfft, src[: min(32, n_pairs)], dst[: min(32, n_pairs)])
            ncf_gpu, t_ccf_gpu = _timed(
                records,
                "DISpy HDF5/vectorized workflow",
                "CCF/PWS",
                lambda: _gpu_ccf_pws(spec, nfft, src, dst),
                window_count=n_win,
                pair_count=n_pairs,
                pair_window_count=n_pair_windows,
            )
            ccf_rel_rms = _rel_rms_pct(ncf_gpu, ncf_cpu)
        else:
            records.append(
                {
                    "workflow": "DISpy HDF5/vectorized workflow",
                    "stage": "CCF/PWS",
                    "elapsed_seconds": None,
                    "status": "skipped_no_cuda",
                    "window_count": n_win,
                    "pair_count": n_pairs,
                    "pair_window_count": n_pair_windows,
                }
            )

        # Stage 5: Phase-shift dispersion imaging using dispy.disp_cal.cal
        cube = _build_shot_cube(ncf_cpu, src, dst, args.shots, args.max_offset)
        disp_params = {
            "Part": "causal",
            "c_range": args.max_offset,
            "cc_len": args.cc_len,
            "cutpoint": [],
            "df": 0.1,
            "dr": 2.0,
            "dt": 1.0 / fs_work,
            "dv": 5.0,
            "fmax": min(20.0, 0.45 * fs_work),
            "fmin": 2.0,
            "method": "Phaseshift",
            "range": [0, cube.shape[0]],
            "step": 1,
            "time_range": min(15.0, 0.5 * args.cc_len),
            "vmax": 800.0,
            "vmin": 150.0,
        }

        def _run_disp(use_gpu_flag: bool):
            out_list = []
            disp_cal.cal(disp_params, cube, lambda _: None, out_list.append, lambda _: None, use_gpu=use_gpu_flag)
            return np.asarray(out_list[0][0], dtype=np.float32)

        disp_cpu, t_disp_cpu = _timed(
            records, "SAC/CPU workflow", "Phase-shift dispersion", lambda: _run_disp(False), shots=cube.shape[0]
        )
        disp_rel_rms = None
        t_disp_gpu = None
        if has_cupy_gpu:
            # One-time CuPy kernel warmup
            _run_disp(True)
            disp_gpu, t_disp_gpu = _timed(
                records,
                "DISpy HDF5/vectorized workflow",
                "Phase-shift dispersion",
                lambda: _run_disp(True),
                shots=cube.shape[0],
            )
            disp_rel_rms = _rel_rms_pct(disp_gpu, disp_cpu)
        else:
            records.append(
                {
                    "workflow": "DISpy HDF5/vectorized workflow",
                    "stage": "Phase-shift dispersion",
                    "elapsed_seconds": None,
                    "status": "skipped_no_cupy_cuda",
                    "shots": cube.shape[0],
                }
            )

    csv_path = args.output_dir / "stage_benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["workflow", "stage", "elapsed_seconds", "status"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "gpu_name": gpu_name,
        "cupy_cuda_ready": has_cupy_gpu,
        "synthetic_input": bool(args.synthetic or not args.data_file.is_file()),
        "channels": ch_count,
        "duration_s": round(used_dur, 3),
        "working_rate_hz": fs_work,
        "window_count": n_win,
        "pair_count": n_pairs,
        "pair_window_count": n_pair_windows,
        "shots": int(cube.shape[0]),
        "ccf_pws_cpu_seconds": t_ccf_cpu,
        "ccf_pws_gpu_seconds": t_ccf_gpu,
        "ccf_pws_speedup": (t_ccf_cpu / t_ccf_gpu) if t_ccf_gpu else None,
        "ccf_pws_relative_rms_percent": ccf_rel_rms,
        "dispersion_cpu_seconds": t_disp_cpu,
        "dispersion_gpu_seconds": t_disp_gpu,
        "dispersion_speedup": (t_disp_cpu / t_disp_gpu) if t_disp_gpu else None,
        "dispersion_relative_rms_percent": disp_rel_rms,
        "records": records,
    }
    json_path = args.output_dir / "stage_benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")
    if ccf_rel_rms is not None:
        print(f"CCF/PWS CPU vs GPU rel. RMS   : {ccf_rel_rms:.4f}% (speedup: {t_ccf_cpu / t_ccf_gpu:.2f}x)")
    if disp_rel_rms is not None:
        print(f"Phase-Shift CPU vs GPU rel.RMS: {disp_rel_rms:.4f}% (speedup: {t_disp_cpu / t_disp_gpu:.2f}x)")


if __name__ == "__main__":
    main()
