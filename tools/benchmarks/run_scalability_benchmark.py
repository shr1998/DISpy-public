"""Reproducible CPU/GPU cross-correlation and phase-shift scalability benchmark for DISpy.

Usage:
    # Fast data-free synthetic benchmark (runs on GPU when available, or CPU-only):
    python tools/benchmarks/run_scalability_benchmark.py --synthetic --out benchmark_synthetic.json

    # Full HDF5 benchmark on a directory of continuous DAS HDF5 recordings (e.g., Hefei dataset):
    python tools/benchmarks/run_scalability_benchmark.py --data-dir /path/to/h5_files --out benchmark_hefei.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dispy import disp_cal  # noqa: E402
from dispy.h5_auto import find_data_struct, read_h5_params  # noqa: E402
from dispy.utillis_new_gpu import allstd_global, corrs_cor, numba_process1  # noqa: E402


def _preprocess_windows(data_cont: np.ndarray, fs_proc: float, cc_len: float, time_step: float):
    """Slice continuous (n_ch, n_samp) traces into overlapping windows and apply Numba QC."""
    win_samp = int(round(cc_len * fs_proc))
    hop_samp = int(round(time_step * fs_proc))
    _, n_samp = data_cont.shape
    if n_samp < win_samp:
        raise ValueError(f"Recording samples ({n_samp}) < window samples ({win_samp}).")
    n_win = (n_samp - win_samp) // hop_samp + 1
    segs = np.lib.stride_tricks.sliding_window_view(data_cont, win_samp, axis=-1)[:, ::hop_samp, :][:, :n_win, :]
    segs = np.ascontiguousarray(segs, dtype=np.float64)
    all_stds = allstd_global(segs)
    data_proc, trace_stds = numba_process1(segs, all_stds)
    sou_ind = (trace_stds < 3.0).astype(np.float64)
    return data_proc, sou_ind, n_win


def _count_pairs(n_ch: int, c_range: int, step: int) -> tuple[int, int]:
    """Return (n_sources, total_pairs) for equal-aperture moving subarrays."""
    starts = list(range(0, max(0, int(n_ch) - int(c_range)), int(step)))
    return len(starts), len(starts) * (int(c_range) + 1)


def _run_ccf_and_phaseshift(
    data_cont: np.ndarray,
    fs_proc: float,
    dr: float,
    c_range: int,
    step: int,
    cc_len: float,
    time_step: float,
    time_range: float,
    freqmin: float,
    freqmax: float,
    run_gpu: bool,
) -> dict:
    n_ch = int(data_cont.shape[0])
    n_sources, n_pairs = _count_pairs(n_ch, c_range, step)
    if n_pairs <= 0:
        raise ValueError(f"c_range={c_range} >= n_ch={n_ch} leaves zero subarrays.")

    cor_params = {
        "b_ch": 0,
        "e_ch": n_ch,
        "c_range": int(c_range),
        "step": int(step),
        "delta": 1.0 / float(fs_proc),
        "freqmin": float(freqmin),
        "freqmax": float(freqmax),
        "freq_norm": "rma",
        "smooth_N": 10,
        "substack": False,
    }

    t0 = time.perf_counter()
    data_seg, sou_ind, n_win = _preprocess_windows(data_cont, fs_proc, cc_len, time_step)
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    ncf_cpu_list = corrs_cor(data_seg, cor_params, sou_ind, lambda *_: None, device=None)
    t_cpu_corrs = time.perf_counter() - t1
    ncf_cpu = np.stack(ncf_cpu_list, axis=0)

    ps_params = {
        "range": [0, int(n_sources * step)],
        "step": int(step),
        "fmin": float(freqmin),
        "fmax": float(freqmax),
        "vmin": 150.0,
        "vmax": 800.0,
        "dv": 10.0,
        "df": 0.2,
        "dt": 1.0 / float(fs_proc),
        "dr": float(dr),
        "cc_len": float(cc_len),
        "time_range": float(time_range),
        "Part": "causal",
    }
    t2 = time.perf_counter()
    ps_cpu_out = []
    disp_cal.cal(ps_params, ncf_cpu, lambda *_: None, ps_cpu_out.append, lambda *_: None, use_gpu=False)
    t_ps_cpu = time.perf_counter() - t2

    result = {
        "channels": n_ch,
        "n_sources": n_sources,
        "n_pairs": n_pairs,
        "n_windows": n_win,
        "pair_windows": int(n_pairs * n_win),
        "prep_s": float(t_prep),
        "cpu_corrs_s": float(t_cpu_corrs),
        "cpu_e2e_s": float(t_prep + t_cpu_corrs),
        "phase_shift_cpu_s": float(t_ps_cpu),
        "backend": "CPU",
    }

    if run_gpu and torch.cuda.is_available():
        _ = corrs_cor(data_seg[:, :1, :], cor_params, sou_ind[:, :1], lambda *_: None, device=torch.device("cuda"))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t3 = time.perf_counter()
        ncf_gpu_list = corrs_cor(data_seg, cor_params, sou_ind, lambda *_: None, device=torch.device("cuda"))
        torch.cuda.synchronize()
        t_gpu_corrs = time.perf_counter() - t3
        peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        ncf_gpu = np.stack(ncf_gpu_list, axis=0)

        max_abs = float(np.max(np.abs(ncf_gpu - ncf_cpu)))
        rel_l2 = 100.0 * float(np.linalg.norm(ncf_gpu - ncf_cpu) / max(np.linalg.norm(ncf_cpu), 1e-30))

        t4 = time.perf_counter()
        ps_gpu_out = []
        disp_cal.cal(ps_params, ncf_gpu, lambda *_: None, ps_gpu_out.append, lambda *_: None, use_gpu=True)
        t_ps_gpu = time.perf_counter() - t4

        result.update(
            {
                "backend": f"GPU ({torch.cuda.get_device_name(0)})",
                "gpu_corrs_s": float(t_gpu_corrs),
                "gpu_e2e_s": float(t_prep + t_gpu_corrs),
                "speedup_e2e": float((t_prep + t_cpu_corrs) / max(t_prep + t_gpu_corrs, 1e-12)),
                "peak_vram_alloc_mb": peak_vram_mb,
                "peak_pytorch_alloc_mib": peak_vram_mb,
                "ncf_max_abs_diff": max_abs,
                "ncf_rel_l2_percent": rel_l2,
                "phase_shift_gpu_s": float(t_ps_gpu),
                "phase_shift_speedup": float(t_ps_cpu / max(t_ps_gpu, 1e-12)),
            }
        )

    return result


def run_synthetic_benchmark(args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(42)
    fs = float(args.fs)
    n_samp = int(round(float(args.duration) * fs))
    data_cont = rng.standard_normal((int(args.channels), n_samp), dtype=np.float64)
    summary = _run_ccf_and_phaseshift(
        data_cont=data_cont,
        fs_proc=fs,
        dr=2.0,
        c_range=int(args.c_range),
        step=int(args.step),
        cc_len=float(args.cc_len),
        time_step=float(args.time_step),
        time_range=min(float(args.time_range), 0.45 * float(args.cc_len)),
        freqmin=2.0,
        freqmax=min(20.0, 0.4 * fs),
        run_gpu=not args.cpu_only,
    )
    summary["mode"] = "synthetic"
    return summary


def run_h5_benchmark(args: argparse.Namespace) -> dict:
    h5_files = sorted(Path(args.data_dir).glob("*.h5"))[: int(args.max_files)]
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {args.data_dir}")

    t_io = time.perf_counter()
    blocks = []
    fs_in = None
    dr = 2.0
    for fp in h5_files:
        struct = find_data_struct(fp)
        meta = read_h5_params(fp, data_struct=struct)
        if fs_in is None:
            fs_in = float(meta["samplerate"])
            dr = float(meta.get("dr", 2.0))
        with h5py.File(fp, "r") as handle:
            arr = np.asarray(handle[struct][:, : int(args.channels)], dtype=np.float64)
        blocks.append(arr.T)  # -> (n_ch, n_samp)
    data_raw = np.concatenate(blocks, axis=1)
    decim = max(1, int(round(fs_in / float(args.fs))))
    fs_proc = fs_in / decim
    if decim > 1:
        data_cont = signal.decimate(data_raw, decim, axis=1, zero_phase=True)
    else:
        data_cont = data_raw
    io_decimate_s = time.perf_counter() - t_io

    summary = _run_ccf_and_phaseshift(
        data_cont=data_cont,
        fs_proc=fs_proc,
        dr=dr,
        c_range=int(args.c_range),
        step=int(args.step),
        cc_len=float(args.cc_len),
        time_step=float(args.time_step),
        time_range=float(args.time_range),
        freqmin=2.0,
        freqmax=min(20.0, 0.4 * fs_proc),
        run_gpu=not args.cpu_only,
    )
    summary["mode"] = "hdf5"
    summary["n_files"] = len(h5_files)
    summary["io_decimate_s"] = float(io_decimate_s)
    summary["cpu_e2e_s"] = float(io_decimate_s + summary["cpu_e2e_s"])
    if "gpu_e2e_s" in summary:
        summary["gpu_e2e_s"] = float(io_decimate_s + summary["gpu_e2e_s"])
        summary["speedup_e2e"] = float(summary["cpu_e2e_s"] / max(summary["gpu_e2e_s"], 1e-12))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Run fast data-free synthetic benchmark.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory of continuous DAS .h5 files.")
    parser.add_argument("--max-files", type=int, default=10, help="Maximum number of .h5 files to stack.")
    parser.add_argument("--channels", type=int, default=64, help="Number of channels to process.")
    parser.add_argument("--c-range", type=int, default=15, help="Subarray offset count (c_range).")
    parser.add_argument("--step", type=int, default=5, help="Source step between successive subarrays.")
    parser.add_argument("--fs", type=float, default=50.0, help="Target processing sampling rate (Hz).")
    parser.add_argument("--duration", type=float, default=30.0, help="Synthetic recording duration (s).")
    parser.add_argument("--cc-len", type=float, default=10.0, help="Cross-correlation window length (s).")
    parser.add_argument("--time-step", type=float, default=5.0, help="Sliding window step (s).")
    parser.add_argument("--time-range", type=float, default=4.0, help="Half lag window saved for phase-shift (s).")
    parser.add_argument("--cpu-only", action="store_true", help="Disable CUDA path even if GPU is present.")
    parser.add_argument("--out", type=Path, default=Path("benchmark_summary.json"), help="Output JSON summary path.")
    args = parser.parse_args()

    if args.data_dir is not None and not args.synthetic:
        summary = run_h5_benchmark(args)
    else:
        summary = run_synthetic_benchmark(args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
