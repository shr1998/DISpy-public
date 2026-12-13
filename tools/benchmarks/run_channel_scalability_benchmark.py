"""Portable channel-scalability benchmark calling DISpy's native `corrs_cor`.

Measures runtime, subarray/pair scaling, CPU-vs-GPU numerical consistency, and
bounded peak PyTorch GPU memory allocation across channel counts using `dispy.utillis_new_gpu.corrs_cor`
with automatic CPU fallback when CUDA is unavailable.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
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

from dispy import utillis_new_gpu as cc  # noqa: E402
from dispy.h5_auto import find_data_struct, read_h5_params  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-file",
        type=Path,
        default=ROOT / "data" / "DISpy_DAS_20220325_0000_0015.h5",
        help="Optional HDF5 DAS file; falls back to synthetic data if omitted or --synthetic.",
    )
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic DAS waveform data.")
    parser.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512],
        help="Channel counts to benchmark (default: 64 128 256 512).",
    )
    parser.add_argument("--duration-s", type=float, default=180.0, help="Recording duration in seconds (default: 180).")
    parser.add_argument("--target-rate", type=float, default=50.0, help="Working sampling rate in Hz (default: 50).")
    parser.add_argument("--cc-len", type=float, default=30.0, help="Window length in seconds (default: 30).")
    parser.add_argument("--step", type=float, default=15.0, help="Window step in seconds (default: 15).")
    parser.add_argument("--max-offset", type=int, default=60, help="Subarray c_range in channels (default: 60).")
    parser.add_argument("--subarray-step", type=int, default=10, help="Moving subarray stride (default: 10).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "benchmarks" / "scalability",
        help="Directory for scalability CSV and JSON outputs.",
    )
    return parser.parse_args()


def _load_or_generate(args: argparse.Namespace, max_ch: int) -> tuple[np.ndarray, float, bool]:
    if not args.synthetic and args.data_file.is_file():
        ds = find_data_struct(args.data_file)
        if not ds:
            raise RuntimeError(f"No 2D numeric dataset found in {args.data_file}")
        meta = read_h5_params(args.data_file, data_struct=ds)
        fs_in = float(meta.get("samplerate") or 100.0)
        with h5py.File(args.data_file, "r") as f:
            n_t, n_c = f[ds].shape
            n_samp = min(n_t, int(round(args.duration_s * fs_in)))
            raw = np.asarray(f[ds][:n_samp, : min(n_c, max_ch)], dtype=np.float32).T
        if raw.shape[0] < max_ch:
            reps = (max_ch + raw.shape[0] - 1) // raw.shape[0]
            raw = np.tile(raw, (reps, 1))[:max_ch]
        decim = max(1, int(round(fs_in / args.target_rate)))
        if decim > 1:
            raw = signal.decimate(raw, decim, axis=1, ftype="iir", zero_phase=True).astype(np.float32)
        return raw, fs_in / decim, False

    rng = np.random.default_rng(7)
    n_samp = int(round(args.duration_s * args.target_rate))
    raw = rng.normal(0.0, 1.0, size=(max_ch, n_samp)).astype(np.float32)
    return raw, args.target_rate, True


def _rel_rms_pct(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    aa = np.concatenate([x.ravel() for x in a]).astype(np.float64)
    bb = np.concatenate([x.ravel() for x in b]).astype(np.float64)
    denom = float(np.sqrt(np.mean(bb * bb)))
    if denom <= 1e-12:
        return 0.0
    return 100.0 * float(np.sqrt(np.mean((aa - bb) ** 2))) / denom


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    max_ch = max(args.channels)
    traces_full, fs_work, is_synth = _load_or_generate(args, max_ch)

    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
        cuda_dev = torch.device("cuda") if has_cuda else None
    except Exception:
        has_cuda = False
        gpu_name = None
        cuda_dev = None

    npts = int(round(args.cc_len * fs_work))
    step_pts = max(1, int(round(args.step * fs_work)))
    windows_full = np.lib.stride_tricks.sliding_window_view(traces_full, npts, axis=1)[:, ::step_pts, :]
    windows_full = np.ascontiguousarray(windows_full, dtype=np.float32)
    all_std = cc.allstd_global(windows_full) + 1e-6
    prep_full, trace_std = cc.numba_process1(windows_full.copy(), all_std)
    sou_full = ((trace_std < 10) & (trace_std > 0) & ~np.isnan(trace_std)).astype(np.float64)

    if cuda_dev is not None:
        import torch
        warm_params = {
            "b_ch": 0,
            "e_ch": min(max_ch, args.max_offset + 2),
            "c_range": min(args.max_offset, max_ch - 2),
            "step": args.subarray_step,
            "delta": 1.0 / fs_work,
            "freqmin": 2.0,
            "freqmax": min(20.0, 0.45 * fs_work),
            "freq_norm": "rma",
            "smooth_N": 10,
            "substack": False,
        }
        _ = cc.corrs_cor(prep_full, warm_params, sou_full, lambda _: None, device=cuda_dev)
        torch.cuda.synchronize()

    rows = []
    for n_ch in args.channels:
        c_range = min(args.max_offset, n_ch - 2)
        sources = list(range(0, n_ch - c_range - 1, args.subarray_step))
        if not sources:
            continue
        params = {
            "b_ch": 0,
            "e_ch": n_ch,
            "c_range": c_range,
            "step": args.subarray_step,
            "delta": 1.0 / fs_work,
            "freqmin": 2.0,
            "freqmax": min(20.0, 0.45 * fs_work),
            "freq_norm": "rma",
            "smooth_N": 10,
            "substack": False,
        }
        data_sub = prep_full[:n_ch]
        sou_sub = sou_full[:n_ch]
        n_win = data_sub.shape[1]
        n_pairs = len(sources) * (c_range + 1)

        t0 = time.perf_counter()
        res_cpu = cc.corrs_cor(data_sub, params, sou_sub, lambda _: None, device=None)
        cpu_s = time.perf_counter() - t0

        gpu_s = None
        peak_vram_mb = None
        rel_rms = None
        if cuda_dev is not None:
            import torch
            torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            res_gpu = cc.corrs_cor(data_sub, params, sou_sub, lambda _: None, device=cuda_dev)
            torch.cuda.synchronize()
            gpu_s = time.perf_counter() - t1
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            rel_rms = round(_rel_rms_pct(res_gpu, res_cpu), 5)

        row = {
            "channels": n_ch,
            "subarrays": len(sources),
            "c_range": c_range,
            "windows": n_win,
            "subarray_pairs": n_pairs,
            "cpu_seconds": round(cpu_s, 4),
            "gpu_seconds": round(gpu_s, 4) if gpu_s is not None else None,
            "speedup": round(cpu_s / gpu_s, 2) if gpu_s else None,
            "peak_vram_mb": peak_vram_mb,
            "peak_pytorch_alloc_mib": peak_vram_mb,
            "relative_rms_percent": rel_rms,
        }
        rows.append(row)
        print(
            f"Nc={n_ch:4d} | subarrays={len(sources):3d} | cpu={cpu_s:7.3f} s | "
            f"gpu={gpu_s if gpu_s is not None else float('nan'):7.3f} s | "
            f"PyTorch alloc={peak_vram_mb} MiB | relRMS={rel_rms}%",
            flush=True,
        )

    csv_path = args.output_dir / "scalability_results.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "gpu_name": gpu_name,
        "synthetic_input": is_synth,
        "working_rate_hz": fs_work,
        "rows": rows,
    }
    json_path = args.output_dir / "scalability_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved CSV : {csv_path}\nSaved JSON: {json_path}")


if __name__ == "__main__":
    main()
