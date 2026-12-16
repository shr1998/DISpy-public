"""Reproduce the Hefei 24-subarray 2D Vs inversion (LS vs AD) from bundled picks."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dispy.gsurf96 import surf96  # noqa: E402
from dispy.init_model import convert_model_to_layer_definitions, make_models  # noqa: E402
from dispy.ls_inv import _warmup_surf96_safe, invert_surf96_adaptive_mc  # noqa: E402
from dispy.SDI import invert_subarrays_ad_batch  # noqa: E402


def _resample_logf(f_obs: np.ndarray, c_obs: np.ndarray, n_freq: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(f_obs)
    f_s = np.asarray(f_obs[order], dtype=np.float64)
    c_s = np.asarray(c_obs[order], dtype=np.float64)
    f_res = np.geomspace(float(f_s.min()), float(f_s.max()), int(n_freq))
    c_res = np.interp(f_res, f_s, c_s)
    return f_res, c_res


def _eval_fundamental_rmse(raw_curves: list[tuple[str, np.ndarray, np.ndarray]], vs_all_mps: np.ndarray, h_km: np.ndarray) -> np.ndarray:
    rmses = np.empty(len(raw_curves), dtype=np.float64)
    h_arr = np.ascontiguousarray(h_km, dtype=np.float64)
    for i, (_, f_obs, c_obs) in enumerate(raw_curves):
        period = np.ascontiguousarray(1.0 / f_obs, dtype=np.float64)
        order = np.argsort(period)
        inv_order = np.argsort(order)
        vs_kms = np.ascontiguousarray(vs_all_mps[i] / 1000.0, dtype=np.float64)
        vp_kms = np.ascontiguousarray(1.73 * vs_kms, dtype=np.float64)
        rho = np.ascontiguousarray(1.74 * np.power(np.maximum(vp_kms, 1e-4), 0.25), dtype=np.float64)
        c_pred = np.asarray(surf96(period[order], h_arr, vp_kms, vs_kms, rho, mode=0, itype=0), dtype=np.float64)[inv_order] * 1000.0
        rmses[i] = float(np.sqrt(np.mean((c_pred - c_obs) ** 2)))
    return rmses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--picks",
        type=Path,
        default=ROOT / "data" / "demo" / "hefei_24subarrays_picks.pkl",
        help="Path to picked dispersion .pkl dictionary.",
    )
    parser.add_argument(
        "--ls-config",
        type=Path,
        default=ROOT / "configs" / "hefei_24subarrays_ls.yaml",
        help="Path to LS inversion YAML preset.",
    )
    parser.add_argument(
        "--ad-config",
        type=Path,
        default=ROOT / "configs" / "hefei_24subarrays_ad.yaml",
        help="Path to AD inversion YAML preset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "hefei-2d-demo",
        help="Output directory for report.json and vs_2d_ls_vs_ad.png.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run a 4-subarray reduced-iteration smoke test for quick verification.",
    )
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(output / ".numba-cache"))

    ls_cfg = yaml.safe_load(args.ls_config.read_text(encoding="utf-8"))["inv_para"]
    ad_cfg = yaml.safe_load(args.ad_config.read_text(encoding="utf-8"))["inv_para"]

    with args.picks.open("rb") as f:
        pk_raw = pickle.load(f)
    keys = sorted(pk_raw.keys(), key=lambda x: float(x))
    if args.fast and len(keys) > 4:
        sel_idx = np.linspace(0, len(keys) - 1, 4, dtype=int)
        keys = [keys[i] for i in sel_idx]
    pk = {k: pk_raw[k] for k in keys}

    depth_m = float(ls_cfg.get("init_model_depth", 60.0))
    n_layers = 10
    h_km = np.full(n_layers, (depth_m / 1000.0) / n_layers, dtype=np.float64)
    n_freq = int(ls_cfg.get("disp_resample_points", 24))
    models_init = make_models(pk, depth_m, num_layers=n_layers)

    raw_curves = []
    targets_res = []
    layer_defs_list = []
    for k in keys:
        arr = np.asarray(pk[k], dtype=np.float64)
        arr = arr[np.argsort(arr[:, 0])]
        f_obs, c_obs = arr[:, 0].copy(), arr[:, 1].copy()
        raw_curves.append((str(k), f_obs, c_obs))
        f_res, c_res = _resample_logf(f_obs, c_obs, n_freq)
        targets_res.append(np.vstack([c_res, f_res]))
        layer_defs_list.append(convert_model_to_layer_definitions(models_init[k]))

    # --- Track A: Multi-threaded LS inversion ---
    _warmup_surf96_safe()
    ls_workers = max(1, int(ls_cfg.get("ls_workers", 4)))
    ls_nstart = 2 if args.fast else max(1, int(ls_cfg.get("step_size", 4)))
    ls_rounds = 1 if args.fast else max(1, int(ls_cfg.get("mc_rounds", 6)))
    ls_lr = float(ls_cfg.get("lr", 0.14))
    ls_gamma = float(ls_cfg.get("gamma", 0.82))

    def _solve_ls_one(idx: int) -> np.ndarray:
        c_res, f_res = targets_res[idx][0], targets_res[idx][1]
        t_res = 1.0 / f_res
        ord_t = np.argsort(t_res)
        ld = layer_defs_list[idx]
        init_vs = np.mean([[layer["vs"][0], layer["vs"][1]] for layer in ld], axis=1) / 1000.0
        lb = [layer["vs"][0] / 1000.0 for layer in ld]
        ub = [layer["vs"][1] / 1000.0 for layer in ld]
        best = invert_surf96_adaptive_mc(
            init_vs,
            h_km,
            {0: t_res[ord_t]},
            {0: c_res[ord_t] / 1000.0},
            lb,
            ub,
            lambda *_: None,
            lambda *_: None,
            idx,
            nstart=ls_nstart,
            n_round=ls_rounds,
            init_scale=ls_lr,
            scale_decay=ls_gamma,
            inv_object="vs",
        )
        return np.asarray(best["model"], dtype=np.float64) * 1000.0

    t_ls0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(ls_workers, len(keys))) as ex:
        ls_vs_all = np.vstack(list(ex.map(_solve_ls_one, range(len(keys)))))
    ls_seconds = round(time.perf_counter() - t_ls0, 3)
    ls_rmses = _eval_fundamental_rmse(raw_curves, ls_vs_all, h_km)

    # --- Track B: Batched AD inversion ---
    req_dev = str(ad_cfg.get("device", "cuda")).strip().lower()
    use_cuda = torch.cuda.is_available() and (req_dev != "cpu")
    device = torch.device("cuda" if use_cuda else "cpu")
    ad_para = SimpleNamespace(
        lr=float(ad_cfg.get("lr", 0.015)),
        optimizer=str(ad_cfg.get("optimizer", "Adam")),
        es=float(ad_cfg.get("es", 1e-7)),
        step_size=int(ad_cfg.get("step_size", 25)),
        gamma=float(ad_cfg.get("gamma", 0.82)),
        iter_max=15 if args.fast else int(ad_cfg.get("iter_max", 150)),
        inv_object="vs",
        vsrange=list(ad_cfg.get("vsrange", [0.65, 1.55])),
        inittal_method=str(ad_cfg.get("inittal_method", "NearSurface")),
        model_num=8 if args.fast else int(ad_cfg.get("model_num", 64)),
    )
    t_ad0 = time.perf_counter()
    out_ad = invert_subarrays_ad_batch(
        ad_para,
        targets_res,
        layer_defs_list,
        task_ids=list(range(len(keys))),
        device=device,
        max_batch_models=max(256, len(keys) * ad_para.model_num),
        n_freq=int(ad_cfg.get("disp_resample_points", 24)),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    ad_seconds = round(time.perf_counter() - t_ad0, 3)
    ad_vs_all = np.vstack([np.asarray(out_ad[i]["vs"], dtype=np.float64) * 1000.0 for i in range(len(keys))])
    ad_rmses = _eval_fundamental_rmse(raw_curves, ad_vs_all, h_km)

    # --- Plot 2D Vs Comparison ---
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ch_vals = np.array([float(k) for k in keys], dtype=np.float64)
    z_m = np.linspace(0.0, depth_m, n_layers)
    fig = Figure(figsize=(10.5, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    extent = [float(ch_vals[0]), float(ch_vals[-1]), depth_m, 0.0]
    im = None
    for ax, vs_mat, title in (
        (axes[0], ls_vs_all, f"LS 2D Vs ({ls_seconds:.1f}s, mean RMSE {np.mean(ls_rmses):.1f} m/s)"),
        (axes[1], ad_vs_all, f"AD 2D Vs [{device.type.upper()}] ({ad_seconds:.1f}s, mean RMSE {np.mean(ad_rmses):.1f} m/s)"),
    ):
        im = ax.imshow(vs_mat.T, extent=extent, aspect="auto", cmap="turbo", vmin=200.0, vmax=1000.0, interpolation="bilinear")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Subarray Channel")
    axes[0].set_ylabel("Depth (m)")
    fig.colorbar(im, ax=axes, label="Vs (m/s)", shrink=0.92)
    fig_path = output / "vs_2d_ls_vs_ad.png"
    fig.savefig(fig_path, dpi=180)

    corr_2d = float(np.corrcoef(ls_vs_all.ravel(), ad_vs_all.ravel())[0, 1]) if ls_vs_all.size > 1 else 1.0
    report = {
        "overall": "pass",
        "fast_mode": bool(args.fast),
        "n_subarrays": len(keys),
        "device": str(device),
        "ls": {
            "seconds": ls_seconds,
            "workers": ls_workers,
            "mean_disp_rmse_mps": round(float(np.mean(ls_rmses)), 3),
        },
        "ad": {
            "seconds": ad_seconds,
            "mean_disp_rmse_mps": round(float(np.mean(ad_rmses)), 3),
        },
        "ls_vs_ad_2d_corr": round(corr_2d, 5),
        "figure": str(fig_path),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
