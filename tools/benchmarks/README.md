# DISpy Reproducibility & Benchmark Scripts

This directory and sibling `configs/` / `tools/manual_tests/` scripts allow independent reproduction of both the Hefei field demonstration and the CPU/GPU computational benchmarks reported in the manuscript on Windows or Linux (with automatic CPU fallback when CUDA is unavailable).

## 1. Field-Data Demonstration (Hefei Urban DAS)

Download the first public 15-minute Hefei DAS block (`DISpy_DAS_20220325_0000_0015.h5`) from Mendeley Data (version 2, DOI: `10.17632/6stx9wytt9.2`), then run:

```bash
python tools/manual_tests/run_hefei_public_15min.py --data-file /path/to/DISpy_DAS_20220325_0000_0015.h5
```

Default configuration parameters are stored in `example.yaml` and `configs/manual/hefei_public_15min.yaml`.

## 2. Quick Data-Free Synthetic Benchmark (`run_scalability_benchmark.py`)

Verify CPU/GPU `corrs_cor` and `disp_cal.cal` timing and numerical consistency without external data:

```bash
python tools/benchmarks/run_scalability_benchmark.py --synthetic --out benchmark_synthetic.json
```

## 3. Continuous HDF5 Scalability Benchmark (`run_scalability_benchmark.py`)

Run end-to-end I/O, decimation, preprocessing, CPU vs. GPU cross-correlation/PWS, and phase-shift dispersion imaging on a directory of continuous DAS `.h5` files (for example, 10 × 60 s files over 256 channels, `c_range=60`, `cc_len=30`, `time_step=15`, `step=1`):

```bash
python tools/benchmarks/run_scalability_benchmark.py \
  --data-dir /path/to/hefei_h5_dir \
  --max-files 10 \
  --channels 256 \
  --c-range 60 \
  --step 1 \
  --cc-len 30 \
  --time-step 15 \
  --time-range 15 \
  --out benchmark_hefei.json
```

## 4. Five-Stage Workflow Benchmark (`run_stage_workflow_benchmark.py`, Figure 10 Protocol)

Compares the conventional SAC/CPU workflow against DISpy's direct HDF5 / vectorized GPU-accelerated workflow across all five manuscript stages (`H5-to-SAC conversion`, `Data loading`, `Preprocessing`, `CCF/PWS`, and `Phase-shift dispersion`):

```bash
# Quick zero-download smoke verification (synthetic 64-channel DAS data):
python tools/benchmarks/run_stage_workflow_benchmark.py --synthetic --channels 64 --duration-s 90 --max-offset 20 --shots 4

# Using the public Hefei 15-min block (Mendeley Data doi:10.17632/6stx9wytt9.2):
python tools/benchmarks/run_stage_workflow_benchmark.py --data-file data/DISpy_DAS_20220325_0000_0015.h5
```

Outputs are saved to `output/benchmarks/stage_workflow/` (`stage_benchmark_results.csv` and `stage_benchmark_summary.json`).

## 5. Multi-Channel Scalability & Bounded PyTorch Allocation Sweep (`run_channel_scalability_benchmark.py`)

Sweeps `dispy.utillis_new_gpu.corrs_cor` across increasing channel counts (`--channels 64 128 256 512`), reporting runtime, speedup, peak GPU allocation, and CPU-vs-GPU numerical consistency:

```bash
# Synthetic scalability check:
python tools/benchmarks/run_channel_scalability_benchmark.py --synthetic --channels 64 128 256 --duration-s 180

# Using the public Hefei HDF5 block:
python tools/benchmarks/run_channel_scalability_benchmark.py --data-file data/DISpy_DAS_20220325_0000_0015.h5 --channels 64 128 256
```

Outputs are saved to `output/benchmarks/scalability/` (`scalability_results.csv` and `scalability_summary.json`).
