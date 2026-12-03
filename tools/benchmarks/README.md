# DISpy Reproducibility & Benchmark Scripts

This directory and sibling `configs/manual/` / `tools/manual_tests/` scripts allow independent reproduction of both the Hefei field demonstration and the CPU/GPU computational benchmarks reported in the manuscript.

## 1. Field-Data Demonstration (Hefei Urban DAS)

Download the first public 15-minute Hefei DAS block (`DISpy_DAS_20220325_0000_0015.h5`) from Mendeley Data (version 1, DOI: `10.17632/6stx9wytt9.1`), then run:

```bash
python tools/manual_tests/run_hefei_public_15min.py --data-file /path/to/DISpy_DAS_20220325_0000_0015.h5
```

Default configuration parameters are stored in `example.yaml` and `configs/manual/hefei_public_15min.yaml`.

## 2. Quick Data-Free Synthetic Benchmark

Verify CPU/GPU `corrs_cor` and `disp_cal.cal` timing and numerical consistency without external data:

```bash
python tools/benchmarks/run_scalability_benchmark.py --synthetic --out benchmark_synthetic.json
```

## 3. Continuous HDF5 Scalability Benchmark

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
