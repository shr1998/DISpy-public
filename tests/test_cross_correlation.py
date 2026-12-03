import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dispy import utillis_new_gpu as cc
from dispy.h5_auto import migrate_cc_channel_params


class CorrelationBackendTests(unittest.TestCase):
    def test_tensor_backend_matches_numpy_for_both_stack_modes(self):
        device = torch.device('cpu')
        for samples in (64, 65):
            data = np.random.default_rng(14).standard_normal((5, 3, samples))
            valid = np.ones(data.shape[:2])
            valid[2, 1] = 0
            for substack in (False, True):
                with self.subTest(samples=samples, substack=substack):
                    params = dict(b_ch=0, e_ch=5, step=1, c_range=3, delta=0.01,
                                  freqmin=2, freqmax=40, freq_norm='rma',
                                  smooth_N=3, substack=substack)
                    expected = cc._corrs_cor_numpy(data, params, valid, lambda _: None, 0, 100)
                    actual = cc.corrs_cor(data, params, valid, lambda _: None, device=device)
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    def test_migrate_legacy_channel_bounds(self):
        old = dict(b_ch=0, e_ch=122, channel_origin=620, read_channel_range=[220, 342])
        self.assertEqual(migrate_cc_channel_params(old), dict(b_ch=620, e_ch=742))

    def test_rma_whitening_replicates_passband_edges_without_zero_padding_boost(self):
        nfft = 3000
        params = dict(delta=0.01, freqmin=2.0, freqmax=40.0, freq_norm='rma', smooth_N=10)
        freq = np.fft.fftfreq(nfft, d=params['delta'])[:nfft // 2]
        selected = np.flatnonzero((freq >= params['freqmin']) & (freq <= params['freqmax']))
        left, right = int(selected[0]), int(selected[-1])

        spectra = np.ones((1, 1, nfft), dtype=np.complex128)
        whitened = cc._whiten_spectra_numpy(spectra.copy(), params)
        # Edge bins must not be inflated (~2x) relative to interior bins.
        np.testing.assert_allclose(np.abs(whitened[0, 0, left:right]),
                                   np.abs(whitened[0, 0, left + 20]), rtol=1e-12)

    def test_overlapping_subarray_spectral_reuse_and_gpu_whitening(self):
        devices = [torch.device('cpu')]
        if torch.cuda.is_available():
            devices.append(torch.device('cuda'))

        for samples in (64, 65):
            data = np.random.default_rng(2026 + samples).standard_normal((10, 4, samples))
            valid = np.ones(data.shape[:2])
            valid[0, 1] = 0
            valid[1, 1] = 1
            valid[3, 0] = 0
            for freq_norm in ('rma', 'phase_only'):
                for substack in (False, True):
                    params = dict(b_ch=0, e_ch=10, step=1, c_range=3, delta=0.01,
                                  freqmin=2.0, freqmax=40.0, freq_norm=freq_norm,
                                  smooth_N=3, substack=substack)
                    expected = cc._corrs_cor_numpy(data, params, valid, lambda _: None, 0, 100)

                    # Compare against independent per-subarray evaluation using the exact active resonance scale.
                    scale = cc._compute_resonance_scale_numpy(data, 0, 10)
                    scaled_data = data if scale is None else data * scale.reshape(1, 1, -1)
                    single_ref = []
                    for source in range(0, 10 - 3 - 1, 1):
                        sub_params = dict(params, b_ch=source, e_ch=source + 4 + 2, step=10)
                        single_ref.extend(
                            cc._corrs_cor_numpy(scaled_data, sub_params, valid, lambda _: None, 0, 100)
                        )
                    np.testing.assert_allclose(expected, single_ref, rtol=1e-12, atol=1e-14)

                    for device in devices:
                        with self.subTest(samples=samples, freq_norm=freq_norm,
                                          substack=substack, device=str(device)):
                            actual = cc.corrs_cor(data, params, valid, lambda _: None, device=device)
                            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    def test_non_overlapping_step_and_empty_sources(self):
        devices = [torch.device('cpu')]
        if torch.cuda.is_available():
            devices.append(torch.device('cuda'))

        data = np.random.default_rng(99).standard_normal((12, 3, 64))
        valid = np.ones(data.shape[:2])
        valid[2, 2] = 0
        valid[8, 0] = 0

        params = dict(b_ch=0, e_ch=12, step=5, c_range=3, delta=0.01,
                      freqmin=2.0, freqmax=40.0, freq_norm='rma',
                      smooth_N=3, substack=True)
        expected = cc._corrs_cor_numpy(data, params, valid, lambda _: None, 0, 100)
        for device in devices:
            actual = cc.corrs_cor(data, params, valid, lambda _: None, device=device)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

        empty_params = dict(params, b_ch=8, e_ch=12, c_range=3)
        self.assertEqual(cc._corrs_cor_numpy(data, empty_params, valid, lambda _: None, 0, 100), [])
        for device in devices:
            self.assertEqual(cc.corrs_cor(data, empty_params, valid, lambda _: None, device=device), [])

    def test_benchmark_script_synthetic_cli(self):
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "tools" / "benchmarks" / "run_scalability_benchmark.py"
        with tempfile.TemporaryDirectory() as tmpd:
            out_json = Path(tmpd) / "bench.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--synthetic",
                    "--channels",
                    "20",
                    "--c-range",
                    "5",
                    "--step",
                    "5",
                    "--duration",
                    "12",
                    "--cc-len",
                    "4",
                    "--time-step",
                    "4",
                    "--time-range",
                    "1.5",
                    "--out",
                    str(out_json),
                ],
                cwd=str(tmpd),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            for key in ("cpu_e2e_s", "backend", "n_pairs", "phase_shift_cpu_s"):
                self.assertIn(key, payload)
            self.assertGreater(payload["cpu_e2e_s"], 0.0)
            self.assertGreater(payload["n_pairs"], 0)
