import unittest

import numpy as np

from dispy import disp_cal


class DispersionMethodTests(unittest.TestCase):
    def setUp(self):
        dt = 0.02
        dr = 5.0
        ntime = 400
        center = ntime // 2
        cc = np.zeros((2, 18, ntime), dtype=np.float32)
        for source in range(cc.shape[0]):
            for trace in range(1, cc.shape[1]):
                offset = trace * dr
                arrival = center + int(round(offset / 300.0 / dt))
                if arrival < ntime:
                    cc[source, trace, arrival] = 1.0
        self.cc = cc
        self.params = {
            'range': [0, 1000],
            'step': 25,
            'fmin': 1.0,
            'fmax': 8.0,
            'vmin': 150.0,
            'vmax': 500.0,
            'dv': 25.0,
            'dt': dt,
            'dr': dr,
            'cc_len': ntime * dt,
            'time_range': 4.0,
            'Part': 'causal',
        }

    def _run(self, method, velocity_bins=15):
        received = []
        method(self.params, self.cc, lambda value: None, received.append, lambda value: None)
        self.assertEqual(len(received), 1)
        image, extent = received[0]
        self.assertEqual(image.shape[0], 2)
        self.assertEqual(image.shape[1], velocity_bins)
        self.assertTrue(np.isfinite(image).all())
        self.assertGreater(image.shape[2], 1)
        self.assertEqual(extent[2:], [150.0, 500.0])

    def test_mfj(self):
        self._run(disp_cal.MFJ_cal)

    def test_cc_fj(self):
        self._run(disp_cal.cc_fj)

    def test_fk(self):
        self._run(disp_cal.cal_fk)

    def test_phase_shift_accepts_matching_half_window(self):
        self._run(lambda *args: disp_cal.cal(*args, use_gpu=False), velocity_bins=15)

    def test_oversized_lag_window_names_parameter_and_limit(self):
        cc = np.zeros((1, 3, 1000))
        params = dict(self.params, dt=0.01, cc_len=10, time_range=10)
        for method in (disp_cal.cal, disp_cal.cal_fk, disp_cal.cc_fj, disp_cal.MFJ_cal):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, r"disp\.time_range=10 s.*5 s.*1000 lag samples"):
                    method(params, cc, lambda *_: None, lambda *_: None, lambda *_: None)

    def test_mismatched_cc_len_names_cc_len_and_dt(self):
        self.params['cc_len'] = 10
        with self.assertRaisesRegex(ValueError, r"disp\.cc_len=10 s.*disp\.dt=0\.02 s span 8 s"):
            self._run(disp_cal.cal)

    def test_frequency_above_nyquist_names_frequency_parameters(self):
        self.params['fmax'] = 40
        with self.assertRaisesRegex(ValueError, r"disp\.fmax=40 Hz.*25 Hz \(Nyquist\)"):
            self._run(disp_cal.cal)

    def test_empty_frequency_band_explains_bin_spacing(self):
        self.params.update(fmin=0.01, fmax=0.1)
        with self.assertRaisesRegex(ValueError, r"No usable FFT bins.*frequency spacing 0\.25 Hz"):
            self._run(disp_cal.cal)

    def test_single_source_dimension_is_preserved(self):
        cube = disp_cal._ensure_cc_cube(self.cc[:1])
        self.assertEqual(cube.shape, (1, 18, 400))

    def test_phase_shift_preserves_near_zero_lag_energy(self):
        dt, dr, ntime = 0.01, 2.0, 400
        center = ntime // 2
        cc = np.zeros((1, 10, ntime), dtype=np.float64)
        # All arrivals fall within 0..10 samples (< 15) of zero lag.
        for trace in range(cc.shape[1]):
            arrival = center + trace
            cc[0, trace, arrival] = 1.0
        params = dict(
            range=[0, 1], step=1, fmin=2.0, fmax=40.0,
            vmin=150.0, vmax=800.0, dv=50.0,
            dt=dt, dr=dr, cc_len=ntime * dt, time_range=2.0, Part='causal',
        )
        received = []
        disp_cal.cal(params, cc, lambda *_: None, received.append, lambda *_: None, use_gpu=False)
        image, _ = received[0]
        self.assertTrue(np.isfinite(image).all())
        self.assertGreater(np.max(image), 0.0)

    def test_all_methods_recover_synthetic_phase_velocity(self):
        dt, dr, ntime, ntraces = 0.01, 2.0, 1000, 61
        center = ntime // 2
        t = (np.arange(ntime) - center) * dt
        cc = np.zeros((1, ntraces, ntime), dtype=np.float64)
        for trace in range(ntraces):
            offset = trace * dr
            amp = 1.0 / np.sqrt(max(offset, 1.0))
            for sign in (1.0, -1.0):
                tau = t - sign * offset / 300.0
                arg = (np.pi * 15.0 * tau) ** 2
                cc[0, trace] += amp * (1.0 - 2.0 * arg) * np.exp(-arg)

        for part in ('causal', 'noncausal', 'both'):
            params = dict(
                range=[0, 1], step=1, fmin=5.0, fmax=30.0,
                vmin=150.0, vmax=600.0, dv=10.0, df=0.2,
                dt=dt, dr=dr, cc_len=ntime * dt, time_range=5.0, Part=part,
            )
            methods = (
                ('Phaseshift', lambda *args: disp_cal.cal(*args, use_gpu=False)),
                ('FK', disp_cal.cal_fk),
                ('cc_fj', disp_cal.cc_fj),
                ('MFJ', disp_cal.MFJ_cal),
            )
            for name, method in methods:
                with self.subTest(part=part, method=name):
                    received = []
                    method(params, cc, lambda *_: None, received.append, lambda *_: None)
                    image, extent = received[0]
                    freqs = np.linspace(extent[0], extent[1], image.shape[2])
                    vels = np.linspace(extent[2], extent[3], image.shape[1])
                    fi = int(np.argmin(np.abs(freqs - 15.0)))
                    peak_v = float(vels[np.argmax(image[0, :, fi])])
                    self.assertAlmostEqual(peak_v, 300.0, delta=20.0)

    def test_fk_is_authentic_unwhitened_rfft2_distinct_from_phase_shift(self):
        dt, dr, ntime, ntraces = 0.01, 2.0, 1000, 61
        center = ntime // 2
        t = (np.arange(ntime) - center) * dt
        cc = np.zeros((1, ntraces, ntime), dtype=np.float64)
        for trace in range(ntraces):
            offset = trace * dr
            # Asymmetric causal (300 m/s) vs noncausal (500 m/s) waves, plus strong spectral tilt
            tau_c = t - offset / 300.0
            tau_n = t + offset / 500.0
            arg_c = (np.pi * 15.0 * tau_c) ** 2
            arg_n = (np.pi * 15.0 * tau_n) ** 2
            cc[0, trace] = (1.0 - 2.0 * arg_c) * np.exp(-arg_c) + 0.6 * (1.0 - 2.0 * arg_n) * np.exp(-arg_n)

        base = dict(
            range=[0, 1], step=1, fmin=6.0, fmax=28.0,
            vmin=150.0, vmax=650.0, dv=5.0, df=0.2,
            dt=dt, dr=dr, cc_len=ntime * dt, time_range=5.0,
        )
        res_ps, res_fk_c, res_fk_n = [], [], []
        disp_cal.cal({**base, 'Part': 'causal'}, cc, lambda *_: None, res_ps.append, lambda *_: None, use_gpu=False)
        disp_cal.cal_fk({**base, 'Part': 'causal'}, cc, lambda *_: None, res_fk_c.append, lambda *_: None)
        disp_cal.cal_fk({**base, 'Part': 'noncausal'}, cc, lambda *_: None, res_fk_n.append, lambda *_: None)

        ps_img, ps_ext = res_ps[0]
        fk_c, fk_ext = res_fk_c[0]
        fk_n, _ = res_fk_n[0]
        self.assertEqual(fk_c.shape, (1, 101, 111))

        # Interpolate Phase-Shift onto the FK grid to verify authentic energy-map distinction
        from scipy.interpolate import RegularGridInterpolator
        ps_freqs = np.linspace(ps_ext[0], ps_ext[1], ps_img.shape[2])
        ps_vels = np.linspace(ps_ext[2], ps_ext[3], ps_img.shape[1])
        fk_freqs = np.linspace(fk_ext[0], fk_ext[1], fk_c.shape[2])
        fk_vels = np.linspace(fk_ext[2], fk_ext[3], fk_c.shape[1])
        ps_interp = RegularGridInterpolator((ps_vels, ps_freqs), ps_img[0], bounds_error=False, fill_value=0.0)
        VV_fk, FF_fk = np.meshgrid(fk_vels, fk_freqs, indexing='ij')
        ps_on_fk = ps_interp(np.stack([VV_fk, FF_fk], axis=-1))
        corr = float(np.corrcoef(ps_on_fk.ravel(), fk_c[0].ravel())[0, 1])
        self.assertLess(corr, 0.90)

        fi_c = int(np.argmin(np.abs(fk_freqs - 15.0)))
        fi_n = int(np.argmin(np.abs(fk_freqs - 20.0)))
        self.assertAlmostEqual(float(fk_vels[np.argmax(fk_c[0, :, fi_c])]), 300.0, delta=20.0)
        self.assertAlmostEqual(float(fk_vels[np.argmax(fk_n[0, :, fi_n])]), 500.0, delta=25.0)

    def test_cc_fj_preserves_signed_bessel_spectrum_and_aperture(self):
        dt, dr, ntime, ntraces = 0.01, 2.0, 1000, 61
        center = ntime // 2
        t = (np.arange(ntime) - center) * dt
        cc = np.zeros((1, ntraces, ntime), dtype=np.float64)
        for trace in range(ntraces):
            offset = trace * dr
            amp = 1.0 / (max(offset, 1.0) ** 2)
            for sign in (1.0, -1.0):
                tau = t - sign * offset / 300.0
                arg = (np.pi * 15.0 * tau) ** 2
                cc[0, trace] += amp * (1.0 - 2.0 * arg) * np.exp(-arg)

        params = dict(
            range=[0, 1], step=1, fmin=5.0, fmax=30.0,
            vmin=150.0, vmax=600.0, dv=10.0,
            dt=dt, dr=dr, cc_len=ntime * dt, time_range=5.0, Part='both',
        )
        received = []
        disp_cal.cc_fj(params, cc, lambda *_: None, received.append, lambda *_: None)
        image, extent = received[0]
        self.assertLess(float(np.min(image)), -0.1)
        self.assertAlmostEqual(float(np.max(image)), 1.0, places=6)
        freqs = np.linspace(extent[0], extent[1], image.shape[2])
        vels = np.linspace(extent[2], extent[3], image.shape[1])
        fi = int(np.argmin(np.abs(freqs - 15.0)))
        peak_v = float(vels[np.argmax(image[0, :, fi])])
        self.assertAlmostEqual(peak_v, 300.0, delta=20.0)

    def test_symmetric_branch_aligns_positive_and_negative_lags_at_zero(self):
        center = 20
        source = np.zeros((2, 40), dtype=np.float64)
        source[:, center + 3] = 1.0
        source[:, center - 3] = 1.0

        both = disp_cal._select_dispersion_branch(source, center, 10, 'both')
        noncausal = disp_cal._select_dispersion_branch(source, center, 10, 'noncausal')

        np.testing.assert_allclose(both[:, 3], 1.0)
        np.testing.assert_allclose(both[:, 2], 0.0)
        np.testing.assert_allclose(noncausal[:, 3], 1.0)
        np.testing.assert_allclose(noncausal[:, 2], 0.0)

    def test_phase_shift_grid_and_extent_match_bounds(self):
        dt, dr, ntime = 0.01, 2.0, 3000
        cc = np.zeros((1, 10, ntime), dtype=np.float64)
        center = ntime // 2
        for trace in range(cc.shape[1]):
            cc[0, trace, center + trace] = 1.0
        params = dict(
            range=[0, 1], step=1, fmin=2.0, fmax=40.0,
            vmin=150.0, vmax=800.0, dv=5.0,
            dt=dt, dr=dr, cc_len=ntime * dt, time_range=15.0, Part='causal',
        )
        received = []
        disp_cal.cal(params, cc, lambda *_: None, received.append, lambda *_: None, use_gpu=False)
        image, extent = received[0]
        self.assertEqual(image.shape, (1, 131, 571))
        self.assertEqual(extent, [2.0, 40.0, 150.0, 800.0])

        # Non-divisible velocity grid near zero and fmin=0 must remain strictly positive and exclude DC.
        edge_out = []
        edge_params = dict(params, fmin=0.0, fmax=10.0, vmin=1.0, vmax=10.0, dv=5.0)
        disp_cal.cal(edge_params, cc, lambda *_: None, edge_out.append, lambda *_: None, use_gpu=False)
        edge_img, edge_ext = edge_out[0]
        self.assertTrue(np.isfinite(edge_img).all())
        self.assertGreater(edge_ext[0], 0.0)
        self.assertEqual(edge_ext[2:], [5.0, 10.0])


if __name__ == '__main__':
    unittest.main()
