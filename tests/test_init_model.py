import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PyQt5.QtWidgets import QApplication

from dispy import SDI
from dispy import init_model
from dispy.gsurf96 import surf96
from dispy.init_model import make_models
from dispy.main import run_inv


class InitModelBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_dead_forced_model_helper_is_removed(self):
        self.assertFalse(hasattr(init_model, "make_forced_model"))
    def test_hefei_like_curve_has_no_hardcoded_deep_wall(self):
        curve = np.array(
            [
                [3.0, 495.0],
                [3.5, 435.0],
                [4.1, 382.0],
                [5.0, 336.0],
                [6.6, 288.0],
                [8.8, 267.0],
                [11.7, 248.0],
            ],
            dtype=float,
        )
        m = make_models({"400": curve}, max_depth=60.0, num_layers=10, vs_step=50.0)["400"]
        self.assertEqual(m.shape, (10, 4))
        # Layer 4 (24-30 m, center 27 m) must not be pinned to 400 m/s
        self.assertLess(m[4, 0], 400.0)
        # Layers 4-8 must stay well below the old [400, 450, 550, 600, 650] wall
        self.assertTrue(np.all(m[4:9, 0] < np.array([400.0, 450.0, 550.0, 600.0, 650.0])))
        self.assertTrue(np.all(m[:, 1] >= m[:, 0] + 100.0))
        np.testing.assert_allclose(m[:, 2], 0.006)
        np.testing.assert_allclose(m[:, 3], 0.006)

    def test_constant_velocity_preserves_endpoints_via_edge_padding(self):
        # f=2.0..12.0 at c=300 -> mapped depth 10..60 m covers max_depth=60 cleanly
        freqs = np.linspace(2.0, 12.0, 6)
        curve = np.column_stack([freqs, np.full_like(freqs, 300.0)])
        m = make_models({"0": curve}, max_depth=60.0, num_layers=10, vs_step=50.0)["0"]
        np.testing.assert_allclose(m[:, 0], 150.0)
        np.testing.assert_allclose(m[:, 1], 550.0)

    def test_invalid_rows_do_not_contaminate_fallback_bounds(self):
        clean_curve = np.array([[0.5, 200.0], [1.0, 220.0]], dtype=float)
        dirty_curve = np.array(
            [
                [0.5, 200.0],
                [1.0, 220.0],
                [0.0, 10000.0],
                [5.0, -100.0],
                [np.nan, 9999.0],
            ],
            dtype=float,
        )
        m_clean = make_models({"0": clean_curve}, max_depth=60.0, num_layers=10, vs_step=50.0)["0"]
        m_dirty = make_models({"0": dirty_curve}, max_depth=60.0, num_layers=10, vs_step=50.0)["0"]
        np.testing.assert_allclose(m_dirty, m_clean)

    def test_period_mode_small_layer_counts_and_neighbor_interpolation(self):
        f_curve = np.array([[2.0, 400.0], [5.0, 300.0], [10.0, 240.0]], dtype=float)
        t_curve = np.column_stack([1.0 / f_curve[:, 0], f_curve[:, 1]])
        m_f = make_models({"10": f_curve}, max_depth=40.0, num_layers=2, is_period=False)["10"]
        m_t = make_models({"10": t_curve}, max_depth=40.0, num_layers=2, is_period=True)["10"]
        np.testing.assert_allclose(m_t, m_f)

        m_1 = make_models({"10": f_curve}, max_depth=40.0, num_layers=1)["10"]
        self.assertEqual(m_1.shape, (1, 4))

        interp_models = make_models(
            {
                "0": np.array([[2.0, 360.0], [10.0, 220.0]]),
                "10": np.empty((0, 2)),
                "20": np.array([[2.0, 440.0], [10.0, 260.0]]),
            },
            max_depth=60.0,
            num_layers=10,
        )
        self.assertTrue(np.all(np.isfinite(interp_models["10"])))
        self.assertTrue(np.all(interp_models["10"][:, 0] >= interp_models["0"][:, 0]))
        self.assertTrue(np.all(interp_models["10"][:, 1] <= interp_models["20"][:, 1]))

        with self.assertRaises(ValueError):
            make_models({"0": f_curve}, max_depth=60.0, num_layers=0)

    def test_run_inv_make_vs_bounds_honors_user_vsrange_on_soft_soil(self):
        params = SimpleNamespace(inv_object="vs", vsrange=[0.55, 1.45])
        layer_defs = [{"d": (0.005, 0.005), "vs": (80.0, 500.0), "density": (1.8, 2.2)} for _ in range(6)]
        worker = run_inv(0, params, np.zeros((2, 2)), layer_defs)
        soft_init = np.linspace(0.15, 0.25, 6)
        lo, hi = worker._make_vs_bounds(soft_init)
        lo_arr = np.asarray(lo, dtype=float)
        hi_arr = np.asarray(hi, dtype=float)
        # Must honor 0.55x multiplier without silent clamp at 0.75x or 0.45 km/s deep floor
        self.assertTrue(np.all(lo_arr < 0.75 * soft_init))
        self.assertTrue(np.all(lo_arr >= 0.05))
        self.assertLess(lo_arr[-1], 0.20)
        self.assertTrue(np.all(hi_arr >= lo_arr + 0.02))

    def test_sdi_ad_inversion_respects_configured_layer_upper_bounds(self):
        h_km = np.full(4, 0.01, dtype=np.float64)
        vs_kms = np.array([0.22, 0.30, 0.42, 0.58], dtype=np.float64)
        vp_kms = 1.73 * vs_kms
        rho = 0.54 * vp_kms + 0.25
        freqs = np.linspace(4.0, 15.0, 8, dtype=np.float64)
        t_s = 1.0 / freqs
        ord_t = np.argsort(t_s)
        c_kms = surf96(t_s[ord_t], h_km, vp_kms, vs_kms, rho, mode=0, itype=0)[np.argsort(ord_t)]
        target = np.vstack([c_kms * 1000.0, freqs])
        layer_defs = [
            {"d": (0.01, 0.01), "vs": (150.0, 320.0), "density": (1.9, 2.3)},
            {"d": (0.01, 0.01), "vs": (200.0, 400.0), "density": (1.9, 2.3)},
            {"d": (0.01, 0.01), "vs": (250.0, 500.0), "density": (1.9, 2.3)},
            {"d": (0.01, 0.01), "vs": (300.0, 620.0), "density": (1.9, 2.3)},
        ]
        # Intentionally wide vsrange[1]=2.5 that would previously escape layer upper_b
        para = SimpleNamespace(
            lr=0.02,
            optimizer="Adam",
            es=1e-7,
            step_size=5,
            gamma=0.82,
            iter_max=10,
            inv_object="vs",
            vsrange=[0.65, 2.50],
            inittal_method="NearSurface",
            model_num=6,
        )
        lb_kms = np.array([l["vs"][0] / 1000.0 for l in layer_defs])
        ub_kms = np.array([l["vs"][1] / 1000.0 for l in layer_defs])

        out_batch = SDI.invert_subarrays_ad_batch(
            para,
            [target],
            [layer_defs],
            task_ids=[0],
            device=torch.device("cpu"),
            n_freq=8,
        )
        vs_b = np.asarray(out_batch[0]["vs"], dtype=float)
        self.assertTrue(np.all(vs_b >= lb_kms - 1e-5))
        self.assertTrue(np.all(vs_b <= ub_kms + 1e-5))

        inv = SDI.grad_cal(para, target, device=torch.device("cpu"))
        inv.inv_pro(layer_defs, lambda *a: None, lambda *a: None, lambda *a: None, 0)
        vs_s = np.asarray(inv.inv_model["vs"], dtype=float)
        self.assertTrue(np.all(vs_s >= lb_kms[None, :] - 1e-5))
        self.assertTrue(np.all(vs_s <= ub_kms[None, :] + 1e-5))


if __name__ == "__main__":
    unittest.main()
