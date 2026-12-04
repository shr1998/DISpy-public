import unittest

import numpy as np

from dispy.init_model import make_models


class InitModelBoundsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
