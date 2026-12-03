import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PyQt5.QtWidgets import QApplication, QSizePolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dispy.gsurf96 import surf96
from dispy.ls_inv import (
    ResidualCallback,
    invert_surf96_adaptive_mc,
    misfit_multimode,
    random_initial_models_monotonic_perturb,
)
from dispy.main import (
    InteractiveDispPlot,
    MainWindow,
    ResponsiveFigureCanvas,
    _ensure_default_inv_params,
    inv_Window,
    pick_Window,
    run_inv,
)


def _get_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _DummyRidgeUNet(nn.Module):
    """Synthetic 6-class U-Net that predicts a non-symmetric diagonal dispersion ridge."""

    def __init__(self, target_norm_row_start=0.72, target_norm_row_end=0.28):
        super().__init__()
        self.row_start = float(target_norm_row_start)
        self.row_end = float(target_norm_row_end)

    def forward(self, x):
        batch, _, height, width = x.shape
        rows = torch.linspace(0.0, 1.0, height, device=x.device).view(1, height, 1)
        cols = torch.linspace(0.0, 1.0, width, device=x.device).view(1, 1, width)
        ridge = self.row_start + (self.row_end - self.row_start) * cols
        sigma = 0.045
        band = torch.exp(-0.5 * ((rows - ridge) / sigma) ** 2)

        logits = torch.full((batch, 6, height, width), -4.0, device=x.device, dtype=torch.float32)
        logits[:, 0, :, :] = 1.5 - 6.0 * band
        logits[:, 1, :, :] = -3.0 + 9.0 * band
        return logits


class TestGuiPickAndInvFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _get_qapp()

    def test_pick_window_hides_unused_pick_and_cut_actions(self):
        E_all = np.random.default_rng(7).uniform(0.0, 1.0, size=(2, 48, 64)).astype(np.float32)
        extent = [2.0, 22.0, 150.0, 900.0]
        params = {"b_ch": 620, "step": 10, "range": [0, 20]}

        win = pick_Window(params, {}, (E_all, extent), lambda _pts: None)
        try:
            self.assertEqual(win.picchose_disp.text(), "620")
            for widget in (win.dispshow, win.dispshow_2):
                self.assertTrue(widget.toggle_interaction_btn.isHidden())
                self.assertTrue(widget.cut_toggle_btn.isHidden())
                self.assertFalse(widget._pick_btn_action.isVisible())
                self.assertFalse(widget._cut_btn_action.isVisible())
                self.assertIsInstance(widget.canvas, ResponsiveFigureCanvas)
            self.assertIsNotNone(win.dispshow.current_E_all)
        finally:
            win.close()

    def test_pick_window_pick_without_transpose_plots_points_and_curves(self):
        rng = np.random.default_rng(11)
        E_all = rng.uniform(0.0, 0.2, size=(2, 64, 96)).astype(np.float32)
        extent = [2.0, 22.0, 150.0, 950.0]
        params = {"b_ch": 620, "step": 10, "range": [0, 20]}
        received = []

        win = pick_Window(params, {}, (E_all, extent), received.append)
        try:
            win.net = _DummyRidgeUNet(0.75, 0.25).to(win.device)
            win.pick_func()
            self.app.processEvents()

            self.assertEqual(len(received), 1)
            self.assertEqual(len(win.centerline_curves), 2)
            self.assertGreater(len(win.centerline_points[0]), 20)

            pts = win.centerline_points[0]
            # Column 0 must be frequency in [2, 22] Hz, Column 1 velocity in [150, 950] m/s.
            self.assertGreaterEqual(float(np.min(pts[:, 0])), 2.0)
            self.assertLessEqual(float(np.max(pts[:, 0])), 22.0)
            self.assertGreaterEqual(float(np.min(pts[:, 1])), 150.0)
            self.assertLessEqual(float(np.max(pts[:, 1])), 950.0)
            # Verify negative slope dV/df matching row_start=0.75 -> row_end=0.25.
            low_f = pts[pts[:, 0] < 7.0, 1]
            high_f = pts[pts[:, 0] > 17.0, 1]
            self.assertGreater(float(np.mean(low_f)), float(np.mean(high_f)) + 150.0)

            ax2 = win.dispshow_2.figure.axes[0]
            self.assertIsNotNone(win.dispshow_2.scatter)
            self.assertGreater(len(win.dispshow_2.scatter.get_offsets()), 20)
            self.assertGreaterEqual(len(ax2.lines), 1)
            self.assertIn("620", ax2.get_title())

            win.turn_next_disp()
            self.app.processEvents()
            self.assertEqual(win.pic_num, 1)
            self.assertEqual(win.picchose_disp.text(), "630")
            self.assertIn("630", win.dispshow_2.figure.axes[0].get_title())
        finally:
            win.close()

    def test_receive_data_and_scatter_lookup_handle_nonzero_origin(self):
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        win = MainWindow()
        try:
            win.params_all = {"inv_para": {}}
            win.params = {"b_ch": 620, "step": 10, "range": [0, 20]}
            win.params_disp = {"b_ch": 620, "step": 10, "fmin": 2.0, "fmax": 22.0, "vmin": 150.0, "vmax": 950.0}
            E_all = np.zeros((2, 32, 48), dtype=np.float32)
            win.E_allextent = [E_all, [2.0, 22.0, 150.0, 950.0]]

            c0 = np.array([[4.0, 500.0], [8.0, 400.0]])
            c1 = np.array([[4.0, 520.0], [8.0, 420.0]])
            win.receive_data([c0, c1])

            self.assertIn("620", win.disp_temp_all)
            self.assertIn("630", win.disp_temp_all)

            plot = InteractiveDispPlot(show_pick_controls=False)
            plot.plot(E_all, win.disp_temp_all, 1, win.params, win.E_allextent[1])
            self.assertIsNotNone(plot.scatter)
            self.assertEqual(len(plot.scatter.get_offsets()), 2)
        finally:
            win.close()
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr

    def test_plot_widgets_resize_flexibly_with_windows(self):
        E_all = np.zeros((1, 32, 48), dtype=np.float32)
        extent = [2.0, 20.0, 150.0, 800.0]
        p_win = pick_Window({"b_ch": 0, "step": 1, "range": [0, 1]}, {}, (E_all, extent), lambda _pts: None)
        i_win = inv_Window(_ensure_default_inv_params({}), {"0": np.array([[4.0, 400.0], [8.0, 300.0]])}, lambda _m: None, lambda _p: None)
        try:
            for widget in (p_win.dispshow, p_win.dispshow_2, i_win.pro_plot, i_win.inv_plot):
                self.assertEqual(widget.canvas.sizePolicy().horizontalPolicy(), QSizePolicy.Expanding)
                self.assertEqual(widget.canvas.sizePolicy().verticalPolicy(), QSizePolicy.Expanding)
                if hasattr(widget, "toolbar"):
                    self.assertEqual(widget.toolbar.minimumWidth(), 0)

            p_win.show()
            p_win.resize(760, 480)
            self.app.processEvents()
            w_small = p_win.dispshow.canvas.width()
            p_win.resize(1320, 760)
            self.app.processEvents()
            w_large = p_win.dispshow.canvas.width()
            self.assertGreater(w_large, w_small)

            i_win.show()
            i_win.resize(860, 540)
            self.app.processEvents()
            inv_small = i_win.pro_plot.canvas.width()
            i_win.resize(1380, 820)
            self.app.processEvents()
            inv_large = i_win.pro_plot.canvas.width()
            self.assertGreater(inv_large, inv_small)
        finally:
            p_win.close()
            i_win.close()

    def test_inv_window_save_before_load_and_ls_single_inv_no_crash(self):
        thickness = np.array([0.006, 0.010, 0.014], dtype=float)
        vs = np.array([0.22, 0.36, 0.55], dtype=float)
        vp = vs * 1.85
        rho = np.array([1.75, 1.90, 2.05], dtype=float)
        freqs = np.linspace(4.0, 20.0, 14)
        periods = 1.0 / freqs
        c_kms = surf96(periods, thickness, vp, vs, rho, mode=0, itype=0, ifunc=2)
        disp_curve = np.column_stack((freqs, c_kms * 1000.0))

        params = _ensure_default_inv_params(
            {
                "ls": True,
                "inv_object": "vs",
                "fmin": 2.0,
                "fmax": 25.0,
                "vmin": 150.0,
                "vmax": 800.0,
                "init_model_depth": 30.0,
                "step": 1,
                "step_size": 2,
                "mc_rounds": 1,
                "lr": 0.2,
                "gamma": 0.5,
                "disp_resample_points": 12,
                "cpu_only": True,
            }
        )
        inv_win = inv_Window(params, {"0": disp_curve}, lambda _m: None, lambda _p: None)
        try:
            with patch("dispy.main.QMessageBox.information"):
                inv_win.save_data()
            for key in ("inv_object", "ls", "vsrange", "mc_rounds", "step_size", "init_model_depth"):
                self.assertIn(key, inv_win.params)

            errors = []
            orig_on_task_error = inv_win.on_task_error

            def _record_error(tid, msg):
                errors.append((tid, msg))
                orig_on_task_error(tid, msg)

            inv_win.on_task_error = _record_error
            inv_win.picchose_disp.setText("0")
            inv_win.reinvert_selected_task()
            self.assertEqual(len(inv_win.active_threads), 1)
            threads = list(inv_win.active_threads)

            deadline_ms = 20000
            elapsed = 0
            while (any(t.isRunning() for t in threads) or inv_win.running_task_ids) and elapsed < deadline_ms:
                self.app.processEvents()
                for t in threads:
                    if t.isRunning():
                        t.wait(50)
                elapsed += 50
            self.app.processEvents()

            self.assertTrue(all(not t.isRunning() for t in threads))
            self.assertFalse(inv_win.running_task_ids)
            self.assertEqual(errors, [])
            self.assertTrue(np.any(inv_win.res_all[0] > 0))
            self.assertTrue(np.all(np.isfinite(inv_win.res_all[0])))
        finally:
            inv_win.close()

    def test_inv_window_ad_cpu_single_inv_no_crash(self):
        thickness = np.array([0.006, 0.010, 0.014], dtype=float)
        vs = np.array([0.22, 0.36, 0.55], dtype=float)
        vp = vs * 1.85
        rho = np.array([1.75, 1.90, 2.05], dtype=float)
        freqs = np.linspace(5.0, 18.0, 10)
        periods = 1.0 / freqs
        c_kms = surf96(periods, thickness, vp, vs, rho, mode=0, itype=0, ifunc=2)
        disp_curve = np.column_stack((freqs, c_kms * 1000.0))

        params = _ensure_default_inv_params(
            {
                "ls": False,
                "inv_object": "vs",
                "fmin": 2.0,
                "fmax": 25.0,
                "vmin": 150.0,
                "vmax": 800.0,
                "init_model_depth": 30.0,
                "step": 1,
                "iter_max": 2,
                "model_num": 4,
                "cpu_only": True,
                "device": "cpu",
            }
        )
        inv_win = inv_Window(params, {"620": disp_curve}, lambda _m: None, lambda _p: None)
        try:
            errors = []
            orig_on_task_error = inv_win.on_task_error

            def _record_error(tid, msg):
                errors.append((tid, msg))
                orig_on_task_error(tid, msg)

            inv_win.on_task_error = _record_error
            inv_win.picchose_disp.setText("620")
            inv_win.reinvert_selected_task()
            self.assertEqual(len(inv_win.active_threads), 1)
            threads = list(inv_win.active_threads)

            deadline_ms = 20000
            elapsed = 0
            while (any(t.isRunning() for t in threads) or inv_win.running_task_ids) and elapsed < deadline_ms:
                self.app.processEvents()
                for t in threads:
                    if t.isRunning():
                        t.wait(50)
                elapsed += 50
            self.app.processEvents()

            self.assertTrue(all(not t.isRunning() for t in threads))
            self.assertFalse(inv_win.running_task_ids)
            self.assertEqual(errors, [])
            self.assertTrue(np.any(inv_win.res_all[0] > 0))
            self.assertTrue(np.all(np.isfinite(inv_win.res_all[0])))
        finally:
            inv_win.close()

    def test_run_inv_resample_duplicates_and_emits_error_signal_on_empty_curve(self):
        params = type("Params", (), _ensure_default_inv_params({"disp_resample_points": 16}))()
        worker = run_inv(0, params, np.empty((2, 0), dtype=float), [])
        t_dup = np.array([0.2, 0.1, 0.2, 0.05])
        c_dup = np.array([0.40, 0.30, 0.44, 0.22])
        t_out, c_out = worker._resample_dispersion_curve(t_dup, c_dup)
        self.assertEqual(len(t_out), 16)
        self.assertTrue(np.all(np.isfinite(c_out)))

        finished = []
        errored = []
        worker.finished_signal.connect(finished.append)
        worker.error_signal.connect(lambda tid, msg: errored.append((tid, msg)))
        worker.start()
        self.assertTrue(worker.wait(5000))
        self.app.processEvents()
        self.assertEqual(finished, [0])
        self.assertEqual(len(errored), 1)

    def test_gsurf96_getsol_terminates_on_strong_lvl_and_higher_mode(self):
        thickness = np.array([0.005, 0.005, 0.005, 0.006, 0.009, 0.015], dtype=float)
        vs = np.array([0.40, 0.24, 0.24, 0.38, 0.55, 0.72], dtype=float)
        vp = vs * 1.73
        rho = 0.54 * vp + 0.25
        periods = 1.0 / np.linspace(5.0, 24.0, 12)

        c_m0 = surf96(periods, thickness, vp, vs, rho, mode=0, itype=0, ifunc=2)
        c_m1 = surf96(periods, thickness, vp, vs, rho, mode=1, itype=0, ifunc=2)

        self.assertEqual(c_m0.shape, (12,))
        self.assertEqual(c_m1.shape, (12,))
        self.assertTrue(np.all(np.isfinite(c_m0)))
        self.assertTrue(np.all(c_m0 > 0.0))
        self.assertTrue(np.all(np.isfinite(c_m1)))

    def test_ls_inv_mono_weight_zero_disables_monotonic_penalty_and_allows_lvl(self):
        d_lvl = np.array([0.005, 0.006, 0.008, 0.012], dtype=float)
        vs_lvl = np.array([0.36, 0.24, 0.42, 0.60], dtype=float)
        vp_lvl = vs_lvl * 1.73
        rho_lvl = 0.54 * vp_lvl + 0.25
        periods = 1.0 / np.linspace(5.0, 22.0, 10)
        c_obs = surf96(periods, d_lvl, vp_lvl, vs_lvl, rho_lvl, mode=0, itype=0, ifunc=2)

        period_dict = {0: periods}
        obs_dict = {0: c_obs}
        rec_cb = ResidualCallback()

        r_default = misfit_multimode(
            vs_lvl, d_lvl, period_dict, obs_dict, lambda _m, _t: None, 0, rec_cb, mono_weight=0.12
        )
        r_nomono = misfit_multimode(
            vs_lvl, d_lvl, period_dict, obs_dict, lambda _m, _t: None, 0, rec_cb, mono_weight=0.0
        )
        self.assertLess(len(r_nomono), len(r_default))
        self.assertLess(float(np.linalg.norm(r_nomono)), float(np.linalg.norm(r_default)))

        low = np.full_like(vs_lvl, 0.12)
        up = np.full_like(vs_lvl, 0.90)
        pert_free = random_initial_models_monotonic_perturb(
            vs_lvl, low, up, nstart=4, scale=0.01, rng=np.random.default_rng(0), enforce_monotonic=False
        )
        pert_mono = random_initial_models_monotonic_perturb(
            vs_lvl, low, up, nstart=4, scale=0.01, rng=np.random.default_rng(0), enforce_monotonic=True
        )
        self.assertTrue(all(m[1] < m[0] - 0.05 for m in pert_free))
        self.assertTrue(all(m[1] >= m[0] - 0.008 - 1e-9 for m in pert_mono))

        best = invert_surf96_adaptive_mc(
            np.array([0.34, 0.26, 0.40, 0.58], dtype=float),
            d_lvl,
            period_dict,
            obs_dict,
            low,
            up,
            lambda _m, _t: None,
            lambda _t: None,
            0,
            nstart=2,
            n_round=1,
            init_scale=0.08,
            scale_decay=0.5,
            mono_weight=0.0,
        )
        self.assertEqual(best["model"].shape, (4,))
        self.assertTrue(np.all(np.isfinite(best["model"])))
        self.assertTrue(np.isfinite(best["loss"]))


if __name__ == "__main__":
    unittest.main()
