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

    def test_pick_window_vertical_resize_expands_canvases(self):
        E_all = np.zeros((1, 32, 48), dtype=np.float32)
        extent = [2.0, 20.0, 150.0, 800.0]
        p_win = pick_Window({"b_ch": 400, "step": 10, "range": [0, 10]}, {}, (E_all, extent), lambda _pts: None)
        try:
            self.assertGreaterEqual(p_win.gridLayout.rowStretch(0), 1)
            p_win.show()
            p_win.resize(700, 450)
            self.app.processEvents()
            h_small = (p_win.dispshow.height(), p_win.dispshow_2.height())

            p_win.resize(1400, 900)
            self.app.processEvents()
            h_large = (p_win.dispshow.height(), p_win.dispshow_2.height())

            self.assertGreater(h_large[0], h_small[0] + 200)
            self.assertGreater(h_large[1], h_small[1] + 200)
        finally:
            p_win.close()

    def test_interactive_disp_plot_uses_mode_colors_matching_legend(self):
        E_all = np.random.default_rng(3).random((1, 40, 40)).astype(np.float32)
        extent = [2.0, 20.0, 150.0, 800.0]
        c0 = np.array([[4.0, 350.0], [8.0, 280.0], [12.0, 240.0]])
        c1 = np.array([[6.0, 560.0], [10.0, 470.0], [14.0, 410.0]])
        combined = np.vstack((c0, c1))
        plot = InteractiveDispPlot(show_pick_controls=False)
        plot.plot(E_all, {"400": combined}, 0, {"b_ch": 400, "step": 10, "range": [0, 10]}, extent, curves=[c0, c1])
        self.assertIsNotNone(plot.scatter)
        fcs = plot.scatter.get_facecolors()
        self.assertEqual(len(fcs), len(combined))
        # Mode dots must match the colored mode lines rather than all white.
        self.assertFalse(np.allclose(fcs[:, :3], 1.0))
        unique_colors = np.unique(np.round(fcs[:, :3], 3), axis=0)
        self.assertEqual(len(unique_colors), 2)

    def test_gsurf96_bounded_and_multithread_safe_after_warmup(self):
        import concurrent.futures
        import time
        from dispy.ls_inv import _warmup_surf96_safe

        _warmup_surf96_safe()
        t_desc = 1.0 / np.linspace(2.0, 25.0, 100)
        t_asc = np.sort(t_desc)
        d = np.full(10, 0.0085, dtype=np.float64)
        vs = np.linspace(0.22, 0.78, 10)
        vp = vs * 1.73
        rho = 1.74 * np.power(np.maximum(vp, 1e-4), 0.25)

        t0 = time.perf_counter()
        for t_grid in (t_asc, t_desc):
            for m in (0, 1, 2):
                c = surf96(t_grid, d, vp, vs, rho, mode=m, itype=0)
                self.assertEqual(len(c), len(t_grid))
        self.assertLess(time.perf_counter() - t0, 5.0)

        def _worker(k):
            return surf96(t_asc, d, vp, vs * (1.0 + 0.001 * k), rho, mode=0, itype=0)

        seq = [_worker(k) for k in range(4)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            par = list(ex.map(_worker, range(4)))
        for s_arr, p_arr in zip(seq, par):
            np.testing.assert_allclose(s_arr, p_arr, rtol=1e-12, atol=1e-12)

    def test_inv_window_ls_uses_multiple_workers_and_ascending_tlist(self):
        thickness = np.array([0.006, 0.010, 0.014], dtype=float)
        vs = np.array([0.22, 0.36, 0.55], dtype=float)
        vp = vs * 1.85
        rho = np.array([1.75, 1.90, 2.05], dtype=float)
        freqs = np.linspace(4.0, 20.0, 14)
        c_kms = surf96(np.sort(1.0 / freqs), thickness, vp, vs, rho, mode=0, itype=0, ifunc=2)
        disp_curve = np.column_stack((freqs, c_kms * 1000.0))

        params = _ensure_default_inv_params(
            {
                "ls": True,
                "ls_workers": 4,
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
        disp_dict = {str(400 + i): disp_curve.copy() for i in range(6)}
        inv_win = inv_Window(params, disp_dict, lambda _m: None, lambda _p: None)
        try:
            self.assertTrue(np.all(np.diff(inv_win.t_list) > 0))
            launched_ids = []
            dummy_threads = []

            def _fake_start():
                tid = inv_win.task_id
                launched_ids.append(tid)
                t = type("DummyT", (), {"_inv_task_id": tid, "isRunning": staticmethod(lambda: True)})()
                dummy_threads.append(t)
                inv_win.active_threads.append(t)
                inv_win.task_id += 1

            with patch.object(inv_win, "start_new_task", side_effect=_fake_start):
                with patch("dispy.main._warmup_surf96_safe"):
                    inv_win.disp_inv()
            self.assertEqual(inv_win.max_threads, 4)
            self.assertEqual(launched_ids, [0, 1, 2, 3])
            inv_win.active_threads.clear()
            if hasattr(inv_win, "timer") and inv_win.timer.isActive():
                inv_win.timer.stop()
        finally:
            inv_win.close()

    def test_freeshow_no_station_selected_beamforming_and_sensitivity_safe(self):
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        win = MainWindow()
        try:
            win.params = {"b_ch": 400, "step": 10, "dr": 2.0, "samplerate": 100.0, "samplerate_in_use": 50.0}
            win.params_disp = {"fmin": 2.0, "fmax": 18.0, "vmin": 150.0, "vmax": 800.0, "dr": 2.0}
            win.params_all = {"cc": dict(win.params), "disp": dict(win.params_disp)}
            win.sen_pick.setText("")

            # Sensitivity with partial vel_model (station 0 uninverted, station 2 valid) & cc_data=None
            win.disp_temp_all = {
                "400": np.column_stack((np.linspace(3.0, 15.0, 8), np.linspace(450.0, 240.0, 8))),
                "410": np.column_stack((np.linspace(3.0, 15.0, 8), np.linspace(450.0, 240.0, 8))),
                "420": np.column_stack((np.linspace(3.0, 15.0, 8), np.linspace(450.0, 240.0, 8))),
            }
            vel_model = np.zeros((3, 4, 5), dtype=float)
            thk = np.full(5, 0.0085, dtype=float)
            vs = np.array([0.22, 0.30, 0.40, 0.52, 0.68], dtype=float)
            vp = vs * 1.73
            rho = 1.74 * np.power(np.maximum(vp, 1e-4), 0.25)
            vel_model[2] = np.vstack((thk, vp, vs, rho))
            win.vel_model = vel_model

            freqs = win._extract_selected_mode_freqs(2, 0)
            self.assertGreaterEqual(float(np.min(freqs)), 3.0)
            self.assertLessEqual(float(np.max(freqs)), 15.0)

            idx_sen = win.free_plot.analysis_combo.findData("sensitivity")
            win.free_plot.analysis_combo.setCurrentIndex(idx_sen)
            win.FKdata()
            self.assertIn("Channel 420", win.free_plot.figure.axes[0].get_title())

            # Beamforming with no station entered and dt resolved from samplerate_in_use=50 Hz
            dt, dx = win._resolve_spatial_dt_dx()
            self.assertAlmostEqual(dt, 0.02, places=9)
            self.assertAlmostEqual(dx, 2.0, places=9)

            nrec, nt = 31, 400
            t = np.arange(nt) * dt
            x = np.arange(nrec - 1) * dx
            cc_rows = np.array([np.sin(2 * np.pi * 8.0 * (t - xi / 300.0)) for xi in x], dtype=float)
            row0_spike = 20.0 * np.cos(2 * np.pi * 5.0 * t)[None, :]
            win.cc_data = [np.vstack((row0_spike, cc_rows))]

            idx_bf = win.free_plot.analysis_combo.findData("beamforming")
            win.free_plot.analysis_combo.setCurrentIndex(idx_bf)
            win.FKdata()
            self.assertIsNotNone(getattr(win.free_plot, "_beamforming_cache", None))
            self.assertIn("Ch 400", win.free_plot.figure.axes[0].get_title())
        finally:
            win.close()
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr

    def test_sensitivity_kernel_conservation_laws_and_beamforming_physics(self):
        import time
        from dispy.main import InteractiveFreePlot

        fp = InteractiveFreePlot()
        thk = np.full(10, 0.0085, dtype=float)
        vs = np.linspace(0.22, 0.78, 10)
        vp = vs * 1.73
        rho = 1.74 * np.power(np.maximum(vp, 1e-4), 0.25)

        t0 = time.perf_counter()
        k_d = fp._srfker96_local("thickness", thk, vp, vs, rho, period=0.125, mode=0)
        k_vp = fp._srfker96_local("vp", thk, vp, vs, rho, period=0.125, mode=0)
        k_vs = fp._srfker96_local("vs", thk, vp, vs, rho, period=0.125, mode=0)
        k_rho = fp._srfker96_local("rho", thk, vp, vs, rho, period=0.125, mode=0)
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(k_d[-1], 0.0)
        self.assertLess(abs(float(np.sum(k_d + k_vp + k_vs)) - 1.0), 0.01)
        self.assertLess(abs(float(np.sum(k_rho))), 0.01)

        dt, dx, nt, nrec = 0.02, 2.0, 500, 40
        t = np.arange(nt) * dt
        x = np.arange(nrec) * dx
        for target_v in (300.0, -300.0):
            wave = np.sum(
                [np.sin(2 * np.pi * f * (t[None, :] - x[:, None] / target_v)) for f in (6.0, 9.0, 12.0)],
                axis=0,
            )
            res = fp.compute_beamforming_spectrum(
                wave, dt=dt, dx=dx, disp_params_like={"fmin": 2.0, "fmax": 18.0, "vmin": 150.0, "vmax": 800.0}
            )
            self.assertAlmostEqual(float(np.max(res["power"])), 1.0, places=6)
            self.assertEqual(np.sign(res["peak_velocity"]), np.sign(target_v))
            self.assertLess(abs(abs(res["peak_velocity"]) - abs(target_v)) / abs(target_v), 0.05)

    def test_inv_window_channel_input_uses_channel_numbers(self):
        disp_curve = np.column_stack((np.linspace(4.0, 20.0, 12), np.linspace(450.0, 240.0, 12)))
        params = _ensure_default_inv_params({"step": 10})

        win_offset = inv_Window(
            params,
            {"400": disp_curve, "410": disp_curve, "420": disp_curve},
            lambda _m: None,
            lambda _p: None,
        )
        try:
            self.assertEqual(win_offset.picchose_disp.text(), "400")
            self.assertEqual(win_offset._resolve_task_id_from_text("420", show_error=False), 2)
            self.assertIsNone(win_offset._resolve_task_id_from_text("405", show_error=False))
            self.assertIsNone(win_offset._resolve_task_id_from_text("1", show_error=False))
            win_offset.pic_num = 2
            win_offset._trigger_render()
            self.assertEqual(win_offset.picchose_disp.text(), "420")
        finally:
            win_offset.close()

        win_zero = inv_Window(
            params,
            {str(i * 10): disp_curve for i in range(15)},
            lambda _m: None,
            lambda _p: None,
        )
        try:
            self.assertEqual(win_zero.picchose_disp.text(), "0")
            self.assertEqual(win_zero._resolve_task_id_from_text("10", show_error=False), 1)
            self.assertEqual(win_zero._resolve_task_id_from_text("20", show_error=False), 2)
        finally:
            win_zero.close()

    def test_ls_max_mode_1_selects_fundamental_not_mode_1(self):
        from dispy.main import InteractiveprocessPlot
        from dispy.utillis_new_gpu import split_dispersion_modes_2xn

        # Fundamental: 3-12 Hz, 520->268 m/s (higher global median ~ 394 m/s)
        # Mode 1:      8-20 Hz, 460->280 m/s (lower global median ~ 370 m/s, strictly higher v(f) on [8, 12] Hz)
        f_grid = np.linspace(2.0, 20.0, 128)
        f0_same = f_grid[(f_grid >= 3.0) & (f_grid <= 12.0)]
        v0_same = 520.0 - 28.0 * (f0_same - 3.0)
        f1_same = f_grid[(f_grid >= 8.0) & (f_grid <= 20.0)]
        v1_same = 460.0 - 15.0 * (f1_same - 8.0)
        target_same = np.vstack((np.concatenate((v0_same, v1_same)), np.concatenate((f0_same, f1_same))))

        split_same_all = split_dispersion_modes_2xn(target_same, max_modes=None)
        split_same_one = split_dispersion_modes_2xn(target_same, max_modes=1)
        self.assertEqual(len(split_same_all), 2)
        self.assertEqual(len(split_same_one), 1)
        self.assertLess(float(np.min(split_same_one[0][1])), 4.0)
        self.assertLessEqual(float(np.max(split_same_one[0][1])), 12.5)

        # Interleaved-grid frequencies (zero exact shared frequencies in overlap)
        f0_inter = np.linspace(3.0, 12.0, 20)
        v0_inter = 520.0 - 28.0 * (f0_inter - 3.0)
        f1_inter = np.linspace(8.0, 20.0, 25)
        v1_inter = 460.0 - 15.0 * (f1_inter - 8.0)
        target_inter = np.vstack((np.concatenate((v0_inter, v1_inter)), np.concatenate((f0_inter, f1_inter))))

        split_inter_all = split_dispersion_modes_2xn(target_inter, max_modes=None)
        split_inter_one = split_dispersion_modes_2xn(target_inter, max_modes=1)
        self.assertEqual(len(split_inter_all), 2)
        self.assertEqual(len(split_inter_one), 1)
        self.assertLess(float(np.min(split_inter_one[0][1])), 4.0)
        self.assertLessEqual(float(np.max(split_inter_one[0][1])), 12.5)

        # Sparse steep single-mode curve must stay intact as 1 mode
        f_sparse = np.array([2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0, 20.0])
        v_sparse = np.array([720.0, 560.0, 440.0, 350.0, 290.0, 240.0, 210.0, 195.0])
        split_sparse = split_dispersion_modes_2xn(np.vstack((v_sparse, f_sparse)), max_modes=None)
        self.assertEqual(len(split_sparse), 1)
        self.assertEqual(split_sparse[0].shape[1], len(f_sparse))

        # Disjoint 2-mode curve (e.g. gap between low-f fundamental and high-f higher mode)
        fd0 = np.linspace(7.2, 8.9, 13)
        vd0 = np.linspace(229.0, 166.0, 13)
        fd1 = np.linspace(13.2, 14.4, 10)
        vd1 = np.linspace(657.0, 576.0, 10)
        split_disjoint = split_dispersion_modes_2xn(
            np.vstack((np.concatenate((vd0, vd1)), np.concatenate((fd0, fd1)))),
            max_modes=1,
        )
        self.assertEqual(len(split_disjoint), 1)
        self.assertLess(float(np.mean(split_disjoint[0][0])), 250.0)
        self.assertLess(float(np.max(split_disjoint[0][1])), 10.0)

        # run_inv with ls=True, max_mode=1 passes Fundamental (not Mode 1) to invert_surf96_adaptive_mc
        captured = {}

        def _fake_invert(initial_model, nd, period_dict, obs_dict, *args, **kwargs):
            captured["periods"] = {k: np.asarray(v, dtype=float) for k, v in period_dict.items()}
            captured["obs"] = {k: np.asarray(v, dtype=float) for k, v in obs_dict.items()}
            return {"loss": 0.0, "model": np.asarray(initial_model, dtype=float), "thickness": None}

        params_obj = type("Params", (), _ensure_default_inv_params({"ls": True, "max_mode": 1, "disp_resample_points": 16}))()
        layer_defs = [{"d": (0.01, 0.01), "vs": (0.25, 0.25), "density": (1.8, 1.8)} for _ in range(4)]
        worker = run_inv(0, params_obj, target_inter, layer_defs)
        with patch("dispy.main.invert_surf96_adaptive_mc", side_effect=_fake_invert), patch("dispy.main._warmup_surf96_safe"):
            worker.run()
        self.assertEqual(list(captured["obs"].keys()), [0])
        inv_freqs = 1.0 / captured["periods"][0]
        self.assertLess(float(np.min(inv_freqs)), 4.0)
        self.assertLessEqual(float(np.max(inv_freqs)), 12.5)

        # InteractiveprocessPlot shows active Obs M0 and gray Obs (excluded) for max_mode=1,
        # and inv_Window cache key changes when max_mode changes.
        pro_plot = InteractiveprocessPlot()
        t_eval = np.sort(1.0 / np.linspace(3.0, 20.0, 20))
        c_one_mode = np.full((1, len(t_eval)), 0.35, dtype=float)
        pro_plot.plot(c_one_mode, t_eval, 0, target_inter, 400, c_one_mode, t_eval)
        legend = pro_plot.figure.axes[0].get_legend()
        self.assertIsNotNone(legend)
        legend_labels = [txt.get_text() for txt in legend.get_texts()]
        self.assertIn("Obs M0", legend_labels)
        self.assertIn("Obs (excluded)", legend_labels)

        disp_curve_ui = np.column_stack((np.concatenate((f0_inter, f1_inter)), np.concatenate((v0_inter, v1_inter))))
        inv_win = inv_Window(_ensure_default_inv_params({"ls": True, "max_mode": 3}), {"400": disp_curve_ui}, lambda _m: None, lambda _p: None)
        try:
            inv_win.data2 = np.array([0.25, 0.35, 0.50, 0.70])
            inv_win.plot_loc = target_inter
            k_m3 = inv_win._get_process_plot_cache_key(ls_mode=True)
            inv_win.params["max_mode"] = 1
            k_m1 = inv_win._get_process_plot_cache_key(ls_mode=True)
            self.assertNotEqual(k_m3, k_m1)
        finally:
            inv_win.close()

    def test_gsurf96_getsol_terminates_on_strong_lvl_and_higher_mode(self):
        thickness = np.array([0.005, 0.005, 0.005, 0.006, 0.009, 0.015], dtype=float)
        vs = np.array([0.40, 0.24, 0.24, 0.38, 0.55, 0.72], dtype=float)
        vp = vs * 1.73
        rho = 1.74 * np.power(np.maximum(vp, 1e-4), 0.25)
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
        rho_lvl = 1.74 * np.power(np.maximum(vp_lvl, 1e-4), 0.25)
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

    def test_ensure_windows_qt_plugin_path_mirrors_non_ascii_dir(self):
        import tempfile
        from dispy.main import _ensure_windows_qt_plugin_path

        if sys.platform != "win32":
            self.skipTest("Windows-specific Qt plugin path helper")

        with tempfile.TemporaryDirectory() as tmpd:
            non_ascii_platforms = Path(tmpd) / "测试路径" / "PyQt5" / "Qt5" / "plugins" / "platforms"
            non_ascii_platforms.mkdir(parents=True, exist_ok=True)
            (non_ascii_platforms / "qwindows.dll").write_bytes(b"stub-qwindows")
            (non_ascii_platforms / "qminimal.dll").write_bytes(b"stub-qminimal")
            ascii_cache = Path(tmpd) / "ascii_cache"

            with patch.dict(os.environ, {"QT_QPA_PLATFORM": "", "QT_QPA_PLATFORM_PLUGIN_PATH": ""}, clear=False):
                resolved = _ensure_windows_qt_plugin_path(
                    search_roots=[str(non_ascii_platforms)],
                    ascii_cache_roots=[str(ascii_cache)],
                )
                self.assertIsNotNone(resolved)
                self.assertTrue(str(resolved).isascii())
                self.assertTrue((Path(resolved) / "qwindows.dll").is_file())
                self.assertEqual(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"), resolved)


if __name__ == "__main__":
    unittest.main()
