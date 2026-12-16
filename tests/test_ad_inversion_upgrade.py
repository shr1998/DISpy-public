import os
import time
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PyQt5.QtWidgets import QApplication

from dispy import SDI
from dispy._surf96_vectorAll_gpu import dltar4_vector
from dispy.gsurf96 import surf96
from dispy.main import run_inv, run_inv_ad_batch


def _synthetic_dispersion_model():
    """Generate a clean 6-layer 1D model and exact fundamental Rayleigh dispersion curve."""
    h_km = np.full(6, 0.008, dtype=np.float64)
    vs_kms = np.array([0.22, 0.28, 0.36, 0.48, 0.62, 0.78], dtype=np.float64)
    vp_kms = 1.73 * vs_kms
    rho = 1.74 * np.power(np.maximum(vp_kms, 1e-4), 0.25)
    freqs = np.linspace(3.5, 16.0, 14, dtype=np.float64)
    t_s = 1.0 / freqs
    ord_t = np.argsort(t_s)
    inv_t = np.argsort(ord_t)
    c_kms = surf96(t_s[ord_t], h_km, vp_kms, vs_kms, rho, mode=0, itype=0)[inv_t]
    target = np.vstack([c_kms * 1000.0, freqs])
    layer_defs = [
        {"d": (0.008, 0.008), "vs": (max(120.0, v * 700.0), v * 1350.0), "density": (1.9, 2.3)}
        for v in vs_kms
    ]
    return h_km, vs_kms, vp_kms, rho, freqs, c_kms, target, layer_defs


class ADInversionUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_branchless_normc_forward_accuracy_and_singularities(self):
        h_km, vs_kms, vp_kms, rho, freqs, c_kms, _, _ = _synthetic_dispersion_model()
        t_s = 1.0 / freqs

        for dtype in (torch.float32, torch.float64):
            F = dltar4_vector(
                torch.tensor(c_kms, dtype=dtype)[None, :],
                torch.tensor(t_s, dtype=dtype)[None, :],
                torch.tensor(h_km, dtype=dtype)[None, :],
                torch.tensor(vp_kms, dtype=dtype)[None, :],
                torch.tensor(vs_kms, dtype=dtype)[None, :],
                torch.tensor(rho, dtype=dtype)[None, :],
                llw=-1,
                device="cpu",
                normalize=True,
            )
            self.assertTrue(torch.all(torch.isfinite(F)))
            self.assertLess(float(F.abs().max().item()), 1.0e-5)

        # Exact equality c == Vs[1] and c == Vp[1] must yield finite output and finite autograd grads
        beta = torch.nn.Parameter(torch.tensor(vs_kms, dtype=torch.float32)[None, :])
        alpha = 1.73 * beta
        rho_t = 1.74 * torch.pow(torch.clamp(alpha, min=1e-4), 0.25)
        c_sing = torch.tensor([vs_kms[1], vp_kms[1], c_kms[4]], dtype=torch.float32)[None, :]
        t_sing = torch.tensor([0.1, 0.1, 0.15], dtype=torch.float32)[None, :]
        F_sing = dltar4_vector(
            c_sing,
            t_sing,
            torch.tensor(h_km, dtype=torch.float32)[None, :],
            alpha,
            beta,
            rho_t,
            llw=-1,
            device="cpu",
            normalize=True,
        )
        self.assertTrue(torch.all(torch.isfinite(F_sing)))
        F_sing.abs().mean().backward()
        self.assertIsNotNone(beta.grad)
        self.assertTrue(torch.all(torch.isfinite(beta.grad)))

    def test_grad_cal_throttling_vsandd_and_cancellation(self):
        _, _, _, _, _, _, target, layer_defs = _synthetic_dispersion_model()
        for inv_obj in ("vs", "vsandd"):
            para = SimpleNamespace(
                lr=0.015,
                optimizer="Adam",
                es=1e-7,
                step_size=15,
                gamma=0.82,
                iter_max=30,
                inv_object=inv_obj,
                vsrange=[0.75, 1.35],
                inittal_method="NearSurface",
                model_num=12,
            )
            devs = [torch.device("cpu")]
            if torch.cuda.is_available():
                devs.append(torch.device("cuda"))
            for dev in devs:
                emitted_models = []
                emitted_steps = []
                emitted_thick = []
                inv = SDI.grad_cal(para, target, device=dev)
                inv.inv_pro(
                    layer_defs,
                    lambda arr, tid: emitted_models.append((np.asarray(arr).copy(), tid)),
                    lambda tid: emitted_steps.append(tid),
                    lambda arr, tid: emitted_thick.append((np.asarray(arr).copy(), tid)),
                    task_id=7,
                    callback_interval_s=0.5,
                    callback_every=10,
                )
                self.assertEqual(emitted_steps[-1], 7)
                self.assertGreaterEqual(len(emitted_models), 1)
                self.assertLessEqual(len(emitted_models), 30 // 5 + 3)
                best_vs = np.asarray(inv.inv_model["best_vs"], dtype=float)
                self.assertEqual(best_vs.shape, (6,))
                self.assertTrue(np.all(np.isfinite(best_vs)))
                if inv_obj == "vsandd":
                    self.assertGreaterEqual(len(emitted_thick), 1)

        # Cooperative early cancellation check
        para_cancel = SimpleNamespace(
            lr=0.015,
            optimizer="Adam",
            es=1e-7,
            step_size=15,
            gamma=0.82,
            iter_max=500,
            inv_object="vs",
            vsrange=[0.75, 1.35],
            inittal_method="NearSurface",
            model_num=16,
        )
        checks = {"n": 0}

        def _stop_soon():
            checks["n"] += 1
            return checks["n"] > 3

        t0 = time.perf_counter()
        inv_c = SDI.grad_cal(para_cancel, target, device=torch.device("cpu"))
        inv_c.inv_pro(layer_defs, lambda *a: None, lambda *a: None, lambda *a: None, 0, stop_check=_stop_soon)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5)
        self.assertTrue(np.all(np.isfinite(inv_c.inv_model["best_vs"])))

    def test_invert_subarrays_ad_batch_multichunk_and_cancel(self):
        _, vs_kms, _, _, _, _, target, layer_defs = _synthetic_dispersion_model()
        targets_list = [target.copy() for _ in range(4)]
        layer_defs_list = [list(layer_defs) for _ in range(4)]

        para = SimpleNamespace(
            lr=0.015,
            optimizer="Adam",
            es=1e-7,
            step_size=15,
            gamma=0.82,
            iter_max=35,
            inv_object="vs",
            vsrange=[0.75, 1.35],
            inittal_method="NearSurface",
            model_num=16,
        )

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for dev in devices:
            done_ids = []
            out = SDI.invert_subarrays_ad_batch(
                para,
                targets_list,
                layer_defs_list,
                task_ids=[10, 11, 12, 13],
                device=dev,
                max_batch_models=32,  # forces 2 subarrays per chunk -> 2 chunks
                n_freq=16,
                finished_callback=lambda tid: done_ids.append(tid),
            )
            self.assertEqual(done_ids, [10, 11, 12, 13])
            self.assertEqual(len(out), 4)
            for pos in range(4):
                vs_est = out[pos]["vs"]
                self.assertEqual(vs_est.shape, vs_kms.shape)
                self.assertTrue(np.all(np.isfinite(vs_est)))

        # Cancellation stops cleanly
        calls = {"k": 0}
        out_abort = SDI.invert_subarrays_ad_batch(
            para,
            targets_list,
            layer_defs_list,
            task_ids=[0, 1, 2, 3],
            device=torch.device("cpu"),
            max_batch_models=32,
            n_freq=12,
            stop_check=lambda: (calls.__setitem__("k", calls["k"] + 1) or calls["k"] > 2),
        )
        self.assertLessEqual(len(out_abort), 4)

    def test_qthread_run_inv_ad_batch_and_safe_failure_signals(self):
        _, _, _, _, _, _, target, layer_defs = _synthetic_dispersion_model()
        para = SimpleNamespace(
            lr=0.015,
            optimizer="Adam",
            es=1e-7,
            step_size=15,
            gamma=0.82,
            iter_max=20,
            inv_object="vs",
            vsrange=[0.75, 1.35],
            inittal_method="NearSurface",
            model_num=8,
            ls=False,
            device="cpu",
        )
        th = run_inv_ad_batch(
            para,
            [target.copy(), target.copy()],
            [list(layer_defs), list(layer_defs)],
            task_ids=[0, 1],
            max_batch_models=16,
            n_freq=12,
        )
        done_tasks = []
        batch_done = []
        th.finished_signal.connect(done_tasks.append)
        th.batch_done_signal.connect(lambda: batch_done.append(True))
        th.start()
        deadline = time.perf_counter() + 15.0
        while th.isRunning() and time.perf_counter() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertTrue(th.wait(1000))
        self.app.processEvents()
        self.assertEqual(sorted(done_tasks), [0, 1])
        self.assertEqual(batch_done, [True])

        # Verify broken target in run_inv never hangs running_task_ids (finished_signal still emits!)
        bad_thread = run_inv(9, para, np.array([[np.nan], [np.nan]]), layer_defs)
        bad_done = []
        bad_msgs = []
        bad_thread.finished_signal.connect(bad_done.append)
        bad_thread.progress_text.connect(bad_msgs.append)
        bad_thread.start()
        deadline = time.perf_counter() + 10.0
        while bad_thread.isRunning() and time.perf_counter() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertTrue(bad_thread.wait(1000))
        self.app.processEvents()
        self.assertEqual(bad_done, [9])
        self.assertTrue(any("failed" in m.lower() for m in bad_msgs))

    def test_reg_loss_respects_configurable_mono_weight(self):
        from dispy.SDI import _compute_reg_loss

        # Non-monotonic profile with a 0.10 km/s drop exceeds the 0.008 km/s allowance.
        beta = torch.tensor([[0.40, 0.30, 0.50]], dtype=torch.float64)
        reg_default = _compute_reg_loss(beta, smooth_weight=0.0)
        reg_zero_mono = _compute_reg_loss(beta, smooth_weight=0.0, mono_weight=0.0)
        reg_double_mono = _compute_reg_loss(beta, smooth_weight=0.0, mono_weight=0.04)

        self.assertGreater(float(reg_default[0]), 0.0)
        self.assertAlmostEqual(float(reg_zero_mono[0]), 0.0, places=12)
        self.assertAlmostEqual(float(reg_double_mono[0]), 2.0 * float(reg_default[0]), places=12)


if __name__ == "__main__":
    unittest.main()
