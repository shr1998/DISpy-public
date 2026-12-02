import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import h5py
import torch
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from dispy.main import DEFAULT_CONFIG_PATH, MainWindow, RawNCFPlotWidget, inv_Window, pick_Window, run_cc, run_disp
from dispy.unet import UNet
from dispy.utillis_new_gpu import cut_cal_data


class GuiInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_correlation_gain_enhances_weak_traces_without_changing_data(self):
        widget = RawNCFPlotWidget()
        self.addCleanup(widget.close)
        data = np.array([[[0, 0, 0, 0], [0, 1e-6, 0, -1e-6]]])
        original = data.copy()
        processed = Mock()
        widget.callback1.connect(processed)
        params = dict(samplerate_in_use=2, cc_len=2, time_range=10, dr=2, step=5, b_ch=620)
        widget.plot(data, 0, params)
        self.assertEqual(widget.ax.get_title(), "Channel 620 | Cross-correlation")
        np.testing.assert_allclose(widget.ax.lines[1].get_ydata(), 0)
        self.assertGreater(np.ptp(widget.ax.lines[2].get_ydata()), 1)
        widget.ax.set_xlim(-0.5, 0.5)
        widget.waveform_gain.setValue(1.3)
        self.assertGreater(np.ptp(widget.ax.lines[2].get_ydata()), 4)
        self.assertEqual(widget.ax.get_xlim(), (-0.5, 0.5))
        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(widget.current_data, original[0])
        processed.assert_called_once()
        np.testing.assert_array_equal(processed.call_args.args[0], original[0])

    def test_correlation_image_switch_preserves_cut_points(self):
        widget = RawNCFPlotWidget()
        self.addCleanup(widget.close)
        data = np.zeros((1, 1, 4))
        params = dict(samplerate_in_use=2, cc_len=2, time_range=1, dr=2, step=5)
        widget.plot(data, 0, params)
        widget.current_scatter_data = np.array([[0.25, 0]])
        changed = Mock()
        widget.callback.connect(changed)
        widget.reset_btn.click()
        self.assertFalse(widget.waveform_gain.isEnabled())
        self.assertEqual(widget.ax.collections[0].get_clim(), (-1, 1))
        np.testing.assert_allclose(widget.scatter.get_offsets(), [[0.25, 0]])
        widget.reset_btn.click()
        self.assertTrue(widget.waveform_gain.isEnabled())
        changed.assert_not_called()

    def assert_unit(self, table, row, unit):
        self.assertEqual(table.horizontalHeaderItem(2).text(), "Unit")
        self.assertEqual(table.item(row, 2).text(), unit)
        self.assertFalse(table.item(row, 2).flags() & Qt.ItemIsEditable)
        self.assertTrue(table.item(row, 1).flags() & Qt.ItemIsEditable)

    def test_dispersion_worker_reports_invalid_lag_as_user_error(self):
        worker = run_disp(dict(method='Phaseshift', dt=0.01, cc_len=10, time_range=10),
                          np.zeros((1, 3, 1000)))
        errors, completed = [], []
        worker.error_signal.connect(errors.append)
        worker.finished_signal.connect(completed.append)
        worker.run()
        self.assertEqual(completed, [])
        self.assertEqual(len(errors), 1)
        self.assertRegex(errors[0], r"disp\.time_range=10 s.*5 s")
        window = SimpleNamespace(show_ccmessage=Mock())
        with patch('dispy.main.QMessageBox.warning') as warning:
            MainWindow.show_dispersion_error(window, errors[0])
        warning.assert_called_once_with(window, 'Dispersion calculation', errors[0])

    def test_default_example_loads_hefei_processing_parameters(self):
        with patch("sys.stdout"), patch("sys.stderr"):
            window = MainWindow()
        self.addCleanup(window.close)
        self.assertEqual(window.parampath.text(), DEFAULT_CONFIG_PATH)
        with patch('dispy.main.QMessageBox.critical') as error:
            window.load_params()
            window.load_params_disp()
        error.assert_not_called()

        cc, disp = window.params, window.params_disp
        expected_file = Path(DEFAULT_CONFIG_PATH).parent / 'data' / 'DISpy_DAS_20220325_0000_0015.h5'
        self.assertEqual(Path(cc['data_path']), expected_file)
        self.assertEqual((cc['samplerate'], cc['samplerate_in_use'], cc['time_len']), (100, 100, 900))
        self.assertEqual((cc['cc_len'], cc['time_step'], cc['time_range']), (30, 30, 15))
        self.assertEqual((cc['b_ch'], cc['e_ch']), (620, 742))
        self.assertNotIn('read_channel_range', cc)
        self.assertNotIn('channel_origin', cc)
        self.assertEqual((cc['dr'] * cc['c_range'], cc['dr'] * cc['step']), (240, 20))
        self.assertEqual((cc['freq_norm'], cc['substack']), ('rma', True))
        self.assertEqual((disp['method'], disp['Part'], disp['range']), ('Phaseshift', 'causal', [0, 10]))
        self.assertEqual((disp['fmin'], disp['fmax'], disp['vmin'], disp['vmax'], disp['dv']),
                         (2.0, 40.0, 150.0, 800.0, 5.0))

    def test_example_dispersion_uses_absolute_channel(self):
        with patch("sys.stdout"), patch("sys.stderr"):
            window = MainWindow()
        self.addCleanup(window.close)
        window.load_params()
        window.load_params_disp()
        window.picchose_disp.setText('620')
        with patch('dispy.main.QMessageBox.critical') as error:
            window.plot_disp((np.ones((1, 5, 5)), [2, 40, 150, 800]))
        error.assert_not_called()
        self.assertEqual(window.disp_plot.figure.axes[0].get_title(), 'Channel 620 Disp')

    def test_parameter_units_do_not_change_saved_yaml(self):
        # MainWindow installs GUI output streams; restore the test runner streams.
        with patch("sys.stdout"), patch("sys.stderr"):
            window = MainWindow()
        self.addCleanup(window.close)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            config = {"cc": {"dr": 2.0, "c_range": 120}, "disp": {"dt": 0.01, "vmin": 150}}
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            window.file_path = str(path)
            window.params_all = config
            window.params, window.params_disp = config["cc"], config["disp"]
            window.load_params_to_table(window.params)
            window.load_params_to_table_disp(window.params_disp)
            self.assert_unit(window.paramshow, 0, "m")
            self.assert_unit(window.paramshow, 1, "channels")
            self.assert_unit(window.paramshow_disp, 0, "s")
            self.assert_unit(window.paramshow_disp, 1, "m/s")
            window.paramshow.item(0, 1).setText("4.0")
            window.paramshow_disp.item(1, 1).setText("200")
            self.assertEqual(yaml.safe_load(path.read_text(encoding="utf-8")),
                             {"cc": {"dr": 4.0, "c_range": 120}, "disp": {"dt": 0.01, "vmin": 200}})

    def test_inversion_parameter_and_layer_units(self):
        params = {"init_model_depth": 60.0, "fmin": 2, "fmax": 40, "vmin": 150, "vmax": 800}
        window = inv_Window(params, {}, lambda *_: None, lambda *_: None)
        self.addCleanup(window.close)
        window.para_load()
        window.para_load()
        self.assert_unit(window.paramshow, 0, "m")
        headers = [window.paramshow_2.horizontalHeaderItem(i).text() for i in range(3)]
        self.assertEqual(headers, ["d (km)", "Vs (m/s)", "density (g/cm\u00b3)"])
        with patch.object(window, "save_data", wraps=window.save_data) as save:
            window.paramshow.item(0, 1).setText("75.0")
            save.assert_called_once()
        self.assertEqual(window.params["init_model_depth"], 75.0)

    def test_plot_rejects_bad_inputs_and_accepts_absolute_channel(self):
        data = np.ones((3, 4, 20))
        window = SimpleNamespace(
            params={"step": 10, "b_ch": 400},
            picchose=Mock(),
            cc_plot=Mock(),
        )
        with patch("dispy.main.QMessageBox.warning") as warning:
            for entry, values in (("", data), ("invalid", data), ("421", data), ("401", data), ("400", [])):
                window.picchose.text.return_value = entry
                MainWindow.plot_with_matplotlib(window, values)
            self.assertEqual(warning.call_count, 5)
            window.cc_plot.plot.assert_not_called()

            window.picchose.text.return_value = "420"
            MainWindow.plot_with_matplotlib(window, data)
            self.assertEqual(window.i_pic, 2)
            self.assertEqual(window.cc_plot.plot.call_args.args[1], 2)

    def test_worker_reports_load_error_without_success(self):
        worker = run_cc({})
        messages = []
        progress = []
        worker.finished_signal.connect(messages.append)
        worker.progress_signal.connect(progress.append)
        with patch("dispy.main.cut_cal_data", side_effect=FileNotFoundError("missing HDF5")):
            worker.run()
        self.assertEqual(messages, ["Cross-correlation failed: missing HDF5"])
        self.assertNotIn(100, progress)

    def test_hdf5_batch_rejects_mixed_rates_with_file_name(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, rate in (("01.h5", 200), ("02.h5", 100)):
                with h5py.File(Path(directory) / name, "w") as handle:
                    waveform = handle.create_dataset("Recording/Traces", shape=(rate, 4), dtype="f")
                    waveform.attrs["sample_rate_hz"] = rate
                    waveform.attrs["channel_spacing_m"] = 2
            config = {
                "datatype": "h5",
                "data_path": directory,
                "files_jug": "mul",
                "shape": "*.h5",
                "time_len": 1,
                "cc_len": 1,
                "meta_flag": False,
                "files_num": 2,
            }
            with patch("dispy.utillis_new_gpu.get_memory", return_value=512):
                with self.assertRaisesRegex(ValueError, r"02\.h5:.*disagrees"):
                    cut_cal_data(config, Mock(), Mock(), Mock(), Mock(), Mock(), lambda: True)

    def test_pick_window_model_load_handles_missing_invalid_and_valid_weights(self):
        params = {"b_ch": 620, "step": 10, "range": [0, 10]}
        e_all = (np.ones((1, 10, 10), dtype=np.float32), [2.0, 40.0, 150.0, 800.0])
        window = pick_Window(params, {}, e_all, lambda *_: None)
        self.addCleanup(window.close)

        with patch("dispy.main.QMessageBox.warning") as warning, \
                patch("dispy.main.QMessageBox.information") as info:
            window.parampath.setText("")
            window.model_load()
            window.parampath.setText(str(Path(tempfile.gettempdir()) / "nonexistent_dispy_unet.pth"))
            window.model_load()
            self.assertEqual(warning.call_count, 2)
            self.assertIsNone(window.net)

            with tempfile.TemporaryDirectory() as directory:
                corrupt_path = Path(directory) / "corrupt.pth"
                corrupt_path.write_text("not a valid checkpoint", encoding="utf-8")
                window.parampath.setText(str(corrupt_path))
                window.model_load()
                self.assertEqual(warning.call_count, 3)
                self.assertIsNone(window.net)

                valid_path = Path(directory) / "valid.pth"
                wrapped = {"state_dict": {f"module.{k}": v for k, v in UNet(6).state_dict().items()}}
                torch.save(wrapped, valid_path)
                window.parampath.setText(str(valid_path))
                window.model_load()
                self.assertIsNotNone(window.net)
                info.assert_called_once()

    def test_pick_window_guards_pick_before_load_and_absolute_channels(self):
        params = {"b_ch": 620, "step": 10, "range": [0, 10]}
        e_all = (np.ones((1, 10, 10), dtype=np.float32), [2.0, 40.0, 150.0, 800.0])
        window = pick_Window(params, {}, e_all, lambda *_: None)
        self.addCleanup(window.close)

        with patch("dispy.main.QMessageBox.warning") as warning:
            window.pick_func()
            warning.assert_called_once()

            window.picchose_disp.setText("999")
            window.plot_disp()
            self.assertEqual(warning.call_count, 2)

            window.picchose_disp.setText("620")
            window.plot_disp()
            self.assertEqual(warning.call_count, 2)
            self.assertEqual(window.pic_num, 0)


if __name__ == "__main__":
    unittest.main()
