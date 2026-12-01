import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import h5py
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from dispy.main import MainWindow, inv_Window, run_cc
from dispy.utillis_new_gpu import cut_cal_data


class GuiInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def assert_unit(self, table, row, unit):
        self.assertEqual(table.horizontalHeaderItem(2).text(), "Unit")
        self.assertEqual(table.item(row, 2).text(), unit)
        self.assertFalse(table.item(row, 2).flags() & Qt.ItemIsEditable)
        self.assertTrue(table.item(row, 1).flags() & Qt.ItemIsEditable)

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
            params={"channel_origin": 400, "step": 10, "b_ch": 0},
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


if __name__ == "__main__":
    unittest.main()
