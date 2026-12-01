import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import h5py

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from main import MainWindow, run_cc
from utillis_new_gpu import cut_cal_data


class GuiInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_plot_rejects_bad_inputs_and_accepts_absolute_channel(self):
        data = np.ones((3, 4, 20))
        window = SimpleNamespace(
            params={"channel_origin": 400, "step": 10, "b_ch": 0},
            picchose=Mock(),
            cc_plot=Mock(),
        )
        with patch("main.QMessageBox.warning") as warning:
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
        with patch("main.cut_cal_data", side_effect=FileNotFoundError("missing HDF5")):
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
            with patch("utillis_new_gpu.get_memory", return_value=512):
                with self.assertRaisesRegex(ValueError, r"02\.h5:.*disagrees"):
                    cut_cal_data(config, Mock(), Mock(), Mock(), Mock(), Mock(), lambda: True)


if __name__ == "__main__":
    unittest.main()
