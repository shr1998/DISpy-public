import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from dispy.h5_auto import (
    read_h5_params, resolve_h5_config_paths, resolve_h5_files, validate_h5_sampling, validate_h5_spacing,
)


class H5InputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.path = self.base / "DAS sample.hdf5"
        with h5py.File(self.path, "w") as handle:
            waveform = handle.create_dataset("Acquisition/Raw[0]/RawData", shape=(12000, 4))
            waveform.attrs["daq_fs"] = 500_000_000
            waveform.parent.attrs["GPSTimeStamp"] = "2022-03-25T00:00:00"
            waveform.parent.attrs["PartEndTime"] = "2022-03-25T00:01:00"

    def test_daq_clock_is_not_waveform_rate(self):
        metadata = read_h5_params(self.path)
        self.assertNotIn("samplerate", metadata)
        with self.assertRaisesRegex(ValueError, "No waveform sampling rate"):
            validate_h5_sampling({}, metadata, 12000)
        self.assertEqual(validate_h5_sampling({"samplerate": 200}, metadata, 12000), 200)
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_h5_sampling({"samplerate": 500e6}, metadata, 12000)

    def test_waveform_rate_and_conflict(self):
        with h5py.File(self.path, "a") as handle:
            handle["Acquisition/Raw[0]"].attrs["OutputDataRate"] = "200 Hz"
            handle.create_group("Unrelated").attrs["fs"] = 500e6
        metadata = read_h5_params(self.path)
        self.assertEqual(validate_h5_sampling({}, metadata, 12000), 200)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            validate_h5_sampling({"samplerate": 100}, metadata, 12000)
        with h5py.File(self.path, "a") as handle:
            handle.attrs["sample_rate"] = 100
        metadata = read_h5_params(self.path)
        self.assertEqual(metadata["samplerate"], 200)
        self.assertIn("Ignored invalid", metadata["samplerate_warning"])
        with h5py.File(self.path, "a") as handle:
            handle.attrs["sample_rate"] = 201
        metadata = read_h5_params(self.path)
        self.assertNotIn("samplerate", metadata)
        self.assertIn("Conflicting", metadata["samplerate_warning"])

    def test_alternative_waveform_names_units_and_scope(self):
        path = self.base / "vendor-style.h5"
        with h5py.File(path, "w") as handle:
            waveform = handle.create_dataset("Recording/Traces", shape=(12000, 4))
            waveform.attrs["Waveform Sampling Rate [kHz]"] = 0.2
            waveform.attrs["Channel_Spacing_mm"] = 2000
            waveform.attrs["start_time"] = "2022-03-25T08:00:00+08:00"
            waveform.attrs["end_time"] = "2022-03-25T00:01:00Z"
            waveform.attrs["optical_dx"] = 1
            handle.attrs["daq_fs"] = 200
            handle.create_group("Summary").attrs["channel_spacing"] = 10
        metadata = read_h5_params(path)
        self.assertEqual(metadata["data_struct"], "Recording/Traces")
        self.assertEqual(metadata["samplerate"], 200)
        self.assertEqual(metadata["time_len"], 60)
        self.assertEqual(validate_h5_spacing({}, metadata), 2)
        self.assertTrue(metadata["dr_source"].endswith("@Channel_Spacing_mm"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            validate_h5_spacing({"dr": 4}, metadata)

    def test_plausible_numbers_do_not_rescue_wrong_names(self):
        with h5py.File(self.path, "a") as handle:
            handle.attrs["daq_fs"] = 200
            handle.attrs["gauge_length_m"] = 2
            handle.attrs["model_start_time"] = "2022-03-26T00:00:00Z"
        metadata = read_h5_params(self.path)
        self.assertNotIn("samplerate", metadata)
        self.assertNotIn("dr", metadata)
        self.assertEqual(metadata["time_len"], 60)

    def test_rejects_outliers_unit_conflict_and_invalid_timestamps(self):
        with h5py.File(self.path, "a") as handle:
            parent = handle["Acquisition/Raw[0]"]
            parent.attrs["sample_rate_hz"] = 500e6
            parent.attrs["channel_spacing_m"] = "2 km"
            parent.attrs["GPSTimeStamp"] = 1648166400000000
        metadata = read_h5_params(self.path)
        for field in ("samplerate", "dr", "starttime"):
            self.assertNotIn(field, metadata)
            self.assertIn("Invalid", metadata[f"{field}_warning"])
        with self.assertRaisesRegex(ValueError, "positive finite"):
            validate_h5_sampling({"samplerate": 200, "time_len": -60}, metadata, 12000)

    def test_does_not_use_reversed_time_interval(self):
        with h5py.File(self.path, "a") as handle:
            handle["Acquisition/Raw[0]"].attrs["PartEndTime"] = "2022-03-24T23:59:00Z"
        metadata = read_h5_params(self.path)
        self.assertNotIn("time_len", metadata)
        self.assertIn("must follow", metadata["time_len_warning"])

    def test_sample_clock_overrides_incorrect_header_duration(self):
        with h5py.File(self.path, "a") as handle:
            raw = handle["Acquisition/Raw[0]"]
            raw.attrs["OutputDataRate"] = 200
            raw.attrs["PartEndTime"] = "2022-03-25T00:03:00Z"
            ticks = 1648166400000000 + 5000 * np.arange(12000, dtype=np.uint64)
            raw.create_dataset("RawDataTime", data=ticks)
        metadata = read_h5_params(self.path)
        self.assertEqual(metadata["time_len"], 60)
        self.assertEqual(metadata["samplerate"], 200)
        self.assertTrue(metadata["time_len_source"].endswith("/RawDataTime"))
        self.assertIn("disagree", metadata["time_len_warning"])
        with h5py.File(self.path, "a") as handle:
            handle["Acquisition/Raw[0]/RawDataTime"][400] += 1
        self.assertEqual(read_h5_params(self.path)["time_len"], 180)

    def test_path_forms(self):
        expected = [str(self.path.resolve())]
        self.assertEqual(resolve_h5_files(self.path), expected)
        self.assertEqual(resolve_h5_files(self.base), expected)
        self.assertEqual(resolve_h5_files(self.base, "DAS*.hdf5"), expected)
        self.assertEqual(resolve_h5_files(self.base / "*.hdf5"), expected)
        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            resolve_h5_files(self.base, "missing*.h5")

    def test_relative_data_path(self):
        params = {"datatype": "H5", "data_path": self.path.name}
        resolve_h5_config_paths(params, self.base / "config.yaml")
        self.assertEqual(resolve_h5_files(params["data_path"]), [str(self.path.resolve())])


if __name__ == "__main__":
    unittest.main()
