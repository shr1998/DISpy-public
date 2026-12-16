import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

from dispy.h5_auto import (
    find_data_struct,
    read_h5_data,
    read_h5_params,
    resolve_h5_config_paths,
    resolve_h5_files,
    scan_h5,
    validate_h5_sampling,
    validate_h5_spacing,
)
from dispy.utillis_new_gpu import cut_cal_data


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


class H5RandomizedFuzzTests(unittest.TestCase):
    SEED = 20261203

    @staticmethod
    def _write_minimal_h5(path: Path, shape=(40, 4), dtype=np.float32, dataset_name="Wave/Signal"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset(dataset_name, data=np.zeros(shape, dtype=dtype))

    def test_randomized_directory_and_glob_discovery(self):
        rng = random.Random(self.SEED)
        dir_tokens = [
            "plain_dir",
            "with spaces/sub dir",
            "中文目录/测试数据",
            "bracket_dir[0]/run[1]",
            "parens_(2022)/v1.2",
            "deep/a/b/c",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(60):
                case_root = root / f"case_{idx:02d}"
                chosen = rng.choice(dir_tokens)
                target_dir = case_root / chosen
                target_dir.mkdir(parents=True, exist_ok=True)

                stem = f"rec_{rng.randint(10, 99)}"
                valid_names = [
                    f"{stem}_01.h5",
                    f"{stem}_02.hdf5",
                    f"Raw[0]_{stem}.H5",
                    f"ALT_{stem}.HDF5",
                ]
                for name in valid_names:
                    self._write_minimal_h5(target_dir / name)

                # Decoys that must never be matched as HDF5 signal files
                (target_dir / "notes.txt").write_text("decoy", encoding="utf-8")
                (target_dir / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
                (target_dir / "stream.tdms").write_bytes(b"TDSm")
                (target_dir / "dir_named_like_file.h5").mkdir(exist_ok=True)

                expected_all = sorted(str((target_dir / n).resolve()) for n in valid_names)
                self.assertEqual(resolve_h5_files(str(target_dir)), expected_all)

                # Directory + pattern variants (leading slash/dot/whitespace, wildcards)
                for pat in ("*", "./*.h5", "/*.h5", " *.hdf5 "):
                    matched = resolve_h5_files(str(target_dir), pat)
                    self.assertTrue(len(matched) >= 2, f"Pattern {pat!r} failed on {target_dir}")
                    for m in matched:
                        self.assertIn(m, expected_all)

                # Direct glob string even when ancestor directories contain [0]/[1]
                glob_matched = resolve_h5_files(str(target_dir / f"{stem}_*.h5"))
                self.assertIn(str((target_dir / f"{stem}_01.h5").resolve()), glob_matched)

                # Literal file with brackets in filename and/or parent folder
                bracket_file = target_dir / f"Raw[0]_{stem}.H5"
                self.assertEqual(resolve_h5_files(str(bracket_file)), [str(bracket_file.resolve())])

                # Nested recursive glob both via pattern and via inline path/**
                nested_dir = target_dir / "day_a" / "hour_01"
                self._write_minimal_h5(nested_dir / "sub_rec.h5")
                rec_from_pat = resolve_h5_files(str(target_dir), "**/*.h5")
                self.assertIn(str((nested_dir / "sub_rec.h5").resolve()), rec_from_pat)
                rec_from_raw = resolve_h5_files(str(target_dir / "**" / "*.h5"))
                self.assertIn(str((nested_dir / "sub_rec.h5").resolve()), rec_from_raw)

                # Config-relative resolution with ../ and whitespace
                cfg_dir = case_root / "cfg"
                cfg_dir.mkdir(exist_ok=True)
                cfg_path = cfg_dir / "run.yaml"
                cfg_path.write_text("datatype: H5\n", encoding="utf-8")
                params = {"datatype": "HDF5", "data_path": f" ../{chosen} ", "example_path": ""}
                resolve_h5_config_paths(params, cfg_path)
                self.assertEqual(resolve_h5_files(params["data_path"]), expected_all)

            empty_dir = root / "empty_only_decoys"
            empty_dir.mkdir()
            (empty_dir / "readme.txt").write_text("no h5 here", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                resolve_h5_files(str(empty_dir))
            with self.assertRaises(FileNotFoundError):
                resolve_h5_files("")

    def test_randomized_h5_structure_discovery(self):
        rng = random.Random(self.SEED + 1)
        group_tokens = ["Acquisition", "Raw[0]", "Recording", "DAS", "Site_A", "Fiber", "Block1", "Zone"]
        ds_tokens = ["RawData", "Wavefield", "Acoustic", "StrainRate", "Traces", "Signal", "Matrix"]
        dtypes = [np.float32, np.float64, np.int16, np.int32, np.uint16]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(120):
                p = root / f"struct_{idx:03d}.h5"
                depth = rng.randint(0, 4)
                if depth == 0:
                    full_ds = rng.choice(ds_tokens)
                else:
                    # Avoid accidental exact classic path unless intentionally testing random path
                    parts = [rng.choice(group_tokens) for _ in range(depth)]
                    ds_leaf = rng.choice(ds_tokens)
                    full_ds = "/".join(parts + [ds_leaf])

                nt = rng.choice([250, 600, 1000])
                nch = rng.choice([12, 24, 48])
                dtype = rng.choice(dtypes)
                arr = np.arange(nt * nch, dtype=np.float32).reshape(nt, nch).astype(dtype)

                with h5py.File(p, "w") as handle:
                    handle.create_dataset(full_ds, data=arr)
                    # Add hostile decoy datasets
                    handle.create_dataset("Cube/RawData", data=np.zeros((8, 8, 8), dtype=np.float32))
                    handle.create_dataset("Broken/RawData", data=np.zeros((0, nch), dtype=np.float32))
                    handle.create_dataset("Meta/raw_data_header", data=np.zeros((1, 64), dtype=np.float32))
                    handle.create_dataset("Meta/das_raw_data_mask", data=np.ones((2, 4), dtype=np.int32))
                    handle.create_dataset("Spec/FFT_Data", data=np.zeros((nt, nch), dtype=np.complex64))
                    handle.create_dataset("Aux/ChannelCoords", data=np.arange(nch, dtype=np.float64))
                    handle.create_dataset("Aux/ActiveFlags", data=np.ones((4, 4), dtype=bool))
                    handle.create_dataset("Aux/Notes", data=np.array([b"meta", b"note"]))
                    handle.create_dataset("ScalarVersion", data=1)
                    if idx % 5 == 0 and full_ds != "Acquisition/Raw[0]/RawData":
                        # 1D degenerate classic dataset should be skipped in favor of real 2D signal
                        handle.create_dataset("Acquisition/Raw[0]/RawData", data=np.zeros((50,), dtype=np.float32))
                    if idx % 7 == 0:
                        handle["BrokenSoftLink"] = h5py.SoftLink("/Missing/Target")

                detected = find_data_struct(p)
                self.assertEqual(detected, full_ds, f"Case {idx} failed: got {detected!r}, expected {full_ds!r}")
                self.assertEqual(find_data_struct(p, preferred=f"/{full_ds}"), full_ds)

                datasets, _attrs = scan_h5(p)
                self.assertIn(full_ds, datasets)
                data_t, resolved = read_h5_data(p, transpose=True)
                self.assertEqual(resolved, full_ds)
                self.assertEqual(data_t.shape, (nch, nt))

            # File without any valid 2D real numeric dataset returns None
            only_decoys = root / "only_decoys.h5"
            with h5py.File(only_decoys, "w") as handle:
                handle.create_dataset("Cube/RawData", data=np.zeros((4, 4, 4), dtype=np.float32))
                handle.create_dataset("Spec/FFT_Data", data=np.zeros((20, 8), dtype=np.complex64))
                handle.create_dataset("Empty/RawData", data=np.zeros((0, 8), dtype=np.float32))
            self.assertIsNone(find_data_struct(only_decoys))

    def test_randomized_metadata_attrs_and_sample_clocks(self):
        rng = random.Random(self.SEED + 2)
        rate_attrs = [
            "OutputDataRate",
            "SampleRate",
            "sample_rate",
            "SamplingFrequency",
            "fs",
            "SamplingRate[Hz]",
            "SampleRate(kHz)",
            "fs_kHz",
        ]
        dr_attrs = [
            "SpatialSamplingInterval",
            "channel_spacing",
            "dx",
            "dr",
            "dx[cm]",
            "channel_spacing(mm)",
            "dr_m",
        ]
        ts_pairs = [
            ("2022-03-25T00:00:00Z", "2022-03-25T00:00:10Z", 10.0),
            ("2022-03-25T08:00:00+08:00", "2022-03-25T08:00:10+08:00", 10.0),
            ("2022-03-25T00:00:00.500000Z", "2022-03-25T00:00:10.500000Z", 10.0),
            ("20220325000000", "20220325000010", 10.0),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(100):
                p = root / f"meta_{idx:03d}.h5"
                grp_parts = [rng.choice(["Acq2", "Recording", "Project", "DAS", "Line1"]) for _ in range(rng.randint(1, 3))]
                ds_name = rng.choice(["Wavefield", "Acoustic", "Traces", "Strain"])
                full_ds = "/".join(grp_parts + [ds_name])

                fs_true = rng.choice([50.0, 100.0, 200.0, 500.0, 1000.0])
                dr_true = rng.choice([1.0, 2.0, 4.0, 8.18, 10.0])
                duration = 10.0
                nt = int(round(fs_true * duration))
                nch = 8
                t_start, t_end, _ = rng.choice(ts_pairs)

                with h5py.File(p, "w") as handle:
                    ds = handle.create_dataset(full_ds, data=np.zeros((nt, nch), dtype=np.float32))
                    owners = [handle]
                    cur = ""
                    for part in grp_parts:
                        cur = f"{cur}/{part}" if cur else part
                        owners.append(handle[cur])
                    owners.append(ds)

                    r_owner = rng.choice(owners)
                    r_key = rng.choice(rate_attrs)
                    r_num = fs_true / 1000.0 if "khz" in r_key.lower() else fs_true
                    r_enc = rng.choice(["float", "str", "bytes", "arr1"])
                    if r_enc == "str":
                        r_val = f" {r_num} "
                    elif r_enc == "bytes":
                        r_val = str(r_num).encode()
                    elif r_enc == "arr1":
                        r_val = np.array([r_num])
                    else:
                        r_val = r_num
                    r_owner.attrs[r_key] = r_val

                    # Non-finite decoy at root should be ignored cleanly when a valid candidate exists
                    if idx % 3 == 0:
                        handle.attrs["SampleRate"] = float("nan")

                    d_owner = rng.choice(owners)
                    d_key = rng.choice(dr_attrs)
                    if "cm" in d_key.lower():
                        d_val = dr_true * 100.0
                    elif "mm" in d_key.lower():
                        d_val = dr_true * 1000.0
                    else:
                        d_val = dr_true
                    d_owner.attrs[d_key] = d_val

                    t_owner = rng.choice(owners)
                    t_owner.attrs["StartTime"] = t_start
                    t_owner.attrs["EndTime"] = t_end

                    # Sibling group whose prefix may resemble grp_parts[0] must not pollute scope
                    sib = handle.create_group("Acq")
                    sib.attrs["SampleRate"] = 9999.0
                    sib.attrs["dr"] = 777.0

                    # Periodically test sample-clock time dataset in ms/us/ns
                    if idx % 4 == 0:
                        scale = rng.choice([1_000, 1_000_000, 1_000_000_000])
                        step = int(round(scale / fs_true))
                        t0 = int(1_650_000_000 * scale)
                        clk_dtype = rng.choice([np.int64, np.uint64])
                        ticks = (t0 + np.arange(nt, dtype=np.int64) * step).astype(clk_dtype)
                        handle.create_dataset(f"{full_ds}Time", data=ticks)

                meta = read_h5_params(p)
                self.assertEqual(meta.get("data_struct"), full_ds)
                self.assertAlmostEqual(meta.get("samplerate", -1.0), fs_true, places=5)
                self.assertAlmostEqual(meta.get("dr", -1.0), dr_true, places=5)
                self.assertAlmostEqual(meta.get("time_len", -1.0), duration, places=5)

                # Empty/None user params must fall back cleanly to inferred H5 metadata
                blank_params = {"samplerate": "", "time_len": None, "dr": " "}
                self.assertAlmostEqual(validate_h5_sampling(blank_params, meta, nt), fs_true, places=5)
                self.assertAlmostEqual(validate_h5_spacing(blank_params, meta), dr_true, places=5)

    def test_randomized_end_to_end_cut_cal_data_loading(self):
        rng = np.random.default_rng(self.SEED + 3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "现场数据[0]" / "Run (2022)"
            out_dir = root / "output_ncf"
            data_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            fs = 100.0
            duration = 4.0
            nt = int(fs * duration)
            nch = 8

            for i in range(2):
                h5_path = data_dir / f"vendor_rec_{i:02d}.h5"
                with h5py.File(h5_path, "w") as handle:
                    handle.create_dataset("Cube/RawData", data=np.zeros((4, 4, 4), dtype=np.float32))
                    handle.create_dataset("Meta/das_raw_data_mask", data=np.ones((2, 2), dtype=np.int32))
                    wf = handle.create_dataset(
                        "Field[0]/Fiber/AcousticSignal",
                        data=rng.standard_normal((nt, nch)).astype(np.float32),
                    )
                    wf.attrs["Waveform Sampling Rate [kHz]"] = 0.1
                    wf.attrs["Channel_Spacing_mm"] = 2000.0
                    wf.attrs["start_time"] = f"2022-03-25T00:00:0{i * 4}Z"
                    wf.attrs["end_time"] = f"2022-03-25T00:00:0{i * 4 + 4}Z"
            (data_dir / "ignore_me.txt").write_text("decoy", encoding="utf-8")

            params = {
                "datatype": "H5",
                "data_path": str(data_dir),
                "files_jug": "mul",
                "shape": "*.h5",
                "outputdir": str(out_dir),
                "samplerate": None,
                "samplerate_in_use": "",
                "time_len": "",
                "dr": None,
                "delta": 1.0 / fs,
                "cc_len": 2,
                "time_step": 2,
                "time_range": 1,
                "step": 2,
                "c_range": 4,
                "freqmin": 2.0,
                "freqmax": 20.0,
                "freq_norm": "rma",
                "smooth_N": 3,
                "substack": True,
                "whole_array": False,
                "meta_flag": False,
                "files_num": 2,
                "STA": False,
            }

            with patch("dispy.utillis_new_gpu.get_memory", return_value=512):
                ncf = cut_cal_data(params, Mock(), Mock(), Mock(), Mock(), Mock(), lambda: True)

            self.assertEqual(params["samplerate"], 100.0)
            self.assertEqual(params["dr"], 2.0)
            self.assertEqual(params["time_len"], 4.0)
            self.assertEqual(ncf.ndim, 3)
            self.assertGreater(ncf.shape[0], 0)
            self.assertEqual(ncf.shape[1], params["c_range"] + 1)
            self.assertTrue(np.all(np.isfinite(ncf)))
            self.assertTrue((out_dir / "NCF" / "cc2.h5").is_file())

    def test_case_insensitive_h5_glob_helper(self):
        from dispy.h5_auto import _case_insensitive_h5_glob

        self.assertEqual(_case_insensitive_h5_glob("./*.h5"), "./*.[hH]5")
        self.assertEqual(_case_insensitive_h5_glob("*.H5"), "*.[hH]5")
        self.assertEqual(_case_insensitive_h5_glob("**/*.hdf5"), "**/*.[hH][dD][fF]5")
        self.assertEqual(_case_insensitive_h5_glob("rec_*.HDF5"), "rec_*.[hH][dD][fF]5")
        self.assertEqual(_case_insensitive_h5_glob("*"), "*")
        self.assertEqual(_case_insensitive_h5_glob("*.[hH]5"), "*.[hH]5")

        # Verify resolver-level glob semantics (bracket character class + mixed suffix case)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("rec1.h5", "rec2.H5", "rec[12].h5", "other.HDF5"):
                self._write_minimal_h5(root / name)
            matched = resolve_h5_files(str(root), "rec[12].h5")
            self.assertEqual(
                matched,
                sorted([str((root / "rec1.h5").resolve()), str((root / "rec2.H5").resolve())]),
            )
            self.assertEqual(
                resolve_h5_files(str(root), "*.hdf5"),
                [str((root / "other.HDF5").resolve())],
            )

    def test_repo_yaml_presets_resolve_to_repo_data_dir(self):
        import yaml
        from dispy.h5_auto import resolve_h5_config_paths

        repo_root = Path(__file__).resolve().parents[1]
        expected_data_root = (repo_root / "data").resolve()
        presets = [
            "example.yaml",
            "configs/hefei_24subarrays_ad.yaml",
            "configs/hefei_24subarrays_ls.yaml",
            "configs/hefei_full_day_96files.yaml",
            "configs/manual/hefei_public_15min.yaml",
        ]
        for rel in presets:
            cfg_path = repo_root / rel
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            cc = cfg["cc"]
            resolve_h5_config_paths(cc, cfg_path)
            resolved = Path(cc["data_path"]).resolve()
            self.assertEqual(resolved.parents[0] if resolved.name == "full_day_15min" else resolved.parent, expected_data_root, rel)

        full_day = yaml.safe_load((repo_root / "configs/hefei_full_day_96files.yaml").read_text(encoding="utf-8"))
        self.assertLessEqual(full_day["cc"]["files_num"], 4)

    def test_validate_h5_sampling_allow_short(self):
        metadata = {"samplerate": 200.0, "time_len": 60.0}
        self.assertEqual(validate_h5_sampling({}, metadata, 9000, allow_short=True), 200.0)
        self.assertEqual(
            validate_h5_sampling({"time_len": 4}, {"samplerate": 100.0, "time_len": 3.99}, 400, allow_short=True),
            100.0,
        )
        with self.assertRaises(ValueError):
            validate_h5_sampling({}, metadata, 0, allow_short=True)
        with self.assertRaises(ValueError):
            validate_h5_sampling({"time_len": 60.0}, metadata, 12001, allow_short=True)
        with self.assertRaises(ValueError):
            validate_h5_sampling({}, metadata, 12500, allow_short=True)
        with self.assertRaises(ValueError):
            validate_h5_sampling({"samplerate": 500e6}, metadata, 9000, allow_short=True)

    def test_cut_cal_data_zero_pads_short_h5_and_rejects_oversized_h5(self):
        rng = np.random.default_rng(self.SEED + 4)
        for fs, working_rate, short_idx in [
            (100.0, "", 1),
            (200.0, 100.0, 1),
            (100.0, "", 0),
        ]:
            with self.subTest(fs=fs, working_rate=working_rate, short_idx=short_idx), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data_dir = root / "h5_short"
                out_dir = root / "out_ncf"
                data_dir.mkdir(parents=True)
                out_dir.mkdir(parents=True)

                duration = 4.0
                nt = int(round(fs * duration))
                nt_short = int(round(0.75 * nt))
                nch = 8

                lengths = [nt, nt]
                lengths[short_idx] = nt_short
                for idx, n_samples in enumerate(lengths):
                    with h5py.File(data_dir / f"rec_{idx:02d}.h5", "w") as handle:
                        wf_data = rng.standard_normal((n_samples, nch)).astype(np.float32)
                        if idx == short_idx:
                            wf_data[:] = 3.5
                        wf = handle.create_dataset("Acquisition/Raw/RawData", data=wf_data)
                        wf.attrs["SamplingFrequency"] = fs
                        wf.attrs["SpatialSamplingInterval"] = 2.0
                        if idx == 0:
                            wf.attrs["StartTime"] = "2022-03-25T00:00:00Z"
                            end_sec = 3 if short_idx == 0 else 4
                            wf.attrs["EndTime"] = f"2022-03-25T00:00:0{end_sec}Z"

                def make_params():
                    return {
                        "datatype": "H5",
                        "data_path": str(data_dir),
                        "files_jug": "mul",
                        "shape": "*.h5",
                        "outputdir": str(out_dir),
                        "samplerate": None,
                        "samplerate_in_use": working_rate,
                        "time_len": duration,
                        "dr": None,
                        "delta": 1.0 / (working_rate or fs),
                        "cc_len": 2,
                        "time_step": 2,
                        "time_range": 1,
                        "step": 2,
                        "c_range": 4,
                        "freqmin": 2.0,
                        "freqmax": 20.0,
                        "freq_norm": "rma",
                        "smooth_N": 3,
                        "substack": True,
                        "whole_array": False,
                        "meta_flag": False,
                        "files_num": 2,
                        "STA": False,
                    }

                messages = []
                captured_data_all = []
                import dispy.utillis_new_gpu as ung
                orig_allstd = ung.allstd_global

                def spy_allstd(arr):
                    captured_data_all.append(arr.copy())
                    return orig_allstd(arr)

                with patch("dispy.utillis_new_gpu.get_memory", return_value=512), patch(
                    "dispy.utillis_new_gpu.allstd_global", side_effect=spy_allstd
                ):
                    ncf = cut_cal_data(make_params(), Mock(), Mock(), messages.append, Mock(), Mock(), lambda: True)

                self.assertEqual(ncf.ndim, 3)
                self.assertTrue(np.all(np.isfinite(ncf)))
                self.assertTrue(
                    any("zero-padded" in msg for msg in messages),
                    f"Expected zero-padded log message, got {messages}",
                )
                self.assertEqual(len(captured_data_all), 1)
                raw_batch = captured_data_all[0]
                eff_rate = float(working_rate or fs)
                expected_eff_samples = int(round(duration * eff_rate))
                short_eff_samples = int(round(0.75 * expected_eff_samples))
                tail_seg = raw_batch[:, short_idx * 2 + 1, :]
                if not working_rate:
                    self.assertTrue(np.all(tail_seg[:, : short_eff_samples - expected_eff_samples // 2] == 3.5))
                    self.assertTrue(np.all(tail_seg[:, short_eff_samples - expected_eff_samples // 2 :] == 0.0))
                else:
                    self.assertGreater(float(np.mean(tail_seg[:, :10])), 3.0)
                    self.assertLess(float(np.max(np.abs(tail_seg[:, -20:]))), 1e-2)

                with h5py.File(data_dir / "rec_01.h5", "w") as handle:
                    wf = handle.create_dataset(
                        "Acquisition/Raw/RawData",
                        data=rng.standard_normal((nt + 10, nch)).astype(np.float32),
                    )
                    wf.attrs["SamplingFrequency"] = fs
                    wf.attrs["SpatialSamplingInterval"] = 2.0

                with patch("dispy.utillis_new_gpu.get_memory", return_value=512), self.assertRaises(ValueError) as ctx:
                    cut_cal_data(make_params(), Mock(), Mock(), Mock(), Mock(), Mock(), lambda: True)
                self.assertIn("rec_01.h5", str(ctx.exception))
                self.assertIn("waveform samples", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
