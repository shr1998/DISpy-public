"""Report DISpy's recognized waveform fields without loading the waveform."""

import argparse
import json
import sys
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dispy.h5_auto import find_data_struct, read_h5_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--dataset", help="Explicit waveform dataset path")
    args = parser.parse_args()
    try:
        with h5py.File(args.file, "r") as handle:
            path = args.dataset or find_data_struct(handle)
            if not path or path not in handle or not isinstance(handle[path], h5py.Dataset):
                parser.error("No waveform dataset found. Check the HDF5 path or specify --dataset.")
            dataset = handle[path]
            if dataset.ndim != 2:
                parser.error("DISpy expects a two-dimensional time-by-channel waveform dataset.")
            result = read_h5_params(handle, path)
            result["waveform_shape"] = dataset.shape
    except OSError as exc:
        parser.error(str(exc))
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
