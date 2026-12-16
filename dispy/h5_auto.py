# -*- coding: utf-8 -*-
"""Helpers for robust HDF5 data and parameter discovery.

The project historically assumed Silixa-like paths such as
``Acquisition/Raw[0]/RawData``.  These helpers keep that format working while
also scanning arbitrary H5 files for equivalent datasets and attributes.
"""

from __future__ import annotations

import re
import os
import datetime as _datetime
from contextlib import nullcontext
from glob import glob as glob_module_glob, has_magic
from pathlib import Path
from typing import Any

import h5py
import numpy as np

try:
    import obspy
except Exception:  # pragma: no cover - obspy is available in the app env.
    obspy = None


DATASET_NAME_HINTS = (
    "rawdata",
    "raw_data",
    "data",
    "strain",
    "das",
    "trace",
    "traces",
)

NON_WAVEFORM_NAME_HINTS = (
    "mask",
    "meta",
    "header",
    "coord",
    "coords",
    "index",
    "calib",
    "table",
    "flag",
    "quality",
    "info",
    "time",
)

PARAM_KEYWORDS = {
    "samplerate": (
        "outputdatarate",
        "samplerate",
        "sample_rate",
        "samplingrate",
        "sampling_rate",
        "samplingfrequency",
        "sampling_frequency",
        "waveform_sampling_rate",
        "data_sampling_rate",
        "sample_frequency",
        "fs",
    ),
    "dr": (
        "spatialsamplinginterval",
        "spatial_sampling_interval",
        "channelspacing",
        "channel_spacing",
        "receiverinterval",
        "receiver_interval",
        "spatial_resolution",
        "channel_interval",
        "dx",
        "dr",
    ),
    "starttime": (
        "partstarttime",
        "starttime",
        "start_time",
        "begintime",
        "begin_time",
        "gpstimestamp",
    ),
    "endtime": (
        "partendtime",
        "endtime",
        "end_time",
        "stoptime",
        "stop_time",
    ),
}


def _decode_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode(errors="ignore")
    if isinstance(value, np.bytes_):
        return bytes(value).decode(errors="ignore")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _decode_value(value.item())
        return [_decode_value(v) for v in value.tolist()]
    return value


_QUANTITY = re.compile(
    r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z]*)\s*"
)
_RATE_UNITS = {"hz": 1, "khz": 1_000, "mhz": 1_000_000}
_DISTANCE_UNITS = {"m": 1, "cm": 0.01, "mm": 0.001, "km": 1_000}
# Automatic inference limits for this application, not instrument specifications.
_RATE_RANGE = (0.001, 100_000)
_SPACING_RANGE = (0.001, 1_000)


def _quantity(value, name_unit, units, default_unit, bounds):
    if isinstance(value, (bool, np.bool_)):
        return None
    match = _QUANTITY.fullmatch(str(value))
    if not match:
        return None
    number, value_unit = match.groups()
    value_unit = value_unit.lower()
    if name_unit and value_unit and name_unit != value_unit:
        return None
    factor = units.get(value_unit or name_unit or default_unit)
    result = float(number) * factor if factor is not None else None
    return result if result is not None and bounds[0] <= result <= bounds[1] else None


def _timestamp(value, _unit):
    # Bare numeric timestamps do not identify their epoch or unit.
    if not isinstance(value, str):
        return None
    try:
        try:
            parsed = _datetime.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            parsed = _datetime.datetime.strptime(value.strip(), "%Y%m%d%H%M%S")
        if not 1980 <= parsed.year <= 2100:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_datetime.timezone.utc)
        return obspy.UTCDateTime(parsed) if obspy is not None else parsed
    except (ValueError, OverflowError):
        return None


def scan_h5(file_or_path):
    """Return dataset and attribute metadata for an open file or path."""
    close_after = False
    if isinstance(file_or_path, (str, bytes, os.PathLike)):
        h5 = h5py.File(file_or_path, "r")
        close_after = True
    else:
        h5 = file_or_path

    datasets = {}
    attrs = {}
    try:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets[obj.name.lstrip("/")] = {
                    "shape": tuple(obj.shape),
                    "ndim": int(obj.ndim),
                    "dtype": str(obj.dtype),
                    "size": int(np.prod(obj.shape)) if obj.shape else 1,
                }
            if hasattr(obj, "attrs"):
                for attr_name, attr_value in obj.attrs.items():
                    attrs[f"{obj.name.lstrip('/')}@{attr_name}"] = _decode_value(attr_value)

        h5.visititems(visitor)
        for attr_name, attr_value in h5.attrs.items():
            attrs[f"/@{attr_name}"] = _decode_value(attr_value)
    finally:
        if close_after:
            h5.close()
    return datasets, attrs


def _is_valid_2d_waveform_dataset(obj) -> bool:
    return (
        isinstance(obj, h5py.Dataset)
        and obj.ndim == 2
        and obj.dtype.kind in "iuf"
        and 0 not in obj.shape
    )


def _first_configured(*values):
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def find_data_struct(file_or_path, preferred=None):
    """Find the most likely numeric signal dataset path in an H5 file."""
    close_after = False
    if isinstance(file_or_path, (str, bytes, os.PathLike)):
        h5 = h5py.File(file_or_path, "r")
        close_after = True
    else:
        h5 = file_or_path

    try:
        if preferred is not None:
            pref = str(preferred).strip().lstrip("/")
            if pref and pref in h5 and isinstance(h5[pref], h5py.Dataset):
                return pref

        classic = "Acquisition/Raw[0]/RawData"
        if classic in h5 and _is_valid_2d_waveform_dataset(h5[classic]):
            return classic

        candidates = []

        def visitor(name, obj):
            if not _is_valid_2d_waveform_dataset(obj):
                return
            size = int(obj.shape[0]) * int(obj.shape[1])
            is_matrix = 1 if (obj.shape[0] >= 2 and obj.shape[1] >= 2) else 0
            leaf_lower = name.rsplit("/", 1)[-1].lower()
            clean_name = name.lower().replace("/", "")
            is_aux = any(bad in leaf_lower for bad in NON_WAVEFORM_NAME_HINTS)
            has_hint = 1 if (not is_aux and any(hint in clean_name for hint in DATASET_NAME_HINTS)) else 0
            candidates.append({
                "name": name,
                "size": size,
                "is_matrix": is_matrix,
                "has_hint": has_hint,
            })

        h5.visititems(visitor)
        if not candidates:
            return None
        matrix_sizes = [c["size"] for c in candidates if c["is_matrix"]]
        max_size = max(matrix_sizes) if matrix_sizes else max(c["size"] for c in candidates)
        candidates.sort(
            key=lambda c: (
                -c["is_matrix"],
                -(c["has_hint"] if c["size"] >= max_size * 0.1 else 0),
                -c["size"],
                c["name"],
            )
        )
        return candidates[0]["name"]
    finally:
        if close_after:
            h5.close()


_H5_SUFFIX_GLOB_RE = re.compile(r"\.(h5|hdf5)$", re.IGNORECASE)


def _case_insensitive_h5_glob(pattern: str) -> str:
    """Rewrite a trailing .h5/.hdf5 glob suffix into a case-insensitive glob class."""
    def _repl(match: re.Match[str]) -> str:
        ext = match.group(1).lower()
        return ".[hH]5" if ext == "h5" else ".[hH][dD][fF]5"

    return _H5_SUFFIX_GLOB_RE.sub(_repl, pattern)


def resolve_h5_files(data_path, pattern=None):
    """Resolve a literal HDF5 file, a directory, or a filename pattern."""
    if not data_path:
        raise FileNotFoundError("Specify an HDF5 file or data directory.")
    raw_path = str(data_path).strip()
    if not raw_path:
        raise FileNotFoundError("Specify an HDF5 file or data directory.")
    clean_pattern = str(pattern).strip() if pattern is not None and str(pattern).strip() else None
    path = Path(raw_path).expanduser()
    suffixes = {".h5", ".hdf5"}
    if path.is_file():
        candidates = [path]
    elif path.is_dir():
        rel_pat = clean_pattern.lstrip("/\\") or "*" if clean_pattern else "*"
        candidates = path.glob(_case_insensitive_h5_glob(rel_pat))
    else:
        parent_dir = None
        for parent in path.parents:
            if parent.is_dir():
                parent_dir = parent
                break
        if parent_dir is not None:
            rel_tail = path.relative_to(parent_dir).as_posix()
            if has_magic(rel_tail):
                candidates = parent_dir.glob(_case_insensitive_h5_glob(rel_tail))
            elif has_magic(raw_path):
                candidates = [
                    Path(p)
                    for p in sorted(glob_module_glob(_case_insensitive_h5_glob(raw_path), recursive=True))
                ]
            else:
                candidates = []
        elif has_magic(raw_path):
            candidates = [
                Path(p)
                for p in sorted(glob_module_glob(_case_insensitive_h5_glob(raw_path), recursive=True))
            ]
        else:
            candidates = []
    matches = sorted({str(p.resolve()) for p in candidates
                      if p.is_file() and p.suffix.lower() in suffixes})
    if not matches:
        raise FileNotFoundError(f"No HDF5 files matched {str(path)!r} (pattern={clean_pattern!r})")
    return matches


def resolve_h5_config_paths(params, config_path):
    """Resolve HDF5 inputs relative to the YAML location."""
    if str(params.get("datatype", "")).lower() not in {"h5", "hdf5"}:
        return
    base = Path(config_path).resolve().parent
    for key in ("data_path", "example_path"):
        val = params.get(key)
        if isinstance(val, str):
            val = val.strip()
        if val:
            params[key] = str(base / Path(val).expanduser())


def migrate_cc_channel_params(params):
    """Hide retired YAML/CCF fields while preserving their channel numbers."""
    params = dict(params)
    columns = params.pop('read_channel_range', None)
    origin = params.pop('channel_origin', None)
    if origin is None and columns is not None:
        origin = columns[0]
    if origin is not None:
        for key in ('b_ch', 'e_ch'):
            if key in params:
                params[key] = int(params[key]) + int(origin)
    return params


def _normalized_name(name):
    return re.sub(r"[ _-]", "", name.lower())


def _resolve_attribute(attrs, data_struct, field, parse, units=()):
    aliases = {_normalized_name(key) for key in PARAM_KEYWORDS[field]}
    scope = str(data_struct or "").strip("/")
    candidates = []
    for key, value in attrs.items():
        owner, _, name = key.rpartition("@")
        owner = owner.strip("/")
        if owner and scope != owner and not scope.startswith(owner + "/"):
            continue
        unit = ""
        if _normalized_name(name) not in aliases:
            suffix = re.fullmatch(r"(.*?)(?:\[([A-Za-z]+)\]|\(([A-Za-z]+)\)|[_ ]([A-Za-z]+))", name)
            if not suffix:
                continue
            unit = next(part.lower() for part in suffix.groups()[1:] if part)
            if _normalized_name(suffix[1]) not in aliases or unit not in units:
                continue
        candidates.append((parse(value, unit), key))
    if not candidates:
        return None, None, "missing"
    valid = [(value, key) for value, key in candidates if value is not None]
    if not valid:
        return None, None, "invalid"
    value, key = valid[0]
    if isinstance(value, (int, float)):
        same = lambda other: np.isclose(value, other, rtol=1e-6, atol=0)
    else:
        same = lambda other: value == other
    if any(not same(other) for other, _ in valid[1:]):
        return None, None, "conflicting"
    key = max((source for _, source in valid), key=lambda source: len(source.rpartition("@")[0]))
    return value, key, "ignored invalid candidates" if len(valid) != len(candidates) else None


def validate_h5_sampling(params, metadata, time_samples, allow_short=False):
    """Validate the configured rate before allocating processing buffers."""
    try:
        raw_rate = _first_configured(params.get("samplerate"), metadata.get("samplerate"))
        rate = float(raw_rate)
    except (TypeError, ValueError):
        raise ValueError(metadata.get("samplerate_warning", "Specify samplerate in Hz.")) from None
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("samplerate must be a positive finite value in Hz.")
    if allow_short and time_samples <= 0:
        raise ValueError("HDF5 waveform dataset contains no time samples.")
    observed = metadata.get("samplerate")
    if observed is not None and not np.isclose(rate, observed, rtol=1e-6, atol=0):
        raise ValueError(f"Configured samplerate {rate:g} Hz disagrees with HDF5 metadata {observed:g} Hz.")
    for is_configured, duration in ((True, params.get("time_len")), (False, metadata.get("time_len"))):
        if duration is None or (isinstance(duration, str) and not duration.strip()):
            continue
        seconds = _quantity(duration, "", {"s": 1}, "s", (1e-9, float("inf")))
        if seconds is None or not np.isfinite(seconds):
            raise ValueError("time_len must be a positive finite value in seconds.")
        expected = rate * seconds
        if allow_short:
            upper = round(expected) if is_configured else expected + max(1, expected * 0.01)
            valid = 0 < time_samples <= upper
        else:
            valid = _matches_sample_count(rate, seconds, time_samples)
        if not valid:
            raise ValueError(
                f"samplerate {rate:g} Hz and duration {duration} s do not match "
                f"the {time_samples} waveform samples in the HDF5 file."
            )
    return rate


def _matches_sample_count(rate, seconds, time_samples):
    return abs(rate * seconds - time_samples) <= max(1, time_samples * 0.01)


def _waveform_sample_clock(file_or_path, data_struct, shape):
    if not data_struct or len(shape) != 2 or shape[0] < 3:
        return None
    name = data_struct.strip("/") + "Time"
    owns_file = isinstance(file_or_path, (str, bytes, os.PathLike))
    with (h5py.File(file_or_path, "r") if owns_file else nullcontext(file_or_path)) as handle:
        clock = handle.get(name)
        if not isinstance(clock, h5py.Dataset) or clock.shape != (shape[0],) or clock.dtype.kind not in "iu":
            return None
        first, second = map(int, clock[:2])
        last = int(clock[-1])
        step = second - first
        if step <= 0 or last - first != (shape[0] - 1) * step or last > np.iinfo(np.int64).max:
            return None
        rates = [scale / step for scale in (1, 1_000, 1_000_000, 1_000_000_000)
                 if 315532800 <= first / scale <= last / scale <= 4133980800
                 and _RATE_RANGE[0] <= scale / step <= _RATE_RANGE[1]]
        if len(rates) != 1:
            return None
        previous = first
        for start in range(1, shape[0], 65536):
            ticks = np.asarray(clock[start:start + 65536], dtype=np.int64)
            if int(ticks[0]) - previous != step or not np.all(np.diff(ticks) == step):
                return None
            previous = int(ticks[-1])
    return rates[0], name


def validate_h5_spacing(params, metadata):
    raw_spacing = _first_configured(params.get("dr"), metadata.get("dr"))
    spacing = _quantity(raw_spacing, "", {"m": 1}, "m", _SPACING_RANGE)
    if spacing is None:
        raise ValueError(metadata.get("dr_warning", "Specify a valid positive channel spacing (dr) in meters."))
    observed = metadata.get("dr")
    if observed is not None and not np.isclose(spacing, observed, rtol=1e-6, atol=0):
        raise ValueError(f"Configured channel spacing {spacing:g} m disagrees with HDF5 metadata {observed:g} m.")
    return spacing


def read_h5_params(file_or_path, data_struct=None):
    """Auto-read common acquisition parameters from H5 attributes."""
    datasets, attrs = scan_h5(file_or_path)
    params = {}

    if data_struct is None:
        data_struct = find_data_struct(file_or_path)
    if data_struct is not None:
        params["data_struct"] = str(data_struct).lstrip("/")

    def resolve(field, parse, units=()):
        value, source, issue = _resolve_attribute(attrs, data_struct, field, parse, units)
        if value is not None:
            params[field] = value
            params[f"{field}_source"] = source
        if issue and (issue != "missing" or field == "samplerate"):
            detail = {"missing": "No waveform sampling rate found; specify samplerate in Hz.",
                      "invalid": f"Invalid HDF5 {field} metadata.",
                      "conflicting": f"Conflicting HDF5 {field} metadata.",
                      "ignored invalid candidates": f"Ignored invalid HDF5 {field} fields."}
            params[f"{field}_warning"] = detail[issue]

    resolve("starttime", _timestamp)
    resolve("endtime", _timestamp)
    if "starttime" in params and "endtime" in params:
        try:
            time_len = params["endtime"] - params["starttime"]
            if hasattr(time_len, "total_seconds"):
                time_len = time_len.total_seconds()
            if time_len > 0 and np.isfinite(time_len):
                params["time_len"] = time_len
            else:
                params["time_len_warning"] = "HDF5 endtime must follow starttime."
        except Exception:
            pass

    shape = datasets.get(params.get("data_struct"), {}).get("shape", ())
    clock = _waveform_sample_clock(file_or_path, data_struct, shape)
    if clock:
        clock_rate, clock_source = clock
        clock_duration = shape[0] / clock_rate
        if "time_len_warning" in params or (
            "time_len" in params and not _matches_sample_count(clock_rate, params["time_len"], shape[0])
        ):
            params["time_len_warning"] = "HDF5 header times disagree with the waveform sample clock; using the sample clock duration."
        params["time_len"] = clock_duration
        params["time_len_source"] = clock_source

    def parse_rate(value, unit):
        rate = _quantity(value, unit, _RATE_UNITS, "hz", _RATE_RANGE)
        if clock and rate is not None and not np.isclose(rate, clock_rate, rtol=1e-6, atol=0):
            return None
        if rate is not None and len(shape) == 2 and "time_len" in params:
            if not _matches_sample_count(rate, params["time_len"], shape[0]):
                return None
        return rate

    resolve("samplerate", parse_rate, _RATE_UNITS)
    if clock and "samplerate" not in params:
        params["samplerate"] = clock_rate
        params["samplerate_source"] = clock_source
    resolve("dr", lambda v, u: _quantity(v, u, _DISTANCE_UNITS, "m", _SPACING_RANGE), _DISTANCE_UNITS)
    if "samplerate" in params:
        params["delta"] = 1.0 / params["samplerate"]

    return params


def read_h5_data(cur_file, data_struct=None, transpose=True):
    """Read signal data using an explicit or auto-detected dataset path."""
    with h5py.File(cur_file, "r") as h5:
        data_struct = find_data_struct(h5, preferred=data_struct)
        if data_struct is None:
            raise KeyError(f"No suitable numeric 2D dataset found in {cur_file}")
        data = np.asarray(h5[data_struct][:])
    if transpose and data.ndim == 2:
        data = data.transpose()
    return data, data_struct


def read_data_compat(cur_file, data_struct=None, para=False, data_temp=True, transpose=True):
    """Compatibility wrapper for existing read_data signatures."""
    data = None
    resolved_struct = data_struct
    if data_temp:
        data, resolved_struct = read_h5_data(cur_file, data_struct=data_struct, transpose=transpose)
    elif data_struct is None:
        resolved_struct = find_data_struct(cur_file)

    if para:
        params = read_h5_params(cur_file, data_struct=resolved_struct)
        if data_temp:
            return data, params
        return params
    return data
