"""Display units for configuration parameters; values are never converted here."""

_GEOMETRY = {"dr": "m", "step": "channels", "c_range": "channels",
             "channel_origin": "channel index", "channel_spacing_m": "m",
             "source_step_channels": "channels", "c_range_channels": "channels"}
_SAMPLING = {"samplerate": "Hz", "samplerate_in_use": "Hz", "samplerate_in_use_hz": "Hz",
             "dt": "s", "delta": "s", "delta_s": "s"}
_WINDOWS = {"cc_len": "s", "time_range": "s", "cutpoint": "s"}
_DISPERSION_LIMITS = {"fmin": "Hz", "fmax": "Hz", "vmin": "m/s", "vmax": "m/s"}

PARAMETER_UNITS = {
    "cc": {
        **_GEOMETRY, **_SAMPLING, **_WINDOWS,
        "time_len": "s", "time_step": "s", "freqmin": "Hz", "freqmax": "Hz",
        "smooth_N": "FFT bins", "b_ch": "channel index", "e_ch": "channel index",
        "read_channel_range": "channel index", "files_num": "files",
    },
    "disp": {
        **_GEOMETRY, **_SAMPLING, **_WINDOWS, **_DISPERSION_LIMITS,
        "df": "Hz", "dv": "m/s", "range": "channel index",
    },
    "inv_para": {
        **_DISPERSION_LIMITS,
        "init_model_depth": "m", "step": "channels", "vsrange": "ratio",
        "retry_nstart_factor": "ratio", "retry_vsrange_expand": "ratio",
        "retry_thickness_expand": "ratio",
    },
}
