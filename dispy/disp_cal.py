# -*- coding: utf-8 -*-
# @Time : 2024/4/17 10:58
# @Author : haoran song
# @Site : 
# @File : disp_cal.py
# @Software: PyCharm
import math

import numpy as np
try:
    from numba import cuda
    HAS_NUMBA_CUDA = True
except Exception:
    cuda = None
    HAS_NUMBA_CUDA = False

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

from scipy import fft
import matplotlib.pyplot as plt
from scipy.fft import fftfreq, rfftfreq
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import butter, filtfilt
from scipy.special import hankel1, j0
# import ccfj


def _ensure_cc_cube(cc_data):
    """Return CCF data as (source, receiver, time), preserving one source."""
    cc = np.asarray(cc_data).squeeze()
    if cc.ndim == 2:
        cc = cc[np.newaxis, ...]
    if cc.ndim != 3:
        raise ValueError(
            f"CCF data must have shape (source, receiver, time), got {cc.shape}"
        )
    return cc


def _finite_parameter(params, name, unit):
    value = params.get(name)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"disp.{name}={value!r}: enter a finite number in {unit}.")
    return number


def _lag_window(params, n_samples, *, use_cc_len=True):
    dt = _finite_parameter(params, 'dt', 'seconds')
    if dt <= 0:
        raise ValueError(f"disp.dt={dt:g} s must be positive. Check the CCF sampling interval.")

    center = n_samples // 2
    if use_cc_len:
        cc_len = _finite_parameter(params, 'cc_len', 'seconds')
        if cc_len <= 0 or abs(cc_len - n_samples * dt) > 1.000001 * dt:
            raise ValueError(
                f"disp.cc_len={cc_len:g} s does not match the loaded CCF: "
                f"{n_samples} lag samples at disp.dt={dt:g} s span {n_samples * dt:g} s. "
                "Check cc_len and dt in the CCF metadata."
            )
        center = math.floor(cc_len / (2 * dt) + 1e-9)

    available = min(center, n_samples - center)
    limit = available * dt
    time_range = _finite_parameter(params, 'time_range', 'seconds')
    if time_range > limit and not math.isclose(time_range, limit, rel_tol=1e-12):
        raise ValueError(
            f"disp.time_range={time_range:g} s exceeds the available one-sided lag "
            f"of {limit:g} s ({n_samples} lag samples, disp.dt={dt:g} s). "
            f"Set dispersion time_range to {limit:g} s or less."
        )
    requested = math.floor(time_range / dt + 1e-9) if use_cc_len else round(time_range / dt)
    side_samples = min(available, requested)
    if side_samples < 4:
        raise ValueError(
            f"disp.time_range={time_range:g} s is too short at disp.dt={dt:g} s. "
            f"Use at least 4 lag samples ({4 * dt:g} s per side)."
        )
    return dt, center, side_samples


def _frequency_bounds(params, dt):
    fmin = _finite_parameter(params, 'fmin', 'Hz')
    fmax = _finite_parameter(params, 'fmax', 'Hz')
    nyquist = 0.5 / dt
    if not 0 <= fmin < fmax <= nyquist:
        raise ValueError(
            f"disp.fmin={fmin:g} Hz and disp.fmax={fmax:g} Hz are invalid at disp.dt={dt:g} s. "
            f"Use 0 <= fmin < fmax <= {nyquist:g} Hz (Nyquist)."
        )
    return fmin, fmax


def butter_lowpass(cutoff, fs, order=5):
    """
    参数：
        cutoff : 截止频率（Hz）
        fs     : 采样频率（Hz）
        order  : 滤波器阶数（默认5阶）
    """
    nyq = 0.5 * fs          # 奈奎斯特频率
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def time_to_freq(ncfst, channels, step=1, do_ifftshift=True):
    cc = ncfst[channels[0]:channels[1], :].copy()
    cc = cc[::step, :]
    n_rows, n_time_points = cc.shape

    n_cols_freq = n_time_points // 2 + 1
    freq_matrix = np.zeros((n_rows, n_cols_freq), dtype=complex)


    for i in range(n_rows):
        row = cc[i, :]
        if do_ifftshift:
            row = np.fft.ifftshift(row)
        freq_matrix[i, :] = np.fft.rfft(row)

    return freq_matrix


def lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = filtfilt(b, a, data)
    return y


def fk_filter(data_filter, dt, dx, w=0.5, show=True, freq_window=1):
    d = data_filter
    n = len(d[0])
    # m为空间方向的采样点数，m增大可以让FK谱光滑一点，以达到插值效果。
    m = len(d[:, 0])
    D = np.zeros((m, n))
    D[:len(d[:, 0])] = d
    # 时间采样率。
    fs = 1 / dt
    # 空间采样率
    xs = 1 / dx
    # 频率 (赫兹)。
    f = np.arange(-n // 2, n // 2) * fs / (n - 1)
    # 波数 (每米)。
    k = 2 * np.pi * np.arange(-m // 2, m // 2) * xs / (m - 1)
    # 二维FFT。
    fk = np.fft.fft2(D)
    mask = np.ones(fk.shape)
    h = len(mask)
    l = len(mask[1])
    temp = (w * h / 2) / l
    for i in range(len(mask[0])):
        # mask[max(int(h / 2), int(round(h / 2 - i * temp))):max(int(h / 2 + 1), int(round(h / 2 + i * temp))), i] = 0
        if i > len(mask[0]) / 2:
            mask[0:max(0, int(round((l - i) * temp))), l - i - 1] = 0
            mask[max(0, int(round(h - (l - i) * temp))):h, l - i - 1] = 0
        else:
            mask[0:max(0, int(round(abs((l - i) * temp - temp * l)))), l - i - 1] = 0
            mask[max(0, int(round(h - abs((l - i) * temp - temp * l)))):h, l - i - 1] = 0
    fk = fk * mask
    if show:
        freq_window = freq_window/dt
        fk_1 = fk.copy()
        pmin = -10
        fs = 1 / dt
        lf = len(f)
        P = abs(np.fft.fftshift(fk_1))
        P /= P.max()
        P = 10 * np.log10(P)
        P2 = abs(fk)
        P2 /= P2.max()
        # P2 = 10 * np.log10(P2)
        plt.pcolormesh(k, f[int(lf / 2):int(lf / 2 + freq_window)],
                       P[:, int(lf / 2):int(lf / 2 + freq_window)].T, cmap='viridis', vmin=pmin, vmax=0)
        plt.xlabel('Wavenumber')
        plt.ylabel('Frequancy(Hz)')
        plt.title('F-K')
        plt.show()
    PP = np.fft.ifft2(fk)
    return PP.real


def _cuda_jit_or_noop(*args, **kwargs):
    if HAS_NUMBA_CUDA and cuda is not None:
        return cuda.jit(*args, **kwargs)
    def decorator(fn):
        return fn
    return decorator


@_cuda_jit_or_noop
def Phase_cal(f_ind, nx, x, rec_fft_n, E, fmin_ind, f, v, dx=8.18):
    i, j = cuda.grid(2)
    offset = 0
    if i < E.shape[0] and j < E.shape[1]:
        f_ind[i, j] = fmin_ind + j
        for k in range(nx):
            x[i, j] = offset + k * dx
            E[i, j] = E[i, j] + math.e ** (1j * 2 * math.pi * f[f_ind[i, j]] * x[i, j] / v[i]) * rec_fft_n[
                k, f_ind[i, j]]

@_cuda_jit_or_noop
def Phase_cal(f_ind, nx, x_dev, rec_fft_n, E_dev, fmin_ind, f_dev, v_dev, dx):
    i, j = cuda.grid(2)
    # E_dev shape: (lv, lf)
    if i < E_dev.shape[0] and j < E_dev.shape[1]:
        fi = fmin_ind + j
        f_ind[i, j] = fi
        # accumulate real and imag separately
        sum_re = 0.0
        sum_im = 0.0
        for k in range(nx):
            xpos = k * dx
            x_dev[i, j] = xpos
            theta = 2.0 * math.pi * f_dev[fi] * xpos / v_dev[i]
            c = math.cos(theta)
            s = math.sin(theta)
            val = rec_fft_n[k, fi]
            val_re = val.real
            val_im = val.imag
            prod_re = c * val_re - s * val_im
            prod_im = c * val_im + s * val_re
            sum_re += prod_re
            sum_im += prod_im
        E_dev[i, j] = complex(sum_re, sum_im)


def _cupy_cuda_ready():
    if not HAS_CUPY or cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _phase_shift_stack(rec_fft_n, f, fmin_ind, fmax_ind, v, dr, use_gpu=None):
    """Compute complex phase-shift stack E(v, f) via CuPy GPU or NumPy CPU fallback."""
    f_band = np.asarray(f[fmin_ind:fmax_ind], dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    x_arr = np.arange(rec_fft_n.shape[0], dtype=np.float64) * float(dr)
    spec_band = np.asarray(rec_fft_n[:, fmin_ind:fmax_ind], dtype=np.complex128)

    allow_gpu = _cupy_cuda_ready() if use_gpu is None else (bool(use_gpu) and _cupy_cuda_ready())
    if allow_gpu:
        try:
            f_g = cp.asarray(f_band)
            v_g = cp.asarray(v_arr)
            x_g = cp.asarray(x_arr)
            spec_g = cp.asarray(spec_band)
            lv = int(v_g.size)
            lf = int(f_g.size)
            E_g = cp.empty((lv, lf), dtype=cp.complex128)
            block = 32
            for v0 in range(0, lv, block):
                v1 = min(v0 + block, lv)
                theta = 2.0 * cp.pi * (x_g[None, :, None] / v_g[v0:v1, None, None]) * f_g[None, None, :]
                E_g[v0:v1] = cp.sum(cp.exp(1j * theta) * spec_g[None, :, :], axis=1)
            return cp.asnumpy(E_g)
        except Exception:
            pass

    E_cpu = np.empty((len(v_arr), len(f_band)), dtype=np.complex128)
    block = 32
    for v0 in range(0, len(v_arr), block):
        v1 = min(v0 + block, len(v_arr))
        theta = 2.0 * np.pi * (x_arr[None, :, None] / v_arr[v0:v1, None, None]) * f_band[None, None, :]
        E_cpu[v0:v1] = np.sum(np.exp(1j * theta) * spec_band[None, :, :], axis=1)
    return E_cpu


def cal(params, cc_t, callback_func, callback_plotdata, callback_str1, use_gpu=None):
    cc_t = _ensure_cc_cube(cc_t)
    dt, len_t, side_samples = _lag_window(params, cc_t.shape[-1])
    fmin, fmax = _frequency_bounds(params, dt)
    start_sta = max(0, int(np.ceil(params['range'][0] / params['step'])))
    end_sta = min(int(np.floor(params['range'][1] / params['step'])), cc_t.shape[0])
    if end_sta <= start_sta:
        raise ValueError(
            f"Station range {params['range']} with step={params['step']} yields no valid stations "
            f"for cc_data with {cc_t.shape[0]} source gather(s)."
        )
    cc = cc_t[:, 1:, :]
    # files.sort(key=lambda files: files.split('_')[-1])
    vmax = float(params['vmax'])
    vmin = float(params['vmin'])
    dv = float(params['dv'])
    if vmin <= 0 or dv <= 0 or vmax < vmin:
        raise ValueError("Velocity range and increment (vmin, vmax, dv) must be positive with vmax >= vmin.")
    v = np.arange(vmax, vmin - 1e-9 * dv, -dv, dtype=np.float64)
    v = v[v > 0]
    if v.size == 0:
        raise ValueError("The velocity range must contain positive values.")
    dr = params['dr']
    E_all = []
    f = np.fft.rfftfreq(side_samples, dt)
    freq_indices = np.flatnonzero((f > 0) & (f >= fmin) & (f <= fmax))
    if freq_indices.size == 0:
        raise ValueError(
            f"No usable FFT bins for disp.fmin={fmin:g} Hz and disp.fmax={fmax:g} Hz "
            f"at disp.time_range={float(params['time_range']):g} s "
            f"(frequency spacing {1 / (dt * side_samples):g} Hz). "
            "Widen the frequency band or increase time_range within the available lag."
        )
    fmin_ind = int(freq_indices[0])
    fmax_ind = int(freq_indices[-1]) + 1
    freq = f[fmin_ind:fmax_ind]
    for i in range(0, end_sta-start_sta):
        source_index = i + start_sta
        callback_str1('Calculating disp')
        callback_func(source_index)
        seisdata_full = np.zeros((cc.shape[1], cc.shape[-1]))
        for i_sta in range(cc.shape[1]):
            # Preserve the preprocessing used for the article results: the
            # first c_range traces are normalized independently before the
            # phase-shift stack.  Using traces 1..c_range and retaining their
            # raw amplitudes noticeably smears the dispersion ridges.
            seisdata_full[i_sta, :] = cc_t[source_index, i_sta, :]
            trace_max = np.max(np.abs(seisdata_full[i_sta]))
            if trace_max > np.finfo(float).eps:
                seisdata_full[i_sta] /= trace_max
        # # seisdata_full[i_sta, int(time_len * sampling) - 4:int(time_len * sampling) + 4] = 0
        #     if len(params['cutpoint']) > 1:
        #         seisdata_full[i_sta,
        #         min(int((len_t + (params['cutpoint'][1][i_sta]) / dt)), seisdata_full.shape[-1]):] = 0
        #         seisdata_full[i_sta,
        #         :max(int((len_t + (params['cutpoint'][0][i_sta]) / dt)), 0)] = 0
        part = str(params.get('Part', 'causal')).strip().lower()
        if part == 'causal':
            seisdata = seisdata_full[:, len_t:len_t + side_samples]
        elif part in ('noncausal', 'acausal'):
            neg_start = max(0, len_t - side_samples + 1)
            seisdata = seisdata_full[:, neg_start:len_t + 1][:, ::-1]
        elif part in ('both', 'symmetric'):
            pos = seisdata_full[:, len_t:len_t + side_samples]
            neg_start = max(0, len_t - side_samples + 1)
            neg = seisdata_full[:, neg_start:len_t + 1][:, ::-1]
            n_min = min(pos.shape[1], neg.shape[1])
            seisdata = 0.5 * (pos[:, :n_min] + neg[:, :n_min])
        else:
            raise ValueError(
                f"Unsupported dispersion 'Part'={params.get('Part')!r}; expected 'causal', 'noncausal', or 'both'."
            )
        # seisdata[i_sta, :32] = 0
        seisdata = np.ascontiguousarray(seisdata)
        n_cc = seisdata
        # cc = cc.normalize()
        # plt.title('NCF_%s' %files[i].split('/')[-1] )
        [nx, nt] = n_cc.shape
        rec_fft = np.zeros((nx, nt), dtype=complex)
        for j in range(nx):
            rec_fft[j, :] = fft.fft(n_cc[j, :], nt, 0)
        rec_fft_amp = abs(rec_fft)
        rec_fft_n = np.divide(
            rec_fft,
            rec_fft_amp,
            out=np.zeros_like(rec_fft),
            where=rec_fft_amp > np.finfo(float).eps,
        )
        E = _phase_shift_stack(rec_fft_n, f, fmin_ind, fmax_ind, v, dr, use_gpu=use_gpu)
        col_max = np.max(np.abs(E), axis=0, keepdims=True)
        col_max = np.where(col_max > np.finfo(float).eps, col_max, 1.0)
        E = np.abs(E) / col_max
        extent = [float(freq[0]), float(freq[-1]), float(v[-1]), float(v[0])]
        # callback_plotdata(E)
        E_all.append(E.real[::-1, :])
        # sor_name = files[i].split('S')[1]
        # plt.figure()
        # plt.imshow(np.real(E), extent=extent, aspect='auto', interpolation='bicubic', cmap='jet')
        # # 去掉坐标轴和边框
        # plt.axis('off')  # 去掉坐标轴
        # # 调整图像的边缘和边距
        # plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        # # 显示图像
        # plt.show()

    callback_plotdata([np.array(E_all), extent])


def _normalize_traces(gather):
    """Normalize each trace in a gather by its peak absolute amplitude."""
    arr = np.asarray(gather, dtype=np.float64)
    scale = np.max(np.abs(arr), axis=-1, keepdims=True)
    return np.divide(arr, scale, out=np.zeros_like(arr), where=scale > np.finfo(float).eps)


def _select_dispersion_branch(source, center, side_samples, part):
    """Extract causal, noncausal, or symmetric NCF lag gather."""
    normalized = str(part or 'causal').strip().lower()
    if normalized == 'causal':
        branch = source[:, center:center + side_samples]
    elif normalized in ('noncausal', 'acausal'):
        neg_start = max(0, center - side_samples + 1)
        branch = source[:, neg_start:center + 1][:, ::-1]
    elif normalized in ('both', 'symmetric'):
        pos = source[:, center:center + side_samples]
        neg_start = max(0, center - side_samples + 1)
        neg = source[:, neg_start:center + 1][:, ::-1]
        n_min = min(pos.shape[1], neg.shape[1])
        branch = 0.5 * (pos[:, :n_min] + neg[:, :n_min])
    else:
        raise ValueError(
            f"Unsupported dispersion 'Part'={part!r}; expected 'causal', 'noncausal', or 'both'."
        )
    return np.ascontiguousarray(branch, dtype=np.float64)


def _dispersion_input(params, cc_t, *, two_sided_both=False):
    """Prepare source gathers and axes shared by the F-J implementations."""
    cc = _ensure_cc_cube(cc_t)
    if cc.shape[1] < 3:
        raise ValueError("CCF data must have shape (source, trace, time)")

    dt, center, side_samples = _lag_window(params, cc.shape[-1], use_cc_len=False)
    fmin, fmax = _frequency_bounds(params, dt)
    dr = float(params['dr'])
    if dt <= 0 or dr <= 0:
        raise ValueError("dt and dr must be positive")

    step = max(float(params.get('step', 1)), 1.0)
    range_value = params.get('range', [0, cc.shape[0] * step])
    start = max(int(np.ceil(float(range_value[0]) / step)), 0)
    end = min(int(np.floor(float(range_value[1]) / step)), cc.shape[0])
    if end <= start:
        start, end = 0, cc.shape[0]

    part = params.get('Part', 'causal')
    normalized_part = str(part or 'causal').strip().lower()
    if two_sided_both and normalized_part in ('both', 'symmetric'):
        gathers = [
            np.ascontiguousarray(
                np.fft.ifftshift(
                    _normalize_traces(cc[source_index, 1:, center - side_samples:center + side_samples]),
                    axes=-1,
                ),
                dtype=np.float64,
            )
            for source_index in range(start, end)
        ]
        n_fft_samples = 2 * side_samples
    else:
        gathers = [
            _normalize_traces(
                _select_dispersion_branch(cc[source_index, 1:, :], center, side_samples, part)
            )
            for source_index in range(start, end)
        ]
        n_fft_samples = side_samples

    frequencies_all = np.fft.rfftfreq(n_fft_samples, dt)
    use_frequency = (frequencies_all >= fmin) & (frequencies_all <= fmax)
    frequencies = frequencies_all[use_frequency]
    if frequencies.size == 0:
        raise ValueError(
            f"No FFT bins for disp.fmin={fmin:g} Hz and disp.fmax={fmax:g} Hz "
            f"(frequency spacing {1 / (dt * n_fft_samples):g} Hz). "
            "Widen the frequency band or increase disp.time_range within the available lag."
        )

    velocities = np.arange(
        float(params['vmin']),
        float(params['vmax']) + 0.5 * float(params['dv']),
        float(params['dv']),
    )
    if velocities.size == 0 or np.any(velocities <= 0):
        raise ValueError("The velocity range must contain positive values")
    offsets = np.arange(1, cc.shape[1], dtype=np.float64) * dr
    return gathers, use_frequency, frequencies, velocities, offsets, start


def _frequency_spectra(gathers, use_frequency):
    return np.asarray([
        np.fft.rfft(gather, axis=-1)[:, use_frequency]
        for gather in gathers
    ])


def _normalize_frequency_columns(image):
    scale = np.max(np.abs(image), axis=0, keepdims=True)
    return np.divide(image, scale, out=np.zeros_like(image), where=scale > 0)


def _minmax_frequency_columns(image):
    col_min = np.min(image, axis=0, keepdims=True)
    col_max = np.max(image, axis=0, keepdims=True)
    rng = col_max - col_min
    return np.divide(
        image - col_min,
        rng,
        out=np.zeros_like(image),
        where=rng > np.finfo(float).eps,
    )


def MFJ_cal(params, cc_t, callback_func, callback_plotdata, callback_str1):
    """Modified F-J transform without multiprocessing or CUDA write races."""
    (gathers, use_frequency, frequencies, velocities, offsets,
     progress_start) = _dispersion_input(params, cc_t)
    spectra = _frequency_spectra(gathers, use_frequency)
    radial_weights = offsets * np.gradient(offsets)
    result = np.empty((len(gathers), velocities.size, frequencies.size), dtype=np.float64)

    callback_str1('Calculating MFJ dispersion')
    for frequency_index, frequency in enumerate(frequencies):
        argument = (2.0 * np.pi * frequency * offsets[None, :] /
                    velocities[:, None])
        kernel = (hankel1(2, argument) - hankel1(0, argument)) * radial_weights
        values = -np.real(np.einsum(
            'vr,sr->sv', kernel, spectra[:, :, frequency_index], optimize=True
        ))
        values[values < 0] = 0
        result[:, :, frequency_index] = values
        callback_func(progress_start + int(
            (frequency_index + 1) * len(gathers) / frequencies.size
        ))

    for source_index in range(result.shape[0]):
        result[source_index] = _normalize_frequency_columns(result[source_index])
    extent = [float(frequencies[0]), float(frequencies[-1]),
              float(velocities[0]), float(velocities[-1])]
    callback_plotdata([result, extent])


def cc_fj(params, cc_t, callback_func, callback_plotdata, callback_str1):
    """Frequency-Bessel (F-J) transform retaining signed Bessel oscillations."""
    (gathers, use_frequency, frequencies, velocities, offsets,
     progress_start) = _dispersion_input(params, cc_t, two_sided_both=True)
    spectra = _frequency_spectra(gathers, use_frequency)
    radial_weights = offsets * np.gradient(offsets)
    result = np.empty((len(gathers), velocities.size, frequencies.size), dtype=np.float64)

    callback_str1('Calculating CC-FJ dispersion')
    for frequency_index, frequency in enumerate(frequencies):
        argument = (2.0 * np.pi * frequency * offsets[None, :] /
                    velocities[:, None])
        kernel = j0(argument) * radial_weights
        result[:, :, frequency_index] = np.einsum(
            'vr,sr->sv', kernel, np.real(spectra[:, :, frequency_index]), optimize=True
        )
        callback_func(progress_start + int(
            (frequency_index + 1) * len(gathers) / frequencies.size
        ))

    for source_index in range(result.shape[0]):
        result[source_index] = _normalize_frequency_columns(result[source_index])
    extent = [float(frequencies[0]), float(frequencies[-1]),
              float(velocities[0]), float(velocities[-1])]
    callback_plotdata([result, extent])


def cal_fk(params, ccdata_t, callback_func, callback_plotdata, callback_str1):
    """Frequency-wavenumber (f-k) to frequency-velocity dispersion via unwhitened 2D rfft2."""
    callback_str1("Starting FK->FV calculation...")
    cc_cube = _ensure_cc_cube(ccdata_t)
    dt, len_t, side_samples = _lag_window(params, cc_cube.shape[-1])
    fmin, fmax = _frequency_bounds(params, dt)

    step = float(params['step'])
    start_sta = max(0, int(np.ceil(float(params['range'][0]) / step)))
    end_sta = min(int(np.floor(float(params['range'][1]) / step)), cc_cube.shape[0])
    if end_sta <= start_sta:
        raise ValueError(
            f"Station range {params['range']} with step={params['step']} yields no valid stations "
            f"for cc_data with {cc_cube.shape[0]} source gather(s)."
        )

    vmin = float(params['vmin'])
    vmax = float(params['vmax'])
    dv = float(params['dv'])
    dr = float(params.get('dr', 1.0))
    if dr <= 0:
        raise ValueError(f"disp.dr={dr:g} m must be positive.")

    n_fft_samples = 2 * side_samples
    df_raw = params.get('df')
    df = float(df_raw) if df_raw not in (None, '') and float(df_raw) > 0 else 1.0 / (n_fft_samples * dt)
    freqs_target = np.arange(fmin, fmax + 0.5 * df, df, dtype=np.float64)
    vels_target = np.arange(vmin, vmax + 0.5 * dv, dv, dtype=np.float64)
    if freqs_target.size == 0 or vels_target.size == 0 or np.any(vels_target <= 0):
        raise ValueError("Target frequency and velocity ranges must be non-empty and positive.")

    part = str(params.get('Part', 'causal') or 'causal').strip().lower()
    if part not in ('causal', 'noncausal', 'acausal', 'both', 'symmetric'):
        raise ValueError(
            f"Unsupported dispersion 'Part'={params.get('Part')!r}; expected 'causal', 'noncausal', or 'both'."
        )

    trace_start = 1 if cc_cube.shape[1] > 1 else 0
    n_traces = cc_cube.shape[1] - trace_start
    if n_traces < 2:
        raise ValueError("CCF data must contain at least 2 receiver traces for f-k transform.")

    freqs_rfft = rfftfreq(n_fft_samples, d=dt)
    k_full = fftfreq(n_traces, d=dr)
    # In rfft2, outgoing causal waves u(x, t) = f(t - x/c) lie at k_x = -f/c <= 0,
    # while incoming noncausal waves u(x, t) = f(t + x/c) lie at k_x = +f/c >= 0.
    neg_raw = np.where(k_full <= 0)[0]
    neg_order = neg_raw[np.argsort(-k_full[neg_raw])]
    k_neg = -k_full[neg_order]

    pos_raw = np.where(k_full >= 0)[0]
    pos_order = pos_raw[np.argsort(k_full[pos_raw])]
    k_pos = k_full[pos_order]

    FF, VV = np.meshgrid(freqs_target, vels_target)
    query_points = np.stack([FF / VV, FF], axis=-1)

    def _interp_branch(k_axis, k_indices, fk_full):
        interp = RegularGridInterpolator(
            (k_axis, freqs_rfft), fk_full[k_indices, :], bounds_error=False, fill_value=0.0
        )
        return interp(query_points)

    fv_all = []
    for i in range(end_sta - start_sta):
        source_index = i + start_sta
        callback_str1('Calculating disp')
        callback_func(source_index)

        seis_two_sided = _normalize_traces(
            cc_cube[source_index, trace_start:, len_t - side_samples:len_t + side_samples]
        )
        fk_full = np.abs(np.fft.rfft2(seis_two_sided))

        if part == 'causal':
            fv_spectrum = _interp_branch(k_neg, neg_order, fk_full)
        elif part in ('noncausal', 'acausal'):
            fv_spectrum = _interp_branch(k_pos, pos_order, fk_full)
        else:
            fv_spectrum = 0.5 * (
                _interp_branch(k_neg, neg_order, fk_full)
                + _interp_branch(k_pos, pos_order, fk_full)
            )

        fv_all.append(_minmax_frequency_columns(fv_spectrum))

    extent = [float(freqs_target[0]), float(freqs_target[-1]), vmin, vmax]
    result = np.array(fv_all)
    callback_plotdata([result, extent])
    callback_str1("FK->FV calculation finished.")
    return result, extent
