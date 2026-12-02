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
    vmax = params['vmax']
    vmin = params['vmin']
    dv = params['dv']
    v = np.arange(vmax, vmin, -dv)
    dr = params['dr']
    E_all = []
    f = (1 / dt) * np.arange((side_samples + 1) // 2) / side_samples
    fmin_ind = max(1, int(np.searchsorted(f, fmin)) - 1)
    fmax_ind = int(np.searchsorted(f, fmax))
    if fmax_ind <= fmin_ind:
        raise ValueError(
            f"No usable FFT bins for disp.fmin={fmin:g} Hz and disp.fmax={fmax:g} Hz "
            f"at disp.time_range={float(params['time_range']):g} s "
            f"(frequency spacing {1 / (dt * side_samples):g} Hz). "
            "Widen the frequency band or increase time_range within the available lag."
        )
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
            trace_max = np.max(seisdata_full[i_sta])
            if abs(trace_max) > np.finfo(float).eps:
                seisdata_full[i_sta] /= trace_max
        # # seisdata_full[i_sta, int(time_len * sampling) - 4:int(time_len * sampling) + 4] = 0
        #     if len(params['cutpoint']) > 1:
        #         seisdata_full[i_sta,
        #         min(int((len_t + (params['cutpoint'][1][i_sta]) / dt)), seisdata_full.shape[-1]):] = 0
        #         seisdata_full[i_sta,
        #         :max(int((len_t + (params['cutpoint'][0][i_sta]) / dt)), 0)] = 0
        seisdata_full_t = seisdata_full[:, len_t - side_samples:len_t + side_samples]
        center = side_samples
        seisdata_full_t[:, max(0, center - 15):center + 15] = 0
            # causal
        part = str(params.get('Part', 'causal')).strip().lower()
        t_split = side_samples
        if part == 'causal':
            seisdata = seisdata_full_t[:, t_split:]
        elif part in ('noncausal', 'acausal'):
            seisdata = seisdata_full_t[:, :t_split][:, ::-1]
        elif part in ('both', 'symmetric'):
            pos = seisdata_full_t[:, t_split:]
            neg = seisdata_full_t[:, :t_split][:, ::-1]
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
        extent = [freq[0], freq[-1], vmin, vmax]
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


def MFJ_cal(params, cc_t, callback_func, callback_plotdata, callback_str1):
    # cc = cc.get()
    cc_t = _ensure_cc_cube(cc_t)
    cc = cc_t[:, 1:, :]
    start_sta = int(np.ceil(params['range'][0]/params['step']))
    end_sta = int(np.floor(params['range'][1]/params['step']))
    fmax = int(params['fmax'])
    vmax = params['vmax']
    vmin = params['vmin']
    dv = params['dv']
    dt = params['dt']
    len_t = int((params['cc_len'] / dt) / 2)
    r_scale = [tra * params['dr'] for tra in range(1, cc_t.shape[-2])]
    c_scale = np.linspace(vmin, vmax, int((vmax - vmin) / dv) + 1)
    t_scalef = [i * dt for i in list(range(-int(params['time_range'] / dt), int(params['time_range'] / dt)))]
    nc = len(c_scale)
    f_min, df = 1 / (cc.shape[-1] * dt), 1 / (params['time_range'])
    f = np.fft.rfftfreq(int(1 / dt * params['time_range']), dt)
    nf = int(fmax / df)
    f_scale = f[1:nf + 1]
    extent = [f_scale[0], f_scale[-1], vmin, vmax]
    H_0 = np.zeros((nf, nc, cc.shape[1] - 1), dtype=complex)
    H_2 = np.zeros((nf, nc, cc.shape[1] - 1), dtype=complex)
    H_0, H_2 = hankel1_cal(f_scale, r_scale, c_scale)
    I_wc_all = []
    for i in range(0, end_sta-start_sta):
        callback_str1('Calculating disp')
        callback_func(i+start_sta)
        seisdata_full = np.zeros((cc.shape[1], cc.shape[-1]))
        for i_sta in range(cc.shape[1]):
            seisdata_full[i_sta, :] = cc_t[i, i_sta, :]
            # seisdata_full[i_sta] /= seisdata_full[i_sta].max()
        # # seisdata_full[i_sta, int(time_len * sampling) - 4:int(time_len * sampling) + 4] = 0
        #     if len(params['cutpoint']) > 1:
        #         seisdata_full[i_sta,
        #         min(int((len_t + (params['cutpoint'][1][i_sta]) / dt)), seisdata_full.shape[-1]):] = 0
        #         seisdata_full[i_sta,
        #         :max(int((len_t + (params['cutpoint'][0][i_sta]) / dt)), 0)] = 0
        seisdata_full_t = seisdata_full[:,
                        int(len_t) - int(params['time_range'] / params['dt']):int(len_t) + int(
                            params['time_range'] / params['dt'])]
        # seisdata_full_t[:,
        # int(params['time_range'] / params['dt']) - 10:int(params['time_range'] / params['dt']) + 10] = 0
        # # ########################################################################################
        # # average
        # p = st[0].data[int(npts / 2):int(npts / 2 + time_len * sampling)]
        # n = st[0].data[int(npts / 2 - time_len * sampling):int(npts / 2)]
        # n = n[::-1]
        # seisdata[i_sta, :] = (p + n) / 2
        # high_pass_filter = np.array([-1, 1])
        # seisdata_full_t = seisdata_full.copy()
        # for i in range(int(time_len * sampling)-smooth_n+1, int(time_len * sampling)+smooth_n+1):
        #     # seisdata_full[:,i] = np.convolve(seisdata_full[:,i], high_pass_filter, mode='same')
        #     for j in range(int(ntrace/2)):
        #         temp = seisdata_full_t[int(-ntrace/2):, i]
        #         temp[int(ntrace/4)] = seisdata_full_t[j, i]
        #         temp = np.convolve(temp, high_pass_filter, mode='same')
        #         seisdata_full[j, i] = temp[int(ntrace/4)]
        #     for j in range(int(ntrace/2), ntrace):
        #         temp = seisdata_full_t[:int(ntrace/2), i]
        #         temp[int(ntrace/4)] = seisdata_full_t[j, i]
        #         temp = np.convolve(temp, high_pass_filter, mode='same')
        #         seisdata_full[j, i] = temp[int(ntrace/4)]
        # seisdata_full[i_sta] = lowpass_filter(seisdata_full[i_sta], 1, 50, order=2)
        # seisdata_full = fk_filter(seisdata_full, params['dt'], 2 * np.mean(r_scale) / len(r_scale), w=5, show=False, freq_window=1)
            # causal
        if params['Part'] == 'causal':
            seisdata = seisdata_full_t[:, int(params['time_range'] / params['dt']):]
        # print(i_sta)
        # seisdata[i_sta, :8] = 0
        # seisdata[i_sta, i_sta*4:] = 0
        if params['Part'] == 'noncausal':
            seisdata = seisdata_full_t[:, :int(params['time_range'] / params['dt'])]
            seisdata = seisdata[:, ::-1]
        # seisdata[i_sta, :32] = 0
        seisdata = np.ascontiguousarray(seisdata)
        seisdata_fj = seisdata
        I_wc = MFJ_cuda.MFJ(seisdata_fj, f_scale, c_scale, r_scale, dt, H_0, H_2)
        I_wc_all.append(I_wc.T)

    callback_plotdata([np.array(I_wc_all), extent])
        # return img_sum, extent, I_wc_all


# def cc_fj(params,cc_t, callback_func, callback_plotdata, callback_str1):
#     cc_t = cc_t.squeeze()
#     ch1 = 1
#     ch2 = cc_t.shape[1]
#     cc = cc_t[:, :, :]
#     start_sta = int(np.ceil(params['range'][0]/params['step']))
#     end_sta = int(np.floor(params['range'][1]/params['step']))
#     fmax = int(params['fmax'])
#     fmin = params['fmin']
#     vmax = params['vmax']
#     vmin = params['vmin']
#     dv = params['dv']
#     dt = params['dt']
#     len_t = int((params['cc_len'] / dt) / 2)
#     # r_scale = [tra * params['dr'] for tra in range(1, cc_t.shape[-2])]
#     r_scale = (np.arange(cc_t.shape[-2])) * params['dr']
#     r_scale = r_scale[ch1:ch2]
#     c_scale = np.round(np.linspace(vmin, vmax, int((vmax - vmin) / dv) + 1))
#     f_scale  = np.fft.rfftfreq(cc_t.shape[-1], dt)
#     ind = [i for i, num in enumerate(f_scale) if num > fmin]
#     fmin_ind = ind[0] - 1
#     ind = [i for i, num in enumerate(f_scale) if num >= fmax]
#     fmax_ind = ind[0]
#     freq = f_scale[fmin_ind:fmax_ind]
#     ds_all=[]
#     for i in range(0, end_sta - start_sta):
#         callback_str1('Calculating disp')
#         callback_func(i+start_sta)
#         seisdata_full = np.zeros((cc.shape[1], cc.shape[-1]))
#         for i_sta in range(cc.shape[1]):
#             seisdata_full[i_sta, :] = cc_t[i, i_sta, :]
#             # seisdata_full[i_sta] /= seisdata_full[i_sta].max()
#         seisdata_full_t = seisdata_full[:,
#                         int(len_t) - int(params['time_range'] / params['dt']):int(len_t) + int(
#                             params['time_range'] / params['dt'])]
#         step = 1
#         seisdata_fj = time_to_freq(seisdata_full,  channels=[ch1, ch2], step=step, do_ifftshift=True)
#
#         ds00 = ccfj.fj_noise(np.real(seisdata_fj), r_scale, c_scale, f_scale, fstride=1, itype=0, func=0)
#         # ds01 = ccfj.fj_noise(np.real(seisdata_fj), r_scale, c_scale, f_scale, fstride=1, itype=1, func=0)
#         # ds10 = ccfj.fj_noise(np.real(seisdata_fj), r_scale, c_scale, f_scale, fstride=1, itype=0, func=1)
#         # ds11 = ccfj.fj_noise(np.real(seisdata_fj), r_scale, c_scale, f_scale, fstride=1, itype=1, func=1)
#         ds_all.append(ds00)
#     extent = [freq[0], freq[-1], vmin, vmax]
#     callback_plotdata([np.array(ds_all), extent])


def _dispersion_input(params, cc_t):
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

    part = str(params.get('Part', 'causal')).lower()
    gathers = []
    for source_index in range(start, end):
        source = cc[source_index, 1:, :]
        if part == 'causal':
            branch = source[:, center:center + side_samples]
        elif part == 'noncausal':
            branch = source[:, center - side_samples:center][:, ::-1]
        else:
            raise ValueError("Part must be 'causal' or 'noncausal'")
        gathers.append(np.ascontiguousarray(branch, dtype=np.float64))

    frequencies_all = np.fft.rfftfreq(side_samples, dt)
    use_frequency = (frequencies_all >= fmin) & (frequencies_all <= fmax)
    frequencies = frequencies_all[use_frequency]
    if frequencies.size == 0:
        raise ValueError(
            f"No FFT bins for disp.fmin={fmin:g} Hz and disp.fmax={fmax:g} Hz "
            f"(frequency spacing {1 / (dt * side_samples):g} Hz). "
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
    spectra = []
    for gather in gathers:
        taper = np.hanning(gather.shape[-1])
        transformed = np.fft.rfft(gather * taper, axis=-1)[:, use_frequency]
        spectra.append(transformed)
    return np.asarray(spectra)


def _normalize_frequency_columns(image):
    scale = np.max(np.abs(image), axis=0, keepdims=True)
    return np.divide(image, scale, out=np.zeros_like(image), where=scale > 0)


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
    """Frequency-Bessel (F-J) transform implemented with SciPy."""
    (gathers, use_frequency, frequencies, velocities, offsets,
     progress_start) = _dispersion_input(params, cc_t)
    spectra = _frequency_spectra(gathers, use_frequency)
    radial_weights = offsets * np.gradient(offsets)
    result = np.empty((len(gathers), velocities.size, frequencies.size), dtype=np.float64)

    callback_str1('Calculating CC-FJ dispersion')
    for frequency_index, frequency in enumerate(frequencies):
        argument = (2.0 * np.pi * frequency * offsets[None, :] /
                    velocities[:, None])
        kernel = j0(argument) * radial_weights
        result[:, :, frequency_index] = np.abs(np.einsum(
            'vr,sr->sv', kernel, spectra[:, :, frequency_index], optimize=True
        ))
        callback_func(progress_start + int(
            (frequency_index + 1) * len(gathers) / frequencies.size
        ))

    for source_index in range(result.shape[0]):
        result[source_index] = _normalize_frequency_columns(result[source_index])
    extent = [float(frequencies[0]), float(frequencies[-1]),
              float(velocities[0]), float(velocities[-1])]
    callback_plotdata([result, extent])


@cuda.jit(device=True)
def bilinear_interp(x, y, x_grid, y_grid, data):
    nx = x_grid.shape[0]
    ny = y_grid.shape[0]
    i = 0
    while i < nx - 2 and x > x_grid[i + 1]:
        i += 1
    j = 0
    while j < ny - 2 and y > y_grid[j + 1]:
        j += 1
    x1, x2 = x_grid[i], x_grid[i + 1]
    y1, y2 = y_grid[j], y_grid[j + 1]
    Q11 = data[i, j]
    Q21 = data[i + 1, j]
    Q12 = data[i, j + 1]
    Q22 = data[i + 1, j + 1]
    if x2 == x1 or y2 == y1:
        return 0.0
    fxy1 = ((x2 - x) / (x2 - x1)) * Q11 + ((x - x1) / (x2 - x1)) * Q21
    fxy2 = ((x2 - x) / (x2 - x1)) * Q12 + ((x - x1) / (x2 - x1)) * Q22
    fxy = ((y2 - y) / (y2 - y1)) * fxy1 + ((y - y1) / (y2 - y1)) * fxy2
    return fxy

@cuda.jit
def fk_to_fv_kernel(freqs, wavenums, fk_spectrum, freqs_target, vels_target, fv_spectrum):
    j, i = cuda.grid(2)
    nv = vels_target.shape[0]
    nf = freqs_target.shape[0]
    if i < nf and j < nv:
        f = freqs_target[i]
        v = vels_target[j]
        k = f / v if v != 0 else 0.0
        val = bilinear_interp(f, k, freqs, wavenums, fk_spectrum)
        fv_spectrum[j, i] = val


def cal_fk(params, ccdata_t, callback_func, callback_plotdata, callback_str1):
    """
    ccdata: np.ndarray, shape = (Nshots, Nstations, Nt)
    """
    callback_str1("Starting FK->FV calculation...")
    ccdata = _ensure_cc_cube(ccdata_t)[:, 1:, :]
    dt, len_t, side_samples = _lag_window(params, ccdata.shape[-1])
    start_sta = int(np.ceil(params['range'][0]/params['step']))
    end_sta = int(np.floor(params['range'][1]/params['step']))
    fmin, fmax = _frequency_bounds(params, dt)
    vmin = params['vmin']
    vmax = params['vmax']
    dv = params['dv']
    df = params['df']
    dr = params.get('dr', 1.0)  # 站间距(m),你可以在params里给定
    Nshots, Nstations, Nt = ccdata.shape
    Fs = 1 / params['dt']

    freqs_full = rfftfreq(Nt, d=1/Fs)   # 时间轴频率（正频）
    wavenums_full = fftfreq(Nstations, d=dr)  # 波数，双边

    # 只取正波数部分（因为面波正向）
    pos_wavenum = wavenums_full >= 0
    wavenums = wavenums_full[pos_wavenum].astype(np.float32)

    # 目标频率和速度轴
    freqs_target = np.arange(fmin, fmax + df/2, df).astype(np.float32)
    vels_target = np.arange(vmin, vmax + dv/2, dv).astype(np.float32)
    lv = len(vels_target)
    lf = len(freqs_target)

    fv_all = []

    threadperblock = (16, 16)
    blockspergrid_x = int(np.ceil(lf / threadperblock[0]))
    blockspergrid_y = int(np.ceil(lv / threadperblock[1]))
    blockspergrid = (blockspergrid_y, blockspergrid_x)

    for i in range(0, end_sta - start_sta):
        callback_str1('Calculating disp')
        callback_func(i+start_sta)
        # seisdata_full = np.zeros((ccdata.shape[1], ccdata.shape[-1]))
        # for i_sta in range(ccdata.shape[1]):
        #     seisdata_full[i_sta, :] = ccdata_t[shot_idx, i_sta, :]
        #     seisdata_full[i_sta] /= seisdata_full[i_sta].max()
        # # # seisdata_full[i_sta, int(time_len * sampling) - 4:int(time_len * sampling) + 4] = 0
        #     if len(params['cutpoint']) > 1:
        #         seisdata_full[i_sta,
        #         min(int((len_t + (params['cutpoint'][1][i_sta]) / dt)), seisdata_full.shape[-1]):] = 0
        #         seisdata_full[i_sta,
        #         :max(int((len_t + (params['cutpoint'][0][i_sta]) / dt)), 0)] = 0
        # seisdata_full[:,
        # int(len_t) - 10:int(len_t) + 10] = 0
        seisdata_full = np.zeros((ccdata.shape[1], ccdata.shape[-1]))
        for i_sta in range(ccdata.shape[1]):
            seisdata_full[i_sta, :] = ccdata_t[i, i_sta, :]
            seisdata_full[i_sta] /= seisdata_full[i_sta].max()
        seisdata_full_t = seisdata_full[:, len_t - side_samples:len_t + side_samples]
        # if params['Part'] == 'causal':
        #     seisdata = seisdata_full_t[:, int(params['time_range'] / params['dt']):]
        # if params['Part'] == 'noncausal':
        #     seisdata = seisdata_full_t[:, :int(params['time_range'] / params['dt'])]
        #     seisdata = seisdata[:, ::-1]
        # seisdata = np.ascontiguousarray(seisdata)
        # seisdata_fj = np.zeros_like(seisdata)

        # 对空间（Nstations）和时间 (Nt) 做2D FFT（时间用rfft）
        fk_full = np.abs(np.fft.rfft2(seisdata_full_t))

        # 取对应正波数部分
        fk = fk_full[pos_wavenum, :].astype(np.float32)  # shape (wavenums, freqs)

        # 频率轴对应 rfft 频率
        freqs = freqs_full[:fk.shape[1]].astype(np.float32)

        # 转置为 (freqs, wavenums)
        fk_T = fk.T

        # 设备内存
        d_freqs = cuda.to_device(freqs)
        d_wavenums = cuda.to_device(wavenums)
        d_fk_spectrum = cuda.to_device(fk_T)
        d_freqs_target = cuda.to_device(freqs_target)
        d_vels_target = cuda.to_device(vels_target)
        d_fv_spectrum = cuda.to_device(np.zeros((lv, lf), dtype=np.float32))

        # 调用核函数
        fk_to_fv_kernel[blockspergrid, threadperblock](
            d_freqs, d_wavenums, d_fk_spectrum,
            d_freqs_target, d_vels_target, d_fv_spectrum)

        fv_spectrum = d_fv_spectrum.copy_to_host()

        # 归一化每列
        for i in range(fv_spectrum.shape[1]):
            col = fv_spectrum[:, i]
            rng = col.max() - col.min()
            if rng > 0:
                fv_spectrum[:, i] = (col - col.min()) / rng

        # 反转速度轴方便显示
        fv_all.append(fv_spectrum)

    extent = [freqs_target[0], freqs_target[-1], vmin, vmax]
    # plt.figure(figsize=(10, 5))
    # plt.imshow(fv_all[0], extent=extent, aspect='auto', origin='lower', cmap='jet')
    # plt.colorbar(label='Normalized Energy')
    # plt.xlabel('Frequency (Hz)')
    # plt.ylabel('Phase Velocity (m/s)')
    # plt.title(f'Shot {i} Frequency-Velocity Dispersion')
    # plt.tight_layout()
    # plt.show()
    callback_plotdata([np.array(fv_all), extent])
    callback_str1("FK->FV calculation finished.")
    return np.array(fv_all), extent
