import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    distance_transform_edt,
    gaussian_filter1d,
    label,
    median_filter,
)


def extract_dispersion_centerlines(
    probability,
    extent,
    threshold=0.45,
    min_area=40,
    min_width=8,
    max_gap=4,
    smooth_sigma=1.5,
    sample_step=2,
):
    """Extract one frequency-velocity centerline from each connected energy band."""
    probability = np.asarray(probability, dtype=float)
    if probability.ndim != 2:
        raise ValueError("probability must be a 2-D velocity-by-frequency array")

    finite = np.isfinite(probability)
    if not np.any(finite):
        return [], np.zeros_like(probability, dtype=np.uint8)

    probability = np.where(finite, probability, 0.0)
    peak = float(np.max(probability))
    if peak <= 0:
        return [], np.zeros_like(probability, dtype=np.uint8)
    if peak > 1.0:
        probability = probability / peak

    structure = np.ones((3, 3), dtype=bool)
    mask = probability >= float(threshold)
    mask = binary_closing(mask, structure=structure, iterations=1)
    mask = binary_opening(mask, structure=structure, iterations=1)
    components, count = label(mask, structure=structure)

    curves_px = []
    accepted_mask = np.zeros_like(mask, dtype=np.uint8)
    for component_id in range(1, count + 1):
        component = components == component_id
        rows, cols = np.nonzero(component)
        if rows.size < int(min_area) or np.unique(cols).size < int(min_width):
            continue

        distance = distance_transform_edt(component)
        x_values = np.arange(cols.min(), cols.max() + 1)
        centers = np.full(x_values.size, np.nan, dtype=float)
        for i, x in enumerate(x_values):
            y_values = np.flatnonzero(component[:, x])
            if y_values.size == 0:
                continue
            weights = distance[y_values, x] ** 2
            centers[i] = (
                np.average(y_values, weights=weights)
                if np.sum(weights) > 0
                else 0.5 * (y_values[0] + y_values[-1])
            )

        valid = np.isfinite(centers)
        if np.count_nonzero(valid) < int(min_width):
            continue

        for missing_index in np.flatnonzero(~valid):
            left = np.flatnonzero(valid[:missing_index])
            right = np.flatnonzero(valid[missing_index + 1:])
            if left.size == 0 or right.size == 0:
                continue
            left_index = int(left[-1])
            right_index = int(missing_index + 1 + right[0])
            if right_index - left_index - 1 <= int(max_gap):
                centers[missing_index] = np.interp(
                    missing_index,
                    [left_index, right_index],
                    [centers[left_index], centers[right_index]],
                )

        valid = np.isfinite(centers)
        x_values = x_values[valid]
        centers = centers[valid]
        if centers.size < int(min_width):
            continue

        centers = median_filter(centers, size=5, mode="nearest")
        centers = gaussian_filter1d(centers, sigma=float(smooth_sigma), mode="nearest")
        curves_px.append(np.column_stack((x_values, centers)))
        accepted_mask[component] = 1

    fmin, fmax, vmin, vmax = np.asarray(extent, dtype=float)
    height, width = probability.shape
    step = max(1, int(sample_step))
    curves = []
    for curve_px in curves_px:
        if step > 1:
            aligned = curve_px[(np.round(curve_px[:, 0]).astype(int) % step) == 0]
            curve_px = aligned if len(aligned) >= 2 else curve_px[::step]
        frequency = fmin + curve_px[:, 0] * (fmax - fmin) / max(width - 1, 1)
        velocity = vmin + curve_px[:, 1] * (vmax - vmin) / max(height - 1, 1)
        curves.append(np.column_stack((frequency, velocity)))

    order = order_centerlines_by_mode(curves)
    curves = [curves[idx] for idx in order]
    return curves, accepted_mask


def combine_centerlines(curves):
    valid = [np.asarray(curve, dtype=float) for curve in curves if len(curve)]
    if not valid:
        return np.empty((0, 2), dtype=float)
    return np.vstack(valid)


def _dedup_sorted_fv(freq, vel):
    """Sort a (freq, vel) branch by frequency and average duplicate frequency entries."""
    freq_arr = np.asarray(freq, dtype=float)
    vel_arr = np.asarray(vel, dtype=float)
    order = np.argsort(freq_arr)
    f_s = freq_arr[order]
    v_s = vel_arr[order]
    uniq_f, inv = np.unique(np.round(f_s, decimals=6), return_inverse=True)
    if uniq_f.size == f_s.size:
        return f_s, v_s
    f_mean = np.array([float(np.mean(f_s[inv == i])) for i in range(uniq_f.size)], dtype=float)
    v_mean = np.array([float(np.mean(v_s[inv == i])) for i in range(uniq_f.size)], dtype=float)
    return f_mean, v_mean


def _compare_curves_physical_fv(curve_a, curve_b):
    """Compare two finite (N, 2) [freq, vel] curves physically by mode order."""
    fa, va = _dedup_sorted_fv(curve_a[:, 0], curve_a[:, 1])
    fb, vb = _dedup_sorted_fv(curve_b[:, 0], curve_b[:, 1])
    f_lo = max(float(fa[0]), float(fb[0]))
    f_hi = min(float(fa[-1]), float(fb[-1]))
    if f_hi > f_lo + 1e-9:
        cand = np.unique(
            np.concatenate([
                fa[(fa >= f_lo) & (fa <= f_hi)],
                fb[(fb >= f_lo) & (fb <= f_hi)],
            ])
        )
        if cand.size < 3:
            cand = np.linspace(f_lo, f_hi, 9)
        va_ov = np.interp(cand, fa, va)
        vb_ov = np.interp(cand, fb, vb)
        dv = float(np.median(va_ov - vb_ov))
        if abs(dv) > 1e-6:
            return -1 if dv < 0.0 else 1
    elif abs(f_hi - f_lo) <= 1e-9 and f_hi >= f_lo - 1e-9:
        va_pt = float(np.interp(f_lo, fa, va))
        vb_pt = float(np.interp(f_lo, fb, vb))
        if abs(va_pt - vb_pt) > 1e-6:
            return -1 if va_pt < vb_pt else 1

    if abs(float(fa[0]) - float(fb[0])) > 1e-6:
        return -1 if float(fa[0]) < float(fb[0]) else 1

    med_a = float(np.median(va))
    med_b = float(np.median(vb))
    if abs(med_a - med_b) > 1e-6:
        return -1 if med_a < med_b else 1
    return 0


def order_centerlines_by_mode(curves):
    """Return curve indices ordered physically from fundamental mode upward."""
    valid = []
    meta = {}
    for index, curve in enumerate(curves):
        array = np.asarray(curve, dtype=float)
        if array.ndim == 2 and array.shape[1] >= 2 and len(array):
            mask = np.isfinite(array[:, 0]) & np.isfinite(array[:, 1])
            pts = array[mask, :2]
        else:
            pts = np.empty((0, 2), dtype=float)
        if len(pts):
            valid.append((index, pts))
            meta[index] = (float(np.min(pts[:, 0])), float(np.median(pts[:, 1])))
        else:
            meta[index] = (float("inf"), float("inf"))

    n_valid = len(valid)
    losses = {index: 0 for index, _ in valid}
    for i in range(n_valid):
        idx_i, pts_i = valid[i]
        for j in range(i + 1, n_valid):
            idx_j, pts_j = valid[j]
            cmp_res = _compare_curves_physical_fv(pts_i, pts_j)
            if cmp_res < 0:
                losses[idx_j] += 1
            elif cmp_res > 0:
                losses[idx_i] += 1

    ranked = []
    for index in range(len(curves)):
        min_f, med_v = meta[index]
        loss_count = losses.get(index, n_valid + 1)
        ranked.append((loss_count, min_f, med_v, index))
    return [index for _, _, _, index in sorted(ranked)]


def order_centerlines_by_min_frequency(curves):
    """Return curve indices ordered by their finite lower-frequency limit."""
    ranked = []
    for index, curve in enumerate(curves):
        array = np.asarray(curve, dtype=float)
        if array.ndim == 2 and array.shape[1] and len(array):
            finite_frequency = array[:, 0][np.isfinite(array[:, 0])]
        else:
            finite_frequency = np.empty(0, dtype=float)
        lower_frequency = (
            float(np.min(finite_frequency)) if len(finite_frequency) else float("inf")
        )
        ranked.append((lower_frequency, index))
    return [index for _, index in sorted(ranked)]
