"""
Numba implementation of the Fortran program surf96.

This module is not a one-to-one translation from Fortran to Python.
The code has been adapted and optimized for Numba.

..

    COMPUTER PROGRAMS IN SEISMOLOGY
    VOLUME IV

    COPYRIGHT 1986, 1991
    D. R. Russell, R. B. Herrmann
    Department of Earth and Atmospheric Sciences
    Saint Louis University
    221 North Grand Boulevard
    St. Louis, Missouri 63103
    U. S. A.

..
    rewrite by liufeng ustc
    liufeng2317@mail.ustc.edu.cn
    version of tensor(pytorch) for forward calculation and inversion
"""
import numpy as np
import torch
from ._surf96 import surf96
from .utillis_new_gpu import numpy2tensor

torch.set_printoptions(precision=8)

num = 0
twopi = 2.0 * np.pi

__all__ = [
    "surf96",
]


class DispersionError(Exception):
    pass


def normc_vector(ee):
    """
    Normalize Haskell or Dunkin vectors.
    """
    t1 = torch.zeros((ee.shape[0]))
    t1 = torch.max(torch.abs(ee), dim=2, keepdim=True)[0]
    mask = t1 < 1.0e-40
    t1[mask] = 1.0
    ee = ee / t1
    ex = torch.log(t1)
    return ee, ex


def dnka_vector(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz, ca=None):
    """
    Dunkin's matrix constructed branchlessly with torch.stack (autograd-safe).
    """
    gamm1 = gam - 1.0
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1
    rho2 = rho * rho
    a0pq = a0 - cpcq
    t = -2.0 * wvno2

    c00 = cpcq - 2.0 * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy
    c01 = (wvno2 * cpy - cqx) / rho
    c02 = -(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho
    c03 = (cpz - wvno2 * cqw) / rho
    c04 = -(2.0 * wvno2 * a0pq + xz + wvno2 * wvno2 * wy) / rho2

    c10 = (gmgmk * cpz - gm1sq * cqw) * rho
    c12 = gammk * cpz - gamm1 * cqw

    c30 = (gm1sq * cpy - gmgmk * cqx) * rho
    c32 = gamm1 * cpy - gammk * cqx

    c40 = -(2.0 * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * xz + gm1sq * gm1sq * wy) * rho2
    c42 = -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy) * rho

    r0 = torch.stack([c00, c01, c02, c03, c04], dim=-1)
    r1 = torch.stack([c10, cpcq, c12, -wz, c03], dim=-1)
    r2 = torch.stack([t * c42, t * c32, a0 + 2.0 * (cpcq - c00), t * c12, t * c02], dim=-1)
    r3 = torch.stack([c30, -xy, c32, cpcq, c01], dim=-1)
    r4 = torch.stack([c40, c30, c42, c10, c00], dim=-1)
    return torch.stack([r0, r1, r2, r3, r4], dim=-2)


def var_vector(p, q, ra, rb, wvno, xka, xkb, dpth):
    """
    Find variables cosP, cosQ, sinP, sinQ without boolean-mask indexing
    (eliminates GPU-CPU synchronization stalls during CUDA execution).
    """
    lt_a = wvno < xka
    gt_a = wvno > xka
    safe_ra = torch.where(ra > 1.0e-12, ra, torch.ones_like(ra))
    sinp_lt = torch.sin(p)
    cosp_lt = torch.cos(p)
    fac_a = torch.where(
        gt_a & (p < 16.0),
        torch.exp(-2.0 * torch.clamp(p, max=16.0)),
        torch.zeros_like(p),
    )
    cosp_gt = 0.5 * (1.0 + fac_a)
    sinp_gt = 0.5 * (1.0 - fac_a)
    pex = torch.where(gt_a, p, torch.zeros_like(p))
    cosp = torch.where(lt_a, cosp_lt, torch.where(gt_a, cosp_gt, torch.ones_like(p)))
    w = torch.where(lt_a, sinp_lt / safe_ra, torch.where(gt_a, sinp_gt / safe_ra, dpth))
    x = torch.where(lt_a, -ra * sinp_lt, torch.where(gt_a, ra * sinp_gt, torch.zeros_like(p)))

    lt_b = wvno < xkb
    gt_b = wvno > xkb
    safe_rb = torch.where(rb > 1.0e-12, rb, torch.ones_like(rb))
    sinq_lt = torch.sin(q)
    cosq_lt = torch.cos(q)
    fac_b = torch.where(
        gt_b & (q < 16.0),
        torch.exp(-2.0 * torch.clamp(q, max=16.0)),
        torch.zeros_like(q),
    )
    cosq_gt = 0.5 * (1.0 + fac_b)
    sinq_gt = 0.5 * (1.0 - fac_b)
    sex = torch.where(gt_b, q, torch.zeros_like(q))
    cosq = torch.where(lt_b, cosq_lt, torch.where(gt_b, cosq_gt, torch.ones_like(q)))
    y = torch.where(lt_b, sinq_lt / safe_rb, torch.where(gt_b, sinq_gt / safe_rb, dpth))
    z = torch.where(lt_b, -rb * sinq_lt, torch.where(gt_b, rb * sinq_gt, torch.zeros_like(q)))

    exa = pex + sex
    a0 = torch.where(exa < 60.0, torch.exp(-torch.clamp(exa, max=60.0)), torch.zeros_like(exa))
    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z

    return w, cosp, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


def dltar_vector(vc, t, d, alpha, beta, rho, ifunc, llw, device="cpu", normalize=True):
    """
    Select Rayleigh or Love wave period equation.
    """
    if ifunc == 1:
        return dltar1_vector(vc, t, d, alpha, beta, rho, llw)
    elif ifunc == 2:
        return dltar4_vector(vc, t, d, alpha, beta, rho, llw, device=device, normalize=normalize)
    else:
        return fast_delta_vector(vc, t, d, alpha, beta, rho, llw)


def dltar1_vector(vc, t, d, alpha, beta, rho, llw):
    """
    Love-wave period equation.
    ----------
    input: 
        vc: phase velocity list of observation : 1D list
        t : period list of observation : 1D list
        d : the thickness : 1D list
        alpha : vp : 1D list
        beta : vs : 1D list
        rho : density : 1D list
        llw : sign for mark contain water layer or not : 0 for contain water layer
    """
    # transform input's type
    vc = numpy2tensor(vc).reshape(-1)
    t = numpy2tensor(t).reshape(-1)
    omega = twopi / t
    wvno = 1 / vc * omega

    # calculate the disperation result
    beta1 = beta[-1]
    rho1 = rho[-1]
    xkb = omega / beta1
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    e1 = rho1 * rb
    e2 = 1.0 / (beta1 * beta1)
    for m in range(len(d) - 2, llw, -1):
        beta1 = beta[m]
        rho1 = rho[m]
        xmu = rho1 * beta1 * beta1
        xkb = omega / beta1
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)
        q = d[m] * rb

        # examine S-wave eigenfunctions,checking whether c < vs,c = vs or c > vs
        # define the intermediate variables
        sinq = torch.zeros_like(wvno)
        y = torch.zeros_like(wvno)
        z = torch.zeros_like(wvno)
        cosq = torch.zeros_like(wvno)
        fac = torch.zeros_like(wvno)
        # wvno < xkb
        mask1 = wvno < xkb
        sinq[mask1] = torch.sin(q[mask1])
        y[mask1] = sinq[mask1] / rb[mask1]
        z[mask1] = -rb[mask1] * sinq[mask1]
        cosq[mask1] = torch.cos(q[mask1])
        # wvno == xkb
        mask2 = wvno == xkb
        cosq[mask2] = 1.0
        y[mask2] = d[m]
        z[mask2] = 0.0
        # wvno > xkb
        mask3 = wvno > xkb
        mask4 = (wvno > xkb) & (q < 16.0)
        fac[mask4] = torch.exp(-2.0 * q)
        cosq[mask3] = (1.0 + fac[mask3]) * 0.5
        sinq[mask3] = (1.0 - fac[mask3]) * 0.5
        y[mask3] = sinq[mask3] / rb[mask3]
        z[mask3] = rb[mask3] * sinq[mask3]

        e10 = e1 * cosq + e2 * xmu * z
        e20 = e1 * y / xmu + e2 * cosq

        ## normalization
        # xnor = torch.abs(e10)
        # ynor = torch.abs(e20)
        # xnor = max(xnor, ynor)
        # if xnor < 1.0e-40:
        #     xnor = 1.0
        # e1 = e10 / xnor
        # e2 = e20 / xnor

        ## without normalizatoin
        e1 = e10
        e2 = e20

    return e1


def _ensure_tensor(x, device, dtype):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def dltar4_vector(pvs_lists, t_lists, d, alpha, beta, rho, llw=1, device="cpu", normalize=True):
    """
    Branchless Dunkin Rayleigh-wave period equation with optional per-layer
    `normc` normalization (`normalize=True`).
    """
    target_device = pvs_lists.device if torch.is_tensor(pvs_lists) else torch.device(device)
    target_dtype = pvs_lists.dtype if (torch.is_tensor(pvs_lists) and pvs_lists.is_floating_point()) else torch.float32

    pvs_lists = _ensure_tensor(pvs_lists, target_device, target_dtype)
    t_lists = _ensure_tensor(t_lists, target_device, target_dtype)
    d = _ensure_tensor(d, target_device, target_dtype)
    alpha = _ensure_tensor(alpha, target_device, target_dtype)
    beta = _ensure_tensor(beta, target_device, target_dtype)
    rho = _ensure_tensor(rho, target_device, target_dtype)

    omega = torch.clamp(twopi / t_lists, min=1.0e-4)
    wvno = omega / pvs_lists
    wvno2 = wvno * wvno

    xka = omega / alpha[:, -1:]
    xkb = omega / beta[:, -1:]
    ra = torch.sqrt((wvno + xka) * torch.abs(wvno - xka) + 1.0e-24)
    rb = torch.sqrt((wvno + xkb) * torch.abs(wvno - xkb) + 1.0e-24)
    t_bot = beta[:, -1:] / omega

    # E vector for the bottom half-space: shape (B, Nf, 5)
    gammk = 2.0 * t_bot * t_bot
    gam = gammk * wvno2
    gamm1 = gam - 1.0
    rho1 = rho[:, -1:]
    e = torch.stack(
        [
            rho1 * rho1 * (gamm1 * gamm1 - gam * gammk * ra * rb),
            -rho1 * ra,
            rho1 * (gamm1 - gammk * ra * rb),
            rho1 * rb,
            wvno2 - ra * rb,
        ],
        dim=-1,
    )
    if normalize:
        e = e / torch.clamp(e.abs().amax(dim=-1, keepdim=True), min=1.0e-30)

    # Propagate upward from layer N-2 down to layer (llw + 1)
    for m in range(d.shape[-1] - 2, llw, -1):
        xka = omega / alpha[:, m : m + 1]
        xkb = omega / beta[:, m : m + 1]
        t_m = beta[:, m : m + 1] / omega
        gammk = 2.0 * t_m * t_m
        gam = gammk * wvno2
        ra = torch.sqrt((wvno + xka) * torch.abs(wvno - xka) + 1.0e-24)
        rb = torch.sqrt((wvno + xkb) * torch.abs(wvno - xkb) + 1.0e-24)

        dpth = d[:, m : m + 1].expand_as(wvno)
        rho1 = rho[:, m : m + 1]
        p = ra * dpth
        q = rb * dpth
        _, _, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = var_vector(
            p, q, ra, rb, wvno, xka, xkb, dpth
        )
        ca = dnka_vector(
            wvno2, gam, gammk, rho1, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz
        )
        e = torch.matmul(e.unsqueeze(-2), ca).squeeze(-2)
        if normalize:
            e = e / torch.clamp(e.abs().amax(dim=-1, keepdim=True), min=1.0e-30)

    if llw == 0:
        xka = omega / alpha[:, 0:1]
        xkb = omega / beta[:, 0:1]
        ra = torch.sqrt((wvno + xka) * torch.abs(wvno - xka) + 1.0e-24)
        rb = torch.sqrt((wvno + xkb) * torch.abs(wvno - xkb) + 1.0e-24)
        dpth = d[:, 0:1].expand_as(wvno)
        rho1 = rho[:, 0:1]
        p = ra * dpth
        q = rb * dpth
        w, cosp, _, _, _, _, _, _, _, _, _, _ = var_vector(
            p, q, ra, rb, wvno, xka, xkb, dpth
        )
        dlt = cosp * e[:, :, 0] - rho1 * w * e[:, :, 1]
    else:
        dlt = e[:, :, 0]
    return dlt


def fast_delta_vector(vc, t, d, alpha, beta, rho, llw):
    """
    Fast delta matrix.

    ----------
    input: 
        vc: phase velocity list of observation : 1D list
        t : period list of observation : 1D list
        d : the thickness : 1D list
        a : vp : 1D list
        b : vs : 1D list
        rho : density : 1D list
        llw : sign for mark contain water layer or not : 0 for contain water layer
    """
    vc = numpy2tensor(vc)
    t = numpy2tensor(t)
    omega = twopi / t
    wvno = 1 / vc * omega

    mmax = len(d)

    # Handle water layer
    if llw == 0:
        beta = beta * 1.0
        beta[0] = 1.0e-8

    # Phase velocity
    c = omega / wvno
    c2 = c * c

    # Rayleigh-wave fast delta matrix
    gam0 = beta[0] ** 2.0 / c2
    mu0 = rho[0] * beta[0] ** 2.0
    t0 = 2.0 - c2 / beta[0] ** 2.0

    X = np.zeros(5, dtype=np.complex_)
    X[0] = 2.0 * t0
    X[1] = -t0 * t0
    X[4] = -4.0
    X *= mu0 * mu0
    X, _ = normc_vector(X, 5)

    for i in range(mmax - 1):
        scale = 0
        gam1 = beta[i + 1] ** 2.0 / c2
        eps = rho[i + 1] / rho[i]
        eta = 2.0 * (gam0 - eps * gam1)
        a = eps + eta
        ap = a - 1.0
        b = 1.0 - eta
        bp = b - 1.0
        gam0 = gam1

        r = (
            np.sqrt(1.0 - c2 / alpha[i] ** 2.0)
            if c < alpha[i]
            else np.sqrt(c2 / alpha[i] ** 2.0 - 1.0) * 1j
            if c > alpha[i]
            else 0.0
        )
        s = (
            np.sqrt(1.0 - c2 / beta[i] ** 2.0)
            if c < beta[i]
            else np.sqrt(c2 / beta[i] ** 2.0 - 1.0) * 1j
            if c > beta[i]
            else 0.0
        )

        if c < alpha[i]:
            Ca = np.cosh(wvno * r * d[i])
            Sa = np.sinh(wvno * r * d[i])
        elif c > alpha[i]:
            Ca = np.cos(wvno * r.imag * d[i])
            Sa = np.sin(wvno * r.imag * d[i]) * 1j
        else:
            Ca = 1.0
            Sa = 0.0

        if c < beta[i]:
            Cb = np.cosh(wvno * s * d[i])
            Sb = np.sinh(wvno * s * d[i])

            # Handle hyperbolic overflow
            if wvno * s.real * d[i] > 80.0:
                scale = 1
                Cb /= Ca
                Sb /= Ca

        elif c > beta[i]:
            Cb = np.cos(wvno * s.imag * d[i])
            Sb = np.sin(wvno * s.imag * d[i]) * 1j

        else:
            Cb = 1.0
            Sb = 0.0

        if i == 0 and llw == 0:
            Cb = 1.0
            Sb = 0.0

        p1 = Cb * X[1] + s * Sb * X[2]
        p2 = Cb * X[3] + s * Sb * X[4]
        p3 = Cb * X[2]
        p4 = Cb * X[4]
        if c == beta[i]:
            p3 = p3 + wvno * d[i] * X[1]
            p4 = p4 + wvno * d[i] * X[3]
        else:
            p3 = p3 + Sb * X[1] / s
            p4 = p4 + Sb * X[3] / s

        if scale == 1:
            q1 = p1 - r * p2
            q3 = p3 - r * p4
            q2 = p4
            q4 = p2
            if c != alpha[i]:
                q2 -= p3 / r
                q4 -= p1 / r
        else:
            q1 = Ca * p1 - r * Sa * p2
            q3 = Ca * p3 - r * Sa * p4
            q2 = Ca * p4
            q4 = Ca * p2
            if c == alpha[i]:
                q2 -= wvno * d[i] * p3
                q4 -= wvno * d[i] * p1
            else:
                q2 -= Sa * p3 / r
                q4 -= Sa * p1 / r

        y1 = a * q1
        y2 = ap * q2
        z1 = bp * q1
        z2 = b * q2
        if scale == 0:
            y1 = y1 + ap * X[0]
            y2 = y2 + a * X[0]
            z1 = z1 + b * X[0]
            z2 = z2 + bp * X[0]

        X[0] = bp * y1 + b * y2
        X[1] = a * y1 + ap * y2
        X[2] = eps * q3
        X[3] = eps * q4
        X[4] = bp * z1 + b * z2
        X, _ = normc_vector(X, 5)

    r = (
        np.sqrt(1.0 - c2 / alpha[-1] ** 2)
        if c < alpha[-1]
        else np.sqrt(c2 / alpha[-1] ** 2 - 1.0) * 1j
        if c > alpha[-1]
        else 0.0
    )
    s = (
        np.sqrt(1.0 - c2 / beta[-1] ** 2)
        if c < beta[-1]
        else np.sqrt(c2 / beta[-1] ** 2 - 1.0) * 1j
        if c > beta[-1]
        else 0.0
    )

    return np.real(X[1] + s * X[3] - r * (X[3] + s * X[4]))
