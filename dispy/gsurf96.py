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

"""
import numpy as np
from numba import jit


def jitted(*args, **kwargs):
    """Custom :func:`jit` with default options."""
    kwargs.update(
        {
            "nopython": False,
            "nogil": True,
            "fastmath": True,
            # "boundscheck": False,
            "cache": True,
        }
    )
    return jit(*args, **kwargs)


twopi = 2.0 * np.pi

@jitted 
def normc(ee, nmat):
    """Normalize Haskell or Dunkin vectors."""
    t1 = 0.0
    for i in range(nmat):
        t1 = max(t1, np.abs(ee[i]))

    if t1 < 1.0e-40:
        t1 = 1.0

    for i in range(nmat):
        ee[i] /= t1

    ex = np.log(t1)
    return ee, ex


@jitted 
def dnka(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz):
    """Dunkin's matrix."""
    ca = np.zeros((5, 5), dtype=np.float64)

    gamm1 = gam - 1.0
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1

    rho2 = rho * rho
    a0pq = a0 - cpcq
    t = -2.0 * wvno2

    ca[0, 0] = cpcq - 2.0 * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy
    ca[0, 1] = (wvno2 * cpy - cqx) / rho
    ca[0, 2] = -(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho
    ca[0, 3] = (cpz - wvno2 * cqw) / rho
    ca[0, 4] = -(2.0 * wvno2 * a0pq + xz + wvno2 * wvno2 * wy) / rho2

    ca[1, 0] = (gmgmk * cpz - gm1sq * cqw) * rho
    ca[1, 1] = cpcq
    ca[1, 2] = gammk * cpz - gamm1 * cqw
    ca[1, 3] = -wz
    ca[1, 4] = ca[0, 3]

    ca[3, 0] = (gm1sq * cpy - gmgmk * cqx) * rho
    ca[3, 1] = -xy
    ca[3, 2] = gamm1 * cpy - gammk * cqx
    ca[3, 3] = ca[1, 1]
    ca[3, 4] = ca[0, 1]

    ca[4, 0] = (
        -(2.0 * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * xz + gm1sq * gm1sq * wy) * rho2
    )
    ca[4, 1] = ca[3, 0]
    ca[4, 2] = (
        -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy)
        * rho
    )
    ca[4, 3] = ca[1, 0]
    ca[4, 4] = ca[0, 0]

    ca[2, 0] = t * ca[4, 2]
    ca[2, 1] = t * ca[3, 2]
    ca[2, 2] = a0 + 2.0 * (cpcq - ca[0, 0])
    ca[2, 3] = t * ca[1, 2]
    ca[2, 4] = t * ca[0, 2]

    return ca


@jitted 
def var(p, q, ra, rb, wvno, xka, xkb, dpth):
    """Find variables cosP, cosQ, sinP, sinQ..."""
    # Examine P-wave eigenfunctions
    # Checking whether c > vp, c = vp or c < vp
    pex = 0.0
    if wvno < xka:
        sinp = np.sin(p)
        w = sinp / ra
        x = -ra * sinp
        cosp = np.cos(p)
    elif wvno == xka:
        cosp = 1.0
        w = dpth
        x = 0.0
    elif wvno > xka:
        pex = p
        fac = np.exp(-2.0 * p) if p < 16.0 else 0.0
        cosp = (1.0 + fac) * 0.5
        sinp = (1.0 - fac) * 0.5
        w = sinp / ra
        x = ra * sinp

    # Examine S-wave eigenfunctions
    # Checking whether c > vs, c = vs or c < vs
    sex = 0.0
    if wvno < xkb:
        sinq = np.sin(q)
        y = sinq / rb
        z = -rb * sinq
        cosq = np.cos(q)
    elif wvno == xkb:
        cosq = 1.0
        y = dpth
        z = 0.0
    elif wvno > xkb:
        sex = q
        fac = np.exp(-2.0 * q) if q < 16.0 else 0.0
        cosq = (1.0 + fac) * 0.5
        sinq = (1.0 - fac) * 0.5
        y = sinq / rb
        z = rb * sinq

    # Form eigenfunction products for use with compound matrices
    exa = pex + sex
    a0 = np.exp(-exa) if exa < 60.0 else 0.0
    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z

    qmp = sex - pex
    fac = np.exp(qmp) if qmp > -40.0 else 0.0
    cosq *= fac
    y *= fac
    z *= fac

    return w, cosp, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


@jitted 
def dltar1(wvno, omega, d, a, b, rho, llw):
    """Love-wave period equation."""
    beta1 = b[-1]
    rho1 = rho[-1]
    xkb = omega / beta1
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    e1 = rho1 * rb
    e2 = 1.0 / (beta1 * beta1)

    for m in range(len(d) - 2, llw, -1):
        beta1 = b[m]
        rho1 = rho[m]
        xmu = rho1 * beta1 * beta1
        xkb = omega / beta1
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)
        q = d[m] * rb

        if wvno < xkb:
            sinq = np.sin(q)
            y = sinq / rb
            z = -rb * sinq
            cosq = np.cos(q)
        elif wvno == xkb:
            cosq = 1.0
            y = d[m]
            z = 0.0
        else:
            fac = np.exp(-2.0 * q) if q < 16.0 else 0.0
            cosq = (1.0 + fac) * 0.5
            sinq = (1.0 - fac) * 0.5
            y = sinq / rb
            z = rb * sinq

        e10 = e1 * cosq + e2 * xmu * z
        e20 = e1 * y / xmu + e2 * cosq
        xnor = np.abs(e10)
        ynor = np.abs(e20)
        xnor = max(xnor, ynor)
        if xnor < 1.0e-40:
            xnor = 1.0
        e1 = e10 / xnor
        e2 = e20 / xnor

    return e1


@jitted 
def dltar4(wvno, omega, d, a, b, rho, llw):
    """Rayleigh-wave period equation."""
    e = np.zeros(5, dtype=np.float64)
    ee = np.zeros(5, dtype=np.float64)

    omega = max(omega, 1.0e-4)
    wvno2 = wvno * wvno
    xka = omega / a[-1]
    xkb = omega / b[-1]
    wvnop = wvno + xka
    wvnom = np.abs(wvno - xka)
    ra = np.sqrt(wvnop * wvnom)
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    t = b[-1] / omega

    # E matrix for the bottom half-space
    gammk = 2.0 * t * t
    gam = gammk * wvno2
    gamm1 = gam - 1.0
    rho1 = rho[-1]
    e[0] = rho1 * rho1 * (gamm1 * gamm1 - gam * gammk * ra * rb)
    e[1] = -rho1 * ra
    e[2] = rho1 * (gamm1 - gammk * ra * rb)
    e[3] = rho1 * rb
    e[4] = wvno2 - ra * rb

    # Matrix multiplication from bottom layer upward
    for m in range(len(d) - 2, llw, -1):
        xka = omega / a[m]
        xkb = omega / b[m]
        t = b[m] / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)

        dpth = d[m]
        rho1 = rho[m]
        p = ra * dpth
        q = rb * dpth

        # Evaluate cosP, cosQ...
        _, _, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = var(
            p, q, ra, rb, wvno, xka, xkb, dpth
        )

        # Evaluate Dunkin's matrix
        ca = dnka(wvno2, gam, gammk, rho1, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz)

        for i in range(5):
            ee[i] = 0.0
            for j in range(5):
                ee[i] += e[j] * ca[j, i]

        ee, _ = normc(ee, 5)
        for i in range(5):
            e[i] = ee[i]

    if llw == 0:
        xka = omega / a[0]
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        dpth = d[0]
        rho1 = rho[0]
        p = ra * dpth
        w, cosp, _, _, _, _, _, _, _, _, _, _ = var(
            p, q, ra, 1.0e-5, wvno, xka, xkb, dpth
        )
        dlt = cosp * e[0] - rho1 * w * e[1]
    else:
        dlt = e[0]

    return dlt


def dltar4_vector(pvs_lists, t_lists, d, alpha, beta, rho, llw=-1, device="cpu"):
    """
    Rayleigh-wave period equation.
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
    omega = twopi / t_lists
    wvno = (1 / pvs_lists * omega)

    # Preallocate Dunkin's matrix [station,pvs_points,5,5]
    ca = np.empty((pvs_lists.shape[0], pvs_lists.shape[1], 5, 5))

    # dunkin's matrix [station,pvs_points,vs,5]
    e = np.zeros((wvno.shape[0], wvno.shape[1], alpha.shape[1], 5))
    omega = np.maximum(omega, 1.0e-4)
    wvno2 = wvno * wvno
    xka = omega / alpha[:, -1]  # 修改为直接索引最后一列
    xkb = omega / beta[:, -1]
    wvnop = wvno + xka
    wvnom = np.abs(wvno - xka)
    ra = np.sqrt(wvnop * wvnom)
    wvnop = wvno + xkb
    wvnom = np.abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom)
    t = beta[:, -1] / omega

    # E matrix for the bottom half-space
    gammk = 2.0 * t * t
    gam = gammk * wvno2
    gamm1 = gam - 1.0
    rho1 = rho[:, -1]
    e[:, :, -1, 0] = rho1 * rho1 * (gamm1 * gamm1 - gam * gammk * ra * rb)
    e[:, :, -1, 1] = -rho1 * ra
    e[:, :, -1, 2] = rho1 * (gamm1 - gammk * ra * rb)
    e[:, :, -1, 3] = rho1 * rb
    e[:, :, -1, 4] = wvno2 - ra * rb
    # Matrix multiplication from bottom layer upward
    for m in range(d.shape[-1] - 2, llw, -1):
        xka = omega / alpha[:, m]  # 这个操作可能也需要修改
        xkb = omega / beta[:, m]
        t = beta[:, m] / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        wvnop = wvno + xkb
        wvnom = np.abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom)

        dpth = np.ones_like(wvno) * d[:, m]
        rho1 = rho[:, m]
        p = ra * dpth
        q = rb * dpth
        # 省略一些中间的计算
        e_temp = e[:, :, m + 1, :]
        ee = np.matmul(e_temp, ca)

        e[:, :, m, :] = ee[:, :, 0, :]

    if llw == 0:
        xka = omega / alpha[0]
        wvnop = wvno + xka
        wvnom = np.abs(wvno - xka)
        ra = np.sqrt(wvnop * wvnom)
        dpth = d[0]
        rho1 = rho[0]
        p = ra * dpth
        w, cosp, _, _, _, _, _, _, _, _, _, _ = var_vector(
            p, q, ra, 1.0e-5, wvno, xka, xkb, dpth
        )
        dlt = cosp * e[:, 0, 0] - rho1 * w * e[:, 0, 1]
    else:
        dlt = e[:, :, 0, 0]
    return dlt



def dnka_vector(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz, ca):
    """
    Dunkin's matrix.
    """
    gamm1 = gam - 1.0
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1
    rho2 = rho * rho
    a0pq = a0 - cpcq
    t = -2.0 * wvno2
    ca = np.zeros_like(ca)

    ca[:, :, 0, 0] = cpcq - 2.0 * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy
    ca[:, :, 0, 1] = (wvno2 * cpy - cqx) / rho
    ca[:, :, 0, 2] = -(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho
    ca[:, :, 0, 3] = (cpz - wvno2 * cqw) / rho
    ca[:, :, 0, 4] = -(2.0 * wvno2 * a0pq + xz + wvno2 * wvno2 * wy) / rho2

    ca[:, :, 1, 0] = (gmgmk * cpz - gm1sq * cqw) * rho
    ca[:, :, 1, 1] = cpcq
    ca[:, :, 1, 2] = gammk * cpz - gamm1 * cqw
    ca[:, :, 1, 3] = -wz
    ca[:, :, 1, 4] = (cpz - wvno2 * cqw) / rho

    ca[:, :, 3, 0] = (gm1sq * cpy - gmgmk * cqx) * rho
    ca[:, :, 3, 1] = -xy
    ca[:, :, 3, 2] = gamm1 * cpy - gammk * cqx
    ca[:, :, 3, 3] = cpcq
    ca[:, :, 3, 4] = (wvno2 * cpy - cqx) / rho

    ca[:, :, 4, 0] = (
            -(2.0 * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * xz + gm1sq * gm1sq * wy) * rho2
    )
    ca[:, :, 4, 1] = (gm1sq * cpy - gmgmk * cqx) * rho
    ca[:, :, 4, 2] = (
            -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy)
            * rho
    )
    ca[:, :, 4, 3] = (gmgmk * cpz - gm1sq * cqw) * rho
    ca[:, :, 4, 4] = cpcq - 2.0 * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy

    ca[:, :, 2, 0] = t * (-(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy) * rho)
    ca[:, :, 2, 1] = t * (gamm1 * cpy - gammk * cqx)
    ca[:, :, 2, 2] = a0 + 2.0 * (cpcq - ca[:, :, 0, 0])
    ca[:, :, 2, 3] = t * (gammk * cpz - gamm1 * cqw)
    ca[:, :, 2, 4] = t * (-(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho)
    return ca


def var_vector(p, q, ra, rb, wvno, xka, xkb, dpth):
    """
    Find variables cosP, cosQ, sinP, sinQ...

    """
    # Examine P-wave eigenfunctions
    # Checking whether c > vp, c = vp or c < vp
    pex = np.zeros_like(wvno)
    fac = np.zeros_like(wvno)
    sinp = np.zeros_like(wvno)
    w = np.zeros_like(wvno)
    x = np.zeros_like(wvno)
    cosp = np.zeros_like(wvno)
    # wvno < xka
    mask = wvno < xka
    sinp[mask] = np.sin(p[mask])
    w[mask] = sinp[mask] / ra[mask]
    x[mask] = -ra[mask] * sinp[mask]
    cosp[mask] = np.cos(p[mask])

    # wvno > xka
    mask = wvno > xka
    pex[mask] = p[mask]
    mask1 = (wvno > xka) & (p < 16.0)
    fac[mask1] = np.exp(-2.0 * p[mask1])
    cosp[mask] = (1.0 + fac[mask]) * 0.5
    sinp[mask] = (1.0 - fac[mask]) * 0.5
    w[mask] = sinp[mask] / ra[mask]
    x[mask] = ra[mask] * sinp[mask]

    # wvno = xka
    mask = wvno == xka
    cosp[mask] = 1.0
    w[mask] = dpth[mask]
    x[mask] = 0.0

    # Examine S-wave eigenfunctions
    # Checking whether c > vs, c = vs or c < vs
    sex = np.zeros_like(wvno)
    fac = np.zeros_like(wvno)
    sinq = np.zeros_like(wvno)
    y = np.zeros_like(wvno)
    z = np.zeros_like(wvno)
    cosq = np.zeros_like(wvno)
    # wvno < xkb
    mask = wvno < xkb
    sinq[mask] = np.sin(q[mask])
    y[mask] = sinq[mask] / rb[mask]
    z[mask] = -rb[mask] * sinq[mask]
    cosq[mask] = np.cos(q[mask])

    # wvno > xkb
    mask = wvno > xkb
    sex[mask] = q[mask]
    mask1 = (wvno > xkb) & (q < 16.0)  # 同时满足wvno>xkb和q<16.0的条件
    fac[mask1] = np.exp(-2.0 * q[mask1])
    cosq[mask] = (1.0 + fac[mask]) * 0.5
    sinq[mask] = (1.0 - fac[mask]) * 0.5
    y[mask] = sinq[mask] / rb[mask]
    z[mask] = rb[mask] * sinq[mask]

    # wvno = xkb
    mask = wvno == xkb
    cosq[mask] = 1.0
    y[mask] = dpth[mask]
    z[mask] = 0.0

    # Form eigenfunction products for use with compound matrices
    a0 = np.zeros_like(wvno)
    exa = pex + sex
    a0[exa < 60.0] = np.exp(-exa[exa < 60.0])
    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z

    # the behind is not using for calculate the parameter which will change the parameter when gradients backpropagation,you can't uncommond it.
    # fac = np.zeros_like(wvno)
    # qmp = sex - pex
    # fac[qmp>-40.0] = np.exp(qmp[qmp>-40.0])
    # cosq *= fac
    # y *= fac
    # z *= fac

    return w, cosp, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


@jitted 
def fast_delta(wvno, omega, d, alpha, beta, rho, llw):
    """
    Fast delta matrix.

    After Buchen and Ben-Hador (1996).

    """
    # Handle water layer
    if llw == 0:
        beta = beta * 1.0
        beta[0] = 1.0e-8

    # Initialize arrays
    mmax = len(d)

    mu = np.zeros(mmax)
    gam = np.zeros(mmax)
    t = np.zeros(mmax)

    r = np.zeros(mmax, dtype=np.complex_)
    s = np.zeros(mmax, dtype=np.complex_)
    Ca = np.ones(mmax - 1, dtype=np.complex_)
    Cb = np.ones(mmax - 1, dtype=np.complex_)
    Sa = np.zeros(mmax - 1, dtype=np.complex_)
    Sb = np.zeros(mmax - 1, dtype=np.complex_)

    eps = np.zeros(mmax - 1, dtype=np.complex_)
    eta = np.zeros(mmax - 1, dtype=np.complex_)
    a = np.zeros(mmax - 1, dtype=np.complex_)
    ap = np.zeros(mmax - 1, dtype=np.complex_)
    b = np.zeros(mmax - 1, dtype=np.complex_)
    bp = np.zeros(mmax - 1, dtype=np.complex_)
    scale = np.zeros(mmax - 1, dtype=np.int32)

    X = np.zeros(5, dtype=np.complex_)

    # Phase velocity
    c = omega / wvno
    c2 = c * c

    # Layer eigenfunctions and other variables
    for i in range(mmax):
        mu[i] = rho[i] * beta[i] ** 2
        gam[i] = beta[i] ** 2 / c2
        t[i] = 2.0 - c2 / beta[i] ** 2

        if c < alpha[i]:
            r[i] = np.sqrt(1.0 - c2 / alpha[i] ** 2)
        elif c > alpha[i]:
            r[i] = np.sqrt(c2 / alpha[i] ** 2 - 1.0) * 1j

        if c < beta[i]:
            s[i] = np.sqrt(1.0 - c2 / beta[i] ** 2)
        elif c > beta[i]:
            s[i] = np.sqrt(c2 / beta[i] ** 2 - 1.0) * 1j

    for i in range(mmax - 1):
        eps[i] = rho[i + 1] / rho[i]
        eta[i] = 2.0 * (gam[i] - eps[i] * gam[i + 1])
        a[i] = eps[i] + eta[i]
        ap[i] = a[i] - 1.0
        b[i] = 1.0 - eta[i]
        bp[i] = b[i] - 1.0

        if c < alpha[i]:
            Ca[i] = np.cosh(wvno * r[i] * d[i])
            Sa[i] = np.sinh(wvno * r[i] * d[i])
        elif c > alpha[i]:
            Ca[i] = np.cos(wvno * r[i].imag * d[i])
            Sa[i] = np.sin(wvno * r[i].imag * d[i]) * 1j

        if c < beta[i]:
            Cb[i] = np.cosh(wvno * s[i] * d[i])
            Sb[i] = np.sinh(wvno * s[i] * d[i])

            # Handle hyperbolic overflow
            if wvno * s[i].real * d[i] > 80.0:
                scale[i] = 1
                Cb[i] /= Ca[i]
                Sb[i] /= Ca[i]

        elif c > beta[i]:
            Cb[i] = np.cos(wvno * s[i].imag * d[i])
            Sb[i] = np.sin(wvno * s[i].imag * d[i]) * 1j

    if llw == 0:
        Cb[0] = 1.0
        Sb[0] = 0.0

    # Rayleigh-wave fast delta matrix
    X[0] = 2.0 * t[0]
    X[1] = -t[0] * t[0]
    X[4] = -4.0
    X *= mu[0] * mu[0]
    X, _ = normc(X, 5)

    for i in range(mmax - 1):
        p1 = Cb[i] * X[1] + s[i] * Sb[i] * X[2]
        p2 = Cb[i] * X[3] + s[i] * Sb[i] * X[4]
        p3 = Cb[i] * X[2]
        p4 = Cb[i] * X[4]
        if c == beta[i]:
            p3 += wvno * d[i] * X[1]
            p4 += wvno * d[i] * X[3]
        else:
            p3 += Sb[i] * X[1] / s[i]
            p4 += Sb[i] * X[3] / s[i]

        if scale[i] == 1:
            q1 = p1 - r[i] * p2
            q3 = p3 - r[i] * p4
            q2 = p4
            q4 = p2
            if c != alpha[i]:
                q2 -= p3 / r[i]
                q4 -= p1 / r[i]
        else:
            q1 = Ca[i] * p1 - r[i] * Sa[i] * p2
            q3 = Ca[i] * p3 - r[i] * Sa[i] * p4
            q2 = Ca[i] * p4
            q4 = Ca[i] * p2
            if c == alpha[i]:
                q2 -= wvno * d[i] * p3
                q4 -= wvno * d[i] * p1
            else:
                q2 -= Sa[i] * p3 / r[i]
                q4 -= Sa[i] * p1 / r[i]

        y1 = a[i] * q1
        y2 = ap[i] * q2
        z1 = bp[i] * q1
        z2 = b[i] * q2
        if scale[i] == 0:
            y1 += ap[i] * X[0]
            y2 += a[i] * X[0]
            z1 += b[i] * X[0]
            z2 += bp[i] * X[0]

        X[0] = bp[i] * y1 + b[i] * y2
        X[1] = a[i] * y1 + ap[i] * y2
        X[2] = eps[i] * q3
        X[3] = eps[i] * q4
        X[4] = bp[i] * z1 + b[i] * z2
        X, _ = normc(X, 5)

    return np.real(X[1] + s[-1] * X[3] - r[-1] * (X[3] + s[-1] * X[4]))


@jitted 
def dltar(wvno, omega, d, a, b, rho, ifunc, llw):
    """Select Rayleigh or Love wave period equation."""
    if ifunc == 1:
        return dltar1(wvno, omega, d, a, b, rho, llw)
    elif ifunc == 2:
        return dltar4(wvno, omega, d, a, b, rho, llw)
    else:
        return fast_delta(wvno, omega, d, a, b, rho, llw)


@jitted 
def nevill(t, c1, c2, del1, del2, d, a, b, rho, ifunc, llw):
    """Hybrid method for refining root once it has been bracketted."""
    x = np.zeros(20, dtype=np.float64)
    y = np.zeros(20, dtype=np.float64)

    # Initial guess
    omega = twopi / t
    c3 = 0.5 * (c1 + c2)
    del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw)
    nev = 1
    nctrl = 1

    while True:
        nctrl += 1
        if nctrl >= 100:
            break

        # Make sure new estimate is inside the previous values
        # If not, perform interval halving
        if c3 < min(c1, c2) or c3 > max(c1, c2):
            nev = 0
            c3 = 0.5 * (c1 + c2)
            del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw)

        s13 = del1 - del3
        s32 = del3 - del2

        # Define new bounds according to the sign of the period equation
        if np.sign(del3) * np.sign(del1) < 0.0:
            c2 = c3
            del2 = del3
        else:
            c1 = c3
            del1 = del3

        # Check for convergence
        if np.abs(c1 - c2) <= 1.0e-6 * c1:
            break

        # If the slopes are not the same between c1, c2 and c3
        # Do not use Neville iteration
        if np.sign(s13) != np.sign(s32):
            nev = 0

        # If the period equation differs by more than a factor of 10
        # Use interval halving to avoid poor behavior of polynomial fit
        ss1 = np.abs(del1)
        s1 = 0.01 * ss1
        ss2 = np.abs(del2)
        s2 = 0.01 * ss2
        if s1 > ss2 or s2 > ss1 or nev == 0:
            c3 = 0.5 * (c1 + c2)
            del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw)
            nev = 1
            m = 1
        else:
            if nev == 2:
                x[m - 1] = c3
                y[m - 1] = del3
            else:
                x[0] = c1
                y[0] = del1
                x[1] = c2
                y[1] = del2
                m = 1

            # Perform Neville iteration
            flag = 1
            for kk in range(m):
                j = m - kk
                denom = y[m] - y[j]
                if np.abs(denom) < 1.0e-10 * np.abs(y[m]):
                    flag = 0
                    break
                else:
                    x[j - 1] = (-y[j - 1] * x[j] + y[m] * x[j - 1]) / denom

            if flag:
                c3 = x[0]
                del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw)
                nev = 2
                m += 1
                m = min(m, 10)
            else:
                c3 = 0.5 * (c1 + c2)
                del3 = dltar(omega / c3, omega, d, a, b, rho, ifunc, llw)
                nev = 1
                m = 1

    return c3


@jitted 
def getsol(t1, c1, clow, dc, cm, betmx, ifirst, del1st, d, a, b, rho, ifunc, llw):
    """Bracket dispersion curve and then refine it."""
    # Bracket solution
    omega = twopi / t1
    del1 = dltar(omega / c1, omega, d, a, b, rho, ifunc, llw)
    del1st = del1 if ifirst else del1st
    idir = -1.0 if not ifirst and np.sign(del1st) * np.sign(del1) < 0.0 else 1.0

    # idir indicates the direction of the search for the true phase velocity from the initial estimate
    nstep = 0
    iret = False
    while True:
        nstep += 1
        if nstep > 2000:
            iret = True
            break

        c2 = c1 + idir * dc

        if c2 <= clow:
            idir = 1.0
            c1 = clow
        else:
            omega = twopi / t1
            del2 = dltar(omega / c2, omega, d, a, b, rho, ifunc, llw)
            if not np.isfinite(del2):
                iret = True
                break

            if np.sign(del1) != np.sign(del2):
                c1 = nevill(t1, c1, c2, del1, del2, d, a, b, rho, ifunc, llw)
                iret = (c1 > betmx) or (not np.isfinite(c1))
                break

            c1 = c2
            del1 = del2

            iret = (c1 >= betmx + dc) or (not np.isfinite(c1))
            if iret:
                break

    return c1, del1st, iret


@jitted 
def gtsolh(a, b):
    """Starting solution."""
    c = 0.95 * b

    for _ in range(5):
        gamma = b / a
        kappa = c / b
        k2 = kappa ** 2
        gk2 = (gamma * kappa) ** 2
        fac1 = np.sqrt(1.0 - gk2)
        fac2 = np.sqrt(1.0 - k2)
        fr = (2.0 - k2) ** 2 - 4.0 * fac1 * fac2
        frp = -4.0 * (2.0 - k2) * kappa
        frp += 4.0 * fac2 * gamma * gamma * kappa / fac1
        frp += 4.0 * fac1 * kappa / fac2
        frp /= b
        c -= fr / frp

    return c


@jitted 
def getc(t, d, a, b, rho, mode, ifunc, dc):
    """Get phase velocity dispersion curve."""
    # Initialize arrays
    kmax = len(t)
    c = np.zeros(kmax, dtype=np.float64)
    cg = np.zeros(kmax, dtype=np.float64)

    # Check for water layer
    llw = 0 if b[0] <= 0.0 else -1

    # Find the extremal velocities to assist in starting search
    betmx = -1.0e20
    betmn = 1.0e20
    mmax = len(d)
    for i in range(mmax):
        if b[i] > 0.01 and b[i] < betmn:
            betmn = b[i]
            jmn = i
            jsol = False
        elif b[i] < 0.01 and a[i] < betmn:
            betmn = a[i]
            jmn = i
            jsol = True
        betmx = max(betmx, b[i])

    # Solid layer solve halfspace period equation
    cc = betmn if jsol else gtsolh(a[jmn], b[jmn])

    # Back off a bit to get a starting value at a lower phase velocity
    cc *= 0.9
    c1 = cc
    cm = cc

    one = 1.0e-2
    onea = 1.5
    for iq in range(mode + 1):
        ibeg = 0
        iend = kmax

        del1st = 0.0
        for k in range(ibeg, iend):
            # Get initial phase velocity estimate to begin search
            ifirst = k == ibeg
            if ifirst and iq == 0:
                clow = cc
                c1 = cc
            elif ifirst and iq > 0:
                clow = c1
                c1 = c[ibeg] + one * dc
            elif not ifirst and iq > 0:
                clow = c[k] + one * dc
                c1 = max(c[k - 1], clow)
            elif not ifirst and iq == 0:
                clow = cm
                c1 = c[k - 1] - onea * dc

            # Bracket root and refine it
            c1, del1st, iret = getsol(
                t[k], c1, clow, dc, cm, betmx, ifirst, del1st, d, a, b, rho, ifunc, llw,
            )

            if iret:
                if iq > 0:
                    # 第一次失败 → 放宽条件再试一次
                    c1 = clow
                    # c1_new = c[k - 1] if k > 0 else cm  # 用前值或半空间值作初值
                    #
                    # c1_new, del1st_new, iret_new = getsol(
                    #     t[k], c1_new, clow_new, dc * 2, cm, betmx, ifirst, del1st,
                    #     d, a, b, rho, ifunc, llw
                    # )
                    # if not iret_new:
                    #     c1 = c1_new
                    # else:
                    #     # 还是失败 → 设 nan 或继承
                    #     c1 = c[k - 1] if k > 0 and not np.isnan(c[k - 1]) else np.nan
                    # for i in range(k, kmax):
                    #     cg[i] = 0.0
                    #
                    # if iq == mode:
                    #     return cg
                    # else:
                    #     c1 = 0.0
                    #     break
                else:
                    raise Exception("failed to find root for fundamental mode")

            c[k] = c1
            cg[k] = c[k]
            c1 = 0.0

    return cg


@jitted 
def surf96(t, d, a, b, rho, mode=0, itype=0, ifunc=2, dc=0.005, dt=0.025):
    """
    Get phase or group velocity dispersion curve.

    Parameters
    ----------
    t : array_like
        Periods (in s).
    d : array_like
        Layer thickness (in km).
    a : array_like
        Layer P-wave velocity (in km/s).
    b : array_like
        Layer S-wave velocity (in km/s).
    rho : array_like
        Layer density (in g/cm3).
    mode : int, optional, default 0
        Mode number (0 if fundamental).
    itype : int, optional, default 0
        Velocity type:
         - 0: phase velocity,
         - 1: group velocity.
    ifunc : int, optional, default 2
        Select wave type and algorithm for period equation:
         - 1: Love-wave (Thomson-Haskell method),
         - 2: Rayleigh-wave (Dunkin's matrix),
         - 3: Rayleigh-wave (fast delta matrix).
    dc : scalar, optional, default 0.005
        Phase velocity increment for root finding.
    dt : scalar, optional, default 0.025
        Frequency increment (%) for calculating group velocity.

    Returns
    -------
    array_like
        Phase or group dispersion velocity.

    """
    nt = len(t)
    t1 = np.empty(nt, dtype=np.float64)
    t2 = np.empty(nt, dtype=np.float64)

    if itype == 1:
        fac = 1.0 + dt
        for i in range(nt):
            t1[i] = t[i] / fac
    else:
        for i in range(nt):
            t1[i] = t[i]

    c1 = getc(t1, d, a, b, rho, mode, ifunc, dc)

    if itype == 1:
        fac = 1.0 - dt
        for i in range(nt):
            t2[i] = t[i] / fac

        c2 = getc(t2, d, a, b, rho, mode, ifunc, dc)

        for i in range(nt):
            if c2[i] > 0.0:
                t1i = 1.0 / t1[i]
                t2i = 1.0 / t2[i]
                c1[i] = (t1i - t2i) / (t1i / c1[i] - t2i / c2[i])
            else:
                c1[i] = 0.0

    return c1
