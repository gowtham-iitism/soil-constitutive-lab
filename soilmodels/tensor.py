"""Stress/strain algebra shared by every model.

Conventions
-----------
* Compression positive, stresses are EFFECTIVE stresses in kPa.
* Axes: y is vertical (axial), x and z are horizontal.
* A symmetric tensor with one shear component is stored as the 4-vector
      v = [xx, yy, zz, sqrt(2)*xy]            (Mandel notation)
  so that the tensor contraction a:b is the plain dot product a @ b.
* Lode angle theta runs from 0 deg (triaxial compression) to 60 deg
  (triaxial extension).
"""
from __future__ import annotations

import numpy as np

SQ2 = np.sqrt(2.0)
SQ3 = np.sqrt(3.0)
SQ23 = np.sqrt(2.0 / 3.0)
I2 = np.array([1.0, 1.0, 1.0, 0.0])
VOL = np.outer(I2, I2)
DEV = np.eye(4) - VOL / 3.0
PA = 101.3


def tr(v):
    return v[0] + v[1] + v[2]


def dev(v):
    return v - I2 * (tr(v) / 3.0)


def norm(v):
    return float(np.sqrt(v @ v))


def elastic_matrix(K, G):
    return K * VOL + 2.0 * G * DEV


def invariants(v):
    """p, q, cos(3 theta). Works on one 4-vector or on an array (4, n)."""
    p = (v[0] + v[1] + v[2]) / 3.0
    a, b, c, t2 = v[0] - p, v[1] - p, v[2] - p, v[3] ** 2 / 2.0
    j2 = 0.5 * (a * a + b * b + c * c) + t2
    j3 = c * (a * b - t2)
    q = np.sqrt(3.0 * j2 + 1e-18)
    c3 = np.clip(13.5 * j3 / (q**3 + 1e-12), -1.0, 1.0)
    return p, q, c3


def principal(v):
    """In-plane principal pair (major, minor) and the out-of-plane stress."""
    m = 0.5 * (v[0] + v[1])
    r = np.sqrt((0.5 * (v[1] - v[0])) ** 2 + 0.5 * v[3] ** 2)
    return m + r, m - r, v[2]


def principal_path(sig):
    """Principal stresses (n, 3) as [near-vertical, near-horizontal, sigma_z].

    The in-plane pair is labelled by continuity (nearest to a linear
    extrapolation), so a path that crosses the hydrostatic axis goes through it
    and does not bounce back, which is what sorting the values would show.
    """
    hi, lo, z = principal(sig.T)
    m, r = 0.5 * (hi + lo), 0.5 * (hi - lo)
    if np.abs(sig[:, 3]).max() < 1e-6 * (1 + np.abs(m).max()):  # no shear stress: the axes never turn
        d = 0.5 * (sig[:, 1] - sig[:, 0])
        return np.column_stack([m + d, m - d, z])
    d = np.zeros(len(r))
    first = np.argmax(r > 1e-6 * (1 + abs(m)))
    sgn = -1.0 if (sig[first, 0] - sig[first, 1]) > 1e-9 + abs(sig[first, 3]) else 1.0
    if abs(sig[first, 0] - sig[first, 1]) <= abs(sig[first, 3]) and sig[first, 3] < 0:
        sgn = -1.0
    prev = prev2 = 0.0
    for i in range(len(r)):
        if i <= first:
            d[i] = sgn * r[i]
        else:
            guess = 2 * prev - prev2
            d[i] = r[i] if abs(r[i] - guess) <= abs(-r[i] - guess) else -r[i]
        prev2, prev = prev, d[i]
    return np.column_stack([m + d, m - d, z])


def from_pq_theta(p, q, th):
    """Principal stresses for (p, q, theta). theta in radians, any range.

    Direction theta = 0 is triaxial compression along axis 1.
    """
    k = 2.0 * q / 3.0
    return (
        p + k * np.cos(th),
        p + k * np.cos(th - 2 * np.pi / 3),
        p + k * np.cos(th + 2 * np.pi / 3),
    )


def pi_plane(s1, s2, s3):
    """Cartesian coordinates in the deviatoric plane, axis 1 pointing up."""
    X = (s2 - s3) / SQ2
    Y = (2 * s1 - s2 - s3) / np.sqrt(6.0)
    return X, Y


def num_gradient(fun, sig):
    """d fun / d sig by vectorised central differences."""
    h = 1e-5 * (abs(sig[0] + sig[1] + sig[2]) / 3.0 + 1.0)
    pts = np.repeat(sig[:, None], 8, axis=1)
    i = np.arange(4)
    pts[i, i] += h
    pts[i, i + 4] -= h
    f = fun(pts)
    return (f[:4] - f[4:]) / (2 * h)


# --- Lode-angle shape functions g(theta), all with g(0) = 1 -------------------
def g_argyris(c3, c):
    """Smooth shape used by SANISAND; c = Me/Mc."""
    return 2.0 * c / ((1.0 + c) - (1.0 - c) * c3)


def g_mohr_coulomb(c3, sinphi):
    """Exact Mohr-Coulomb hexagon; sinphi = 0 gives the Tresca hexagon."""
    th = np.arccos(np.clip(c3, -1, 1)) / 3.0
    return (3 - sinphi) / (SQ3 * (1 + sinphi) * np.sin(th) + (3 - sinphi) * np.cos(th))


def cone_ratio(c3, k, kind):
    """q/p on the Matsuoka-Nakai ('mn') or Lade-Duncan ('ld') cone."""
    c3 = np.asarray(c3, float)
    lo, hi = np.zeros_like(c3), np.full_like(c3, 3.0)
    for _ in range(50):
        x = 0.5 * (lo + hi)
        i3 = 1 - x * x / 3 + 2 * x**3 * c3 / 27
        lhs = 9 - x * x if kind == "mn" else 27.0
        inside = lhs < k * i3
        lo, hi = np.where(inside, x, lo), np.where(inside, hi, x)
    return 0.5 * (lo + hi)