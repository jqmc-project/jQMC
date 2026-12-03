"""Exact references for determinant-weighted single-electron-move quantities.

A candidate configuration moves one electron, so its geminal ``G'`` differs from the
base ``G`` in one row (up move) or one column (dn move). Near a node of ``G'`` the
inverse ``G'^-1`` and every log-derivative ``d ln det G'`` are intrinsically
ill-conditioned, while their determinant-weighted forms are polynomials in the matrix
entries: the ratio ``R = det G' / det G`` and the ratio-weighted inverse
``N' = R G'^-1 = adj(G') / det G``. These are computed here with exact rational
(``fractions``) arithmetic on the fp64 geminal tables of the backend under test, so a
backend is judged against the exact value of its own inputs. Complex (twist) tables use
exact Gaussian rationals.

Candidates are physical one-electron moves placed on or next to a node of ``G'``: the
moved electron is put exactly on another same-spin electron (two identical rows or
columns, ``R = 0`` exactly), or placed next to a node by a bisection of its position on the
ratio.
"""

# Copyright (C) 2024- Kosuke Nakano
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in
#   the documentation and/or other materials provided with the
#   distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import numpy as np


class _Gauss:
    """Exact Gaussian rational ``re + i im`` (both ``Fraction``)."""

    __slots__ = ("re", "im")

    def __init__(self, re: Fraction, im: Fraction = Fraction(0)) -> None:
        self.re, self.im = re, im

    def __add__(self, o: _Gauss) -> _Gauss:
        return _Gauss(self.re + o.re, self.im + o.im)

    def __sub__(self, o: _Gauss) -> _Gauss:
        return _Gauss(self.re - o.re, self.im - o.im)

    def __mul__(self, o: _Gauss) -> _Gauss:
        return _Gauss(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def __truediv__(self, o: _Gauss) -> _Gauss:
        d = o.re * o.re + o.im * o.im
        return _Gauss((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)

    def __neg__(self) -> _Gauss:
        return _Gauss(-self.re, -self.im)

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def __complex__(self) -> complex:
        return complex(float(self.re), float(self.im))


def _exact_matrix(m: np.ndarray) -> list[list[_Gauss]]:
    m = np.asarray(m)
    if np.iscomplexobj(m):
        return [[_Gauss(Fraction(float(x.real)), Fraction(float(x.imag))) for x in row] for row in m]
    return [[_Gauss(Fraction(float(x))) for x in row] for row in m]


def _det(m: list[list[_Gauss]]) -> _Gauss:
    """Exact determinant by fraction-exact Gaussian elimination."""
    m = [row[:] for row in m]
    n = len(m)
    det = _Gauss(Fraction(1))
    for c in range(n):
        p = next((r for r in range(c, n) if not m[r][c].is_zero()), None)
        if p is None:
            return _Gauss(Fraction(0))
        if p != c:
            m[c], m[p] = m[p], m[c]
            det = -det
        det = det * m[c][c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    return det


def moved_configuration(
    r_up: np.ndarray,
    r_dn: np.ndarray,
    spin_up: bool,
    index: int,
    position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The configuration with electron ``index`` of one spin at ``position``."""
    up, dn = np.array(r_up, dtype=np.float64), np.array(r_dn, dtype=np.float64)
    (up if spin_up else dn)[index] = position
    return up, dn


def node_candidate(
    geminal: Callable[[np.ndarray, np.ndarray], np.ndarray],
    r_up: np.ndarray,
    r_dn: np.ndarray,
    spin_up: bool,
    index: int,
    target: str | float,
    cell: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A one-electron candidate whose ratio is on a node (``"coincident"``) or near ``target``.

    ``geminal(r_up, r_dn)`` is the backend's fp64 geminal table. ``"coincident"`` puts the
    moved electron on the other same-spin electron (``G'`` then has two identical rows or
    columns). A float target is reached within a factor two (or as closely as float32-rounded
    tables resolve the ratio, in mixed precision): for a real geminal by bisecting
    the segment from the electron to a point beyond a node (a fixed PCG64 cloud around the
    electron, plus uniform points of the simulation ``cell`` when given), for a complex one by
    bisecting the offset of the moved electron from another same-spin electron on ``|R|``. This is a
    construction aid on the fp64 ratio only; the reference is the exact ratio of the
    configuration it returns.
    """
    same = r_up if spin_up else r_dn
    if target == "coincident":
        partner = (index + 1) % len(same)
        return moved_configuration(r_up, r_dn, spin_up, index, np.asarray(same[partner]))
    g0 = np.asarray(geminal(r_up, r_dn))
    x0 = np.linalg.inv(g0)

    def ratio_at(p: np.ndarray) -> complex:
        up, dn = moved_configuration(r_up, r_dn, spin_up, index, p)
        g1 = np.asarray(geminal(up, dn))
        if spin_up:
            return complex(1.0 + (g1[index] - g0[index]) @ x0[:, index])
        return complex(1.0 + x0[index] @ (g1[:, index] - g0[:, index]))

    rng = np.random.default_rng(index + (0 if spin_up else 1000))
    start = np.asarray(same[index], dtype=np.float64)
    cloud = [start + rng.normal(scale=scale, size=3) for scale in (1.5, 3.0) for _ in range(256)]
    if cell is not None:
        cloud += list(rng.uniform(size=(1024, 3)) @ np.asarray(cell))
    if not np.iscomplexobj(g0):
        # Real ratio: bisect the segment from the electron (R = 1) to a cloud point beyond a
        # node (R < 0); the continuous ratio takes every value in between.
        beyond = next((q for q in cloud if ratio_at(q).real < 0.0), None)
        if beyond is None:
            raise AssertionError("no node of the moved geminal around the electron")
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            p = start + mid * (beyond - start)
            r = ratio_at(p).real
            if abs(r - target) <= 0.5 * target:
                return moved_configuration(r_up, r_dn, spin_up, index, p)
            lo, hi = (mid, hi) if r > target else (lo, mid)
        # Tables rounded to float32 (mixed precision) resolve the ratio only to their own
        # rounding: the bisection then ends at the closest candidate the tables allow.
        return moved_configuration(r_up, r_dn, spin_up, index, start + lo * (beyond - start))

    # Complex ratio: the zeros of a complex ratio are curves, which a line search does not
    # meet. Move the electron a distance delta off another same-spin electron (two nearly
    # identical rows or columns, |R| ~ |c| delta) and bisect delta on |R|.
    if len(same) < 2:
        raise AssertionError("a complex near-node candidate needs two electrons of the moved spin")
    partner = np.asarray(same[(index + 1) % len(same)], dtype=np.float64)
    direction = np.array([0.6, 0.48, 0.64])
    lo, hi = 0.0, 1.0
    if abs(ratio_at(partner + hi * direction)) <= target:
        raise AssertionError(f"|R| at the largest offset is already below {target}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        p = partner + mid * direction
        r = abs(ratio_at(p))
        if abs(r - target) <= 0.5 * target:
            return moved_configuration(r_up, r_dn, spin_up, index, p)
        lo, hi = (mid, hi) if r < target else (lo, mid)
    return moved_configuration(r_up, r_dn, spin_up, index, partner + hi * direction)


def exact_drift_numerators(
    g_base: np.ndarray, g_moved: np.ndarray, d_moved: np.ndarray, n_up: int
) -> tuple[complex | float, np.ndarray]:
    """Exact ``R`` and determinant drift numerators ``R d ln det G' / dr`` of every electron.

    ``d_moved[i, j, e, c]`` is ``dG'[i, j] / dr_{e, c}`` at the moved configuration (electrons
    up first, ``n_up`` of them): an up electron ``e`` moves row ``e`` of ``G'``, a down electron
    ``l = e - n_up`` column ``l``. The numerator of electron ``e`` along ``c`` is
    ``det(G' with that row (column) replaced by its derivative) / det G``, i.e. the derivative
    of ``det G'`` over ``det G``, computed in exact rational arithmetic on the fp64 tables and
    rounded once. Returns ``(R, numerators (n_e, 3))``.
    """
    base, moved = _exact_matrix(g_base), _exact_matrix(g_moved)
    det_base = _det(base)
    n = len(moved)
    n_e = d_moved.shape[2]
    complex_tables = np.iscomplexobj(g_base) or np.iscomplexobj(d_moved)
    out = np.zeros((n_e, 3), dtype=np.complex128)
    for e in range(n_e):
        for c in range(3):
            d = _exact_matrix(d_moved[:, :, e, c])
            m = [row[:] for row in moved]
            if e < n_up:
                m[e] = d[e][:]
            else:
                col = e - n_up
                for i in range(n):
                    m[i][col] = d[i][col]
            out[e, c] = complex(_det(m) / det_base)
    ratio = complex(_det(moved) / det_base)
    if not complex_tables:
        return ratio.real, out.real
    return ratio, out
