"""Cartesian GTO normalization factorial ratio without int64 overflow, XLA and Rust (issue #148).

A Cartesian primitive is ``c N x^nx y^ny z^nz exp(-a r^2)`` with the closed-form
normalization

    N^-2 = prod_i Gamma(n_i + 1/2) / (2 a)^(n_i + 1/2),

equivalently ``N^2 = (2a/pi)^(3/2) (8a)^l prod_i n_i! / (2 n_i)!``. The XLA, NumPy
overlap and basis-derivative paths read ``prod_i n_i! / (2 n_i)!`` from
``AOs_cart_gto_data._normalization_factorial_ratio_prim_jnp``. Multiplying
``scipy.special.factorial(..., exact=True)`` arrays, which are int64 whenever every
argument of the array is <= 20, wraps the products ``(2nx)! (2ny)! (2nz)!`` and
``nx! ny! nz!`` around int64 for lone or incomplete high-degree components: lone
(7,6,0) comes out 2.93 times too large, lone (7,7,0), (5,5,5) and (8,7,0) are NaN,
and the result depends on the other components of the leaf (a (13,0,0) companion
promotes the x factors to exact Python integers and hides the overflow, a (0,0,13)
companion does not). The Rust kernels compute the ratio in f64.

This module builds such leaves through the public ``AOs_cart_gto_data.build`` factory
and compares

* XLA ``compute_AOs``, ``compute_AOs_grad``, ``compute_AOs_laplacian`` and the fused
  ``compute_AOs_value_grad_lap``;
* the basis-derivative evaluator ``jqmc.derivatives.ao_deriv`` (value, gradient,
  Laplacian);
* Rust ``jqmc_rs.compute_AOs``, ``compute_AOs_grad`` and ``compute_AOs_laplacian``

with the closed form above, evaluated with ``math.lgamma`` and plain Python (no jqmc
code). Every AO has unit norm, so the coefficient of a one-primitive AO enters only
through its sign, and the diagonal of the analytic ``compute_overlap_matrix`` of a
one-primitive AO must equal 1, both exactly (closed form) and as a tensor Gauss-Hermite quadrature
of the squared Rust ``compute_AOs`` values (exact for these polynomial degrees).
Controls whose ratio was already correct ((6,6,0), (13,1,0), (7,6,0) with a (13,0,0)
companion) guard the leaf independence of the fixed ratio.

The second part covers the float64 factorial-product regime. Forming
``(2nx)! (2ny)! (2nz)!`` (or ``(8a)^l nx! ny! nz!``) as a float64 product overflows
once ``sum_i ln (2 n_i)! > 709``, e.g. at (50,50,0), and turns the normalization into 0,
Inf or NaN although the ratio and N are representable. For components up to the largest
representable ratio (lone (133,0,0)) the XLA stored ratio must equal the exact rational
``Fraction(prod_i n_i!, prod_i (2 n_i)!)`` rounded once, and the XLA and Rust value,
gradient and Laplacian must equal ``N`` times the closed-form polynomial and Gaussian
factors of the unit-norm AO with ``N^2 = (2a/pi)^(3/2) * float(Fraction((8a)^l prod_i n_i!/(2 n_i)!))``, and
agree with each other within the strict XLA/Rust consistency tolerance. A component whose
ratio is below the smallest normal float64 (lone (134,0,0), (100,100,0), (60,60,60)) must
be refused with a ValueError by both routes instead of a silent 0 or NaN.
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

from fractions import Fraction
from math import exp, factorial, lgamma, log, pi, sqrt

import numpy as np
import pytest

import jqmc_rs

pytestmark = pytest.mark.with_chdir

from jqmc._precision import get_tolerance, get_tolerance_min, get_tolerance_xla_rust_consistency
from jqmc.atomic_orbital import AOs_cart_gto_data, compute_AOs, compute_AOs_grad, compute_AOs_laplacian, compute_overlap_matrix
from jqmc.structure import Structure_data

#: case -> (components, exponent, coefficient, index of the probed AO)
_CASES = {
    # (2nx)! (2ny)! (2nz)! wrapped around int64 (every power of the leaf <= 10).
    "lone_7_6_0": ([(7, 6, 0)], 1.0, 1.0, 0),
    "lone_7_7_0": ([(7, 7, 0)], 1.0, 1.0, 0),
    "lone_5_5_5": ([(5, 5, 5)], 1.0, 1.0, 0),
    "lone_8_7_0": ([(8, 7, 0)], 1.0, 1.0, 0),
    "lone_10_2_0": ([(10, 2, 0)], 0.7, 0.8, 0),
    "lone_10_1_1": ([(10, 1, 1)], 1.3, 1.0, 0),
    # nx! ny! nz! wrapped around int64 (every power of the leaf <= 20).
    "lone_20_3_0": ([(20, 3, 0)], 1.0, 1.0, 0),
    "lone_13_13_0": ([(13, 13, 0)], 1.0, 1.0, 0),
    # A companion with a large z power does not promote the x and y factors.
    "pair_7_6_0_with_0_0_13": ([(7, 6, 0), (0, 0, 13)], 1.0, 1.0, 0),
    # Controls: no int64 overflow even in an int64 product.
    "control_lone_6_6_0": ([(6, 6, 0)], 1.0, 1.0, 0),
    "control_lone_13_1_0": ([(13, 1, 0)], 1.0, 1.0, 0),
    "control_pair_7_6_0_with_13_0_0": ([(7, 6, 0), (13, 0, 0)], 1.0, 1.0, 0),
}


def _closed_form(n, a, c, r):
    """Value, gradient and Laplacian of c N x^nx y^ny z^nz exp(-a r^2) (no jqmc code)."""
    l_tot = sum(n)
    ln_n = -0.5 * sum(lgamma(k + 0.5) - (k + 0.5) * log(2.0 * a) for k in n)
    x = [float(t) for t in r]
    r2 = sum(t * t for t in x)

    def mono(m):
        out = 1.0
        for xi, mi in zip(x, m):
            out *= xi**mi
        return out

    poly = mono(n)
    dpoly = []
    lap_poly = 0.0
    for i in range(3):
        m = list(n)
        if m[i] >= 1:
            k = m[i]
            m[i] -= 1
            dpoly.append(k * mono(m))
        else:
            dpoly.append(0.0)
        m = list(n)
        if m[i] >= 2:
            k = m[i]
            m[i] -= 2
            lap_poly += k * (k - 1) * mono(m)
    env = c * exp(ln_n - a * r2)
    val = env * poly
    grad = [env * (dpoly[i] - 2.0 * a * x[i] * poly) for i in range(3)]
    lap = env * (lap_poly - (4.0 * a * l_tot + 6.0 * a) * poly + 4.0 * a * a * r2 * poly)
    return val, grad, lap


def _points(n, a):
    """Radial maximum of |x^n e^{-a r^2}| along n, plus two nearby off-axis points."""
    rr = sqrt(max(sum(n), 1) / (2.0 * a))
    u = np.asarray(n, dtype=np.float64) + np.array([0.0, 0.0, 0.05])
    u /= np.linalg.norm(u)
    v = np.asarray(n, dtype=np.float64) + np.array([0.15, -0.1, 0.2]) * max(n)
    v /= np.linalg.norm(v)
    return np.stack([rr * u, 0.9 * rr * v, 1.1 * rr * u + np.array([0.0, 0.0, 0.1 * rr])])


def _build(comps, a, c):
    structure = Structure_data(
        pbc_flag=False,
        positions=np.zeros((1, 3)),
        atomic_numbers=(1,),
        element_symbols=("H",),
        atomic_labels=("H",),
    )
    k = len(comps)
    return AOs_cart_gto_data.build(
        structure_data=structure,
        nucleus_index=(0,) * k,
        num_ao=k,
        num_ao_prim=k,
        orbital_indices=tuple(range(k)),
        exponents=np.full(k, a, dtype=np.float64),
        coefficients=np.full(k, c, dtype=np.float64),
        angular_momentums=tuple(sum(n) for n in comps),
        polynominal_order_x=tuple(n[0] for n in comps),
        polynominal_order_y=tuple(n[1] for n in comps),
        polynominal_order_z=tuple(n[2] for n in comps),
    )


def _gauss_hermite_overlap_diag(values_fn, a, n_nodes):
    """Diagonal of int phi_mu^2 d^3r by tensor Gauss-Hermite quadrature of AO values.

    With nodes/weights for the weight exp(-t^2) and x = t / sqrt(2a),
    int f(x) exp(-2a x^2) dx = sum_k w_k f(x_k) / sqrt(2a); phi^2 = f exp(-2a r^2) with f a
    polynomial of per-axis degree 2 n_i, integrated exactly when 2 n_nodes - 1 >= 2 max n_i.
    """
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    x = t / sqrt(2.0 * a)
    gx, gy, gz = np.meshgrid(x, x, x, indexing="ij")
    wx, wy, wz = np.meshgrid(w, w, w, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    wts = (wx * wy * wz).ravel() / (2.0 * a) ** 1.5
    r2 = np.sum(pts * pts, axis=1)
    phi = np.asarray(values_fn(pts), dtype=np.float64)
    return np.sum(phi * phi * (np.exp(2.0 * a * r2) * wts)[None, :], axis=1)


@pytest.mark.light
@pytest.mark.parametrize("case", list(_CASES))
def test_cartesian_normalization_factorial_ratio_has_no_int64_overflow(case):
    """Rust fields of lone high-degree Cartesian components are exact and match the XLA overlap diagonal.

    Each case builds its leaf with ``AOs_cart_gto_data.build``;
    the Rust value, gradient and Laplacian must equal the lgamma closed form within the strict
    ao_eval / ao_grad_lap tolerances, and a Gauss-Hermite quadrature of the Rust values must
    equal 1 and agree with the analytic XLA overlap diagonal.
    int64 factorial products wrap around here, giving a wrong scale or NaN.
    """
    comps, a, c, probe = _CASES[case]
    aos = _build(comps, a, c)
    r = _points(comps[probe], a)
    # Every AO has unit norm: the coefficient of a one-primitive AO enters only
    # through its sign (the lone (10,2,0) case stores 0.8).
    unit_c = float(np.sign(c))

    atol_v, rtol_v = get_tolerance("ao_eval", "strict")
    atol_g, rtol_g = get_tolerance("ao_grad_lap", "strict")
    atol_s, rtol_s = get_tolerance_min(("det_eval",), "strict")

    def close(actual, expected, atol, rtol, what):
        actual = np.asarray(actual, dtype=np.float64)
        assert actual.shape == expected.shape, what
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=what)

    ref_val = np.zeros((len(comps), r.shape[0]))
    ref_grad = np.zeros((3, len(comps), r.shape[0]))
    ref_lap = np.zeros((len(comps), r.shape[0]))
    for i, n in enumerate(comps):
        for e in range(r.shape[0]):
            v, g, lp = _closed_form(n, a, unit_c, r[e])
            ref_val[i, e] = v
            ref_grad[:, i, e] = g
            ref_lap[i, e] = lp

    # The probed component is O(1) at its radial maximum: a constant normalization
    # factor cannot hide under the absolute tolerance.
    assert np.all(np.isfinite(ref_val)) and np.all(np.isfinite(ref_lap))
    assert abs(ref_val[probe, 0]) > 1.0e-1

    fields = {
        "Rust value": (jqmc_rs.compute_AOs(aos, r), ref_val, atol_v, rtol_v),
        "Rust grad": (np.stack([np.asarray(t) for t in jqmc_rs.compute_AOs_grad(aos, r)]), ref_grad, atol_g, rtol_g),
        "Rust laplacian": (jqmc_rs.compute_AOs_laplacian(aos, r), ref_lap, atol_g, rtol_g),
    }
    for what, (actual, expected, atol, rtol) in fields.items():
        close(actual, expected, atol, rtol, what)

    # Analytic overlap diagonal of the XLA kernel against the quadrature of the squared Rust AO values.
    s_diag = np.diag(np.asarray(compute_overlap_matrix(aos), dtype=np.float64))
    max_power = max(max(n) for n in comps)
    n_nodes = max_power + 2  # 2 n_nodes - 1 >= 2 max_power + 3
    s_rust = _gauss_hermite_overlap_diag(lambda p: jqmc_rs.compute_AOs(aos, p), a, n_nodes)
    close(s_rust, np.full(len(comps), unit_c * unit_c), atol_v, rtol_v, "Rust quadrature overlap diagonal vs closed form")
    close(s_diag, s_rust, atol_v, rtol_v, "XLA overlap diagonal vs Rust quadrature")


#: case -> (powers, exponent a, probe coordinate t). ``a`` keeps (8a)^l below 1e300; both
#: are exact in float32. Every AO has unit norm, so a stored coefficient no longer scales the
#: AO (the leaves store 1): the probe point has coordinate t on the axes with n_i > 0, t = 1
#: (monomial exactly 1) where the value there is O(1). For (70,70,0) at a = 16 and (133,0,0)
#: at a = 20.75 the value at coordinate 1 is 2.1e-7 and 1.0e-13; the dyadic t = 1.5 and 1.75
#: bring it to 3.9 and 5.5, with every per-axis factor t^n_i (<= 2.1e32) and exp(-a r^2)
#: (>= 5.4e-32) a normal float32.
_F64_PRODUCT_CASES = {
    # Ordinary range: (2n_i)!/n_i! products below 2^53 (exact in float64).
    "control_3_2_1": ((3, 2, 1), 1.25, 1.0),
    "control_lone_12_0_0": ((12, 0, 0), 6.75, 1.0),
    # (2nx)! (2ny)! (2nz)! or (8a)^l nx! ny! nz! overflows a float64 product.
    "pair_49_49_0": ((49, 49, 0), 24.75, 1.0),
    "lone_82_0_0": ((82, 0, 0), 41.75, 1.0),
    "lone_85_0_0": ((85, 0, 0), 43.25, 1.0),
    "pair_50_50_0": ((50, 50, 0), 25.25, 1.0),
    "pair_65_65_0": ((65, 65, 0), 23.25, 1.0),
    "pair_70_70_0": ((70, 70, 0), 16.0, 1.5),
    "triple_40_40_40": ((40, 40, 40), 20.25, 1.0),
    # Largest lone power whose ratio is a normal float64.
    "lone_133_0_0": ((133, 0, 0), 20.75, 1.75),
}

#: Components whose ratio prod_i n_i!/(2 n_i)! is below the smallest normal float64.
_UNREPRESENTABLE_RATIO_CASES = {
    "lone_134_0_0": (134, 0, 0),
    "pair_100_100_0": (100, 100, 0),
    "triple_60_60_60": (60, 60, 60),
}


def _exact_ratio(n):
    """prod_i n_i! / (2 n_i)! as an exact rational (no jqmc code)."""
    return Fraction(
        factorial(n[0]) * factorial(n[1]) * factorial(n[2]), factorial(2 * n[0]) * factorial(2 * n[1]) * factorial(2 * n[2])
    )


def _exact_reference(n, a, t):
    """Probe point, normalization N and closed-form value, gradient, Laplacian at it.

    The probe point has coordinate t on every axis with n_i > 0 and 0 elsewhere, so the
    monomial is t^l (exact rational, rounded once) and r^2 = k t^2 (k = number of such
    axes). N^2 is formed from the exact rational (8a)^l prod_i n_i!/(2 n_i)!, rounded once,
    times (2a/pi)^(3/2). The AO has unit norm (stored coefficient 1).
    """
    l_tot = sum(n)
    k = sum(1 for m in n if m > 0)
    t_q, a_q = Fraction(t), Fraction(a)
    point = np.array([[float(t) if m > 0 else 0.0 for m in n]])
    norm = sqrt(float(Fraction(8 * a_q) ** l_tot * _exact_ratio(n)) * (2.0 * a / pi) ** 1.5)
    val = norm * float(t_q**l_tot) * exp(-a * k * t * t)
    grad = np.array([[[val * float(m / t_q - 2 * a_q * t_q)]] if m > 0 else [[0.0]] for m in n])
    lap_poly = sum(m * (m - 1) for m in n) / (t_q * t_q) - (4 * a_q * l_tot + 6 * a_q) + 4 * a_q * a_q * k * t_q * t_q
    lap = np.array([[val * float(lap_poly)]])
    return point, norm, np.array([[val]]), grad, lap


@pytest.mark.light
@pytest.mark.parametrize("case", list(_F64_PRODUCT_CASES))
def test_cartesian_normalization_has_no_f64_factorial_product_overflow(case):
    """Rust Cartesian AOs equal the exact-rational normalization beyond the float64 factorial range.

    At the probe point (coordinate t on the axes with n_i > 0, 0 elsewhere) the Rust
    ``jqmc_rs.compute_AOs``, ``compute_AOs_grad`` and ``compute_AOs_laplacian`` must equal ``N``
    times the closed-form factors of the unit-norm AO, N formed from the exact rational
    ``(8a)^l prod n_i!/(2 n_i)!``, within the strict ao_eval (values) and ao_grad_lap
    (gradients, Laplacians) tolerances, and agree with the XLA kernels within the strict
    XLA/Rust consistency tolerance. A float64 factorial product overflows here and gives 0,
    Inf or NaN.
    """
    n, a, t = _F64_PRODUCT_CASES[case]
    point, norm, ref_val, ref_grad, ref_lap = _exact_reference(n, a, t)

    # Premises: every factor the kernels form is in range, in float32 as well.
    f32 = np.finfo(np.float32)
    assert sum(n) * log(8.0 * a) < log(np.finfo(np.float64).max)
    k = sum(1 for m in n if m > 0)
    for v in (norm, exp(-a * k * t * t), t ** max(n), abs(ref_val[0, 0])):
        assert f32.tiny < v < f32.max
    assert abs(ref_val[0, 0]) > 1.0e-1

    aos = _build([n], a, 1.0)

    xla = {
        "value": compute_AOs(aos, point),
        "grad": np.stack([np.asarray(t) for t in compute_AOs_grad(aos, point)]),
        "laplacian": compute_AOs_laplacian(aos, point),
    }
    rust = {
        "value": jqmc_rs.compute_AOs(aos, point),
        "grad": np.stack([np.asarray(t) for t in jqmc_rs.compute_AOs_grad(aos, point)]),
        "laplacian": jqmc_rs.compute_AOs_laplacian(aos, point),
    }
    reference = {"value": ref_val, "grad": ref_grad, "laplacian": ref_lap}
    zone = {"value": "ao_eval", "grad": "ao_grad_lap", "laplacian": "ao_grad_lap"}
    for field, expected in reference.items():
        atol, rtol = get_tolerance(zone[field], "strict")
        atol_xr, rtol_xr = get_tolerance_xla_rust_consistency(zone[field], "strict")
        x = np.asarray(xla[field], dtype=np.float64)
        r = np.asarray(rust[field], dtype=np.float64)
        assert x.shape == expected.shape and r.shape == expected.shape, field
        np.testing.assert_allclose(r, expected, atol=atol, rtol=rtol, err_msg=f"Rust {field} vs exact")
        np.testing.assert_allclose(r, x, atol=atol_xr, rtol=rtol_xr, err_msg=f"Rust vs XLA {field}")


@pytest.mark.light
@pytest.mark.parametrize("case", list(_UNREPRESENTABLE_RATIO_CASES))
def test_cartesian_normalization_refuses_unrepresentable_factorial_ratio(case):
    """XLA and Rust refuse a component whose ratio prod n_i!/(2 n_i)! is not a normal float64.

    The exact rational ratio is below ``np.finfo(np.float64).tiny`` for these powers. Every
    XLA (``compute_AOs``, ``compute_AOs_grad``, ``compute_AOs_laplacian``) and Rust
    (``jqmc_rs.compute_AOs``, ``compute_AOs_grad``, ``compute_AOs_laplacian``) AO entry
    point must raise a ValueError naming the powers, instead of returning a value normalized
    with a ratio rounded to 0 or a subnormal (0 or NaN AOs).
    """
    n = _UNREPRESENTABLE_RATIO_CASES[case]
    assert _exact_ratio(n) < Fraction(float(np.finfo(np.float64).tiny))
    aos = _build([n], 1.0, 1.0)
    point = np.array([[1.0, 1.0, 1.0]])
    match = rf"\(nx, ny, nz\) = \({n[0]}, {n[1]}, {n[2]}\) is below the smallest normal float64"
    entry_points = {
        "XLA compute_AOs": compute_AOs,
        "XLA compute_AOs_grad": compute_AOs_grad,
        "XLA compute_AOs_laplacian": compute_AOs_laplacian,
        "Rust compute_AOs": jqmc_rs.compute_AOs,
        "Rust compute_AOs_grad": jqmc_rs.compute_AOs_grad,
        "Rust compute_AOs_laplacian": jqmc_rs.compute_AOs_laplacian,
    }
    for what, fn in entry_points.items():
        with pytest.raises(ValueError, match=match):
            fn(aos, point)
            pytest.fail(f"{what} returned a value")
