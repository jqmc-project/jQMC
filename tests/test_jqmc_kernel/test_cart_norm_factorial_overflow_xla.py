"""XLA rows moved from ``tests/test_rs_kernel/test_cart_norm_factorial_overflow.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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

from jqmc.derivatives.ao_deriv import ao_deriv
from jqmc.derivatives.ao_deriv import ao_grad
from jqmc.derivatives.ao_deriv import ao_laplacian
from jqmc.atomic_orbital import compute_AOs
from jqmc.atomic_orbital import compute_AOs_grad
from jqmc.atomic_orbital import compute_AOs_laplacian
from jqmc.atomic_orbital import compute_AOs_value_grad_lap
from jqmc.atomic_orbital import compute_overlap_matrix
from math import exp
from jqmc._precision import get_tolerance
from jqmc._precision import get_tolerance_min
from math import lgamma
from math import log
import numpy as np
from tests.test_rs_kernel.test_cart_norm_factorial_overflow import (
    _CASES,
    _F64_PRODUCT_CASES,
    _build,
    _closed_form,
    _exact_ratio,
    _exact_reference,
    _points,
)

import pytest

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("case", list(_CASES))
def test_cartesian_normalization_factorial_ratio_has_no_int64_overflow(case):
    """XLA and basis-derivative fields and the overlap diagonal of lone high-degree Cartesian components are exact.

    Each case builds its leaf with ``AOs_cart_gto_data.build``; the stored factorial ratio
    must equal ``prod_i n_i! / (2 n_i)!`` (lgamma), the XLA and ao_deriv value,
    gradient and Laplacian must equal the lgamma closed form within the strict ao_eval /
    ao_grad_lap tolerances, and the analytic overlap diagonal must equal 1 within the
    strict det_eval tolerance.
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

    # The stored ratio itself, per component, against lgamma (fp64 storage).
    ref_ratio = np.array([exp(sum(lgamma(k + 1) - lgamma(2 * k + 1) for k in n)) for n in comps])
    close(aos._normalization_factorial_ratio_prim_jnp, ref_ratio, 0.0, rtol_s, "stored factorial ratio")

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

    xla_vgl = compute_AOs_value_grad_lap(aos, r)
    fields = {
        "XLA value": (compute_AOs(aos, r), ref_val, atol_v, rtol_v),
        "XLA fused value": (xla_vgl[0], ref_val, atol_v, rtol_v),
        "XLA grad": (np.stack([np.asarray(t) for t in compute_AOs_grad(aos, r)]), ref_grad, atol_g, rtol_g),
        "XLA laplacian": (compute_AOs_laplacian(aos, r), ref_lap, atol_g, rtol_g),
        "XLA fused grad": (np.stack([np.asarray(t) for t in xla_vgl[1:4]]), ref_grad, atol_g, rtol_g),
        "XLA fused laplacian": (xla_vgl[4], ref_lap, atol_g, rtol_g),
        "ao_deriv value": (ao_deriv(aos, r, (0, 0, 0)), ref_val, atol_g, rtol_g),
        "ao_deriv grad": (ao_grad(aos, r), ref_grad, atol_g, rtol_g),
        "ao_deriv laplacian": (ao_laplacian(aos, r), ref_lap, atol_g, rtol_g),
    }
    for what, (actual, expected, atol, rtol) in fields.items():
        close(actual, expected, atol, rtol, what)

    # Analytic overlap diagonal of one-primitive unit-norm AOs: exactly 1.
    s_diag = np.diag(np.asarray(compute_overlap_matrix(aos), dtype=np.float64))
    close(s_diag, np.full(len(comps), unit_c * unit_c), atol_s, rtol_s, "XLA overlap diagonal vs closed form")


@pytest.mark.light
@pytest.mark.parametrize("case", list(_F64_PRODUCT_CASES))
def test_cartesian_normalization_has_no_f64_factorial_product_overflow(case):
    """XLA Cartesian AOs equal the exact-rational normalization beyond the float64 factorial range.

    The XLA stored ratio must equal ``Fraction(prod n_i!, prod (2 n_i)!)`` rounded once
    (strict det_eval relative tolerance). At the probe point (coordinate t on the axes with
    n_i > 0, 0 elsewhere) the XLA ``compute_AOs``, ``compute_AOs_grad`` and
    ``compute_AOs_laplacian`` must equal ``N``
    times the closed-form factors of the unit-norm AO, N formed from the exact rational
    ``(8a)^l prod n_i!/(2 n_i)!``, within the strict ao_eval (values) and ao_grad_lap
    (gradients, Laplacians) tolerances. A float64 factorial product overflows here and gives 0,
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
    _, rtol_s = get_tolerance_min(("det_eval",), "strict")
    np.testing.assert_allclose(
        np.asarray(aos._normalization_factorial_ratio_prim_jnp, dtype=np.float64),
        np.array([float(_exact_ratio(n))]),
        rtol=rtol_s,
        err_msg="stored factorial ratio",
    )

    xla = {
        "value": compute_AOs(aos, point),
        "grad": np.stack([np.asarray(t) for t in compute_AOs_grad(aos, point)]),
        "laplacian": compute_AOs_laplacian(aos, point),
    }
    reference = {"value": ref_val, "grad": ref_grad, "laplacian": ref_lap}
    zone = {"value": "ao_eval", "grad": "ao_grad_lap", "laplacian": "ao_grad_lap"}
    for field, expected in reference.items():
        atol, rtol = get_tolerance(zone[field], "strict")
        x = np.asarray(xla[field], dtype=np.float64)
        assert x.shape == expected.shape, field
        np.testing.assert_allclose(x, expected, atol=atol, rtol=rtol, err_msg=f"XLA {field} vs exact")
