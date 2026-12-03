"""XLA rows moved from ``tests/test_rs_kernel/test_cart_incomplete_shell_normalization.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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

from jqmc.atomic_orbital import compute_AOs
from jqmc.atomic_orbital import compute_AOs_grad
from jqmc.atomic_orbital import compute_AOs_laplacian
from jqmc.atomic_orbital import compute_AOs_value_grad_lap
from jqmc._precision import get_tolerance
import numpy as np
from tests.test_rs_kernel.test_cart_incomplete_shell_normalization import (
    _CASES,
    _build,
    _closed_form,
    _points,
)

import pytest

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("case", list(_CASES))
def test_incomplete_cartesian_shell_fields_match_closed_form_normalization(case):
    """XLA Cartesian AO fields of incomplete shells equal the closed-form normalized Gaussian.

    Each case builds its AO set with ``AOs_cart_gto_data.build`` and evaluates it at the
    radial maximum of the probed component and two nearby points. The XLA value,
    gradient, Laplacian and fused value/gradient/Laplacian must equal the lgamma closed form within the strict
    ao_eval / ao_grad_lap tolerances of the active precision mode. A regression
    scales the XLA fields of every incomplete shell by (8a)^((1 - l)/2).
    """
    comps, a, c, probe, check_value = _CASES[case]
    aos = _build(comps, a, c)
    r = _points(comps[probe], a)

    ref_val = np.zeros((len(comps), r.shape[0]))
    ref_grad = np.zeros((3, len(comps), r.shape[0]))
    ref_lap = np.zeros((len(comps), r.shape[0]))
    # Every AO has unit norm: the coefficient of a one-primitive shell enters
    # only through its sign (the lone d_xy case stores 0.7).
    unit_c = float(np.sign(c))
    for i, n in enumerate(comps):
        for e in range(r.shape[0]):
            v, g, lp = _closed_form(n, a, unit_c, r[e])
            ref_val[i, e] = v
            ref_grad[:, i, e] = g
            ref_lap[i, e] = lp

    # The probed component is O(1) at its radial maximum: a constant normalization
    # factor cannot hide under the absolute tolerance.
    assert np.all(np.isfinite(ref_val)) and np.all(np.isfinite(ref_lap))
    assert abs(ref_val[probe, 0]) > 1.0e-2

    atol_v, rtol_v = get_tolerance("ao_eval", "strict")
    atol_g, rtol_g = get_tolerance("ao_grad_lap", "strict")

    def close(actual, expected, atol, rtol, what):
        actual = np.asarray(actual, dtype=np.float64)
        assert actual.shape == expected.shape, what
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=what)

    xla_vgl = compute_AOs_value_grad_lap(aos, r)
    fields = {
        "XLA fused value": (xla_vgl[0], ref_val, atol_v, rtol_v),
        "XLA grad": (np.stack([np.asarray(t) for t in compute_AOs_grad(aos, r)]), ref_grad, atol_g, rtol_g),
        "XLA laplacian": (compute_AOs_laplacian(aos, r), ref_lap, atol_g, rtol_g),
        "XLA fused grad": (np.stack([np.asarray(t) for t in xla_vgl[1:4]]), ref_grad, atol_g, rtol_g),
        "XLA fused laplacian": (xla_vgl[4], ref_lap, atol_g, rtol_g),
    }
    if check_value:
        fields["XLA value"] = (compute_AOs(aos, r), ref_val, atol_v, rtol_v)

    for what, (actual, expected, atol, rtol) in fields.items():
        close(actual, expected, atol, rtol, what)
