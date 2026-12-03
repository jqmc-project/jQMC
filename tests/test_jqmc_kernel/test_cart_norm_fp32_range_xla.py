"""XLA rows moved from ``tests/test_rs_kernel/test_cart_norm_fp32_range.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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
from jqmc._precision import get_tolerance
import numpy as np
from math import sqrt
from tests.test_rs_kernel.test_cart_norm_fp32_range import (
    _CASES,
    _build,
    _closed_form_value,
)

import pytest

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("case", list(_CASES))
def test_cartesian_ao_value_normalization_keeps_fp32_range(case):
    """XLA standalone Cartesian AO values stay finite and equal the closed form at high l / extreme exponents.

    Each case builds a complete Cartesian shell or a single axis component with
    ``AOs_cart_gto_data.build`` and evaluates the XLA ``compute_AOs`` at the radial maximum and on
    the (1,1,1) diagonal at the same radius. The values must be finite and equal the lgamma closed form within the strict ao_eval
    tolerance of the active mode. A normalization assembled from float32 pieces gives mixed-precision values that are
    Inf, 0, NaN or off by more than the tolerance.
    """
    comps, a = _CASES[case]
    l_tot = sum(comps[0])
    rr = sqrt(l_tot / (2.0 * a))
    r = np.array([[rr, 0.2 * rr, 0.1 * rr], [rr / sqrt(3.0)] * 3])
    expected = np.array([[_closed_form_value(n, a, p) for p in r] for n in comps])

    atol, rtol = get_tolerance("ao_eval", "strict")
    # The reference is O(1e-4) .. O(1e3) at these points for the probed components, well
    # above the absolute tolerance: a non-finite, zero or rescaled kernel value cannot hide.
    assert np.all(np.isfinite(expected))
    assert np.max(np.abs(expected)) > atol
    aos = _build(comps, a)
    for what, actual in (("XLA compute_AOs", compute_AOs(aos, r)),):
        actual = np.asarray(actual, dtype=np.float64)
        assert actual.shape == expected.shape, what
        assert np.all(np.isfinite(actual)), what
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=what)
