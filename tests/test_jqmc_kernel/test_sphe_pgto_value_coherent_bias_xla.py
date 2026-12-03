"""XLA rows moved from ``tests/test_rs_kernel/test_sphe_pgto_value_coherent_bias.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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


from jqmc._precision import get_dtype_np
from jqmc._setting import ao_value_coherent_bias_bounds
import numpy as np
import pytest
from tests.test_rs_kernel.test_sphe_pgto_value_coherent_bias import (
    _INDEPENDENT_ROUTES,
    _N_POINTS,
    _assert_no_coherent_scale_bias,
    _independent_s_lattice_sums,
    _leaf_and_points,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
def test_sphe_pgto_xla_value_has_no_coherent_scale_bias():
    """XLA ``compute_AOs`` periodic sphe-pGTO s-AO values carry no coherent scale bias vs the fused value."""
    _assert_no_coherent_scale_bias("xla_compute_AOs")


@pytest.mark.light
@pytest.mark.parametrize("route", ["xla_compute_AOs", "xla_compute_AOs_value_grad_lap"])
def test_sphe_pgto_value_has_no_coherent_scale_bias_vs_independent_lattice_sum(route):
    """Periodic sphe-pGTO s-AO values carry no coherent scale bias vs an independent fp64 lattice sum."""
    aos, points = _leaf_and_points()
    home_rows, reference = _independent_s_lattice_sums(aos, points)
    # Both s shells of the fixture (the diffuse and the compact exponent) on both atoms.
    assert home_rows.size >= 2
    actual = np.asarray(_INDEPENDENT_ROUTES[route](aos, points), dtype=np.float64)[home_rows]
    assert actual.shape == reference.shape == (home_rows.size, _N_POINTS)
    assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference))

    error = actual - reference
    norm2 = np.sum(reference * reference, axis=1)
    assert np.all(norm2 > 0.0)
    kappa = np.sum(reference * error, axis=1) / norm2
    standard_error = np.sqrt(np.sum(error * error, axis=1) / norm2) / np.sqrt(_N_POINTS)
    bound, standard_error_bound = ao_value_coherent_bias_bounds(float(np.finfo(get_dtype_np("ao_eval")).eps))
    assert np.all(standard_error <= standard_error_bound), (route, standard_error, standard_error_bound)
    assert np.all(np.abs(kappa) <= bound), (route, kappa, bound)
