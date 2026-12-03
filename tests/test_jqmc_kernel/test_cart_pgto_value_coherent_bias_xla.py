"""XLA rows moved from ``tests/test_rs_kernel/test_cart_pgto_value_coherent_bias.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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
import numpy as np
import pytest
from tests.test_rs_kernel.test_cart_pgto_value_coherent_bias import (
    coherent_bias_bounds,
    measure,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("route", ["xla_compute_AOs"])
def test_cart_pgto_value_has_no_coherent_scale_bias_vs_independent_lattice_sum(route):
    """Periodic Cartesian pGTO s-AO values carry no resolved coherent scale bias vs an fp64 lattice sum."""
    home_rows, kappa, standard_error, n_eff = measure(route)
    # Both s shells of the fixture on both atoms.
    assert home_rows.size >= 4
    zone_eps = float(np.finfo(get_dtype_np("ao_eval")).eps)
    bound, standard_error_bound, min_n_eff = coherent_bias_bounds(zone_eps)
    # Resolution guard: the verdict below must not be decided by sampling noise.
    assert np.all(n_eff >= min_n_eff), ("unresolved: effective sample size too small", route, n_eff, min_n_eff)
    assert np.all(standard_error <= standard_error_bound), (
        "unresolved: weighted standard error exceeds its fraction of the bound",
        route,
        standard_error,
        standard_error_bound,
    )
    assert np.all(np.abs(kappa) <= bound), (route, home_rows, kappa, bound)
