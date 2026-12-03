"""Mixed-precision XLA dE_L/dc with per-walker rotated ECP meshes against the same route rebuilt in full precision."""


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

import numpy as np
import pytest

from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.derivatives.bridge import _MASK_DEFAULTS
from tests._precision_fidelity import mixed_vs_full
from tests.test_rs_kernel._native_precision_fidelity import full_source_hamiltonian_factory
from tests.test_rs_kernel._rs_fixtures import rs_energy_ham
from tests.test_rs_kernel.test_batch_mesh_per_walker import (
    _CASES,
    _NW,
    _ZONES_GRAD,
    _assert_parts_close,
    _distinct_rotations,
    _ham,
    _is_complex,
    _walker_batch,
    _xla_c_param_grads,
)

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.skip_full_precision(reason="mixed XLA dE_L/dc against the same route rebuilt in full precision")
@pytest.mark.parametrize("pattern", _CASES)
def test_xla_batch_param_grads_with_rotated_meshes_keep_mixed_fidelity(pattern):
    """Mixed XLA dE_L/dc on per-walker rotated meshes equals the full-precision rebuild (issue #717).

    The walkers, per-walker rotations and mask of the native per-step batch test. The XLA
    route is evaluated on a Hamiltonian reloaded under the mixed policy from the serialized
    full-precision input and on an independently reloaded full Hamiltonian, at the same
    walkers and rotations, and must agree within the budget of the native-vs-XLA dE_L/dc
    comparison of that test.
    """
    ham = _ham(pattern)
    cplx = _is_complex(ham)
    ru_b, rd_b = _walker_batch(ham, nw=_NW, seed=0)
    ru_b, rd_b = np.ascontiguousarray(ru_b), np.ascontiguousarray(rd_b)
    rts = _distinct_rotations(_NW)
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES_GRAD, level="medium")
    if cplx:
        # Fixed positions and quadrature allow the strict parity policy here.
        atol, rtol = get_tolerance_xla_rust_consistency(_ZONES_GRAD, level="strict")
    mask = dict(_MASK_DEFAULTS)
    mixed_xla, full_xla = mixed_vs_full(
        full_source_hamiltonian_factory(lambda: rs_energy_ham(pattern)),
        lambda fresh: _xla_c_param_grads(fresh, ru_b, rd_b, rts, mask),
    )
    blocks = sorted(full_xla)
    assert blocks, f"{pattern}: XLA c-axis assembler emitted no block"
    assert set(mixed_xla) == set(blocks)
    for block in blocks:
        assert np.isfinite(full_xla[block]).all(), f"{pattern} {block}: non-finite fp64 reference"
        _assert_parts_close(mixed_xla[block], full_xla[block], atol, rtol, f"{pattern} mixed XLA dE_L/dc vs fp64 block={block}")
