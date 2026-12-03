"""XLA rows moved from ``tests/test_rs_kernel/test_gfmc_observables.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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

from tests.test_rs_kernel.test_gfmc_observables import _ZERO_ATOL, _ZERO_RTOL


from jqmc._precision import get_tolerance_min as _d8_zone_tolerance
import numpy as np
import pytest
from tests.test_rs_kernel.test_gfmc_observables import (
    _ALL_REAL,
    _COMPLEX_CELLS,
    _DEGENERATE,
    _ZONES_BY_FLAGS,
    _cfg,
    _ham,
    _xla_components,
    _xla_components_complex,
)

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.light
@pytest.mark.parametrize("cell", _ALL_REAL, ids=[c["id"] for c in _ALL_REAL])
@pytest.mark.parametrize("seed", [0, 1])
def test_gfmc_reference_assembly_matches_production(cell, seed):
    """Anti-drift pin: the per-summand LEAF assembly
    (``const + v_ee + v_ii + zv_opt + ecp_local + S'`` / ``fn_kin + fn_ecp``) must
    reproduce the PRODUCTION ``_compute_V_elements_t`` ``(v_diag, b_l)`` it decomposes.
    The Rust component rows are pinned against the leaf summands and the total against
    the production closure, so this row ties the two together: if the extracted closure
    ever diverges from the leaf kernels its summands are built from, it goes red before
    a Rust-vs-reference row can be fooled by a matching-but-wrong oracle.
    """
    ham = _ham(cell)
    ru, rd = _cfg(ham, seed)
    c = _xla_components(ham, ru, rd, cell["alat"], np.eye(3), cell["nlm"])
    zones = _ZONES_BY_FLAGS[cell["pbc"]][cell["withj"]]
    atol, rtol = _d8_zone_tolerance(zones, level="strict")
    for k_leaf, k_prod in (("v_diag_leaf", "v_diag"), ("b_l_leaf", "b_l")):
        assert abs(c[k_leaf] - c[k_prod]) <= atol + rtol * abs(c[k_prod]), (cell["id"], seed, k_leaf, c[k_leaf], c[k_prod])


@pytest.mark.light
@pytest.mark.parametrize("cell", _ALL_REAL, ids=[c["id"] for c in _ALL_REAL])
def test_gfmc_branch_liveness(cell):
    """Records which maskable channels are live. A channel declared degenerate must
    be EXACTLY zero over several states (so the corresponding parity row is honestly
    reported as vacuous for that cell); a channel NOT declared degenerate must be
    non-zero for at least one state (so its parity row is real coverage).
    """
    ham = _ham(cell)
    seen = dict.fromkeys(("sp_kin", "fn_ecp", "sp_ecp", "v_nl_sum"), 0.0)
    for seed in range(16):
        ru, rd = _cfg(ham, seed)
        c = _xla_components(ham, ru, rd, cell["alat"], np.eye(3), cell["nlm"])
        for k in seen:
            seen[k] = max(seen[k], abs(c[k]))
    degen = set(_DEGENERATE.get(cell["id"], ()))
    if cell["nlm"] is None:
        degen |= {"fn_ecp", "sp_ecp", "v_nl_sum"}  # the ECP branch is not taken at all
    for k, v in seen.items():
        if k in degen:
            assert v <= _ZERO_ATOL + _ZERO_RTOL, (cell["id"], k, "declared degenerate but is LIVE", v)
        else:
            assert v > _ZERO_ATOL, (cell["id"], k, "declared live but is identically zero", v)


@pytest.mark.light
@pytest.mark.parametrize("cell", _COMPLEX_CELLS, ids=[c["id"] for c in _COMPLEX_CELLS])
def test_gfmc_complex_path_is_not_gamma_degenerate(cell):
    """Guard against a vacuous complex cell: at least one observable component must
    carry a non-negligible imaginary part, otherwise the Re-projection trap could not
    be detected by ANY of the rows above (at Gamma the trap is invisible).
    """
    ham = _ham(cell)
    ims = []
    for seed in range(3):
        ru, rd = _cfg(ham, seed)
        ref = _xla_components_complex(ham, ru, rd, cell["alat"], np.eye(3), cell["nlm"])
        ims.append(max(abs(ref[k].imag) for k in ("e_l", "b_l", "v_diag", "zv_opt", "sp_total")))
    assert max(ims) > _ZERO_ATOL, (cell["id"], "complex cell has no imaginary content", ims)
