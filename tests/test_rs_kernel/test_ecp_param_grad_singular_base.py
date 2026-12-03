"""Native ECP parameter gradients of e_L at an exactly singular geminal.

The native non-local ECP derivatives of the local energy with respect to the J1
parameters, the MO coefficients (SD) and the geminal lambda matrix (AGP) form
one base geminal inverse per walker, on which every mesh point's rank-1
Sherman-Morrison ratio rides (the shared mesh collection and the MO / lambda
kernels). That base inverse must be the guarded seed inverse (the equilibrated
LU inverse, replaced by the equilibrated SVD pseudo-inverse when the LU fails
its guard): a Gauss-Jordan inverse of an exactly singular geminal is non-finite
and every derivative formed from it was NaN.

Input: the committed water ccECP geminal (SD and AGP) with J1/J2 at the
deterministic well-conditioned start, made exactly singular by moving the
second up electron onto the first (two identical rows of G) or the second down
electron onto the first (two identical columns); the test asserts that
structure. The derivatives of the production context methods must be finite.

The complex-twist twin (the native ECP MO-coefficient derivative behind the
driver's complex parameter-derivative adapter) forms the same kind of base
inverse from the complex geminal. Its input is the open-shell O ccECP twist at
k = (1/4, 1/4, 1/4) (SD, no Jastrow) at the deterministic well-conditioned
start with the second down electron moved onto the first (two identical
columns of the complex G, asserted): Gauss-Jordan row operations keep two
identical columns identical, so the bare inverse meets an exactly zero pivot.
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

import numpy as np
import pytest

import jqmc_rs
from jqmc.determinant import compute_geminal_all_elements
from jqmc.jqmc_mcmc import _NV_BASE_MESH, Nv_default, _RsComplexPdCtx
from tests._det_gradlap_chain_fixtures import build_case, start_configuration
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell
from tests.test_rs_kernel._rs_fixtures import draw_well_conditioned_cfg

pytestmark = [pytest.mark.with_chdir, pytest.mark.light]

_MESH = _NV_BASE_MESH[Nv_default]
_W = np.asarray(_MESH.weights, float)
_GP = np.asarray(_MESH.grid_points, float)
_KERNELS = {"SD": ("pd_el_ecp_j1", "pd_el_ecp_mo"), "AGP": ("pd_el_ecp_j1", "pd_el_ecp_lambda")}


@pytest.mark.parametrize("kind", ["coincident_up", "coincident_dn"])
@pytest.mark.parametrize("geminal_kind", ["SD", "AGP"])
def test_ecp_param_grads_at_singular_geminal_are_finite(geminal_kind, kind):
    """ECP dE_L/d(J1, MO or lambda) at an exactly singular G: finite."""
    ham = _build_ham_for_cell("water_ccecp_ccpvqz.h5", True, None, geminal_kind)
    wf = ham.wavefunction_data
    assert bool(ham.coulomb_potential_data.ecp_flag)
    assert wf.jastrow_data.jastrow_one_body_data is not None
    r_up, r_dn = (np.array(r, dtype=np.float64) for r in draw_well_conditioned_cfg(ham, seed=0))
    if kind == "coincident_up":
        r_up[1] = r_up[0]
        G = np.asarray(compute_geminal_all_elements(wf.geminal_data, r_up, r_dn))
        assert np.array_equal(G[0], G[1]), f"{geminal_kind}: rows 0 and 1 of G must be identical"
    else:
        r_dn[1] = r_dn[0]
        G = np.asarray(compute_geminal_all_elements(wf.geminal_data, r_up, r_dn))
        assert np.array_equal(G[:, 0], G[:, 1]), f"{geminal_kind}: columns 0 and 1 of G must be identical"

    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        False,
        False,
        want_force=False,
        want_gfmc=False,
        want_param_deriv=True,
    )
    non_finite = []
    for name in _KERNELS[geminal_kind]:
        out = getattr(ctx, name)(r_up, r_dn, _W, _GP)
        for i, block in enumerate(out if isinstance(out, tuple) else (out,)):
            block = np.asarray(block)
            assert block.size > 0, f"{geminal_kind} {kind}: {name}[{i}] is empty"
            if not np.all(np.isfinite(block)):
                non_finite.append(f"{name}[{i}]")
    assert not non_finite, f"{geminal_kind} {kind}: non-finite {non_finite}"


def test_complex_ecp_mo_grad_at_singular_geminal_is_finite(tmp_path):
    """Complex-twist ECP dE_L/dMO at an exactly singular complex G: finite."""
    ham = build_case("sd_complex_twist_open", str(tmp_path))
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    assert bool(cp.ecp_flag)
    r_up, r_dn = (np.array(r, dtype=np.float64) for r in start_configuration(ham))
    r_dn[1] = r_dn[0]
    G = np.asarray(compute_geminal_all_elements(wf.geminal_data, r_up, r_dn))
    assert np.iscomplexobj(G), "the twist geminal must be complex"
    assert np.array_equal(G[:, 0], G[:, 1]), "columns 0 and 1 of G must be identical"

    adapter = _RsComplexPdCtx(wf.geminal_data, wf.jastrow_data, cp)
    out = adapter.pd_el_ecp_mo(r_up, r_dn, _W, _GP)
    non_finite = []
    for i, block in enumerate(out):
        block = np.asarray(block)
        assert block.size > 0, f"pd_el_ecp_mo[{i}] is empty"
        if not np.all(np.isfinite(block)):
            non_finite.append(f"pd_el_ecp_mo[{i}]")
    assert not non_finite, f"complex twist coincident_dn: non-finite {non_finite}"
