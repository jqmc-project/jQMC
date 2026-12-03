"""Same-input GFMC measurement derivatives for plane-wave and B-spline determinants with an active pGTO J3."""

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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jqmc_rs
from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.coulomb_potential import icosahedron_sym_mesh_Nv12
from jqmc.derivatives import gfmc
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell
from tests.test_rs_kernel import test_gfmc_forces as helpers

pytestmark = [pytest.mark.heavy, pytest.mark.with_chdir]

_ZONES = ("ao_eval", "ao_grad_lap", "det_eval", "wf_kinetic", "ewald", "coulomb", "jastrow_eval", "jastrow_grad_lap")


def _grid_j3_hamiltonian(basis):
    """Committed QE Li Gamma ccECP PW/B-spline SD with exp J1/J2 and an active periodic pGTO J3."""
    from tests.test_rs_kernel._rs_fixtures import build_grid_pgto_j3_ham

    return build_grid_pgto_j3_ham(basis)


@pytest.fixture(autouse=True)
def _release_oracle_compilations():
    """Release the distinct fixed-input derivative programs between cases."""
    yield
    jax.clear_caches()


@pytest.mark.parametrize("basis", ["bspline", "pw"])
@pytest.mark.parametrize("dltmove", [False, True], ids=["tmove", "dltmove"])
def test_native_gfmc_grid_j3_derivatives_match_xla(basis, dltmove):
    """Rust returns every XLA GFMC derivative leaf for a PW/B-spline determinant with active J3.

    Committed QE Li Gamma ccECP uses PW/B-spline SD, exp J1/J2 and an
    active periodic pGTO J3 (see _grid_j3_hamiltonian). Both backends receive
    the same seed-0 _pbc_cfg configuration, no cond(G) screening, identity
    Nv12 quadrature and alat0.30.
    Nuclear, up/down electron and all nine strain entries use the existing
    medium XLA/Rust GFMC consistency policy within full and mixed separately.
    The companion energy-AD test checks the XLA reference independently;
    removing J3 must change the returned forces and strain derivatives at this
    same tolerance, so a native kernel that drops J3 cannot pass.
    """
    ham = _grid_j3_hamiltonian(basis)
    ru, rd = (jnp.asarray(value) for value in helpers._pbc_cfg(ham, 0))
    move = "dltmove" if dltmove else "tmove"
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    weights = np.asarray(icosahedron_sym_mesh_Nv12.weights)
    points = np.asarray(icosahedron_sym_mesh_Nv12.grid_points)
    args = (wf.geminal_data, wf.jastrow_data, cp, np.asarray(ru), np.asarray(rd), 0.30, np.eye(3), weights, points, 1, dltmove)
    native_force = jqmc_rs._gfmc_grad_e_L_ecp_pbc(*args)
    native_stress = jqmc_rs._gfmc_stress_ecp_pbc_withj(*args)
    xla_force = gfmc.grad_e_L_t_wrt_positions(ham, ru, rd, jnp.eye(3), 0.30, non_local_move=move)
    xla_stress = gfmc.grad_e_L_t_wrt_strain(ham, ru, rd, jnp.eye(3), 0.30, non_local_move=move)
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES, level="medium")
    for quantity, actual, reference in zip(
        ("nuclear", "electron-up", "electron-down", "strain"),
        (*native_force, native_stress),
        (*xla_force, xla_stress),
        strict=True,
    ):
        np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol, equal_nan=False, err_msg=quantity)
    no_j3 = wf.jastrow_data.replace(jastrow_three_body_data=None)
    without_j3 = jqmc_rs._gfmc_grad_e_L_ecp_pbc(args[0], no_j3, *args[2:])
    without_j3_stress = jqmc_rs._gfmc_stress_ecp_pbc_withj(args[0], no_j3, *args[2:])
    assert not np.allclose(np.concatenate(native_force), np.concatenate(without_j3), atol=atol, rtol=rtol, equal_nan=False)
    assert not np.allclose(native_stress, without_j3_stress, atol=atol, rtol=rtol, equal_nan=False)
