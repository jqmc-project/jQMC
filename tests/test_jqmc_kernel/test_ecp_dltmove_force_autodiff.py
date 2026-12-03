"""Closed-form dltmove ECP correction forces versus autodiff of the correction value.

``ecp_force.grad_V_ecp_nl_dltmove`` (wrt ``r`` and ``R``) assembles the derivative of the
molecular ``dltmove`` correction ``delta = sum_g max(V^det_g, 0) (1 - jr_g)`` from the
rank-one one-electron-move mesh state: the determinant ratios ``V^det_g / ang_g`` and the
configuration-weighted det-only and full Pulay sums.  The reference differentiates
``ecp_force._dltmove_delta``, which forms ``det_ratio`` from whole determinants and ``jr``
from whole Jastrow values at every mesh configuration, with ``jax.grad``.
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

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = [pytest.mark.with_chdir]

jax.config.update("jax_enable_x64", True)

from jqmc._precision import get_tolerance_cancelling_mean, get_tolerance_min, is_mixed_precision_enabled
from jqmc.derivatives import ecp_force
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import (
    Jastrow_data,
    Jastrow_one_body_data,
    Jastrow_three_body_data,
    Jastrow_two_body_data,
    _phase_free_j3_orbitals,
)
from jqmc.jqmc_mcmc import _extract_active_positions_from_ham, _inject_active_positions
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data
from tests._ecp_core_electrons import core_electrons_of

_TREXIO = os.path.join(os.path.dirname(os.path.dirname(__file__)), "trexio_example_files")
_ZONES = ("ao_eval", "ao_grad_lap", "jastrow_eval", "jastrow_grad_lap", "det_eval", "coulomb")
# A tilted quadrature rotation (Rodrigues, axis (1, 2, 3), angle 0.4 rad) keeps the mesh off the
# symmetry axes of the molecule.
_AXIS = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
_K = np.array([[0.0, -_AXIS[2], _AXIS[1]], [_AXIS[2], 0.0, -_AXIS[0]], [-_AXIS[1], _AXIS[0], 0.0]])
_RT = np.eye(3) + np.sin(0.4) * _K + (1.0 - np.cos(0.4)) * (_K @ _K)


def _build_ham(stem: str) -> Hamiltonian_data:
    """Molecular ccECP Hamiltonian with J1 (exp) + J2 (exp) + an AO-leaf J3 (random symmetric block)."""
    structure, aos, _mos_up, _mos_dn, geminal, coulomb = read_trexio_file(os.path.join(_TREXIO, stem), store_tuple=True)
    j1 = Jastrow_one_body_data.init_jastrow_one_body_data(
        jastrow_1b_param=1.0,
        structure_data=structure,
        core_electrons=core_electrons_of(coulomb, len(structure.positions)),
        jastrow_1b_type="exp",
    )
    j2 = Jastrow_two_body_data.init_jastrow_two_body_data(jastrow_2b_param=1.0, jastrow_2b_type="exp", structure_data=structure)
    rng = np.random.default_rng(5)
    n = int(aos._num_orb)
    j_matrix = rng.normal(size=(n, n + 1)) * 0.1
    j_matrix[:, :-1] = 0.5 * (j_matrix[:, :-1] + j_matrix[:, :-1].T)
    j3 = Jastrow_three_body_data(orb_data=_phase_free_j3_orbitals(aos), j_matrix=j_matrix)
    jastrow = Jastrow_data(jastrow_one_body_data=j1, jastrow_two_body_data=j2, jastrow_three_body_data=j3)
    return Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal),
    )


def _draw(ham: Hamiltonian_data, seed: int):
    """Electrons scattered around the nuclei (seeded)."""
    gd = ham.wavefunction_data.geminal_data
    R = np.asarray(ham.structure_data.positions)
    rng = np.random.default_rng(seed)
    nu, nd = int(gd.num_electron_up), int(gd.num_electron_dn)
    r_up = jnp.asarray(R[rng.integers(0, len(R), nu)] + rng.normal(scale=0.8, size=(nu, 3)))
    r_dn = jnp.asarray(R[rng.integers(0, len(R), nd)] + rng.normal(scale=0.8, size=(nd, 3)))
    return r_up, r_dn


def _assert_derivative_block(actual: np.ndarray, reference: np.ndarray) -> None:
    """Strict zone tolerance for one homogeneous derivative block (same-precision routes).

    Full compares element by element. In mixed both routes cross fp32 forward zones, so their
    disagreement is set by the block's largest term, not by an element that happens to cancel;
    the strict pair is rebased once onto ``max|reference|`` (``get_tolerance_cancelling_mean``).
    """
    assert actual.shape == reference.shape
    assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference))
    atol, rtol = get_tolerance_min(_ZONES, "strict")
    if is_mixed_precision_enabled():
        atol, rtol = get_tolerance_cancelling_mean(atol, rtol, np.max(np.abs(reference)))
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("axis", ["r", "R"])
@pytest.mark.parametrize("stem", ["N2_ecp_ccpvtz_cart.h5", "Cl2_ecp_ccpvtz_cart.h5"])
def test_dltmove_correction_forces_match_autodiff_of_delta(stem, axis):
    """Closed-form d delta / d r and d delta / d R of the molecular ``dltmove`` correction
    (``ecp_force.grad_V_ecp_nl_dltmove``) equal ``jax.grad`` of ``ecp_force._dltmove_delta``
    on ccECP N2 and Cl2 with J1 + J2 + an AO-leaf J3."""
    ham = _build_ham(stem)
    r_up, r_dn = _draw(ham, seed=0)
    RT = jnp.asarray(_RT)
    # Non-vacuity: some localised (V^det >= 0) candidates carry a Jastrow ratio != 1.
    delta = float(ecp_force._dltmove_delta(ham, r_up, r_dn, RT))
    assert abs(delta) > get_tolerance_min(_ZONES, "strict")[0]

    actual = np.asarray(ecp_force.grad_V_ecp_nl_dltmove(ham, r_up, r_dn, RT, wrt=axis))
    if axis == "r":
        g_up, g_dn = jax.jit(jax.grad(lambda a, b: ecp_force._dltmove_delta(ham, a, b, RT), argnums=(0, 1)))(r_up, r_dn)
        reference = np.concatenate([np.asarray(g_up), np.asarray(g_dn)], axis=0)
    else:
        active = _extract_active_positions_from_ham(ham)
        grad = jax.jit(jax.grad(lambda act: ecp_force._dltmove_delta(_inject_active_positions(ham, act), r_up, r_dn, RT)))(
            active
        )
        reference = np.asarray(grad["positions"])
    _assert_derivative_block(actual, reference)
