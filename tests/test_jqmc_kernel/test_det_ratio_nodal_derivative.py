"""Determinant-ratio derivatives are finite at a nodal proposal.

A proposal with ``det G' = 0`` against a nonsingular reference has ratio 0 and
a finite ratio derivative (the cofactor of ``G'``). Both checks use the
synthetic one-electron p_x Gaussian with an explicit ECP and no Jastrow
(``test_ecp_projector_reference._projector_hamiltonian(1, 1)``):

* the reverse-mode gradient of the nearest-neighbour ECP non-local total at
  ``r = (0.31, -0.27, 0.49)`` (Nv = 18, identity rotation; eight quadrature
  points lie on the nodal plane x = 0) equals the gradient of the analytic
  p-channel eigenvalue ``V(rho) = 2.1 exp(-0.9 rho^2) / rho``, i.e.
  ``-V (1/rho^2 + 1.8) r``;
* the gradient of the discretized-kinetic ``-x`` hop element at ``x = alat``
  (the hop lands on the node) equals its fourth-order central finite difference.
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._precision import get_dtype_np, get_tolerance, get_tolerance_min
from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors
from jqmc.determinant import compute_geminal_all_elements
from jqmc.wavefunction import compute_discretized_kinetic_energy
from tests.test_jqmc_kernel.test_ecp_projector_reference import _projector_hamiltonian

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_R_DN = jnp.zeros((0, 3))


@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="One fixed electron whose quadrature mesh has exact nodal points.",
)
def test_nn_ecp_gradient_is_finite_at_nodal_proposals():
    """Reverse-mode d(sum V_nonlocal)/dr equals the analytic p-channel gradient."""
    ham = _projector_hamiltonian(1, 1)
    coulomb, wf = ham.coulomb_potential_data, ham.wavefunction_data
    r_up = jnp.asarray([[0.31, -0.27, 0.49]])

    def total(r):
        return jnp.real(compute_ecp_non_local_parts_nearest_neighbors(coulomb, wf, r, _R_DN, jnp.eye(3), NN=1, Nv=18)[3])

    mesh_up, mesh_dn, _, _ = compute_ecp_non_local_parts_nearest_neighbors(coulomb, wf, r_up, _R_DN, jnp.eye(3), NN=1, Nv=18)
    proposals = jax.vmap(compute_geminal_all_elements, in_axes=(None, 0, 0))(wf.geminal_data, mesh_up, mesh_dn)
    assert int(np.sum(np.asarray(proposals) == 0.0)) == 8

    gradient = np.asarray(jax.grad(total)(r_up))
    r = np.asarray(r_up)
    rho = np.linalg.norm(r)
    potential = 2.1 * np.exp(-0.9 * rho**2) / rho
    expected = -potential * (1.0 / rho**2 + 1.8) * r
    atol, rtol = get_tolerance_min(("coulomb",), "strict")
    np.testing.assert_allclose(gradient, expected, atol=atol, rtol=rtol)


@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="One fixed electron one lattice step from the nodal plane.",
)
def test_discretized_kinetic_gradient_is_finite_at_a_nodal_hop():
    """d(-x hop element)/dr at x = alat is finite and equals its central finite difference."""
    ham = _projector_hamiltonian(1, 1)
    wf = ham.wavefunction_data
    alat = 0.3
    r_up = np.asarray([[alat, -0.27, 0.49]])

    def element(r):
        # Shift order x+, x-, y+, y-, z+, z-; index 1 is the -x hop onto x = 0.
        return jnp.real(compute_discretized_kinetic_energy(alat, wf, r, _R_DN, jnp.eye(3))[2][1])

    assert float(element(jnp.asarray(r_up))) == 0.0
    gradient = np.asarray(jax.grad(element)(jnp.asarray(r_up)))

    # Fourth-order central difference with step eps^(1/3) of the orbital-value
    # zone: the O(step^4) truncation and the value rounding / step both stay
    # well inside the zone's strict pair.
    step = float(np.finfo(get_dtype_np("ao_eval")).eps) ** (1.0 / 3.0)
    finite_difference = np.zeros_like(r_up)
    for axis in range(3):
        unit = np.zeros_like(r_up)
        unit[0, axis] = step
        f = {k: float(element(jnp.asarray(r_up + k * unit))) for k in (-2, -1, 1, 2)}
        finite_difference[0, axis] = (f[-2] - 8.0 * f[-1] + 8.0 * f[1] - f[2]) / (12.0 * step)
    atol, rtol = get_tolerance("ao_eval", "strict")
    np.testing.assert_allclose(gradient, finite_difference, atol=atol, rtol=rtol)
