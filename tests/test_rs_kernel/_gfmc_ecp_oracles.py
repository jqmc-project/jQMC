"""Independent Python/XLA oracles for GFMC ECP force and stress tests."""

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


def _inject(obj, positions):
    from jqmc.jqmc_mcmc import _inject_active_positions

    return _inject_active_positions(obj, {"positions": positions})


def _e_L_t_ecp(ham, ru, rd, alat, RT, dltmove):
    """Continuum ECP measurement energy for the ``novar=0`` route."""
    from jqmc.coulomb_potential import (
        compute_coulomb_potential_ee_dispatch as ee_d,
    )
    from jqmc.coulomb_potential import (
        compute_coulomb_potential_ei_dispatch as ei_d,
    )
    from jqmc.coulomb_potential import (
        compute_coulomb_potential_ii_dispatch as ii_d,
    )
    from jqmc.coulomb_potential import compute_ecp_local_parts_all_pairs
    from jqmc.coulomb_potential import (
        compute_ecp_non_local_parts_nearest_neighbors as nn_ecp,
    )
    from jqmc.jastrow_factor import compute_Jastrow_part
    from jqmc.wavefunction import compute_kinetic_energy_all_elements

    wf = ham.wavefunction_data
    cd = ham.coulomb_potential_data
    jd = wf.jastrow_data
    kc_u, kc_dn = compute_kinetic_energy_all_elements(wf, ru, rd)
    ei_u, ei_dn = ei_d(coulomb_potential_data=cd, r_up_carts=ru, r_dn_carts=rd)
    elel = ee_d(coulomb_potential_data=cd, r_up_carts=ru, r_dn_carts=rd)
    iiv = ii_d(coulomb_potential_data=cd)
    ecpl = compute_ecp_local_parts_all_pairs(coulomb_potential_data=cd, r_up_carts=ru, r_dn_carts=rd)
    if dltmove:
        mu, md, Vdet, _ = nn_ecp(
            coulomb_potential_data=cd,
            wavefunction_data=wf,
            r_up_carts=ru,
            r_dn_carts=rd,
            RT=RT,
            flag_determinant_only=True,
        )
        Jb = compute_Jastrow_part(jd, ru, rd)

        def _jr(m):
            return jnp.exp(compute_Jastrow_part(jd, mu[m], md[m]) - Jb)

        jr = jnp.array([_jr(m) for m in range(Vdet.shape[0])])
        nl = jnp.sum(jnp.maximum(Vdet, 0.0)) + jnp.sum(jnp.minimum(Vdet, 0.0) * jr)
    else:
        _, _, Vnl, _ = nn_ecp(
            coulomb_potential_data=cd,
            wavefunction_data=wf,
            r_up_carts=ru,
            r_dn_carts=rd,
            RT=RT,
        )
        nl = jnp.sum(jnp.maximum(Vnl, 0.0)) + jnp.sum(jnp.minimum(Vnl, 0.0))
    return elel + iiv + jnp.sum(ei_u + kc_u) + jnp.sum(ei_dn + kc_dn) + ecpl + nl


def _oracle_complex_force(ham, r_up, r_dn, RT, alat, dltmove):
    """Differentiate ``Re e_L_t`` directly with respect to nuclei and electrons."""
    P0 = jnp.asarray(ham.structure_data.positions, dtype=jnp.float64)

    def eL(P, ru, rd):
        return jnp.real(_e_L_t_ecp(_inject(ham, P), ru, rd, alat, RT, dltmove))

    return jax.grad(eL, argnums=(0, 1, 2))(P0, jnp.asarray(r_up), jnp.asarray(r_dn))


def _oracle_complex_stress(ham, r_up, r_dn, RT, alat, dltmove):
    """Differentiate ``Re e_L_t`` through the full affine Hamiltonian strain."""

    def eL(eps):
        F = jnp.eye(3, dtype=jnp.float64) + eps
        strained_ham = ham._apply_strain(F)
        return jnp.real(_e_L_t_ecp(strained_ham, r_up @ F.T, r_dn @ F.T, alat, RT, dltmove))

    return jax.jacrev(eL)(jnp.zeros((3, 3), dtype=jnp.float64))
