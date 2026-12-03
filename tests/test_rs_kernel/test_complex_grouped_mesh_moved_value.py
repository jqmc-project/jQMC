"""The grouped complex ECP mesh force / stress keeps a moved orbital value below the value cut.

At a twist, a Cartesian determinant selects the grouped mesh reduction of the native
MCMC force and stress (``grad_e_L_pbc_complex_batch`` /
``grad_e_L_eps_pbc_complex_batch``): the moved electron's orbital values on the ECP mesh
are folded against the unscreened base bar column, so their value is the candidate det
ratio. The moved value must take the definition of that base column (every AO term,
unscreened). A value screen bounds only the dropped AO value by ``1e-12``; when the
orbital itself is that small at the electron, the dropped value is the whole candidate
ratio.

Input: a two-electron complex single determinant (k = (1/4, 1/4, 1/4) for spin up, its
opposite twist for spin down) in a 14-bohr cubic cell with one charge-neutral He
nucleus, one normalized Cartesian s Gaussian of exponent 6, no Jastrow, and an ECP with
a unit s projector ``exp(-r^2 / 4)`` and a zero local channel. Both electrons sit at
``r^2 = 5.2`` from the nucleus, where the s value (about 8e-14) is below the 1e-12 value
cut of the mesh screen. Every ECP quadrature point lies at the electron's distance from
the nucleus, so every candidate det ratio is one.

Independent reference: the XLA derivative of the same local energy
(``assemble.compute_grad_e_L``, AD through unscreened AOs), at the strict XLA-Rust pair of
the zones these outputs cross (float64 in both modes at a twist).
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jqmc_rs
from jqmc import _setting
from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.atomic_orbital import build_AOs_cart_pgto_complex_data
from jqmc.coulomb_potential import Coulomb_potential_data, Ewald_data
from jqmc.derivatives import assemble
from jqmc.determinant import SD_data
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data
from jqmc.jqmc_mcmc import _NV_BASE_MESH, _geminal_inv_batched
from jqmc.molecular_orbital import MOs_data
from jqmc.structure import Structure_data
from jqmc.wavefunction import Wavefunction_data

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

_CELL = 14.0
_EXPONENT = 6.0
_R2 = 5.2
_TWIST = (0.25, 0.25, 0.25)
_ZONES = (
    "ao_bloch_eval",
    "mo_eval",
    "mo_grad",
    "det_eval",
    "det_grad_lap",
    "det_ratio",
    "jastrow_ratio",
    "coulomb",
    "ewald",
)


def _hamiltonian():
    structure = Structure_data.build(
        positions=np.zeros((1, 3)),
        atomic_numbers=(2,),
        element_symbols=("He",),
        atomic_labels=("He",),
        pbc_flag=True,
        vec_a=(_CELL, 0.0, 0.0),
        vec_b=(0.0, _CELL, 0.0),
        vec_c=(0.0, 0.0, _CELL),
    )
    aos = build_AOs_cart_pgto_complex_data(
        structure,
        k_point=_TWIST,
        nucleus_index=[0],
        num_ao=1,
        num_ao_prim=1,
        orbital_indices=[0],
        exponents=np.array([_EXPONENT]),
        coefficients=np.array([1.0]),
        angular_momentums=[0],
        polynominal_order_x=[0],
        polynominal_order_y=[0],
        polynominal_order_z=[0],
    )
    one = np.eye(1, dtype=np.complex128)
    geminal = SD_data.build(
        num_electron_up=1,
        num_electron_dn=1,
        mos_up=MOs_data.build(aos_data=aos, mo_coefficients=one),
        mos_dn=MOs_data.build(aos_data=aos.with_negated_k(), mo_coefficients=one),
        time_reversal=False,
    )
    terms = dict(
        structure_data=structure,
        ecp_flag=True,
        z_cores=(0.0,),
        max_ang_mom_plus_1=(1,),
        num_ecps=2,
        nucleus_index=(0, 0),
        ang_moms=(0, 1),
        coefficients=(1.0, 0.0),
        exponents=(0.25, 1.0),
        powers=(2, 2),
    )
    ewald = Ewald_data.build(structure_data=structure, coulomb_potential_data=Coulomb_potential_data(**terms), n_electron=2)
    coulomb = Coulomb_potential_data.build(**terms, ewald_data=ewald)
    wavefunction = Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data())
    return Hamiltonian_data(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wavefunction)


def test_grouped_complex_mesh_force_and_stress_keep_a_moved_value_below_the_value_cut():
    """Native grouped complex MCMC force and stress equal the XLA derivatives of the same e_L."""
    hamiltonian = _hamiltonian()
    geminal = hamiltonian.wavefunction_data.geminal_data
    r = np.sqrt(_R2)
    r_up = np.array([[r * np.array([0.48, 0.6, -0.64])]])
    r_dn = np.array([[r * np.array([0.6, -0.8, 0.0])]])
    # The orbital value at the electrons is below the absolute bound of the value screens.
    ao_value = (2.0 * _EXPONENT / np.pi) ** 0.75 * np.exp(-_EXPONENT * _R2)
    assert ao_value < _setting.FAST_AO_SCREEN_ABS_BOUND
    mesh = _NV_BASE_MESH[_setting.Nv_default]
    weights = np.asarray(mesh.weights, float)
    grid = np.asarray(mesh.grid_points, float)[None]
    _, ginv, _, _ = _geminal_inv_batched(geminal, jnp.asarray(r_up), jnp.asarray(r_dn))
    ginv = np.asarray(ginv).astype(np.complex128)
    context = jqmc_rs.build_obs_ctx(
        geminal,
        hamiltonian.wavefunction_data.jastrow_data,
        hamiltonian.coulomb_potential_data,
        True,
        True,
        True,
        want_force=True,
        want_gfmc=False,
        want_param_deriv=False,
    )
    g_nuc, g_up, g_dn = (np.asarray(x, float) for x in context.grad_e_L_pbc_complex_batch(r_up, r_dn, weights, grid, ginv))
    stress = np.asarray(context.grad_e_L_eps_pbc_complex_batch(r_up, r_dn, weights, grid, ginv), float)
    args = (hamiltonian, jnp.asarray(r_up[0]), jnp.asarray(r_dn[0]), np.eye(3))
    gi = jnp.asarray(ginv[0])
    x_nuc = np.real(np.asarray(assemble.compute_grad_e_L(*args, wrt="R", geminal_inv=gi)))
    x_up, x_dn = assemble.compute_grad_e_L(*args, wrt="r", geminal_inv=gi)
    x_elec = np.concatenate([np.real(np.asarray(x_up)), np.real(np.asarray(x_dn))])
    x_stress = np.real(np.asarray(assemble.compute_grad_e_L(*args, wrt="eps", geminal_inv=gi)))
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES, "strict")
    np.testing.assert_allclose(g_nuc[0], x_nuc, atol=atol, rtol=rtol, err_msg="nuclear force")
    np.testing.assert_allclose(np.concatenate([g_up[0], g_dn[0]]), x_elec, atol=atol, rtol=rtol, err_msg="electron force")
    np.testing.assert_allclose(stress[0], x_stress, atol=atol, rtol=rtol, err_msg="stress")
