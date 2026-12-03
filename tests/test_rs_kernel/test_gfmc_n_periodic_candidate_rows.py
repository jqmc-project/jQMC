"""Native GFMC_n keeps the non-local ECP energy carried by a tight periodic s orbital.

The determinant and three-body Jastrow candidate rows of the periodic fixed-mesh
projection must be the AO value definition of the rows the walker carries. A
candidate row that drops a periodic image by the relative screen
``min_exp * r^2 > LEPSBAS`` while the carried row keeps it removes a finite
contribution: at ``min_exp * r^2 = 21`` the normalized s value is about 2e-9, far
above the 1e-12 absolute bound of the FAST screens.

The input is a two-electron Gamma-point single determinant in a 14-bohr cubic cell
with one charge-neutral He nucleus and an ECP with a unit s projector
``exp(-r^2 / 4)`` and a zero local channel. The up and down electrons start on the x
and y axes at ``r^2 = 21/6``. The projection mesh is the six axial points, without
rotation, so every quadrature point lies at the electron's distance from the
nucleus. Two orbital sets are used:

* ``determinant``: the determinant orbital is one normalized Cartesian s Gaussian of
  exponent 6 and there is no Jastrow. Every determinant ratio on the mesh is one.
* ``three_body_jastrow``: the determinant orbital is a diffuse s Gaussian
  (exponent 0.5) and a three-body Jastrow on the exponent-6 s basis carries only its
  one-body column ``c``. The Jastrow ratio on the mesh is
  ``exp(c (phi(r') - phi(r))) = 1``; with ``c = 1e5`` a dropped candidate value
  changes it by about 2e-4.

In both cases the non-local energy is ``sum_e exp(-r_e^2 / 4)`` at the walker
positions. The production ``run_gfmc_projection_n_batch`` is run twice with the same
keys, once with the quadrature weights and once with zero weights; the walk is the
same, so the difference isolates the non-local energy, which must equal the analytic
value within the strict pair of the zones it crosses, before and after one hop.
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

import numpy as np
import pytest

import jqmc_rs
from jqmc import _setting
from jqmc._precision import get_tolerance_min
from jqmc.atomic_orbital import AOs_cart_pgto_data
from jqmc.coulomb_potential import Coulomb_potential_data, Ewald_data
from jqmc.determinant import SD_data
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_three_body_data
from jqmc.molecular_orbital import MOs_data
from jqmc.structure import Structure_data
from jqmc.wavefunction import Wavefunction_data

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

_CELL = 14.0
_TIGHT_EXPONENT = 6.0
_DIFFUSE_EXPONENT = 0.5
_J1_COEFFICIENT = 1.0e5
_R2 = 21.0 / 6.0
_ZONES = ("ao_eval", "mo_eval", "det_ratio", "jastrow_eval", "jastrow_ratio", "coulomb")
_AXIAL_MESH = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))


def _structure():
    return Structure_data.build(
        positions=np.zeros((1, 3)),
        atomic_numbers=(2,),
        element_symbols=("He",),
        atomic_labels=("He",),
        pbc_flag=True,
        vec_a=(_CELL, 0.0, 0.0),
        vec_b=(0.0, _CELL, 0.0),
        vec_c=(0.0, 0.0, _CELL),
    )


def _s_orbital(structure, exponent):
    return AOs_cart_pgto_data.build(
        structure_data=structure,
        nucleus_index=[0],
        num_ao=1,
        num_ao_prim=1,
        orbital_indices=[0],
        exponents=np.array([exponent]),
        coefficients=np.array([1.0]),
        angular_momentums=[0],
        polynominal_order_x=[0],
        polynominal_order_y=[0],
        polynominal_order_z=[0],
    )


def _hamiltonian(case):
    structure = _structure()
    det_exponent = _TIGHT_EXPONENT if case == "determinant" else _DIFFUSE_EXPONENT
    mos = MOs_data.build(aos_data=_s_orbital(structure, det_exponent), mo_coefficients=np.eye(1))
    geminal = SD_data.build(num_electron_up=1, num_electron_dn=1, mos_up=mos, mos_dn=mos, time_reversal=True)
    if case == "determinant":
        jastrow = Jastrow_data()
    else:
        j3 = Jastrow_three_body_data(
            orb_data=_s_orbital(structure, _TIGHT_EXPONENT),
            j_matrix=np.array([[0.0, _J1_COEFFICIENT]]),
        )
        j3.sanity_check()
        jastrow = Jastrow_data(jastrow_three_body_data=j3)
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
    wavefunction = Wavefunction_data(geminal_data=geminal, jastrow_data=jastrow)
    return Hamiltonian_data(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wavefunction)


def _gfmc_n_energy(hamiltonian, weights, num_hops):
    context = jqmc_rs.build_obs_ctx(
        hamiltonian.wavefunction_data.geminal_data,
        hamiltonian.wavefunction_data.jastrow_data,
        hamiltonian.coulomb_potential_data,
        False,
        True,
        False,
        want_force=False,
        want_gfmc=True,
    )
    r = np.sqrt(_R2)
    out = context.run_gfmc_projection_n_batch(
        np.array([[[r, 0.0, 0.0]]]),
        np.array([[[0.0, r, 0.0]]]),
        0.025,
        0.0,
        num_hops,
        np.asarray([[11, 23]], dtype=np.uint32),
        np.zeros((0, 1, 3, 3)),
        np.asarray(weights, float),
        np.asarray(_AXIAL_MESH, float),
        random_mesh=False,
        dltmove=False,
        nn=1,
        want_force=False,
        want_stress=False,
        inverse_refresh_threshold=float(_setting.SM_INVERSE_REFRESH_RESIDUAL_THRESHOLD),
    )
    return float(np.asarray(out["e_L"], float)[0]), np.asarray(out["r_up"], float)[0], np.asarray(out["r_dn"], float)[0]


@pytest.mark.parametrize("num_hops", [0, 1])
@pytest.mark.parametrize("case", ["determinant", "three_body_jastrow"])
def test_native_gfmc_n_keeps_the_nonlocal_energy_of_a_tight_periodic_s_orbital(case, num_hops):
    """Native GFMC_n non-local energy equals sum_e exp(-r_e^2 / 4) before and after a hop."""
    hamiltonian = _hamiltonian(case)
    weights = np.full(len(_AXIAL_MESH), 1.0 / len(_AXIAL_MESH))
    with_mesh, r_up, r_dn = _gfmc_n_energy(hamiltonian, weights, num_hops)
    without_mesh, r_up_zero, r_dn_zero = _gfmc_n_energy(hamiltonian, np.zeros_like(weights), num_hops)
    assert np.array_equal(r_up, r_up_zero) and np.array_equal(r_dn, r_dn_zero)
    radii2 = np.concatenate([np.sum(r_up**2, axis=-1), np.sum(r_dn**2, axis=-1)])
    # The tight s value at the walker positions is far above the absolute bound of the FAST
    # screens, and the relative periodic image screen drops it.
    ao_value = (2.0 * _TIGHT_EXPONENT / np.pi) ** 0.75 * np.exp(-_TIGHT_EXPONENT * radii2)
    assert np.all(ao_value > 1.0e3 * _setting.FAST_AO_SCREEN_ABS_BOUND)
    nonlocal_energy = with_mesh - without_mesh
    reference = float(np.sum(np.exp(-0.25 * radii2)))
    atol, rtol = get_tolerance_min(_ZONES, "strict")
    np.testing.assert_allclose(nonlocal_energy, reference, atol=atol, rtol=rtol)
