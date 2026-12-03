"""Basis-optimization flags on AO bases without Gaussian parameters (plane wave, B-spline) are refused before sampling."""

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

import os
from functools import lru_cache

import jax
import numpy as np
import pytest

from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.wavefunction import Wavefunction_data

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]


@lru_cache(maxsize=4)
def _li_gamma(kind):
    """Li Gamma QE orbitals as an SD on a ``kind`` AO basis, with the ccECP Coulomb data."""
    from jqmc.pw_pgto_projection import project_pw_to_mixed, project_pw_to_spline
    from jqmc.qe_to_jqmc import build_hamiltonian_from_wavefunction, build_wavefunction_from_projection
    from jqmc.qe_wrapper import load_qe_reference
    from jqmc.upf_wrapper import UPFExponentInit, parse_gaussinfo
    from tests._test_data_cache import qe_example_files_root
    from tests.test_jqmc_kernel._grad_fidelity_harness import _QE_PGTO_ALPHA_WINDOW, _QE_PW_G_CUT_FRACTION, _window_shells

    save = os.path.join(qe_example_files_root(), "Li_gamma", "out", "li.save")
    upf = os.path.join(save, "Li.ccECP.upf")
    reference = load_qe_reference(save)
    g_max = float(np.sqrt(2.0 * reference.ecutwfc))
    if kind == "bspline":
        projection = project_pw_to_spline(reference, mesh_factor=1.0, order=5)
    else:
        exponents = UPFExponentInit({"li": upf}, g_target=g_max)
        shells = _window_shells(
            [exponents.shells_for_element(label) for label in reference.atom_labels], *_QE_PGTO_ALPHA_WINDOW
        )
        projection = project_pw_to_mixed(reference, shells, g_cut=_QE_PW_G_CUT_FRACTION * g_max, drop_diffuse=False)
    structure, aos, geminal = build_wavefunction_from_projection(reference, projection, kind=kind)
    hamiltonian = build_hamiltonian_from_wavefunction(
        structure, aos, geminal, j1_param=None, j2_param=None, ecp_by_element={"Li": parse_gaussinfo(upf)}
    )
    return hamiltonian, aos


def _hamiltonian(kind):
    base, _aos = _li_gamma(kind)
    jastrow = Jastrow_data(
        jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(
            jastrow_2b_param=0.5, structure_data=base.structure_data
        ),
    )
    return Hamiltonian_data(
        structure_data=base.structure_data,
        coulomb_potential_data=base.coulomb_potential_data,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow, geminal_data=base.wavefunction_data.geminal_data),
    )


def _mcmc(hamiltonian):
    from jqmc.jqmc_mcmc import MCMC

    return MCMC(
        hamiltonian_data=hamiltonian,
        Dt=2.0,
        mcmc_seed=7,
        num_walkers=2,
        comput_position_deriv=False,
        comput_log_WF_param_deriv=True,
        comput_e_L_param_deriv=False,
        epsilon_AS=1e-6,
    )


_RUN = dict(num_mcmc_steps=10, num_opt_steps=1, num_mcmc_warmup_steps=0, num_mcmc_bin_blocks=1)
_SR = {"method": "sr", "delta": 1e-3, "epsilon": 1e-3, "cg_flag": True}
_NONE = dict(opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, opt_geminal=False)

# (AO kind, owner of the basis flag, flag, other flag set with it or None)
REFUSED_CASES = {
    "pw-geminal-alone": ("pw", "geminal", "opt_lambda_basis_exp", None),
    "pw-geminal-with-opt_geminal": ("pw", "geminal", "opt_lambda_basis_exp", "opt_geminal"),
    "bspline-geminal-alone": ("bspline", "geminal", "opt_lambda_basis_coeff", None),
    "bspline-geminal-with-opt_geminal": ("bspline", "geminal", "opt_lambda_basis_coeff", "opt_geminal"),
}
_AO_TYPE = {"pw": "AOs_plane_wave_data", "bspline": "AOs_bspline_data"}


@pytest.mark.light
@pytest.mark.parametrize("case", list(REFUSED_CASES), ids=list(REFUSED_CASES))
def test_basis_flag_on_an_ao_basis_without_gaussian_parameters_is_refused_before_sampling(case):
    """A plane-wave or B-spline geminal basis has no basis parameters: the flag is refused, alone or with other flags."""
    kind, _owner, flag, other = REFUSED_CASES[case]
    mcmc = _mcmc(_hamiltonian(kind))
    hamiltonian = mcmc.hamiltonian_data
    flags = {**_NONE, flag: True}
    if other is not None:
        flags[other] = True
    with pytest.raises(ValueError, match=rf"{flag}.*{_AO_TYPE[kind]}"):
        mcmc.run_optimize(**_RUN, **flags, optimizer_kwargs=_SR)
    assert mcmc._MCMC__mcmc_counter == 0, "no step was sampled"
    assert mcmc.hamiltonian_data is hamiltonian


@pytest.mark.light
def test_basis_flag_on_a_composite_gaussian_plus_plane_wave_basis_still_optimizes_the_gaussian_child():
    """A Gaussian + plane-wave composite owns Gaussian parameters: the geminal basis flag is accepted and the Gaussian child moves."""
    hamiltonian = _hamiltonian("pgto+pw")
    mcmc = _mcmc(hamiltonian)
    mcmc.run_optimize(**_RUN, **{**_NONE, "opt_geminal": True, "opt_lambda_basis_exp": True}, optimizer_kwargs=_SR)
    before = hamiltonian.wavefunction_data.geminal_data.orb_data_up_spin.aos_data.children
    after = mcmc.hamiltonian_data.wavefunction_data.geminal_data.orb_data_up_spin.aos_data.children
    gaussian = [index for index, child in enumerate(before) if hasattr(child, "radial")]
    assert gaussian, "the composite has a Gaussian child"
    for index in gaussian:
        assert not np.array_equal(np.asarray(before[index].radial.exponents), np.asarray(after[index].radial.exponents))
