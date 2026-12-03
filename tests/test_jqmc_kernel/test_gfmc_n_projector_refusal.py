"""GFMC_n refuses a projector weight that lost its sign and a non-finite on-the-fly E_scf."""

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
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc import jqmc_gfmc
from jqmc._precision import get_tolerance_min
from jqmc.determinant import compute_geminal_all_elements
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data
from jqmc.jqmc_gfmc import GFMC_n
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data
from tests.test_rs_kernel._rs_fixtures import draw_well_conditioned_cfg, rs_ham

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

_TREXIO = os.path.join(os.path.dirname(os.path.dirname(__file__)), "trexio_example_files", "H2_ae_ccpvdz_cart.h5")


def _h2_gfmc_n(E_scf, num_walkers=2, mcmc_seed=1353):
    """All-electron H2 without Jastrow, two hops per measurement."""
    structure_data, _, _, _, geminal_data, coulomb_potential_data = read_trexio_file(trexio_file=_TREXIO, store_tuple=True)
    jastrow_data = Jastrow_data(jastrow_one_body_data=None, jastrow_two_body_data=None, jastrow_three_body_data=None)
    hamiltonian_data = Hamiltonian_data(
        structure_data=structure_data,
        coulomb_potential_data=coulomb_potential_data,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow_data, geminal_data=geminal_data),
    )
    return GFMC_n(
        hamiltonian_data=hamiltonian_data,
        num_walkers=num_walkers,
        num_mcmc_per_measurement=2,
        mcmc_seed=mcmc_seed,
        E_scf=E_scf,
        alat=0.30,
    )


_ZONES = ("ao_eval", "det_ratio", "wf_kinetic", "coulomb")

# One walker, seed 1353: with this E_scf the first branching interval has a hop with
# H_diag - E_scf of about -2.47 while the measured configuration keeps about +0.01.
INTERMEDIATE_ONLY_E_SCF = 62.29135956122335


# One walker, seed 1354: with this E_scf every hop of the first branching interval keeps
# H_diag - E_scf of about +0.059 while the measured configuration has about -0.059.
MEASURED_ONLY_SEED = 1354
MEASURED_ONLY_E_SCF = 63.60290635023567


def first_interval_gaps(gfmc):
    """(min over hops, measured) H_diag - E_scf of the driver's first interval, on XLA.

    The walk does not depend on E_scf, so the first interval of ``run`` is replayed from
    the driver's initial walker, key and geminal inverse.
    """
    ham = gfmc.hamiltonian_data
    inverse = jqmc_gfmc._seed_gfmc_t_geminal_inverse(
        ham.wavefunction_data.geminal_data, gfmc._latest_r_up_carts, gfmc._latest_r_dn_carts
    )
    out = jqmc_gfmc._jit_vmap_projection_n(
        jnp.ones(1),
        gfmc._latest_r_up_carts,
        gfmc._latest_r_dn_carts,
        inverse,
        gfmc._jax_PRNG_key_list,
        gfmc._E_scf,
        2,
        True,
        "tmove",
        0.30,
        ham,
    )
    measured_V_diag = jqmc_gfmc._jit_vmap_V_elements_n(ham, out[1], out[2], out[5], out[6], "tmove", 0.30, True, out[3])[0]
    return float(out[-1][0]), float(np.real(measured_V_diag[0])) - gfmc._E_scf


def assert_intermediate_only_refusal(gfmc):
    """The step is refused although the measured configuration alone would be accepted."""
    min_hop_gap, measured_gap = first_interval_gaps(gfmc)
    assert min_hop_gap < 0.0 < measured_gap, (min_hop_gap, measured_gap)
    with pytest.raises(ValueError) as exc_info:
        gfmc.run(num_mcmc_steps=1)
    message = str(exc_info.value)
    assert "GFMC_n requires H_diag > E_scf at every projection hop, but 1 walker(s)" in message
    assert "step=0, walker=0, min(H_diag - E_scf)=" in message


def assert_measured_only_refusal(gfmc):
    """The step is refused although every hop alone would be accepted."""
    min_hop_gap, measured_gap = first_interval_gaps(gfmc)
    assert measured_gap < 0.0 < min_hop_gap, (min_hop_gap, measured_gap)
    with pytest.raises(ValueError) as exc_info:
        gfmc.run(num_mcmc_steps=1)
    message = str(exc_info.value)
    assert "GFMC_n requires H_diag > E_scf at every projection hop, but 1 walker(s)" in message
    # A negative reported minimum can only come from the measured configuration.
    reported = re.search(r"step=0, walker=0, min\(H_diag - E_scf\)=(?:np\.float64\()?([-+0-9.eE]+)", message)
    assert reported is not None, message
    assert float(reported.group(1)) < 0.0, message


@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_gfmc_n_projection_carries_min_h_diag_minus_e_scf():
    """The projection returns the minimum of H_diag - E_scf over all hops of the interval.

    The interval rotation and the hop draws depend only on the key, so the
    p-hop prefix of a three-hop interval walks the same path; its last returned
    V_diag is the diagonal of hop p. The three-hop minimum must be the smallest
    of the three prefix values minus E_scf, not only the last hop's.
    """
    ham = rs_ham("mol_h2_cart_sd_jnone")
    r_up, r_dn = draw_well_conditioned_cfg(ham, seed=1353, scale=0.7)
    inverse = jnp.linalg.inv(compute_geminal_all_elements(ham.wavefunction_data.geminal_data, r_up, r_dn))
    E_scf = -1.0

    def project(hops):
        return jqmc_gfmc._jit_vmap_projection_n(
            jnp.ones(1),
            jnp.asarray(r_up)[None],
            jnp.asarray(r_dn)[None],
            inverse[None],
            jax.random.PRNGKey(1353)[None],
            E_scf,
            hops,
            True,
            "tmove",
            0.30,
            ham,
        )

    hop_V_diag = [float(np.real(project(hops)[7][0])) for hops in (1, 2, 3)]
    carried = float(project(3)[-1][0])
    atol, rtol = get_tolerance_min(_ZONES, "strict")
    np.testing.assert_allclose(carried, min(hop_V_diag) - E_scf, atol=atol, rtol=rtol)
    jax.clear_caches()


def test_gfmc_n_refuses_hop_with_h_diag_not_above_e_scf():
    """An E_scf above every lattice diagonal H_diag makes each hop weight b_x negative.

    Two hops per measurement multiply two negative factors, so w_L stays positive and
    finite; only the carried H_diag - E_scf minimum shows the violation. The driver
    refuses the first branching step and names the cause, the step and each walker.
    """
    gfmc = _h2_gfmc_n(E_scf=1.0e6)
    with pytest.raises(ValueError) as exc_info:
        gfmc.run(num_mcmc_steps=1)
    message = str(exc_info.value)
    assert "GFMC_n requires H_diag > E_scf at every projection hop" in message
    assert "2 walker(s) had H_diag - E_scf <= 0 (E_scf=1000000.0)" in message
    assert "Lower E_scf, reduce alat, or check the trial wavefunction for e_L outliers" in message
    assert "sampling_rank=0, world_rank=0, step=0, walker=0, min(H_diag - E_scf)=" in message
    assert "step=0, walker=1," in message


def test_gfmc_n_refuses_intermediate_hop_violation_with_positive_measured_gap():
    """Only an intermediate hop has H_diag - E_scf <= 0; the measured gap is positive.

    A refusal that read only the measured configuration would accept this step and
    its biased weight. The carried hop minimum must refuse it.
    """
    assert_intermediate_only_refusal(_h2_gfmc_n(E_scf=INTERMEDIATE_ONLY_E_SCF, num_walkers=1))


def test_gfmc_n_refuses_measured_configuration_violation_with_positive_hop_gaps():
    """Only the measured configuration has H_diag - E_scf <= 0; every hop gap is positive.

    The estimator weight w_L / (H_diag - E_scf) of the measured configuration then has
    the wrong sign. A refusal that read only the hop minimum would accept this step.
    """
    assert_measured_only_refusal(_h2_gfmc_n(E_scf=MEASURED_ONLY_E_SCF, num_walkers=1, mcmc_seed=MEASURED_ONLY_SEED))


def test_gfmc_n_refuses_nonfinite_on_the_fly_e_scf():
    """A non-finite weight product in the E_scf history is refused, not stored.

    The first on-the-fly E_scf jackknife runs at chain step 19 (10 collect steps,
    then 10 bin blocks). One NaN product is placed in the history after 19 steps,
    so that jackknife is non-finite; the driver must raise instead of storing it as
    the next projection energy.
    """
    gfmc = _h2_gfmc_n(E_scf=-1.0)
    gfmc.run(num_mcmc_steps=19)
    E_scf_before = gfmc._E_scf
    assert np.isfinite(E_scf_before)
    gfmc._G_L[-1] = np.full_like(gfmc._G_L[-1], np.nan)
    with pytest.raises(FloatingPointError) as exc_info:
        gfmc.run(num_mcmc_steps=1)
    message = str(exc_info.value)
    assert "GFMC_n on-the-fly E_scf jackknife at step=19 is non-finite (E_scf=nan)" in message
    assert "refusing to store it as the next projection energy" in message
    assert gfmc._E_scf == E_scf_before
