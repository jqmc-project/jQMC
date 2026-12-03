"""The native GFMC_n chunk carries the projector-denominator minimum to the driver refusal."""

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
import numpy as np
import pytest

from jqmc.jqmc_gfmc import GFMC_n
from tests.test_jqmc_kernel.test_gfmc_n_projector_refusal import (
    INTERMEDIATE_ONLY_E_SCF,
    MEASURED_ONLY_E_SCF,
    MEASURED_ONLY_SEED,
    _h2_gfmc_n,
    assert_intermediate_only_refusal,
    assert_measured_only_refusal,
)
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_gfmc_projection import (
    _EL_ZONES,
    _EL_ZONES_PBC,
    _MESH_GP,
    _MESH_W,
    _assert_close,
    _cfg,
    _ctx,
    _gfmc_projection_tolerance,
    _xla_interval_n,
    _xla_interval_n_complex,
)

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]


_PATTERNS = ["mol_h2_cart_sd_jnone", "twist_sphepgto_jnone"]


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_native_interval_n_returns_min_h_diag_minus_e_scf(pattern):
    """The native real and complex-twist intervals return min over hops of H_diag - E_scf.

    The reference is the XLA interval machine: with identity rotations the p-hop
    prefix walks the same path, and its final V_diag is the diagonal seen by hop
    p + 1. Three hops are compared, so a carry that keeps only one hop fails
    unless that hop happens to hold the minimum.
    """
    ham = rs_ham(pattern)
    complex_twist = pattern.startswith("twist")
    r_up, r_dn = _cfg(ham, 17)
    key = jax.random.PRNGKey(29)
    E_scf, hops = -1.0, 3
    if complex_twist:
        prefix = [_xla_interval_n_complex(ham, r_up, r_dn, 0.30, E_scf, p, key) for p in range(hops)]
        run = _ctx(ham, complex_=True).run_gfmc_projection_n_complex
    else:
        prefix = [_xla_interval_n(ham, r_up, r_dn, 0.30, E_scf, p, key, "tmove") for p in range(hops)]
        run = _ctx(ham).run_gfmc_projection_n
    got = run(
        r_up, r_dn, 0.30, E_scf, hops, int(key[0]), int(key[1]), np.zeros((0, 3, 3)), _MESH_W, _MESH_GP, random_mesh=False, nn=1
    )
    expected = min(float(np.real(row["V_diag"])) for row in prefix) - E_scf
    atol, rtol = _gfmc_projection_tolerance(_EL_ZONES_PBC if ham.structure_data.pbc_flag else _EL_ZONES)
    _assert_close(float(got["min_V_diag_minus_E_scf"]), expected, atol, rtol, f"min(H_diag - E_scf)[{pattern}]")


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_native_gfmc_n_refuses_hop_with_h_diag_not_above_e_scf(pattern, monkeypatch):
    """The native GFMC_n interval carries min(H_diag - E_scf) like the XLA projection.

    With E_scf above every lattice diagonal H_diag, both hops of the interval have a
    negative weight b_x while w_L stays positive. The native real and complex-twist
    chunks return the carried minimum, and the driver refuses the first branching
    step with the same cause, step and walker as on XLA.
    """
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    gfmc = GFMC_n(
        hamiltonian_data=rs_ham(pattern),
        num_walkers=2,
        num_mcmc_per_measurement=2,
        mcmc_seed=1353,
        E_scf=1.0e6,
        alat=0.30,
    )
    with pytest.raises(ValueError) as exc_info:
        gfmc.run(num_mcmc_steps=1)
    assert gfmc._native_gfmc_chunk_route == "native"
    message = str(exc_info.value)
    assert "GFMC_n requires H_diag > E_scf at every projection hop" in message
    assert "2 walker(s) had H_diag - E_scf <= 0 (E_scf=1000000.0)" in message
    assert "sampling_rank=0, world_rank=0, step=0, walker=0, min(H_diag - E_scf)=" in message
    assert "step=0, walker=1," in message


# One walker each. H2 is the XLA test's walker and E_scf (real native interval). For the
# complex-twist native interval, seed 1356 gives a first interval whose smaller hop
# H_diag is about 67.350 and whose measured H_diag is about 67.772; E_scf lies between.
_INTERMEDIATE_ONLY_TWIST_SEED = 1356
_INTERMEDIATE_ONLY_TWIST_E_SCF = 67.5611


@pytest.mark.parametrize("pattern", _PATTERNS)
def test_native_gfmc_n_refuses_intermediate_hop_violation_with_positive_measured_gap(pattern, monkeypatch):
    """Only an intermediate hop has H_diag - E_scf <= 0 on the native route; the measured gap is positive.

    The native real and complex-twist chunks must return the hop minimum so that
    the driver refuses the step; a refusal that read only the measured
    configuration would accept it.
    """
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    if pattern == "mol_h2_cart_sd_jnone":
        gfmc = _h2_gfmc_n(E_scf=INTERMEDIATE_ONLY_E_SCF, num_walkers=1)
    else:
        gfmc = GFMC_n(
            hamiltonian_data=rs_ham(pattern),
            num_walkers=1,
            num_mcmc_per_measurement=2,
            mcmc_seed=_INTERMEDIATE_ONLY_TWIST_SEED,
            E_scf=_INTERMEDIATE_ONLY_TWIST_E_SCF,
            alat=0.30,
        )
    assert_intermediate_only_refusal(gfmc)
    assert gfmc._native_gfmc_chunk_route == "native"


def test_native_gfmc_n_refuses_measured_configuration_violation_with_positive_hop_gaps(monkeypatch):
    """Only the measured configuration has H_diag - E_scf <= 0 on the native real route.

    Same walker and E_scf as the XLA test: every hop gap is positive, so the driver must
    include the gap of the measured configuration to refuse the step.
    """
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    gfmc = _h2_gfmc_n(E_scf=MEASURED_ONLY_E_SCF, num_walkers=1, mcmc_seed=MEASURED_ONLY_SEED)
    assert_measured_only_refusal(gfmc)
    assert gfmc._native_gfmc_chunk_route == "native"
