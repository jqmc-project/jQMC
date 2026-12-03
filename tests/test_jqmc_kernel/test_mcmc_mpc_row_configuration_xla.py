"""XLA rows moved from ``tests/test_rs_kernel/test_mcmc_mpc_row_configuration.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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


from jqmc._precision import get_tolerance_min
from jqmc.jqmc_mcmc import _native_energy_chunk_route
import numpy as np
import pytest
from tests.test_rs_kernel.test_mcmc_mpc_row_configuration import (
    _NUM_STEPS,
    _NUM_WALKERS,
    _ROUTES,
    _ZONES,
    _driver,
    _hamiltonian,
    _reference_dV,
    _saved_walkers,
)

pytestmark = pytest.mark.without_chdir


@pytest.mark.heavy
@pytest.mark.parametrize("steps", [1, _NUM_STEPS], ids=["steps-1", "steps-12"])
@pytest.mark.parametrize("route", ["xla"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="production-driver-generated")
def test_last_mpc_row_matches_reference_at_saved_walkers(route, steps, monkeypatch, tmp_path):
    """The last stored ``mpc_dV`` row equals the XLA dV at the walkers saved after that step.

    Periodic H2 all-electron SD, three walkers, seed 17, ``run(1)`` and ``run(12)`` on each
    storage route. The reference is ``compute_mpc_correction_ee`` on independently built
    tables at the checkpointed final positions, at the strict coulomb/ewald zone tolerance of
    the active precision mode. With twelve steps the previous row must differ from that
    reference, so a row evaluated one step late cannot pass.
    """
    flag, extra = _ROUTES[route]
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", flag)
    if flag == "1":
        assert _native_energy_chunk_route(
            complex_wf=False,
            want_force=False,
            want_stress=False,
            want_param_deriv=bool(extra),
            real_force_chunk_fused=False,
        ) is (route == "native-chunk"), f"{route}: the arguments do not select this native storage route"
    ham = _hamiltonian()
    driver = _driver(ham, **extra)
    driver.run(num_mcmc_steps=steps)

    stored = np.asarray(driver.mpc_dV)
    assert stored.shape == (steps, _NUM_WALKERS)
    reference = _reference_dV(ham, *_saved_walkers(driver, ham, tmp_path / "checkpoint"))
    atol, rtol = get_tolerance_min(_ZONES, level="strict")
    np.testing.assert_allclose(
        stored[-1],
        reference,
        atol=atol,
        rtol=rtol,
        err_msg=f"{route}: the last mpc_dV row is not dV at the walkers held after that step",
    )
    if steps > 1:
        band = atol + rtol * np.max(np.abs(reference))
        assert np.max(np.abs(stored[-2] - reference)) > 10.0 * band, (
            f"{route}: the previous row equals the final reference, so a one-step-late row would pass"
        )
