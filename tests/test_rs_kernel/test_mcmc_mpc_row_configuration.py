"""MCMC: every stored ``mpc_dV`` row is evaluated on the walker configuration of its own step.

``MCMC.run`` stores the passive MPC observable ``dV = V_ee^MPC - V_ee^Ewald`` on three
routes: the native energy chunk (energy-only runs with the native extension), the native
per-step dispatch (here selected by a parameter-derivative request) and the XLA per-step
dispatch (``JQMC_FLAG_RUST_ON_CPU=0``). ``get_E_mpc`` pairs row ``t`` of ``mpc_dV`` with row
``t`` of ``e_L``, so each row must be evaluated on the configuration the walkers hold after
step ``t``, not on the previous step or on mixed-up spin positions (issue #1168).

The reference is the XLA evaluator ``jqmc.mpc.compute_mpc_correction_ee`` on tables built
independently of the driver, at the walker positions read back from the driver's saved
checkpoint. The second test ties every row of one chunk to that reference: a chunked
``run(12)`` must store the rows of twelve ``run(1)`` calls, whose single row per chunk
the first test checks.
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

import numpy as np
import pytest

import jqmc_rs  # noqa: F401  (a missing native build fails collection, never skips)
from jqmc._checkpoint import load_rank_checkpoint, merge_rank_checkpoints
from jqmc._precision import get_tolerance_min
from jqmc._setting import MPC_CUTOFF_HA
from jqmc.jqmc_mcmc import MCMC, _native_energy_chunk_route
from jqmc.mpc import build_mpc_data, compute_mpc_correction_ee
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell

pytestmark = pytest.mark.without_chdir

#: Route -> (JQMC_FLAG_RUST_ON_CPU, extra MCMC arguments). A parameter-derivative request keeps
#: the native run on the per-step dispatch; an energy-only native run takes the chunk.
_ROUTES = {
    "xla": ("0", {}),
    "native-per-step": ("1", {"comput_log_WF_param_deriv": True}),
    "native-chunk": ("1", {}),
}
_NUM_WALKERS = 3
_NUM_STEPS = 12
_ZONES = ("coulomb", "ewald")


def _hamiltonian():
    ham = _build_ham_for_cell("H2_pbc_ae_cart.h5", False, None, "SD")
    assert bool(ham.structure_data.pbc_flag), "the MPC observable needs a periodic fixture"
    return ham


def _driver(ham, **extra):
    return MCMC(
        hamiltonian_data=ham,
        Dt=2.0,
        mcmc_seed=17,
        epsilon_AS=1.0e-6,
        num_walkers=_NUM_WALKERS,
        num_mcmc_per_measurement=2,
        mpc=True,
        **extra,
    )


def _saved_walkers(driver, ham, root):
    """Final walker positions as the real rank writer and merge save them."""
    root.mkdir()
    driver.save_to_hdf5(str(root / "rank0.h5"))
    merged = root / "restart.h5"
    merge_rank_checkpoints(
        output_path=str(merged),
        mpi_size=1,
        driver_type="MCMC",
        hamiltonian_data=ham,
        tmp_pattern=str(root / "rank{rank}.h5"),
    )
    walkers = load_rank_checkpoint(str(merged), rank=0)["walker_state"]
    return np.asarray(walkers["latest_r_up_carts"]), np.asarray(walkers["latest_r_dn_carts"])


def _reference_dV(ham, r_up, r_dn):
    """XLA dV per walker on MPC tables built independently of the driver."""
    mpc_data = build_mpc_data(ham, cutoff_ha=MPC_CUTOFF_HA)
    ewald_data = ham.coulomb_potential_data.ewald_data
    return np.array([float(compute_mpc_correction_ee(mpc_data, ewald_data, r_up[w], r_dn[w])) for w in range(_NUM_WALKERS)])


@pytest.mark.heavy
@pytest.mark.parametrize("steps", [1, _NUM_STEPS], ids=["steps-1", "steps-12"])
@pytest.mark.parametrize("route", ["native-per-step", "native-chunk"])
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


@pytest.mark.heavy
@pytest.mark.gdd_electron_configuration(mode="required", position_source="production-driver-generated")
def test_native_chunk_rows_equal_single_step_chunks(monkeypatch):
    """A chunked ``run(12)`` stores the ``e_L`` and ``mpc_dV`` rows of twelve ``run(1)`` calls.

    Native energy-chunk route, periodic H2 all-electron SD, three walkers, seed 17. The
    random keys are the only carried random state, so both drivers visit the same walker
    configurations, and with chunk length one every stored row is the last row of its chunk,
    which the reference test above checks. Rows are compared at the strict local_energy
    (``e_L``) and coulomb/ewald (``mpc_dV``) zone tolerances of the active precision mode.
    """
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    ham = _hamiltonian()
    whole = _driver(ham)
    whole.run(num_mcmc_steps=_NUM_STEPS)
    split = _driver(ham)
    for _ in range(_NUM_STEPS):
        split.run(num_mcmc_steps=1)

    assert np.asarray(whole.mpc_dV).shape == (_NUM_STEPS, _NUM_WALKERS)
    # Each run() starts from a freshly rebuilt geminal inverse while a chunk carries it,
    # so the rows agree to rounding, not bit for bit.
    atol, rtol = get_tolerance_min(("local_energy",), level="strict")
    np.testing.assert_allclose(
        np.asarray(whole.e_L),
        np.asarray(split.e_L),
        atol=atol,
        rtol=rtol,
        err_msg="chunked run(12) e_L rows differ from twelve run(1)",
    )
    atol, rtol = get_tolerance_min(_ZONES, level="strict")
    np.testing.assert_allclose(
        np.asarray(whole.mpc_dV),
        np.asarray(split.mpc_dV),
        atol=atol,
        rtol=rtol,
        err_msg="chunked run(12) mpc_dV rows differ from twelve run(1)",
    )
