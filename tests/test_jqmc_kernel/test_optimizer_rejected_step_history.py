"""A rejected optimization step consumes its samples, as an accepted step does.

Each case runs the production ``MCMC.run_optimize`` on H2 (all-electron
cc-pVDZ, Pade J1 + J2, SR, fixed seed) with the real sampler and the real
optimizer, on the device and on the host optimizer path. The first
optimization step is rejected after sampling:

* ``non_finite_energy``: the energy estimate of the step is NaN, so
  ``run_optimize`` rejects the step before the batch and returns;
* ``non_finite_update``: the update that ``finalize_optimization_step``
  returns carries a NaN, so ``run_optimize`` rejects the step after the
  optimizer received its batch and returns;
* ``rejected_candidate``: ``MCMC.validate_wavefunction_candidate`` refuses the
  candidate wavefunction, so ``run_optimize`` raises (a twist-decomposed run
  rejects the step at the same place and returns).

The checks are statements about what the sampler holds afterwards and what it
can still do:

1. no sample history is left: no energy, weight or derivative row, and the
   measurement counter is zero; the walkers and the wavefunction are kept;
2. a checkpoint written in that state holds exactly the fixed part of the
   restart-size accounting of optimizer sampling (no history array);
3. the next optimization on the same sampler, and on the restored sampler,
   samples again and updates the wavefunction;
4. the updated parameters of the device path equal those of the host path
   run through the same scenario.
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

import dataclasses

import jax
import numpy as np
import pytest

import jqmc.jqmc_optimizer as optimizer_module
from jqmc._checkpoint import checkpoint_array_nbytes, merge_rank_checkpoints
from jqmc._setting import atol_consistency, rtol_consistency
from jqmc.jqmc_mcmc import MCMC
from tests.test_jqmc_kernel import test_optimizer_real_batch_update as reference

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

jax.config.update("jax_enable_x64", True)

_NUM_WALKERS = 4
_NUM_STEPS = 20
_NUM_WARMUP_STEPS = 4
_NUM_BIN_BLOCKS = 4
_SEED = 20261121
_BLOCK_NAMES = ("j1_param", "j2_param")
_REJECTIONS = ("non_finite_energy", "non_finite_update", "rejected_candidate")


def _optimize(mcmc: MCMC, *, use_device_optimizer: bool, num_opt_steps: int) -> None:
    mcmc.run_optimize(
        num_mcmc_steps=_NUM_STEPS,
        num_opt_steps=num_opt_steps,
        num_mcmc_warmup_steps=_NUM_WARMUP_STEPS,
        num_mcmc_bin_blocks=_NUM_BIN_BLOCKS,
        optimizer_kwargs={"method": "sr", "delta": 0.05, "epsilon": 1.0e-3, "cg_flag": False},
        opt_J1_param=True,
        opt_J2_param=True,
        opt_J3_param=False,
        dump_wavefunction=False,
        use_device_optimizer=use_device_optimizer,
    )


def _optimize_with_rejected_first_step(mcmc: MCMC, rejection: str, *, use_device_optimizer: bool) -> None:
    """Two requested steps; the first one is rejected after its sampling."""
    production_finalize = optimizer_module.finalize_optimization_step
    reached = []

    def non_finite_update(*args, **kwargs):
        result = production_finalize(*args, **kwargs)
        reached.append("update")
        first = result.updates[0]
        delta = np.array(first.delta, copy=True)
        delta.reshape(-1)[0] = np.nan
        return dataclasses.replace(result, updates=(dataclasses.replace(first, delta=delta), *result.updates[1:]))

    def refuse_candidate(self, candidate):
        reached.append("candidate")
        raise ValueError("planted candidate rejection")

    production_estimate = MCMC.estimate_energy

    def non_finite_energy(self, **kwargs):
        estimate = production_estimate(self, **kwargs)
        reached.append("energy")
        return dataclasses.replace(estimate, mean=float("nan"))

    with pytest.MonkeyPatch.context() as patch:
        if rejection == "non_finite_energy":
            patch.setattr(MCMC, "estimate_energy", non_finite_energy)
            _optimize(mcmc, use_device_optimizer=use_device_optimizer, num_opt_steps=2)
        elif rejection == "non_finite_update":
            patch.setattr(optimizer_module, "finalize_optimization_step", non_finite_update)
            _optimize(mcmc, use_device_optimizer=use_device_optimizer, num_opt_steps=2)
        else:
            patch.setattr(MCMC, "validate_wavefunction_candidate", refuse_candidate)
            with pytest.raises(ValueError, match="planted candidate rejection"):
                _optimize(mcmc, use_device_optimizer=use_device_optimizer, num_opt_steps=2)
    assert len(reached) == 1, "the planted rejection was not reached exactly once"
    assert mcmc.i_opt == 0, "the rejected step was counted as an accepted update"


def _derivative_row_counts(mcmc: MCMC) -> dict[str, dict[str, int]]:
    stored = mcmc._MCMC__stored_log_WF_derivative_sources
    return {name: {component: len(rows) for component, rows in components.items()} for name, components in stored.items()}


def _assert_no_sample_history(mcmc: MCMC, label: str) -> None:
    assert mcmc.mcmc_counter == 0, f"{label}: the measurement counter of the rejected step is kept"
    assert mcmc.e_L.shape[0] == mcmc.w_L.shape[0] == 0, f"{label}: energy or weight rows of the rejected step are kept"
    assert all(count == 0 for rows in _derivative_row_counts(mcmc).values() for count in rows.values()), (
        f"{label}: derivative rows of the rejected step are kept"
    )


def _restored_from_checkpoint(mcmc: MCMC) -> MCMC:
    """Write the checkpoint of one rank with the production writer and merge, and load it."""
    mcmc.save_to_hdf5("rank0.h5")
    merge_rank_checkpoints(
        output_path="rejected.h5",
        mpi_size=1,
        driver_type="MCMC",
        hamiltonian_data=mcmc.hamiltonian_data,
        tmp_pattern="rank{rank}.h5",
    )
    return MCMC.load_from_hdf5("rejected.h5", rank=0)


def _new_sampler() -> MCMC:
    return MCMC(
        hamiltonian_data=reference._build_hamiltonian(),
        mcmc_seed=_SEED,
        num_walkers=_NUM_WALKERS,
        Dt=2.0,
        comput_log_WF_param_deriv=True,
    )


@pytest.mark.parametrize("rejection", _REJECTIONS)
def test_a_rejected_step_consumes_its_samples_on_both_optimizer_paths(rejection):
    """A rejected step leaves no sample history; the checkpoint holds the fixed part only; optimization continues.

    The host path receives the same seed, rejection and continuation. Until
    the first accepted update both paths sample the same chain with the same
    parameters and solve the same SR system on the same samples, so their
    updated parameters agree to the consistency tolerance of the host/device
    route comparisons.
    """
    start = reference._jastrow_parameters(reference._build_hamiltonian())

    updated = {}
    for path, use_device_optimizer in (("device", True), ("host", False)):
        mcmc = _new_sampler()
        _optimize_with_rejected_first_step(mcmc, rejection, use_device_optimizer=use_device_optimizer)
        _assert_no_sample_history(mcmc, path)
        np.testing.assert_array_equal(reference._jastrow_parameters(mcmc.hamiltonian_data), start)

        fixed_nbytes = mcmc._restart_size_terms(for_optimization=True).fixed_nbytes
        restored = _restored_from_checkpoint(mcmc)
        assert checkpoint_array_nbytes("rejected.h5") == fixed_nbytes, f"{path}: the checkpoint holds a sample history"
        _assert_no_sample_history(restored, f"{path}, restored")

        for label, sampler in (("same sampler", mcmc), ("restored sampler", restored)):
            _optimize(sampler, use_device_optimizer=use_device_optimizer, num_opt_steps=1)
            assert sampler.i_opt == 1, f"{path}, {label}: the optimization after the rejected step made no update"
            updated[path, label] = reference._jastrow_parameters(sampler.hamiltonian_data)
            assert np.all(np.isfinite(updated[path, label])) and not np.any(updated[path, label] == start)

    for label in ("same sampler", "restored sampler"):
        np.testing.assert_allclose(
            updated["device", label],
            updated["host", label],
            atol=atol_consistency,
            rtol=rtol_consistency,
            err_msg=f"{label}: device path differs from the host path after a rejected step ({rejection})",
        )
