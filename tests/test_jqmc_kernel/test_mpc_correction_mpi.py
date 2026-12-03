"""Two-rank references for the MPC finite-size correction estimators of MCMC and GFMC/LRDMC."""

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

import jax.numpy as jnp
import numpy as np
import pytest
from mpi4py import MPI

from jqmc._precision import get_dtype_np, get_tolerance_min
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from tests._fixed_estimator_oracle import fixed_mpc_corrections, fixed_samples, weighted_mean_reference
from tests._mpi_collective_check import collective_check
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell
from tests.test_jqmc_kernel.test_estimator_reduction_mpi import _mcmc_driver, _rank_samples
from tests.test_jqmc_kernel.test_gfmc_estimator_reference import _history_settings, _stored_driver

pytestmark = [pytest.mark.without_chdir, pytest.mark.mpi_only]


def _assert_pairs(actual, expected, names):
    atol, rtol = get_tolerance_min(("local_energy",), "strict")
    for name, actual_value, expected_value in zip(names, actual, expected, strict=True):
        np.testing.assert_allclose(actual_value, expected_value, atol=atol, rtol=rtol, equal_nan=False, err_msg=name)


def _rank_mpc_corrections(rank):
    """Explicit real per-walker dV of one rank; the two ranks differ in scale and offset."""
    return fixed_mpc_corrections(get_dtype_np("local_energy")) * (1 + 0.6 * rank) + 0.013 * rank


def _raw_ensemble_jackknife(weights, values, warmup, bins):
    """Delete one (rank, time block, walker) cell of the raw ensembles, then normalize.

    ``weights`` and ``values`` are ``(ranks, time, walkers)``. Each replicate is
    ``Re(sum(w v) / sum(w))`` over all remaining cells of every rank; the result
    is the replicate mean and ``sqrt((M - 1) / M * sum((r - mean)^2))``.
    """
    weights, values = weights[:, warmup:], values[:, warmup:]
    replicates = []
    for rank in range(weights.shape[0]):
        for block in np.array_split(np.arange(weights.shape[1]), bins):
            for walker in range(weights.shape[2]):
                keep = np.ones(weights.shape, dtype=bool)
                keep[rank, block, walker] = False
                replicates.append(np.real(np.sum(weights[keep] * values[keep]) / np.sum(weights[keep])))
    replicates = np.asarray(replicates)
    mean = np.mean(replicates)
    return mean, np.sqrt((len(replicates) - 1) / len(replicates) * np.sum((replicates - mean) ** 2))


@pytest.mark.light
@pytest.mark.parametrize("warmup,bins", [(0, 4), (1, 3)])
@pytest.mark.parametrize("complex_values", [False, True])
def test_mcmc_mpi_mpc_correction_matches_raw_ensemble_jackknife(complex_values, warmup, bins):
    """Two-rank MCMC get_dE_mpc and get_E_mpc equal a delete-one jackknife of the raw global ensemble.

    Parameter-set stored buffers, no wavefunction, positions or sampling: each
    rank holds ten time slices of three unequal walkers with its own weights,
    real or complex energies and explicit real dV = V_ee^MPC - V_ee^Ewald (the
    ranks differ). Warmup/bins 0/4 and 1/3 give unequal and equal time blocks.
    The reference deletes one (rank, time block, walker) cell from the
    concatenated ensemble of both ranks and normalizes sum(w v) / sum(w) over
    the rest, with v = dV and v = e_L + dV; it uses no production helper and no
    collective. Means and errors on every rank use the same-mode local_energy
    strict policy; no statistical band.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    rank = comm.Get_rank()
    samples = [_rank_samples(r, complex_values) for r in range(2)]
    corrections = [_rank_mpc_corrections(r) for r in range(2)]
    driver = _mcmc_driver(samples[rank], comm)
    driver._MCMC__mpc = True
    driver._MCMC__stored_mpc_dV = corrections[rank]
    driver._MCMC__stored_e_L2 = np.abs(samples[rank].energy) ** 2
    actual = (*driver.get_dE_mpc(warmup, bins), *driver.get_E_mpc(warmup, bins))
    weights = np.stack([s.fractions * s.bare_weights[:, None] for s in samples])
    energies = np.stack([s.energy for s in samples])
    expected = (
        *_raw_ensemble_jackknife(weights, np.stack(corrections), warmup, bins),
        *_raw_ensemble_jackknife(weights, energies + np.stack(corrections), warmup, bins),
    )
    with collective_check(comm):
        _assert_pairs(actual, expected, ("dE_mpc-mean", "dE_mpc-error", "E_mpc-mean", "E_mpc-error"))


@pytest.mark.light
@pytest.mark.parametrize("driver_kind", ["conventional", "load-balanced"])
@pytest.mark.parametrize("history", ["uniform", "history-warmup"])
def test_gfmc_mpi_mpc_correction_matches_weighted_jackknife(driver_kind, history):
    """Two-rank GFMC get_dE_mpc and get_E_mpc equal an independent weighted jackknife.

    Ten fixed time slices of three unequal walkers with explicit real dV are
    globally reduced moments on rank zero, as production GFMC stores them;
    non-root buffers are poison NaNs. Four/three blocks on two ranks take the
    scattered-bin branch. The reference is the walker-level weighted
    delete-one-block jackknife with explicit bare-weight products of
    tests/_fixed_estimator_oracle, for v = dV and v = e_L + dV. Means and
    errors on every rank use the same-mode local_energy strict policy.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    samples = fixed_samples(False, get_dtype_np("local_energy"))
    corrections = fixed_mpc_corrections(get_dtype_np("local_energy"))
    collect, warmup, bins = _history_settings(history)
    driver = _stored_driver(driver_kind, samples, history, 1.0)
    driver._stored_e_L2 = np.sum(samples.fractions * np.abs(samples.energy) ** 2, axis=1)[:, None]
    driver._stored_mpc_dV = np.sum(samples.fractions * corrections, axis=1)[:, None]
    driver._mpc = True
    driver._mpi_comm, driver._mpi_rank, driver._mpi_size = comm, comm.Get_rank(), comm.Get_size()
    if comm.Get_rank() != 0:
        for name in ("w_L", "e_L", "e_L2", "mpc_dV"):
            attr = "_stored_" + name
            setattr(driver, attr, np.full_like(getattr(driver, attr), np.nan))
    actual = (*driver.get_dE_mpc(warmup, bins), *driver.get_E_mpc(warmup, bins))
    expected = (
        *weighted_mean_reference(samples, corrections, collect, warmup, bins),
        *weighted_mean_reference(samples, samples.energy + corrections, collect, warmup, bins),
    )
    with collective_check(comm):
        _assert_pairs(actual, expected, ("dE_mpc-mean", "dE_mpc-error", "E_mpc-mean", "E_mpc-error"))


def _gfmc_mpc_driver(driver_kind, num_walkers, comm):
    """One small periodic all-electron H2 LRDMC driver with the MPC observable on."""
    driver_class = {"conventional": GFMC_t, "load-balanced": GFMC_n}[driver_kind]
    extra = {} if driver_class is GFMC_t else {"num_mcmc_per_measurement": 8}
    return driver_class(
        hamiltonian_data=_build_ham_for_cell("H2_pbc_ae_cart.h5", False, None, "SD"),
        num_walkers=num_walkers,
        num_gfmc_collect_steps=2,
        mcmc_seed=17,
        alat=0.30,
        non_local_move="tmove",
        mpc=True,
        mpi_comm_in=comm,
        **extra,
    )


@pytest.mark.heavy
@pytest.mark.parametrize("driver_kind", ["conventional", "load-balanced"])
def test_gfmc_mpi_run_mpc_rows_equal_one_rank_run_of_the_same_walkers(driver_kind):
    """Two ranks holding the same walkers store the MPC row of a one-rank run of those walkers.

    Periodic all-electron H2, two walkers per rank, five branching steps, MPC
    on. Before sampling, rank zero's walker positions and random keys are
    broadcast, so both ranks start from the same two walkers with the same
    keys, and a one-rank (COMM_SELF) driver is given them too. Each rank then
    propagates the same two-walker batch as the one-rank driver, and branching
    over the two copies selects, on each rank, the walkers the one-rank run
    selects. The global weighted mean sum_i w_i dV_i / sum_i w_i over the
    walkers of both ranks therefore equals the one-rank mean over its two
    walkers. Rank zero's stored mpc_dV row of the two-rank run must equal the
    one-rank row, together with the e_L and w_L rows that carry the same
    weights. Different walkers on the two ranks are not used: the propagation
    key stream of a walker also advances while other walkers of its batch are
    still projecting, so a different batch split gives a different trajectory.
    Same-mode local_energy strict policy; no statistical band.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    distributed = _gfmc_mpc_driver(driver_kind, 2, comm)
    serial = _gfmc_mpc_driver(driver_kind, 2, MPI.COMM_SELF)
    state = ("_jax_PRNG_key_list", "_latest_r_up_carts", "_latest_r_dn_carts")
    walkers = comm.bcast([np.asarray(getattr(distributed, name)) for name in state], root=0)
    for driver in (distributed, serial):
        for name, value in zip(state, walkers, strict=True):
            setattr(driver, name, jnp.asarray(value))
        driver.run(num_mcmc_steps=5)
    with collective_check(comm):
        if comm.Get_rank() == 0:
            names = ("mpc_dV", "e_L", "w_L")
            _assert_pairs(
                [getattr(distributed, "_stored_" + name) for name in names],
                [getattr(serial, "_stored_" + name) for name in names],
                names,
            )
