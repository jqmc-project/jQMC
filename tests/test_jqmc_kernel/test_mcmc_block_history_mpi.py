"""The block-mean history on two MPI ranks: one sampling communicator, and a twist-averaged run."""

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

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from jqmc import _twist_average, jqmc_mcmc
from jqmc._block_history import HISTORY_BLOCK_LENGTH_ATTR, HISTORY_PARTIAL_BLOCK_STEPS_ATTR
from jqmc._checkpoint import checkpoint_array_nbytes, dataclass_array_nbytes, load_observables_from_checkpoint
from jqmc._precision import get_tolerance_min, get_tolerance_reduction_order
from jqmc._setting import RESTART_CHK_BYTES_PER_GB
from jqmc._twist_average import load_twist, run_twist_average_from_hamiltonians
from jqmc._twist_checkpoint import shared_state_path, twist_checkpoint_path
from jqmc.jqmc_mcmc import MCMC
from tests._mpi_collective_check import collective_check
from tests.test_jqmc_kernel.test_cli_twist_driver_equivalence_mpi import _WEIGHTS, _write_twist_input
from tests.test_jqmc_kernel.test_twist_partial_resume_mpi import _read_h2_twists
from tests.test_jqmc_kernel.test_mcmc_block_history import (
    _ARRAY_NAMES,
    _BINS,
    _EQUIVALENCE_CASES,
    _SEED,
    _WALKERS,
    _WARMUP,
    _aligned_steps,
    _assert_blocked_run_equals_per_step_run,
    _block_means,
    _canonical_driver_kwargs,
)


_RUST_FP64_ONLY = pytest.mark.skip_mixed_precision(
    reason="the Rust route computes in fp64 only; mixed precision on it is refused",
    alternative_guarantee_ref="IMPL-DRVH-RUST-ROUTE-MIXED-REFUSAL-001",
)

pytestmark = [pytest.mark.heavy, pytest.mark.without_chdir, pytest.mark.mpi_only]


def _two_rank_blocked_history_equals_contracted_per_step_history(case, tmp_path, monkeypatch):
    """On two ranks of one sampling communicator the blocked history is the contraction of the per-step one.

    The one-rank comparison of the canonical fixtures, repeated on two real
    MPI ranks for one real fixture (native backend) and for the complex
    fixture with the tied complex lambda block (XLA backend). The limit is
    built from the size terms summed over both ranks, so each rank alone
    would fit with one row per step; both ranks must select block length 2.
    Each rank checks its own rows against the contraction of its own
    per-step arrays; the estimators reduce over both ranks and must agree in
    mean and jackknife error. The two ranks sample different chains.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    monkeypatch.chdir(tmp_path)
    _pattern, native, observables = _EQUIVALENCE_CASES[case]
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if native else "0")
    hamiltonian, driver_kwargs = _canonical_driver_kwargs(case)
    per_step, blocked = _assert_blocked_run_equals_per_step_run(hamiltonian, driver_kwargs, observables, comm=comm)
    assert comm.allgather(blocked.history_block_length) == [2, 2]
    assert comm.allgather(per_step.history_block_length) == [1, 1]
    energies = comm.allgather(np.asarray(per_step.e_L))
    assert not np.array_equal(energies[0], energies[1])


@pytest.mark.parametrize("case", ["p16-xla-all"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="Two walkers per rank, the same fixed seed in both runs.",
)
def test_two_rank_blocked_history_equals_contracted_per_step_history(case, tmp_path, monkeypatch):
    """XLA route of ``_two_rank_blocked_history_equals_contracted_per_step_history``."""
    _two_rank_blocked_history_equals_contracted_per_step_history(case=case, tmp_path=tmp_path, monkeypatch=monkeypatch)


@_RUST_FP64_ONLY
@pytest.mark.parametrize("case", ["p04-native-all"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="Two walkers per rank, the same fixed seed in both runs.",
)
def test_two_rank_blocked_history_equals_contracted_per_step_history_rust(case, tmp_path, monkeypatch):
    """Rust route of ``_two_rank_blocked_history_equals_contracted_per_step_history``; the Rust route computes in fp64 only."""
    _two_rank_blocked_history_equals_contracted_per_step_history(case=case, tmp_path=tmp_path, monkeypatch=monkeypatch)


def _history_nbytes(path):
    """Array bytes of the history datasets of one merged checkpoint (every rank's observables group)."""
    total = 0
    with h5py.File(path, "r") as checkpoint:
        for name in checkpoint:
            if name.startswith("rank_"):

                def visit(_name, item):
                    nonlocal total
                    if isinstance(item, h5py.Dataset):
                        total += int(item.size) * int(item.dtype.itemsize)

                checkpoint[f"{name}/observables"].visititems(visit)
    return total


@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="production-driver-generated", reason="Two twists, two walkers each, one fixed seed."
)
def test_twist_averaged_run_takes_one_block_length_from_the_directory_total(tmp_path, monkeypatch):
    """A twist-averaged run selects one block length from the size of the whole checkpoint directory.

    The committed two-twist lithium input (two k-points, one rank each) is
    run through the twist driver with atomic forces and stress, two walkers
    per twist, first with the default limit (one row per step). The limit
    of the second run lies between what the directory needs with block
    length 2 and what it needs with one row per step, both taken from the
    array bytes of the first directory: its fixed part is everything outside
    the histories, shared-state file included. A limit applied to each twist
    file separately would leave both twists at one row per step; the
    directory total requires block length 2 in both. Checked: each twist
    file stores block length 2; its rows equal the contraction of the
    per-step file's arrays and its final walker positions are identical; the
    per-twist and Brillouin-zone energies, forces and stresses of the two
    runs agree at the strict tolerance. The regularization factor of this
    fixture is identically one, so its step weights are all equal: this test
    is about the job-wide selection, and the weighting of the block means is
    covered by the canonical fixtures.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    root = Path(comm.bcast(str(tmp_path) if comm.Get_rank() == 0 else None, root=0))
    monkeypatch.chdir(root)
    source = root / "twists.h5"
    if comm.Get_rank() == 0:
        _write_twist_input(source)
    comm.Barrier()
    hamiltonians = [load_twist(str(source), index) for index in range(2)]
    steps = _aligned_steps()
    common = dict(
        hamiltonian_list=hamiltonians,
        weights=_WEIGHTS,
        mcmc_seed=_SEED,
        num_walkers=_WALKERS,
        world_comm=comm,
        resume=False,
        num_mcmc_steps=steps,
        num_mcmc_warmup_steps=_WARMUP,
        num_mcmc_bin_blocks=_BINS,
        compute_force=True,
        compute_stress=True,
    )
    sampler = {"num_mcmc_per_measurement": 2}
    directories = {name: str(root / name) for name in ("per-step", "blocked")}
    per_step = run_twist_average_from_hamiltonians(**common, checkpoint_dir=directories["per-step"], mcmc_kwargs=sampler)

    limit = None
    if comm.Get_rank() == 0:
        files = [twist_checkpoint_path(directories["per-step"], index) for index in range(2)]
        history_nbytes = sum(_history_nbytes(path) for path in files)
        total_nbytes = sum(checkpoint_array_nbytes(path) for path in files)
        total_nbytes += checkpoint_array_nbytes(shared_state_path(directories["per-step"]))
        fixed_nbytes = total_nbytes - history_nbytes
        # Without parameter derivatives a blocked row has the size of a per-step row.
        limit = (fixed_nbytes + (history_nbytes // 2 + history_nbytes) // 2) / RESTART_CHK_BYTES_PER_GB
        # Each twist file alone, with one row per step, is below the limit.
        assert max(checkpoint_array_nbytes(path) for path in files) < limit * RESTART_CHK_BYTES_PER_GB
    limit = comm.bcast(limit, root=0)
    blocked = run_twist_average_from_hamiltonians(
        **common, checkpoint_dir=directories["blocked"], mcmc_kwargs={**sampler, "max_restart_chk_size_gb": limit}
    )

    atol, rtol = get_tolerance_min(("local_energy",), "strict")
    for name in ("per_twist_E", "per_twist_E_std", "per_twist_F", "per_twist_F_std", "per_twist_T", "per_twist_T_std"):
        np.testing.assert_allclose(getattr(blocked, name), getattr(per_step, name), atol=atol, rtol=rtol, err_msg=name)
    np.testing.assert_allclose(blocked.energy.E_TA, per_step.energy.E_TA, atol=atol, rtol=rtol)
    np.testing.assert_allclose(blocked.energy.E_TA_std, per_step.energy.E_TA_std, atol=atol, rtol=rtol)
    if comm.Get_rank() != 0:
        return
    row_atol, row_rtol = get_tolerance_reduction_order(("local_energy",), "strict")
    for index in range(2):
        steps_file = twist_checkpoint_path(directories["per-step"], index)
        rows_file = twist_checkpoint_path(directories["blocked"], index)
        with h5py.File(rows_file, "r") as rows_h5, h5py.File(steps_file, "r") as steps_h5:
            assert rows_h5["rank_0/observables"].attrs[HISTORY_BLOCK_LENGTH_ATTR] == 2
            assert steps_h5["rank_0/observables"].attrs[HISTORY_BLOCK_LENGTH_ATTR] == 1
            for walkers in ("latest_r_up_carts", "latest_r_dn_carts"):
                np.testing.assert_array_equal(
                    rows_h5[f"rank_0/walker_state/{walkers}"][()], steps_h5[f"rank_0/walker_state/{walkers}"][()]
                )
        step_arrays = load_observables_from_checkpoint(steps_file)[0]
        row_arrays = load_observables_from_checkpoint(rows_file)[0]
        weights = step_arrays["w_L"]
        assert weights.shape[0] == steps
        np.testing.assert_allclose(
            row_arrays["w_L"], np.add.reduceat(weights, np.arange(0, steps, 2), axis=0), atol=row_atol, rtol=row_rtol
        )
        compared = []
        for name in _ARRAY_NAMES:
            if name in step_arrays:
                assert row_arrays[name].dtype == step_arrays[name].dtype, name
                np.testing.assert_allclose(
                    row_arrays[name], _block_means(weights, step_arrays[name], 2), atol=row_atol, rtol=row_rtol, err_msg=name
                )
                compared.append(name)
        assert {"e_L", "e_L2", "force_HF", "E_L_force_PP", "stress_HF", "E_L_stress_PP"} <= set(compared)


@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="production-driver-generated", reason="Two twists, two walkers each, one fixed seed."
)
def test_twist_stopped_with_too_few_blocks_is_saved_and_a_restart_completes(tmp_path, monkeypatch):
    """A twist stopped on max_time with fewer history blocks than bins is saved, and the run can be completed.

    The committed H2 Gamma and k = 1/4 inputs of the partial-resume test, one
    rank each, two walkers, 200 requested measurements, a warmup of 40 and 10
    bins. The limit, from the samplers' own size terms, leaves room for two
    rows more than block length 2 needs for the directory, so block length 2
    is selected in every run of this test. No regularization: every step
    weight is one. The reference is the uninterrupted run. In the second run
    only the clock of twist 1 is changed: it passes max_time once 51
    measurements are stored. Twist 1 then holds 26 history rows, 6 after the
    warmup, fewer than the 10 bins, and ends inside a block; twist 0
    completes. Asserted:

    1. the run returns no result on both ranks and world rank 0 warns once,
       naming twist 1 with its measurements, the warmup and the bins (no rank
       is left waiting for the other);
    2. twist 0 is certified complete with its energy; twist 1 is written, not
       certified and without statistics, and holds 51 steps with block length
       2 and one step in its partial block; its 25 complete rows are
       bit-identical to the first 25 rows of the uninterrupted file;
    3. the saved chain of twist 1, loaded by the MCMC driver and continued
       for the remaining 149 steps, equals the uninterrupted chain at the
       strict tolerance of the one-rank continuation test;
    4. a restart samples only twist 1 again; the per-twist values and the BZ
       average equal the uninterrupted run exactly, and both files are
       certified complete with block length 2.

    No sampler, communication or reduction is mocked.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2
    rank = comm.Get_rank()
    root = Path(comm.bcast(str(tmp_path) if rank == 0 else None, root=0))
    monkeypatch.chdir(root)
    hamiltonians = _read_h2_twists()
    steps, stop_after = _aligned_steps(), 51
    sampler = {"num_mcmc_per_measurement": 1}
    local_terms = MCMC(
        hamiltonian_data=hamiltonians[rank], mcmc_seed=_SEED, num_walkers=_WALKERS, mpi_comm_in=MPI.COMM_SELF, **sampler
    )._restart_size_terms()
    fixed_nbytes, _row_nbytes, blocked_row_nbytes = (int(v) for v in comm.allreduce(np.asarray(local_terms, dtype=np.int64)))
    fixed_nbytes += dataclass_array_nbytes(hamiltonians[0].wavefunction_data.jastrow_data)
    limit = (fixed_nbytes + (steps // 2 + 2) * blocked_row_nbytes) / RESTART_CHK_BYTES_PER_GB
    options = dict(
        hamiltonian_list=hamiltonians,
        weights=[0.25, 0.75],
        mcmc_seed=_SEED,
        num_walkers=_WALKERS,
        num_mcmc_steps=steps,
        num_mcmc_warmup_steps=_WARMUP,
        num_mcmc_bin_blocks=_BINS,
        mcmc_kwargs={**sampler, "max_restart_chk_size_gb": limit},
        world_comm=comm,
    )
    directories = {name: str(root / name) for name in ("uninterrupted", "stopped")}
    files = {name: [twist_checkpoint_path(directory, index) for index in range(2)] for name, directory in directories.items()}
    expected = run_twist_average_from_hamiltonians(checkpoint_dir=directories["uninterrupted"], **options)
    comm.Barrier()

    real_run = MCMC.run

    def run_with_twist_one_stopped(driver, *args, **kwargs):
        if rank != 1:
            return real_run(driver, *args, **kwargs)
        ticks = 0

        def clock():
            nonlocal ticks
            ticks += 1
            # Every step weight is one, so the stored weight sums count the measurements.
            stored = int(round(float(np.asarray(driver.w_L)[:, 0].sum())))
            return (1000 if stored >= stop_after else 0) + ticks * 1e-6

        with monkeypatch.context() as patch:
            patch.setattr(jqmc_mcmc, "time", SimpleNamespace(perf_counter=clock))
            return real_run(driver, *args, **kwargs)

    warnings = []
    with monkeypatch.context() as patch:
        patch.setattr(MCMC, "run", run_with_twist_one_stopped)
        patch.setattr(_twist_average.logger, "warning", lambda message, *args, **kwargs: warnings.append(message))
        stopped = run_twist_average_from_hamiltonians(checkpoint_dir=directories["stopped"], max_time=50.0, **options)
    comm.Barrier()
    # 1. no result anywhere; the rank that writes the log names the twist.
    assert comm.allgather(stopped is None) == [True, True]
    shortfall = (
        f"Twist 1: not enough samples for the final output yet: {stop_after} measurements, "
        f"warmup steps = {_WARMUP}, bin blocks = {_BINS}."
    )
    assert comm.allgather([message for message in warnings if "not enough samples" in message]) == [[shortfall], []]

    # 2. both chains are on disk; only the complete one is certified.
    complete_rows = stop_after // 2
    reference = load_observables_from_checkpoint(files["uninterrupted"][1])[0]
    saved = load_observables_from_checkpoint(files["stopped"][1])[0]
    with collective_check(comm):
        with h5py.File(files["stopped"][0], "r") as twist:
            assert bool(twist["_meta"].attrs["converged"])
            assert float(twist["_meta"].attrs["E_k"]) == expected.per_twist_E[0]
        with h5py.File(files["stopped"][1], "r") as twist:
            assert not bool(twist["_meta"].attrs["converged"]) and "E_k" not in twist["_meta"].attrs
            assert int(twist["rank_0/driver_config"].attrs["mcmc_counter"]) == stop_after
            layout = twist["rank_0/observables"].attrs
            assert int(layout[HISTORY_BLOCK_LENGTH_ATTR]) == 2 and int(layout[HISTORY_PARTIAL_BLOCK_STEPS_ATTR]) == 1
        assert np.all(reference["w_L"] == 2.0), "the step weights are not all one: the clock does not count steps"
        for name in ("w_L", "e_L", "e_L2"):
            assert saved[name].shape[0] == complete_rows + 1 and reference[name].shape[0] == steps // 2, name
            np.testing.assert_array_equal(saved[name][:complete_rows], reference[name][:complete_rows], err_msg=name)
        np.testing.assert_array_equal(saved["w_L"][complete_rows], 1.0)

    # 3. the saved chain is a valid restart point of the MCMC driver (on the rank of twist 1).
    with collective_check(comm):
        if rank == 1:
            continued = MCMC.load_from_hdf5(
                files["stopped"][1], rank=0, mpi_comm_in=MPI.COMM_SELF, max_restart_chk_size_gb=limit
            )
            continued.run(num_mcmc_steps=steps - stop_after)
            assert continued.mcmc_counter == steps and continued.history_block_length == 2
            zones = ("ao_eval", "det_eval", "det_grad_lap", "coulomb", "local_energy")
            atol, rtol = get_tolerance_min(zones, "strict")
            for name in ("w_L", "e_L", "e_L2"):
                np.testing.assert_allclose(getattr(continued, name), reference[name], atol=atol, rtol=rtol, err_msg=name)

    # 4. a restart samples the stopped twist again and reproduces the uninterrupted run.
    calls = []

    def counted_run(driver, *args, **kwargs):
        calls.append(rank)
        return real_run(driver, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(MCMC, "run", counted_run)
        resumed = run_twist_average_from_hamiltonians(checkpoint_dir=directories["stopped"], resume=True, **options)
    comm.Barrier()
    assert comm.allgather(len(calls)) == [0, 1]
    for name in ("per_twist_E", "per_twist_E_std"):
        np.testing.assert_array_equal(getattr(resumed, name), getattr(expected, name), err_msg=name)
    np.testing.assert_array_equal(
        [resumed.energy.E_TA, resumed.energy.E_TA_std], [expected.energy.E_TA, expected.energy.E_TA_std]
    )
    with collective_check(comm):
        for index in range(2):
            with h5py.File(files["stopped"][index], "r") as twist:
                assert bool(twist["_meta"].attrs["converged"])
                assert int(twist["rank_0/observables"].attrs[HISTORY_BLOCK_LENGTH_ATTR]) == 2
                assert twist["rank_0/observables/e_L"].shape[0] == steps // 2
