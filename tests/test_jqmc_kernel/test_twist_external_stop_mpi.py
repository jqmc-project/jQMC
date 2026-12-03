"""A stop request ends every twist of a twist-averaged MCMC or LRDMC job on two real MPI ranks, and the log says so."""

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

import faulthandler
from functools import wraps
import io
import logging
from pathlib import Path
import shutil
import sys

from mpi4py import MPI
import pytest
import toml

from jqmc import _output_json
from jqmc._checkpoint import load_rank_checkpoint
from jqmc._setting import GFMC_MIN_BIN_BLOCKS, GFMC_MIN_COLLECT_STEPS, GFMC_MIN_WARMUP_STEPS
from jqmc._twist_average import _run_twist_average_gfmc_debug, run_twist_average_from_hamiltonians, run_twist_average_gfmc
from jqmc._twist_checkpoint import load_twist_checkpoint_summary, twist_checkpoint_path
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t, _GFMC_n_debug, _GFMC_t_debug
from jqmc.jqmc_mcmc import MCMC
from tests.test_jqmc_kernel.test_twist_partial_resume_mpi import _read_h2_twists

pytestmark = [pytest.mark.heavy, pytest.mark.without_chdir, pytest.mark.mpi_only]

# A twist group that leaves its loop while the other waits in a collective
# would hang the job; the watchdog turns that deadlock into a failed run. It
# writes to the process's real stderr: ``--capture=tee-sys`` (the MPI test
# argv) replaces ``sys.stderr`` with a stream that has no file descriptor.
_DEADLOCK_TIMEOUT_SEC = 600
# Point-to-point tag of "twist 0 has finished sampling"; no driver sends on COMM_WORLD.
_TWIST_0_DONE_TAG = 4711
# The step unit of the twist stop report of each job type.
_STEP_UNIT = {"mcmc": "measurements", "lrdmc-tau": "branching steps", "lrdmc-bra": "branching steps"}


def _job(job_type, comm):
    """Driver, sampler class, stop file and options of a two-twist H2 job.

    The committed Gamma and k025 H2 AE Cartesian twists, weights 1/4 and 3/4,
    two walkers per twist and seed 12345. The requested steps lie beyond the
    first read point of the stop file on every sampling route: ``mcmc`` reads
    it after every step, or after a whole chunk of up to 500 steps on the
    native route, and LRDMC every 30 branching steps.
    """
    options = dict(hamiltonian_list=_read_h2_twists(), weights=[0.25, 0.75], mcmc_seed=12345, num_walkers=2, world_comm=comm)
    if job_type == "mcmc":
        options.update(
            num_mcmc_steps=600,
            num_mcmc_warmup_steps=5,
            num_mcmc_bin_blocks=3,
            mcmc_kwargs={"num_mcmc_per_measurement": 1},
        )
        return run_twist_average_from_hamiltonians, MCMC, "external_control_mcmc.toml", options
    gfmc_kwargs = {"alat": 0.5, "num_gfmc_collect_steps": GFMC_MIN_COLLECT_STEPS}
    if job_type == "lrdmc-bra":
        gfmc_kwargs.update(E_scf=-1.0, num_mcmc_per_measurement=2)
    options.update(
        gfmc_kind="n" if job_type == "lrdmc-bra" else "tau",
        num_mcmc_steps=80,
        num_mcmc_warmup_steps=GFMC_MIN_WARMUP_STEPS,
        num_mcmc_bin_blocks=GFMC_MIN_BIN_BLOCKS,
        gfmc_kwargs=gfmc_kwargs,
    )
    return run_twist_average_gfmc, GFMC_n if job_type == "lrdmc-bra" else GFMC_t, "external_control_gfmc.toml", options


def _set_stop_true(filename):
    """Change ``stop`` to ``true`` in the job's stop file, as a user does; there is nothing to edit without a file."""
    path = Path(filename)
    if not path.is_file():
        return
    payload = toml.loads(path.read_text())
    payload["external_control"]["stop"] = True
    path.write_text(toml.dumps(payload))


def _act_at_twist_start(monkeypatch, sampler_cls, filename, comm, *, requesting_rank, twist_1_waits):
    """Order the twists and the user's stop request around the real sampling loop.

    On ``requesting_rank`` the stop file is set to ``stop = true`` just before
    that rank's twist starts sampling. With ``twist_1_waits`` rank 1 starts
    sampling only after rank 0 (world root, twist 0) has finished its own
    sampling. The sampler itself runs unchanged.
    """
    real_run = sampler_cls.run
    rank = comm.Get_rank()

    @wraps(real_run)
    def run(sampler, *args, **kwargs):
        if twist_1_waits and rank == 1:
            comm.recv(source=0, tag=_TWIST_0_DONE_TAG)
        if rank == requesting_rank:
            _set_stop_true(filename)
        result = real_run(sampler, *args, **kwargs)
        if twist_1_waits and rank == 0:
            comm.send(True, dest=1, tag=_TWIST_0_DONE_TAG)
        return result

    monkeypatch.setattr(sampler_cls, "run", run)


def _run_with_rank0_output(comm, job_type, records_path, job, **kwargs):
    """Run ``job(**kwargs)`` with the output of the ``jqmc`` CLI: world rank 0 prints and records, the other ranks do not.

    As in the CLI, the ``jqmc`` logger prints INFO on world rank 0 and only
    errors elsewhere, and rank 0's recording session writes the values of
    the printed lines to ``records_path`` (the ``jqmc_output.jsonl`` format).
    Returns, on every rank, rank 0's printed text and its run as
    :func:`jqmc._output_json.merge_run` gives it.
    """
    rank0 = comm.Get_rank() == 0
    log = logging.getLogger("jqmc")
    level = log.level
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    session = _output_json.Session(writer=False)
    if rank0:
        session.own(str(records_path))
    session.attach(handler)
    log.setLevel(logging.INFO if rank0 else logging.ERROR)
    log.addHandler(handler)
    try:
        session.activate(job_type, restart=False)
        job(**kwargs)
        session.finish()
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
        session.detach()
    printed = (stream.getvalue(), _output_json.merge_run(_output_json.read_runs(str(records_path))[-1])) if rank0 else None
    return comm.bcast(printed, root=0)


def _assert_reported_as_stop_file_stops(text, run, filename, unit, stopped):
    """Rank 0's log and records name the stop file as the reason of each ``(twist, steps, requested steps)`` stopped.

    The stop report has one line per twist that stopped early, also for a
    twist sampled on the other rank, and each record entry carries the reason
    of its twist; no twist is reported as a max_time stop.
    """
    for twist, steps, requested in stopped:
        line = f"Twist {twist} stopped on stop = true in {filename} after {steps} of {requested} {unit}: "
        assert line in text, f"the log does not report twist {twist} as stopped by the stop file"
    assert "stopped on max_time" not in text, "a stop-file stop is reported as a max_time stop"
    assert run["incomplete_twists"] == [
        {"twist": twist, "steps": steps, "requested_steps": requested, "stopped_by": "stop_flag"}
        for twist, steps, requested in stopped
    ]
    assert run["stopped_by_stop_flag"] and not run["stopped_by_max_time"]


def _sampled_steps(checkpoint_dir, twist):
    return int(load_rank_checkpoint(twist_checkpoint_path(checkpoint_dir, twist), rank=0)["driver_config"]["mcmc_counter"])


def _shared_root(comm, tmp_path, monkeypatch):
    root = Path(comm.bcast(str(tmp_path) if comm.Get_rank() == 0 else None, root=0))
    # The stop file lives in the working directory, shared by both ranks.
    monkeypatch.chdir(root)
    return root


@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-tau", "lrdmc-bra"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="production-driver-generated")
def test_stop_request_ends_a_twist_that_samples_after_another_stopped(tmp_path, monkeypatch, job_type):
    """``stop = true`` stops both twists, also the one that starts after the world-root twist stopped.

    Two twists on two real ranks. The stop request is written just before
    twist 0 (the twist of world rank 0) starts sampling, and twist 1 starts
    sampling only after twist 0 has stopped. Each twist must stop at its own
    first read point, before its requested steps, write a checkpoint that is
    not marked complete, and the job must end normally and remove the stop
    file. A stop file that is reset when a twist starts, or removed when the
    world-root twist stops, lets a twist run all its steps. The log of world
    rank 0 and its records, written as by the CLI, must report both twists
    as stopped by the stop file with the steps saved in their checkpoints.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "launch this MPI-only contract with mpirun -np 2"
    root = _shared_root(comm, tmp_path, monkeypatch)
    run, sampler_cls, filename, options = _job(job_type, comm)
    checkpoint_dir = str(root / "checkpoints")
    _act_at_twist_start(monkeypatch, sampler_cls, filename, comm, requesting_rank=0, twist_1_waits=True)
    faulthandler.dump_traceback_later(_DEADLOCK_TIMEOUT_SEC, exit=True, file=sys.__stderr__)
    try:
        text, recorded = _run_with_rank0_output(
            comm, job_type, root / "records.jsonl", run, checkpoint_dir=checkpoint_dir, **options
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    comm.Barrier()
    requested = options["num_mcmc_steps"]
    stopped = []
    for twist in range(2):
        steps = _sampled_steps(checkpoint_dir, twist)
        assert 0 < steps < requested, f"twist {twist} sampled {steps} of {requested} steps despite stop = true"
        assert not load_twist_checkpoint_summary(checkpoint_dir, twist)["converged"]
        stopped.append((twist, steps, requested))
    assert not Path(filename).exists(), "the job must remove its stop file when it ends"
    _assert_reported_as_stop_file_stops(text, recorded, filename, _STEP_UNIT[job_type], stopped)


@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-tau", "lrdmc-bra"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="production-driver-generated")
def test_stop_request_ends_the_resumed_twist_when_the_world_root_twist_is_complete(tmp_path, monkeypatch, job_type):
    """A resume that reuses the world-root twist still has a stop file, and ``stop = true`` ends the other twist.

    A first uninterrupted run completes both twists. A recovery directory
    holds only the complete twist 0. A resume with the BZ weights swapped
    must be refused on both ranks before sampling, leave twist 0
    byte-identical, write no twist 1 and leave no stop file behind. On the
    resume with the original weights world rank 0 samples nothing and only
    twist 1 samples. The stop request is written into the job's stop file
    just before twist 1 starts sampling. Twist 1 must stop before its
    requested steps and stay not complete, twist 0 must stay byte-identical,
    and the job must end normally and remove the stop file. The log of world
    rank 0, which samples nothing, and its records, written as by the CLI,
    must report twist 1 as stopped by the stop file with the steps saved in
    its checkpoint, and no other twist as stopped.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "launch this MPI-only contract with mpirun -np 2"
    root = _shared_root(comm, tmp_path, monkeypatch)
    run, sampler_cls, filename, options = _job(job_type, comm)
    complete_dir, recovery_dir = str(root / "complete"), str(root / "recovery")
    run(checkpoint_dir=complete_dir, **options)
    comm.Barrier()
    requested = options["num_mcmc_steps"]
    assert [_sampled_steps(complete_dir, twist) for twist in range(2)] == [requested, requested]
    if comm.Get_rank() == 0:
        Path(recovery_dir).mkdir()
        shutil.copy2(twist_checkpoint_path(complete_dir, 0), twist_checkpoint_path(recovery_dir, 0))
    comm.Barrier()
    reused = Path(twist_checkpoint_path(recovery_dir, 0)).read_bytes()
    with pytest.raises(ValueError, match=r"normalized BZ weight .* but resume expects .*: refusing to blend"):
        run(checkpoint_dir=recovery_dir, resume=True, **{**options, "weights": [0.75, 0.25]})
    comm.Barrier()
    assert Path(twist_checkpoint_path(recovery_dir, 0)).read_bytes() == reused
    assert not Path(twist_checkpoint_path(recovery_dir, 1)).exists()
    assert not Path(filename).exists(), "a refused restart must not leave a stop file"
    _act_at_twist_start(monkeypatch, sampler_cls, filename, comm, requesting_rank=1, twist_1_waits=False)
    faulthandler.dump_traceback_later(_DEADLOCK_TIMEOUT_SEC, exit=True, file=sys.__stderr__)
    try:
        text, recorded = _run_with_rank0_output(
            comm, job_type, root / "records.jsonl", run, checkpoint_dir=recovery_dir, resume=True, **options
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    comm.Barrier()
    steps = _sampled_steps(recovery_dir, 1)
    assert 0 < steps < requested, f"resumed twist 1 sampled {steps} of {requested} steps despite stop = true"
    assert not load_twist_checkpoint_summary(recovery_dir, 1)["converged"]
    assert Path(twist_checkpoint_path(recovery_dir, 0)).read_bytes() == reused
    assert not Path(filename).exists(), "the job must remove its stop file when it ends"
    _assert_reported_as_stop_file_stops(text, recorded, filename, _STEP_UNIT[job_type], [(1, steps, requested)])


@pytest.mark.parametrize("gfmc_kind", ["tau_debug", "n_debug"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="production-driver-generated")
def test_reference_gfmc_twist_run_keeps_an_existing_stop_file(tmp_path, monkeypatch, gfmc_kind):
    """A two-twist run of a reference GFMC driver leaves an existing stop file as it is.

    The reference drivers read no stop file, so a twist-averaged job of them
    must neither rewrite nor remove ``external_control_gfmc.toml``. The file
    holds ``stop = true`` before the job on the two real ranks; its text must
    be unchanged when each twist starts sampling and after the job.
    """
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "launch this MPI-only contract with mpirun -np 2"
    _shared_root(comm, tmp_path, monkeypatch)
    path = Path("external_control_gfmc.toml")
    if comm.Get_rank() == 0:
        path.write_text(toml.dumps({"external_control": {"stop": True}}))
    comm.Barrier()
    original = path.read_text()
    sampler_cls = _GFMC_t_debug if gfmc_kind == "tau_debug" else _GFMC_n_debug
    real_run = sampler_cls.run
    at_start = []

    @wraps(real_run)
    def run(sampler, *args, **kwargs):
        at_start.append(path.read_text() if path.is_file() else None)
        return real_run(sampler, *args, **kwargs)

    monkeypatch.setattr(sampler_cls, "run", run)
    gfmc_kwargs = {"alat": 0.5, "num_gfmc_collect_steps": GFMC_MIN_COLLECT_STEPS}
    if gfmc_kind == "n_debug":
        gfmc_kwargs.update(E_scf=-1.0, num_mcmc_per_measurement=2)
    faulthandler.dump_traceback_later(_DEADLOCK_TIMEOUT_SEC, exit=True, file=sys.__stderr__)
    try:
        _run_twist_average_gfmc_debug(
            hamiltonian_list=_read_h2_twists(),
            weights=[0.25, 0.75],
            gfmc_kind=gfmc_kind.removesuffix("_debug"),
            mcmc_seed=12345,
            num_walkers=2,
            num_mcmc_steps=20,
            num_mcmc_warmup_steps=5,
            num_mcmc_bin_blocks=3,
            gfmc_kwargs=gfmc_kwargs,
            world_comm=comm,
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    comm.Barrier()
    assert at_start, "the reference sampler did not run"
    assert all(text == original for text in at_start), f"stop file at sampler start: {at_start}"
    assert path.read_text() == original
