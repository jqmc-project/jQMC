"""Per-rank verbosity on two MPI ranks: each rank writes the records of its own log to its own file."""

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
import copy
import logging
import sys
from pathlib import Path

from mpi4py import MPI
import pytest
import toml

from jqmc import _output_json, jqmc_cli
from jqmc._precision import is_mixed_precision_enabled
from jqmc._setting import GFMC_MIN_BIN_BLOCKS, GFMC_MIN_COLLECT_STEPS, GFMC_MIN_STEPS, GFMC_MIN_WARMUP_STEPS
from tests.test_jqmc_kernel.test_cli_restart_values import _write_hamiltonian
from tests.test_jqmc_kernel._printed_output import assert_run_output, capture_printed

pytestmark = [pytest.mark.light, pytest.mark.with_chdir, pytest.mark.mpi_only]


def _shared_root(tmp_path) -> Path:
    """The directory of rank 0's ``tmp_path``, with the two-electron H2 Hamiltonian; the same on both ranks."""
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "launch this MPI-only contract with mpirun -np 2"
    root = Path(comm.bcast(str(tmp_path) if comm.Get_rank() == 0 else None, root=0))
    if comm.Get_rank() == 0:
        _write_hamiltonian(root)
    comm.Barrier()
    return root


def _run(root: Path, job_type: str, verbosity: str, *, restart: bool, monkeypatch) -> None:
    """Run the actual CLI on both ranks in ``root``: a short run, or its restart from ``restart.h5``."""
    params = copy.deepcopy(jqmc_cli.cli_parameters[job_type])
    if job_type == "vmc":
        params.update(num_mcmc_steps=8, num_mcmc_per_measurement=1, num_mcmc_warmup_steps=0, num_mcmc_bin_blocks=2)
        params.update(num_opt_steps=1)
        for key in params:
            if key.startswith("opt_"):
                params[key] = key == "opt_J2_param"
        params["optimizer_kwargs"].update(method="sr", delta=0.01, use_lm=False)
    elif job_type == "mcmc":
        params.update(num_mcmc_steps=8, num_mcmc_per_measurement=1, num_mcmc_warmup_steps=0, num_mcmc_bin_blocks=2)
    else:
        params.update(
            num_mcmc_steps=GFMC_MIN_STEPS,
            num_mcmc_per_measurement=1,
            num_gfmc_warmup_steps=GFMC_MIN_WARMUP_STEPS,
            num_gfmc_bin_blocks=GFMC_MIN_BIN_BLOCKS,
            num_gfmc_collect_steps=GFMC_MIN_COLLECT_STEPS,
        )
    control = {
        "job_type": job_type,
        "mcmc_seed": 12345,
        "hamiltonian_h5": str(root / "hamiltonian.h5"),
        "restart": restart,
        "restart_chk": str(root / "restart.h5"),
        "verbosity": verbosity,
    }
    if restart:
        # The keys frozen by the checkpoint are left out of the continuation input.
        params.pop("alat" if job_type.startswith("lrdmc") else "Dt", None)
        params.pop("E_scf", None)
    else:
        control["number_of_walkers"] = 2
    payload = {
        "control": control,
        "precision": {"mode": "mixed" if is_mixed_precision_enabled() else "full"},
        job_type: params,
    }
    input_file = root / "input.toml"
    if MPI.COMM_WORLD.Get_rank() == 0:
        input_file.write_text(toml.dumps(payload), encoding="utf-8")
    MPI.COMM_WORLD.Barrier()
    logger = logging.getLogger("jqmc")
    handlers, level = list(logger.handlers), logger.level
    try:
        with monkeypatch.context() as patch:
            patch.chdir(root)
            patch.setattr(sys, "argv", ["jqmc", str(input_file)])
            patch.setattr(jqmc_cli, "cli_parameters", copy.deepcopy(jqmc_cli.cli_parameters))
            jqmc_cli._cli()
    finally:
        for handler in logger.handlers:
            if handler not in handlers and isinstance(handler, logging.FileHandler):
                handler.close()
        logger.handlers, logger.level = handlers, level
    MPI.COMM_WORLD.Barrier()


def _kinds(runs: list[list[dict]]) -> list[list[str]]:
    return [[record["record"] for record in records] for records in runs]


@pytest.mark.parametrize("job_type", ["vmc", "mcmc", "lrdmc-bra"])
def test_each_rank_writes_the_records_of_its_own_log_to_its_own_file(tmp_path, monkeypatch, job_type):
    """With ``verbosity = "mpi-low"`` rank N writes jqmc_output_mpirank_N.jsonl, and no rank writes jqmc_output.jsonl.

    After a run and after its restart, the last run of each rank's file holds
    the values of every line of that rank's log_jqmc_mpirank_N.log (each line
    formatted again from them gives the printed text, no tolerance); rank 1
    prints fewer lines than rank 0, and its records hold only those.
    ``restart = true`` appends a run to each rank's file.
    """
    rank = MPI.COMM_WORLD.Get_rank()
    root = _shared_root(tmp_path)
    captures = capture_printed(monkeypatch)
    own_file = root / _output_json.output_filename("mpi-low", rank)
    assert own_file.name == f"jqmc_output_mpirank_{rank}.jsonl"
    step_kinds = ["run", "step", "end"] if job_type == "vmc" else ["run", "end"]
    for restart, expected_kinds in ((False, [step_kinds]), (True, [step_kinds] * 2)):
        _run(root, job_type, "mpi-low", restart=restart, monkeypatch=monkeypatch)
        assert (root / f"log_jqmc_mpirank_{rank}.log").is_file()
        runs = _output_json.read_runs(str(own_file))
        assert _kinds(runs) == expected_kinds, f"rank {rank}, restart = {restart}"
        run = assert_run_output(captures[-1], runs[-1], f"rank {rank}, restart = {restart}")
        assert run["job_type"] == job_type
        assert not (root / _output_json.OUTPUT_FILENAME).exists()
    if job_type == "vmc":
        assert [records[1]["step"] for records in runs] == [1, 2]


def test_a_plain_verbosity_run_on_two_ranks_writes_only_jqmc_output_jsonl(tmp_path, monkeypatch, capsys):
    """With ``verbosity = "low"`` rank 0 alone writes jqmc_output.jsonl, the records of its standard output.

    No per-rank file and no per-rank log is written.
    """
    rank = MPI.COMM_WORLD.Get_rank()
    root = _shared_root(tmp_path)
    captures = capture_printed(monkeypatch)
    capsys.readouterr()
    _run(root, "vmc", "low", restart=False, monkeypatch=monkeypatch)
    capsys.readouterr()
    assert _output_json.output_filename("low", rank) == _output_json.OUTPUT_FILENAME
    assert sorted(path.name for path in root.glob("*mpirank*")) == []
    if rank == 0:
        runs = _output_json.read_runs(str(root / _output_json.OUTPUT_FILENAME))
        assert _kinds(runs) == [["run", "step", "end"]]
        (events,) = captures
        assert assert_run_output(events, runs[-1], "rank 0 standard output")["job_type"] == "vmc"
