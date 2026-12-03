"""Records of jqmc_output.jsonl when a run fails or starts anew."""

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

import datetime
import io
import logging
import os
import sys

import h5py
import numpy as np
import pytest
import toml

from jqmc import _output_json, jqmc_cli
from tests.test_jqmc_kernel._printed_output import assert_printed_lines_match_records, capture_printed

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]


def _record_kinds(path: str) -> list[list[str]]:
    return [[record["record"] for record in run] for run in _output_json.read_runs(path)]


def test_an_exception_after_the_run_record_leaves_run_and_error_without_end(monkeypatch):
    """``jqmc_cli._cli`` writes the error record of an exception raised during a step; no end record follows."""

    def run_until_an_exception(session):
        handler = logging.StreamHandler(io.StringIO())
        log = logging.Logger("jqmc-output-json-error")
        log.addHandler(handler)
        session.attach(handler)
        session.activate("vmc", restart=False)
        log.info(_output_json.OPT_STEP(step=1, total_opt_steps=2))
        log.info(_output_json.ENERGY(energy=-1.0, energy_error=0.25))
        raise RuntimeError("stopped in step 1")

    monkeypatch.setattr(jqmc_cli, "_run_cli", run_until_an_exception)
    with pytest.raises(RuntimeError, match="stopped in step 1"):
        jqmc_cli._cli()
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "step", "error"]]
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    assert records[1]["energy"] == -1.0
    assert records[2]["exception"] == "RuntimeError: stopped in step 1"


def test_a_run_without_restart_truncates_an_existing_file():
    """``restart = false`` starts the file anew: the records of an earlier chain are gone."""
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "step"}\n{"record": "end"}\n')
    session = _output_json.Session(writer=True)
    session.activate("vmc", restart=False)
    session.finish()
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "end"]]


_TORN = '{"record": "run"}\n{"record": "end"}\n{"record": "run"}\n{"record": "st'


def test_read_runs_ignores_a_torn_last_line():
    """A last line without a newline is a record cut off by a kill: the earlier runs are read, the torn run has no end."""
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write(_TORN)
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "end"], ["run"]]


def test_read_runs_raises_on_a_corrupt_line_that_is_not_the_last():
    """Only the last line may be incomplete: a torn record followed by another record is an error."""
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write(_TORN + '{"record": "run"}\n')
    with pytest.raises(ValueError):
        _output_json.read_runs(_output_json.OUTPUT_FILENAME)


@pytest.mark.parametrize(
    "filename", [_output_json.OUTPUT_FILENAME, _output_json.output_filename("mpi-low", 1)], ids=["rank-0-file", "per-rank-file"]
)
def test_a_restart_removes_a_torn_last_line_before_appending(filename, caplog):
    """``restart = true`` truncates the file after its last newline, warns once, and appends its run cleanly."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(_TORN)
    session = _output_json.Session(writer=True)
    if filename != _output_json.OUTPUT_FILENAME:
        session.own(filename)
    session.activate("vmc", restart=True)
    with caplog.at_level(logging.WARNING, logger="jqmc"):
        session.finish()
    with open(filename, encoding="utf-8") as f:
        assert f.read().startswith(_TORN.rsplit("\n", 1)[0] + '\n{"record":"run"')
    assert _record_kinds(filename) == [["run", "end"], ["run"], ["run", "end"]]
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        f"{filename}: removed an incomplete last line left by a run that stopped while writing it."
    ]


def test_only_the_writer_rank_opens_writes_and_finishes_the_file():
    """Rank 0 owns jqmc_output.jsonl: the session of another rank neither truncates, appends, ends nor fails a run."""

    def run(restart: bool, energy: float) -> None:
        handler = logging.StreamHandler(io.StringIO())
        log = logging.Logger("jqmc-output-json-ranks")
        log.addHandler(handler)
        rank_0, rank_1 = _output_json.Session(writer=True), _output_json.Session(writer=False)
        rank_0.attach(handler)  # the CLI attaches rank 0 only
        for session in (rank_0, rank_1):
            session.activate("vmc", restart=restart)
        log.info(_output_json.OPT_STEP(step=1, total_opt_steps=1))
        log.info(_output_json.ENERGY(energy=energy, energy_error=0.25))
        rank_1.finish()
        rank_0.finish()
        rank_1.fail(RuntimeError("never written"))
        rank_0.detach()
        rank_1.detach()

    run(restart=False, energy=-1.0)
    run(restart=True, energy=-2.0)
    runs = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    assert [[record["record"] for record in records] for records in runs] == [["run", "step", "end"]] * 2
    assert [records[1]["energy"] for records in runs] == [-1.0, -2.0]


def test_a_recognized_vmc_restart_that_fails_validation_appends_run_and_error(monkeypatch):
    """A single-twist VMC restart rejected before sampling (checkpoint of 2 ranks, run on 1) leaves run and error."""
    with h5py.File("restart.chk", "w") as checkpoint:
        checkpoint.create_group("_meta").attrs["mpi_size"] = 2
        checkpoint.create_group("rank_0")
        checkpoint.create_group("rank_1")
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    control = {"job_type": "vmc", "restart": True, "restart_chk": "restart.chk", "hamiltonian_h5": "hamiltonian_data.h5"}
    with open("vmc.toml", "w", encoding="utf-8") as f:
        toml.dump({"control": control}, f)
    monkeypatch.setattr(sys, "argv", ["jqmc", "vmc.toml"])
    with pytest.raises(ValueError, match="Restart MPI size mismatch"):
        jqmc_cli._cli()
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "end"], ["run", "error"]]
    error = _output_json.read_runs(_output_json.OUTPUT_FILENAME)[-1][-1]
    assert error["type"] == "ValueError" and "Restart MPI size mismatch" in error["message"]


def test_with_a_per_rank_verbosity_a_rejected_restart_appends_run_and_error_to_the_rank_file(monkeypatch):
    """With ``verbosity = "mpi-low"`` the same rejected restart appends run and error to jqmc_output_mpirank_0.jsonl.

    jqmc_output.jsonl is neither created nor touched.
    """
    with h5py.File("restart.chk", "w") as checkpoint:
        checkpoint.create_group("_meta").attrs["mpi_size"] = 2
        checkpoint.create_group("rank_0")
        checkpoint.create_group("rank_1")
    rank_file = _output_json.output_filename("mpi-low", 0)
    with open(rank_file, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    control = {
        "job_type": "vmc",
        "restart": True,
        "restart_chk": "restart.chk",
        "hamiltonian_h5": "hamiltonian_data.h5",
        "verbosity": "mpi-low",
    }
    with open("vmc.toml", "w", encoding="utf-8") as f:
        toml.dump({"control": control}, f)
    monkeypatch.setattr(sys, "argv", ["jqmc", "vmc.toml"])
    log = logging.getLogger("jqmc")
    handlers, level = list(log.handlers), log.level
    try:
        with pytest.raises(ValueError, match="Restart MPI size mismatch"):
            jqmc_cli._cli()
    finally:
        for handler in log.handlers:
            if handler not in handlers:
                handler.close()
        log.handlers, log.level = handlers, level
    assert rank_file == "jqmc_output_mpirank_0.jsonl"
    assert _record_kinds(rank_file) == [["run", "end"], ["run", "error"]]
    assert "Restart MPI size mismatch" in _output_json.read_runs(rank_file)[-1][-1]["message"]
    assert not os.path.exists(_output_json.OUTPUT_FILENAME)


def _run_input(text: str, monkeypatch) -> pytest.ExceptionInfo:
    """Run ``jqmc input.toml`` on ``text`` and return the exception that stopped it."""
    with open("input.toml", "w", encoding="utf-8") as f:
        f.write(text)
    monkeypatch.setattr(sys, "argv", ["jqmc", "input.toml"])
    with pytest.raises((SystemExit, ValueError)) as excinfo:
        jqmc_cli._cli()
    return excinfo


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ({"restart": False}, "job_type should be specified."),
        ({"job_type": "vnc", "restart": False}, "Unsupported [control] job_type = 'vnc'."),
    ],
    ids=["missing_key", "invalid_job_type"],
)
def test_an_input_error_before_the_run_starts_writes_a_run_with_job_type_null_and_its_error(
    monkeypatch, capsys, control, message
):
    """A missing required key or an invalid job_type writes run (``job_type`` null, input echoed) and error.

    ``restart = false`` truncates the file, as an activated run does. A missing key still
    exits with status 1 and prints the message on standard output only.
    """
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    excinfo = _run_input(toml.dumps({"control": control}), monkeypatch)
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "error"]]
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    run, error = records
    assert run["job_type"] is None and run["input_parameters"]["explicit"]["control"] == control
    assert message in error["message"]
    assert "steps" not in _output_json.merge_run(records) and _output_json.merge_run(records)["job_type"] is None
    if excinfo.type is SystemExit:
        printed = capsys.readouterr()
        assert excinfo.value.code == 1 and error["type"] == "SystemExit" and error["message"] == message
        assert message in printed.out and printed.err == ""


@pytest.mark.parametrize("text", [toml.dumps({"control": {"restart": True}}), "[control\n"], ids=["restart", "unreadable"])
def test_an_input_error_appends_when_restart_is_true_or_unknown(monkeypatch, text):
    """``restart = true``, or a TOML file that cannot be read, appends the run and error to the earlier records."""
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    excinfo = _run_input(text, monkeypatch)
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "end"], ["run", "error"]]
    error = _output_json.read_runs(_output_json.OUTPUT_FILENAME)[-1][-1]
    assert error["type"] == excinfo.type.__name__ and error["message"] == str(excinfo.value)


def test_with_a_per_rank_verbosity_an_input_error_is_written_to_the_rank_file(monkeypatch):
    """With ``verbosity = "mpi-low"`` a missing job_type writes run and error to jqmc_output_mpirank_0.jsonl only."""
    log = logging.getLogger("jqmc")
    handlers, level = list(log.handlers), log.level
    try:
        _run_input(toml.dumps({"control": {"verbosity": "mpi-low"}}), monkeypatch)
    finally:
        for handler in log.handlers:
            if handler not in handlers:
                handler.close()
        log.handlers, log.level = handlers, level
    rank_file = _output_json.output_filename("mpi-low", 0)
    assert _record_kinds(rank_file) == [["run", "error"]]
    assert _output_json.read_runs(rank_file)[0][-1]["message"] == "job_type should be specified."
    assert not os.path.exists(_output_json.OUTPUT_FILENAME)


def test_an_argument_error_writes_no_records(monkeypatch):
    """A missing input file stops ``jqmc`` before the run starts, as the console script does, and writes no file."""
    monkeypatch.setattr(sys, "argv", ["jqmc", "missing.toml"])
    with pytest.raises(SystemExit, match="does not exist"):
        jqmc_cli._cli()
    assert not os.path.exists(_output_json.OUTPUT_FILENAME)


@pytest.mark.parametrize("failing", ["open", "flush_and_close"])
def test_a_failure_to_write_the_error_record_does_not_hide_the_exception(monkeypatch, capsys, failing):
    """When jqmc_output.jsonl cannot be written, the exception that stopped the run still propagates.

    ``open``: the file cannot be opened. ``flush_and_close``: it opens on ``/dev/full``, so flushing the
    records fails with ENOSPC, and so does the retry when the session closes the file.
    """
    if failing == "open":
        os.mkdir(_output_json.OUTPUT_FILENAME)
    else:
        os.symlink("/dev/full", _output_json.OUTPUT_FILENAME)
    excinfo = _run_input(toml.dumps({"control": {"restart": False}}), monkeypatch)
    assert excinfo.type is SystemExit and excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "the error record could not be written" in err
    assert (f"{_output_json.OUTPUT_FILENAME} could not be closed" in err) == (failing == "flush_and_close")


def test_toml_date_and_time_inputs_are_echoed_unchanged_and_recorded_as_printed():
    """A TOML datetime, date or time is printed as before and stored as that printed string."""
    section = toml.loads("[metadata]\ncreated = 2026-11-25T13:00:00Z\nday = 2026-11-25\nat = 13:00:00\n")["metadata"]
    assert isinstance(section["created"], datetime.datetime)
    assert type(section["day"]) is datetime.date and isinstance(section["at"], datetime.time)
    for name, value in section.items():
        printed = _output_json.INPUT_ITEM(section="metadata", name=name, value=value)
        assert str(printed) == f"  {name}={value}"
        assert printed.values["value"] == str(value)


@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
def test_an_mcmc_or_lrdmc_run_writes_its_run_record_before_sampling(monkeypatch, job_type):
    """The run record is on disk before sampling starts; an exception during sampling then appends the error record."""
    progress = _output_json.MCMC_PROGRESS if job_type == "mcmc" else _output_json.GFMC_PROGRESS
    counter = "mcmc_counter" if job_type == "mcmc" else "gfmc_counter"

    def run_until_an_exception(session):
        handler = logging.StreamHandler(io.StringIO())
        log = logging.Logger("jqmc-output-json-sampling")
        log.addHandler(handler)
        session.attach(handler)
        session.activate(job_type, restart=False)
        log.info(_output_json.MPI_PROCESSES(num_mpi_processes=1))
        session.write_run()
        # A run killed from here on leaves its run record without an end record.
        assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run"]]
        log.info(progress(**{counter: 3, f"{counter}_target": 10}, _progress=30.0, _elapsed=1.0))
        raise RuntimeError("stopped while sampling")

    monkeypatch.setattr(jqmc_cli, "_run_cli", run_until_an_exception)
    with pytest.raises(RuntimeError, match="stopped while sampling"):
        jqmc_cli._cli()
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    assert [record["record"] for record in records] == ["run", "error"]
    assert records[0]["num_mpi_processes"] == 1 and records[0][counter] is None
    assert records[1][counter] == 3 and records[1]["type"] == "RuntimeError"


@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
def test_a_recognized_mcmc_or_lrdmc_restart_that_fails_validation_appends_run_and_error(monkeypatch, job_type):
    """A single-twist MCMC/LRDMC restart rejected before sampling (checkpoint of 2 ranks, run on 1) leaves run and error."""
    with h5py.File("restart.chk", "w") as checkpoint:
        checkpoint.create_group("_meta").attrs["mpi_size"] = 2
        checkpoint.create_group("rank_0")
        checkpoint.create_group("rank_1")
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    control = {"job_type": job_type, "restart": True, "restart_chk": "restart.chk", "hamiltonian_h5": "hamiltonian_data.h5"}
    with open("input.toml", "w", encoding="utf-8") as f:
        toml.dump({"control": control}, f)
    monkeypatch.setattr(sys, "argv", ["jqmc", "input.toml"])
    with pytest.raises(ValueError, match="Restart MPI size mismatch"):
        jqmc_cli._cli()
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "end"], ["run", "error"]]
    run, error = _output_json.read_runs(_output_json.OUTPUT_FILENAME)[-1]
    assert run["job_type"] == job_type
    assert error["type"] == "ValueError" and "Restart MPI size mismatch" in error["message"]


def test_stress_and_pressure_tables_are_recorded_at_full_precision_and_read_back_as_printed(monkeypatch):
    """The stress and pressure rows store the unrounded values; formatted by their lines they give the printed rows."""
    captures = capture_printed(monkeypatch)
    sigma = np.array([[1.234567e-3, 2.5e-6, -3.75e-6], [2.5e-6, -4.0e-3, 1.0e-7], [-3.75e-6, 1.0e-7, 7.125e-4]])
    sigma_err = np.full((3, 3), 5.6789e-5)
    p_hydro = (1.5e-3, 3.3e-5)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    log = logging.getLogger("jqmc")
    level = log.level
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    session = _output_json.Session(writer=True)
    session.attach(handler)
    session.activate("mcmc", restart=False)
    try:
        jqmc_cli._log_stress_section(sigma, sigma_err, -np.diag(sigma), np.diag(sigma_err), p_hydro)
        session.finish()
    finally:
        session.detach()
        log.removeHandler(handler)
        log.setLevel(level)
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    run = _output_json.merge_run(records)
    stress, pressure = run["stress_tensor"], run["pressure"]
    assert stress["sigma_xy"] == sigma[0, 1] and stress["sigma_zz_err"] == sigma_err[2, 2]
    assert pressure["Py"] == -sigma[1, 1] and pressure["P_hydro"] == p_hydro[0] and pressure["P_hydro_err"] == p_hydro[1]
    assert len(stress) == 12 and len(pressure) == 8
    (events,) = captures
    assert_printed_lines_match_records(events, records, "stress and pressure tables")


@pytest.mark.parametrize("job_type", ["vmc", "mcmc", "lrdmc-bra", "lrdmc-tau"])
def test_a_twist_averaged_run_writes_its_records_and_a_restart_appends(monkeypatch, job_type):
    """A run dispatched to the twist-averaged drivers writes its records and a restart appends the next run.

    The fresh run truncates the file, the run record is on disk before the driver samples, the run ends with its
    end record, and the per-twist values are fields of the records.
    """
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')
    on_disk_when_sampling = []

    def dispatch(**kwargs):
        log = logging.getLogger("jqmc")
        log.info(_output_json.TWIST_DISPATCH(num_twists=2, hamiltonian_file=kwargs["hamiltonian_h5"], bz_weight_sum=1.0))
        kwargs["session"].write_run()
        on_disk_when_sampling.append(_record_kinds(_output_json.OUTPUT_FILENAME))
        log.info(_output_json.TWIST_AVERAGE_ENERGY(energy=-1.25, energy_error=0.125, s_twist=0.5))
        if job_type == "vmc":  # each optimization chunk prints the timing; the first one is kept
            for seconds in (2.0, 3.0):
                log.info(_output_json.TOTAL_OPT_TIME(_steps=1, total_opt_time_sec=seconds))

    monkeypatch.setattr(jqmc_cli, "_resolve_twist_dispatch", lambda *args, **kwargs: "twist_average")
    monkeypatch.setattr(jqmc_cli, "_run_twist_average_dispatch", dispatch)
    for restart in (False, True):
        control = {"job_type": job_type, "restart": restart, "restart_chk": "restart", "hamiltonian_h5": "twists.h5"}
        with open("input.toml", "w", encoding="utf-8") as f:
            toml.dump({"control": control}, f)
        monkeypatch.setattr(sys, "argv", ["jqmc", "input.toml"])
        jqmc_cli._cli()
    assert on_disk_when_sampling == [[["run"]], [["run", "end"], ["run"]]]
    runs = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    assert [[record["record"] for record in records] for records in runs] == [["run", "end"]] * 2
    for run, end in runs:
        assert run["job_type"] == job_type and run["twist_average"] is None
        assert run["twist_dispatch"] == {"num_twists": 2, "hamiltonian_file": "twists.h5", "bz_weight_sum": 1.0}
        assert end["program_ended"] and end["twist_average"]["energy"] == -1.25 and end["twist_average"]["per_twist"] == []
        if job_type == "vmc":
            assert end["total_opt_time_sec"] == 2.0


def test_the_twist_stop_report_gives_incomplete_twists_and_the_stop_reason(monkeypatch):
    """Each twist of the stop report is an incomplete_twists entry with its own stop reason.

    The line of each twist names its reason, max_time or stop = true in the
    stop file, and sets the top-level flag of that reason. A stop-flag line
    printed by the writer's own sampler does not change the reason reported
    for another twist.
    """
    captures = capture_printed(monkeypatch)
    max_time_twist = _output_json.TWIST_STOPPED_NO_AVERAGE["max_time"](
        twist=1, steps=450, requested_steps=600, _unit="measurements"
    )
    stop_file_twist = _output_json.TWIST_STOPPED_IN_AVERAGE["stop_flag"](
        twist=0, steps=40, requested_steps=80, _unit="branching steps", _file="external_control_gfmc.toml"
    )
    assert str(max_time_twist).startswith("Twist 1 stopped on max_time after 450 of 600 measurements: ")
    assert str(stop_file_twist).startswith(
        "Twist 0 stopped on stop = true in external_control_gfmc.toml after 40 of 80 branching steps: "
    )
    max_time_entry = {"twist": 1, "steps": 450, "requested_steps": 600, "stopped_by": "max_time"}
    stop_file_entry = {"twist": 0, "steps": 40, "requested_steps": 80, "stopped_by": "stop_flag"}
    sampler_stop_flag = _output_json.MCMC_STOP_FLAG(_file="external_control_mcmc.toml")
    cases = [
        # (lines, incomplete_twists, stopped_by_max_time, stopped_by_stop_flag)
        ([max_time_twist], [max_time_entry], True, False),
        ([stop_file_twist], [stop_file_entry], False, True),
        ([sampler_stop_flag, max_time_twist], [max_time_entry], True, True),
        ([max_time_twist, stop_file_twist], [max_time_entry, stop_file_entry], True, True),
    ]
    for lines, expected, by_max_time, by_stop_flag in cases:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        log = logging.Logger("jqmc-output-json-twist-stop")
        log.addHandler(handler)
        session = _output_json.Session(writer=True)
        session.attach(handler)
        session.activate("mcmc", restart=False)
        session.write_run()
        for line in lines:
            log.warning(line)
        session.finish()
        session.detach()
        (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
        run = _output_json.merge_run(records)
        assert_printed_lines_match_records(captures[-1], records, f"twist stop report {[str(line) for line in lines]}")
        assert run["incomplete_twists"] == expected
        assert run["stopped_by_max_time"] is by_max_time and run["stopped_by_stop_flag"] is by_stop_flag


def test_the_mpc_setup_of_a_rank_that_does_not_build_the_tables_holds_its_printed_lines():
    """A rank that prints only the broadcast and total-time MPC setup lines records those two, the rest null."""
    handler = logging.StreamHandler(io.StringIO())
    log = logging.Logger("jqmc-output-json-mpc-setup")
    log.addHandler(handler)
    session = _output_json.Session(writer=True)
    session.attach(handler)
    session.activate("mcmc", restart=False)
    session.write_run()
    log.warning(_output_json.MPC_SETUP_BROADCAST(broadcast_ranks=2))
    log.warning(_output_json.MPC_SETUP_DONE(total_time_sec=1.5))
    session.finish()
    session.detach()
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    assert _output_json.merge_run(records)["mpc_setup"] == {
        "broadcast_ranks": 2,
        "cutoff": None,
        "grid": None,
        "n_max": None,
        "note": None,
        "steps": [],
        "total_time_sec": 1.5,
    }


@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
def test_an_mpc_run_writes_its_records(monkeypatch, job_type):
    """A fresh MCMC/LRDMC run with [coulomb] mpc = true truncates the file and writes its records, also when it fails."""
    with open(_output_json.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        f.write('{"record": "run"}\n{"record": "end"}\n')

    class _ReachedHamiltonian(Exception):
        pass

    def stop_at_the_hamiltonian(path):
        raise _ReachedHamiltonian(path)

    monkeypatch.setattr(jqmc_cli, "_resolve_twist_dispatch", lambda *args, **kwargs: "single")
    monkeypatch.setattr(jqmc_cli.Hamiltonian_data, "load_from_hdf5", stop_at_the_hamiltonian)
    control = {"job_type": job_type, "restart": False, "restart_chk": "restart.chk", "hamiltonian_h5": "hamiltonian_data.h5"}
    section = {"num_mcmc_steps": 1000, **({"num_mcmc_per_measurement": 10} if job_type == "lrdmc-bra" else {})}
    with open("input.toml", "w", encoding="utf-8") as f:
        toml.dump({"control": control, job_type: section, "coulomb": {"mpc": True}}, f)
    monkeypatch.setattr(sys, "argv", ["jqmc", "input.toml"])
    with pytest.raises(_ReachedHamiltonian):
        jqmc_cli._cli()
    assert _record_kinds(_output_json.OUTPUT_FILENAME) == [["run", "error"]]
    run, error = _output_json.read_runs(_output_json.OUTPUT_FILENAME)[0]
    assert run["job_type"] == job_type and run["input_parameters"]["explicit"]["coulomb"] == {"mpc": True}
    assert error["type"] == "_ReachedHamiltonian"
