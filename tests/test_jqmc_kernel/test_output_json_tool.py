"""Records of jqmc_tool_output.jsonl: each covered jqmc-tool command appends the values of the lines it prints."""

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

import json
import os
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import jqmc
from jqmc import _output_json, _output_json_tool, jqmc_tool, output_json
from tests.test_jqmc_kernel import test_cli_twist_dispatch as twist_dispatch_tests
from tests.test_jqmc_kernel import test_jqmc_tool as tool_tests
from tests.test_jqmc_kernel._printed_output import (
    assert_tool_record_matches_printed,
    capture_tool_printed,
    uncovered_tool_numeric_lines,
)

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

_DATA = Path(__file__).resolve().parents[1]
_TREXIO = _DATA / "trexio_example_files" / "H2_ecp_ccpvtz_cart.h5"
_PERIODIC_HAMILTONIAN = _DATA / "jqmc_hamiltonian_data" / "periodic_j3_basis_audit_initial.h5"


def _mcmc_checkpoint(path: str, *, mpc: bool) -> None:
    """Two ranks with fluctuating energies, weights and forces (and an MPC correction when ``mpc``)."""
    objs = []
    for rank in range(2):
        obj = tool_tests._random_force_obj(60, 3, 11 + rank)
        if mpc:
            obj.mpc_dV = 0.01 * np.random.default_rng(21 + rank).standard_normal(obj.e_L.shape)
        objs.append(obj)
    tool_tests._write_chk(path, objs)


def _no_input():
    pass


# Command line -> (input it reads, the fields its record holds). Together they print every line of jqmc._output_json_tool.
_CASES = {
    "mcmc compute-energy": (["m.h5", "-b", "5", "-w", "2"], lambda: _mcmc_checkpoint("m.h5", mpc=True), "energy"),
    "lrdmc compute-energy": (
        ["a0/restart.h5", "-b", "10", "-w", "30", "-c", "5"],
        lambda: tool_tests._write_lrdmc_extrapolation_series(Path.cwd(), with_mpc=True),
        "energy",
    ),
    "mcmc compute-force": (["m.h5", "-b", "5", "-w", "2"], lambda: _mcmc_checkpoint("m.h5", mpc=False), "force"),
    "lrdmc compute-force": (
        ["restart.h5", "-b", "10", "-w", "25", "-c", "5"],
        lambda: tool_tests.TestComputeForce._write_force_twist_dir(Path("restart.h5"), "lrdmc"),
        "force",
    ),
    "lrdmc extrapolate-energy": (
        ["a0/restart.h5", "a1/restart.h5", "-p", "1", "-b", "10", "-w", "30", "-c", "5"],
        lambda: tool_tests._write_lrdmc_extrapolation_series(Path.cwd(), with_mpc=True),
        "extrapolation",
    ),
    "trexio show-info": ([str(_TREXIO)], _no_input, "system"),
    "hamiltonian show-info": ([str(_PERIODIC_HAMILTONIAN)], _no_input, "system"),
    # The twist table of a twist-averaged input, then the summary of the twist chosen with --twist.
    "hamiltonian show-info (twist-averaged input)": (
        ["li_2_twists.h5", "--twist", "1"],
        lambda: twist_dispatch_tests._write_combined_twist_input(Path.cwd(), 2),
        "system",
    ),
    "trexio convert-to": ([str(_TREXIO), "-o", "hamiltonian_data.h5", "-j2", "1.0", "-j3", "ao-small"], _no_input, None),
    "qe": (["li.save", "-k", "pw", "-o", "hamiltonian_data.h5"], _no_input, None),
}


def _run(command: str, arguments: list[str]):
    """Run ``jqmc-tool command arguments``; every number it prints on standard output is in its record.

    A printed line with a number is a recorded line whose values the record
    holds, or one of the named non-result lines (``NON_RESULT_LINES``,
    ``TOOL_NON_RESULT_LINES``).
    """
    with pytest.MonkeyPatch.context() as patch:
        captures = capture_tool_printed(patch)
        result = CliRunner().invoke(jqmc_tool._cli, [*command.split(), *arguments])
    assert len(captures) <= 1, "one record per invocation"
    uncovered = uncovered_tool_numeric_lines(captures[0] if captures else [], result.stdout)
    assert uncovered == [], f"{command}: printed numbers that its record does not hold: {uncovered}"
    return result


def _records() -> list[dict]:
    with open(_output_json_tool.OUTPUT_FILENAME, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# The fields of each kind of record besides ``environment`` (all of them, null when not printed).
_FIELDS = {
    "energy": {
        "energy",
        "energy_error",
        "dE_mpc",
        "dE_mpc_error",
        "energy_mpc",
        "energy_mpc_error",
        "num_mpi_ranks",
        "num_binned_samples",
        "num_twists",
    },
    "force": {"atomic_forces", "pressure", "num_mpi_ranks", "num_binned_samples"},
    "extrapolation": {
        "extrapolated_energy",
        "extrapolated_energy_error",
        "extrapolated_energy_mpc",
        "extrapolated_energy_mpc_error",
        "polynomial_order",
        "per_alat_results",
        "mpc_cutoff",
        "checkpoints",
    },
    "system": set(_output_json._system()),
    None: set(),
}


def _assert_record_holds_the_printed_output(record: dict, printed: list, kind: str | None) -> None:
    """The record holds the fields of its kind, and every line the command printed is formatted again from it.

    Every number, formatted as its printed line formats it, gives the printed number: no tolerance.
    """
    fields = set(record) - {"record", "command", "arguments", "environment", "exception", "type", "message"}
    assert fields == _FIELDS[kind], f"{record['command']}: fields {sorted(fields ^ _FIELDS[kind])}"
    assert_tool_record_matches_printed(printed, record, record["command"])


@pytest.mark.parametrize("case", list(_CASES))
def test_each_command_records_the_values_of_the_lines_it_prints(case, monkeypatch):
    """One ``result`` record per covered command: its command line and the values of every line it printed.

    Every other line with a number that the command prints on standard output is a named non-result line.
    """
    monkeypatch.setattr("jqmc.jqmc_qe.run_qe2jqmc", lambda **_kwargs: None)
    command = case.split(" (")[0]
    arguments, write_input, kind = _CASES[case]
    write_input()
    captures = capture_tool_printed(monkeypatch)
    result = _run(command, arguments)
    assert result.exit_code == 0, result.output
    (record,) = _records()
    assert (record["record"], record["command"], record["arguments"]) == ("result", command, arguments)
    assert record["environment"]["git_commit"] is not None, "build information"
    _assert_record_holds_the_printed_output(record, captures[0], kind)
    if command == "lrdmc compute-force":
        # A twist directory with stored pressures prints P_hydro; the record holds it under the keys of jqmc_output.jsonl.
        assert "\nP_hydro = " in result.stdout
        (row_target,) = _output_json.PRESSURE_ROWS["P_hydro"].targets
        assert row_target.key == ("pressure",)
        assert set(record["pressure"]) == set(_output_json.PRESSURE_ROWS["P_hydro"]._recorded(row_target))


@pytest.mark.parametrize(
    ("arguments", "error_type", "message"),
    [
        # Exits with status 1 after printing "Error: ...": the printed message is the error message.
        (["m.h5", "-b", "5"], "Exit", "atomic_force was not enabled during the MCMC run. Cannot compute forces."),
        # Rejected while the arguments are parsed, before the command body runs.
        (["m.h5", "-b", "x"], "BadParameter", "Input should be a valid integer, unable to parse string as an integer"),
    ],
)
def test_a_recognized_command_that_fails_appends_an_error_record(arguments, error_type, message, monkeypatch):
    """A failed command appends an ``error`` record after the earlier ``result``; it is not left as the last record."""
    obj = tool_tests._make_mcmc_obj(60, 3, with_force=False)
    tool_tests._write_chk("m.h5", [obj])
    assert _run("mcmc compute-energy", ["m.h5", "-b", "5"]).exit_code == 0
    captures = capture_tool_printed(monkeypatch)
    result = _run("mcmc compute-force", arguments)
    assert result.exit_code != 0
    first, error = _records()
    assert first["record"] == "result"
    assert (error["record"], error["command"], error["arguments"]) == ("error", "mcmc compute-force", arguments)
    assert (error["type"], error["message"], error["exception"]) == (error_type, message, f"{error_type}: {message}")
    _assert_record_holds_the_printed_output(error, captures[0], "force")


def test_each_invocation_appends_its_record():
    """Two invocations in one directory leave two records, in order; the file is never truncated."""
    _mcmc_checkpoint("m.h5", mpc=False)
    for bins in ("5", "10"):
        assert _run("mcmc compute-energy", ["m.h5", "-b", bins]).exit_code == 0
    records = _records()
    assert [record["arguments"] for record in records] == [["m.h5", "-b", "5"], ["m.h5", "-b", "10"]]
    assert [record["num_binned_samples"] for record in records] == [30, 60]  # bins x 3 walkers x 2 ranks


# A command that succeeds and one that fails (its input is missing), with the exit status each has.
_READ_ONLY_CASES = {
    "succeeds": ("trexio show-info", [str(_TREXIO)], 0),
    "fails": ("mcmc compute-energy", ["absent.h5"], 1),
}


@pytest.mark.parametrize("case", ["succeeds", "fails"])
def test_a_command_in_a_read_only_directory_behaves_as_in_a_writable_one(case, monkeypatch):
    """The record is an additional output: where it cannot be written the command prints, exits and fails as it would
    in a writable directory, writes no record and says so in one warning line on standard error."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only directory")
    command, arguments, exit_code = _READ_ONLY_CASES[case]
    writable = _run(command, arguments)
    assert writable.exit_code == exit_code, writable.output
    read_only = Path("read_only").resolve()
    read_only.mkdir()
    read_only.chmod(0o555)
    monkeypatch.chdir(read_only)
    try:
        result = _run(command, arguments)
    finally:
        read_only.chmod(0o755)
    assert (result.exit_code, result.stdout) == (writable.exit_code, writable.stdout)
    assert repr(result.exception) == repr(writable.exception)
    record = read_only / _output_json_tool.OUTPUT_FILENAME
    assert not record.exists()
    warning = f"jqmc-tool: could not write {_output_json_tool.OUTPUT_FILENAME}: [Errno 13] Permission denied: '{record}'"
    assert [line for line in result.stderr.splitlines() if line.startswith("jqmc-tool: ")] == [warning]


def test_read_tool_records_ignores_a_torn_last_line_and_raises_on_an_earlier_one():
    """A last line without a newline is an incomplete record and is ignored; a corrupt earlier line is an error."""
    torn = '{"record": "result"}\n{"record": "res'
    Path(_output_json_tool.OUTPUT_FILENAME).write_text(torn, encoding="utf-8")
    assert _output_json_tool.read_tool_records(_output_json_tool.OUTPUT_FILENAME) == [{"record": "result"}]
    Path(_output_json_tool.OUTPUT_FILENAME).write_text(torn + '{"record": "result"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        _output_json_tool.read_tool_records(_output_json_tool.OUTPUT_FILENAME)


def test_the_public_reader_module_reads_both_files_with_the_writers_definitions():
    """``jqmc.output_json`` exports the writers' own names and readers; ``read_tool_records`` returns every record in order."""
    assert output_json.OUTPUT_FILENAME is _output_json.OUTPUT_FILENAME
    assert output_json.PER_RANK_VERBOSITIES is _output_json.PER_RANK_VERBOSITIES
    assert output_json.read_runs is _output_json.read_runs
    assert output_json.merge_run is _output_json.merge_run
    assert output_json.output_filename is _output_json.output_filename
    assert output_json.TOOL_OUTPUT_FILENAME == _output_json_tool.OUTPUT_FILENAME == "jqmc_tool_output.jsonl"
    for name in output_json.__all__:
        assert getattr(jqmc, name) is getattr(output_json, name), name
    _mcmc_checkpoint("m.h5", mpc=False)
    for bins in ("5", "10"):
        assert _run("mcmc compute-energy", ["m.h5", "-b", bins]).exit_code == 0
    assert output_json.read_tool_records(output_json.TOOL_OUTPUT_FILENAME) == _records()
    assert [record["arguments"] for record in _records()] == [["m.h5", "-b", "5"], ["m.h5", "-b", "10"]]


def _hamiltonian(path: str) -> str:
    jqmc_tool.trexio_convert_to(
        trexio_file=str(_TREXIO), hamiltonian_file=path, j1_parmeter=None, j2_parmeter=1.0, j3_basis_type="ao-small"
    )
    return path


def _optimization_steps() -> None:
    for step in (1, 2):
        _hamiltonian(f"hamiltonian_data_opt_step_{step}.h5")


def _vmc_output() -> None:
    tool_tests.TestVmcAnalyzeOutput._write_runs("jqmc_output.jsonl", tool_tests.TestVmcAnalyzeOutput._SAMPLE_RUN)


# Commands whose result is a file they write, or (analyze-output) a table of values already in jqmc_output.jsonl.
_FILE_COMMANDS = {
    "hamiltonian to-xyz": (["hamiltonian_data.h5", "-o", "struct.xyz"], lambda: _hamiltonian("hamiltonian_data.h5")),
    "hamiltonian conv-wf": (["hamiltonian_data.h5", "-c", "jagp"], lambda: _hamiltonian("hamiltonian_data.h5")),
    "vmc average-wf": (["hamiltonian_data_opt_step_1.h5", "hamiltonian_data_opt_step_2.h5"], _optimization_steps),
    "vmc analyze-output": (["jqmc_output.jsonl"], _vmc_output),
}


@pytest.mark.parametrize("command", list(_FILE_COMMANDS))
def test_a_command_whose_result_is_not_a_value_records_its_invocation(command):
    """``result`` on success and ``error`` on failure, with the command line and the build information, and no values."""
    arguments, write_input = _FILE_COMMANDS[command]
    write_input()
    result = _run(command, arguments)
    assert result.exit_code == 0, result.output
    failed = _run(command, ["absent.h5" if arguments[0].endswith(".h5") else "absent.jsonl", *arguments[1:]])
    assert failed.exit_code != 0
    records = _records()
    assert [(r["record"], r["command"]) for r in records] == [("result", command), ("error", command)]
    assert records[0]["arguments"] == arguments
    assert records[1]["arguments"] == ["absent.h5" if arguments[0].endswith(".h5") else "absent.jsonl", *arguments[1:]]
    assert all(r["environment"]["git_commit"] is not None for r in records), "build information"
    assert set(records[0]) == {"record", "command", "arguments", "environment"}
    assert set(records[1]) == {"record", "command", "arguments", "environment", "exception", "type", "message"}
    assert records[1]["message"], "the error record names the failure"
    if command == "vmc average-wf":
        # It refuses a missing input with "Error: ..." and status 1: the printed message is the record's.
        assert _printed_errors(failed) == [records[1]["message"]]
        assert records[1]["type"] == "Exit"


def _printed_errors(result) -> list[str]:
    return [line[len("Error: ") :] for line in result.output.splitlines() if line.startswith("Error: ")]


@pytest.mark.parametrize("refusal", ["not-json", "no-steps", "non-finite"])
def test_analyze_output_records_the_message_of_each_refusal(refusal):
    """Every refusal of ``vmc analyze-output`` stores the message it prints in its error record."""
    if refusal == "not-json":
        Path("jqmc_output.jsonl").write_text("not a record\n")
    elif refusal == "no-steps":
        tool_tests.TestVmcAnalyzeOutput._write_runs("jqmc_output.jsonl", [])
    else:  # a diverged optimization step
        tool_tests.TestVmcAnalyzeOutput._write_runs("jqmc_output.jsonl", [(1, float("nan"), 0.05, 0.123, 0.045, 2.733)])
    result = _run("vmc analyze-output", ["jqmc_output.jsonl"])
    assert result.exit_code == 1, result.output
    (record,) = _records()
    assert (record["record"], record["type"]) == ("error", "Exit")
    assert _printed_errors(result) == [record["message"]]
    assert record["message"]
