"""Deterministic reader of jQMC results for the workflows.

This module extracts **facts only** from the files a jQMC run writes. It
contains no heuristic judgments or convergence assessments -- those belong
to a higher-level diagnostics layer.

The results of ``jqmc`` are read from ``jqmc_output.jsonl`` in the work
directory, the results of ``jqmc-tool`` from ``jqmc_tool_output.jsonl``
(see ``doc/output_json.md``); no value is parsed from standard output. The
run of a job is the last run of ``jqmc_output.jsonl`` whose input file is
the job's input TOML; it is used only when it ends with an ``end`` record.

For VMC it extracts the data of every optimization step, not only the
last value.

Public API
----------
parse_vmc_output(work_dir)
    Read the VMC optimization results -> VMC_Diagnostic_Data.
parse_mcmc_output(work_dir)
    Read the MCMC sampling results -> MCMC_Diagnostic_Data.
parse_lrdmc_output(work_dir)
    Read the LRDMC results -> LRDMC_Diagnostic_Data.
parse_lrdmc_ext_output(work_dir)
    Read the LRDMC extrapolation results -> LRDMC_Ext_Diagnostic_Data.
parse_input_params(toml_path)
    Extract key parameters from a TOML input file -> Input_Parameters.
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

import glob
import os
import re
from logging import getLogger

import toml

# The readers of the jqmc output files. Every module of jqmc_workflow takes
# these names from here, so they are imported in one place only.
from jqmc.output_json import (  # noqa: F401 (PER_RANK_VERBOSITIES: re-exported)
    OUTPUT_FILENAME,
    PER_RANK_VERBOSITIES,
    TOOL_OUTPUT_FILENAME,
    merge_run,
    read_runs,
    read_tool_records,
)

from ._results import (
    Input_Parameters,
    LRDMC_Diagnostic_Data,
    LRDMC_Ext_Diagnostic_Data,
    MCMC_Diagnostic_Data,
    VMC_Diagnostic_Data,
    VMC_Step_Data,
)

logger = getLogger("jqmc-workflow").getChild(__name__)

_STDERR_TAIL_LINES = 200


# -- Internal helpers ----------------------------------------------


def _read_text(path: str) -> str | None:
    """Read a text file, returning *None* if it doesn't exist or can't be read."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError as exc:
        logger.debug("Cannot read %s: %s", path, exc)
        return None


def _tail(text: str, max_lines: int = _STDERR_TAIL_LINES) -> str:
    """Return the last *max_lines* lines of *text*."""
    lines = text.splitlines(keepends=True)
    return "".join(lines[-max_lines:])


def _find_input_files(work_dir: str) -> list:
    """Return jQMC input TOML files in *work_dir*, sorted by step index.

    Reads ``workflow_state.toml`` ``[[jobs]]`` records and returns the
    ``input_file`` paths that exist on disk, ordered by ``step``.

    Only jobs in ``"fetched"`` or ``"completed"`` status are considered:
    cancelled / failed / still-submitted jobs may have stale inputs
    that would mislead downstream parsing (e.g. the wrong hamiltonian
    file reference).
    """
    state_path = os.path.join(work_dir, "workflow_state.toml")
    if not os.path.isfile(state_path):
        return []
    try:
        state = toml.load(state_path)
    except Exception:
        return []
    files = []
    for job in state.get("jobs", []):
        if job.get("status") not in ("fetched", "completed"):
            continue
        name = job.get("input_file", "")
        if name:
            path = os.path.join(work_dir, name)
            if os.path.isfile(path):
                files.append((job.get("step", 0), path))
    files.sort()
    return [path for _, path in files]


def _find_hamiltonian_h5(work_dir: str) -> str | None:
    """Extract ``[control] hamiltonian_h5`` from input TOML files in *work_dir*.

    Uses ``workflow_state.toml`` ``[[jobs]]`` to locate input files.
    Returns the value from the last input that contains
    ``[control] hamiltonian_h5``, or *None* if not found.
    """
    for fpath in reversed(_find_input_files(work_dir)):
        try:
            data = toml.load(fpath)
            h5 = data.get("control", {}).get("hamiltonian_h5")
            if h5:
                return h5
        except Exception:
            continue
    return None


def _apply_run_metadata(result, meta: dict) -> None:
    """Apply run metadata dict to a diagnostic data object."""
    result.num_mpi_processes = meta["num_mpi_processes"]
    result.num_walkers_per_process = meta["num_walkers_per_process"]
    result.jax_backend = meta["jax_backend"]
    result.jax_devices = meta["jax_devices"]


# -- jqmc_output.jsonl / jqmc_tool_output.jsonl --------------------

#: Job statuses whose run is meant to have completed.
_DONE_STATUSES = ("fetched", "completed")


def _read_job_runs(work_dir: str) -> list[list[dict]] | None:
    """The runs of ``jqmc_output.jsonl`` in *work_dir*, or *None* when the file is absent."""
    path = os.path.join(work_dir, OUTPUT_FILENAME)
    if not os.path.isfile(path):
        return None
    return read_runs(path)


def _last_run_of(runs: list[list[dict]], input_file: str) -> list[dict] | None:
    """The records of the last run whose input file is *input_file*, or *None*."""
    for records in reversed(runs):
        if records[0]["input_parameters"]["input_file"] == input_file:
            return records
    return None


def _job_records(runs: list[list[dict]] | None, work_dir: str, input_file: str) -> tuple[list[dict] | None, str | None]:
    """``(records, None)`` of the run of the job *input_file* when it ended normally, else ``(None, why)``."""
    if runs is None:
        return None, f"jqmc wrote no {OUTPUT_FILENAME} run for {input_file} (no {OUTPUT_FILENAME} in {work_dir})"
    records = _last_run_of(runs, input_file)
    if records is None:
        return None, f"jqmc wrote no {OUTPUT_FILENAME} run for {input_file}"
    last = records[-1]
    if last["record"] == "end":
        return records, None
    if last["record"] == "error":
        return None, f"jqmc stopped with an error in the run of {input_file}: {last['exception']}"
    return None, f"the jqmc run of {input_file} has no end record (it did not finish)"


def job_run_problem(work_dir: str, input_file: str, *, require_run: bool = True) -> str | None:
    """Why the jqmc run of the job *input_file* did not end normally, or *None* when it did.

    The run of the job is the last run of ``jqmc_output.jsonl`` whose input
    file is *input_file*. It ended normally when its last record is an
    ``end`` record; an ``error`` record, a missing ``end`` record or no run
    at all is abnormal. A restarted run repeats the step numbers of a run
    that did not finish, so such a run is never used.

    With ``require_run=False``, no run at all is not a problem: a job that
    completed remotely but is not fetched yet has no local run.
    """
    try:
        runs = _read_job_runs(work_dir)
    except (OSError, ValueError) as exc:
        return f"{OUTPUT_FILENAME} in {work_dir} cannot be read ({exc})"
    if not require_run and (runs is None or _last_run_of(runs, input_file) is None):
        return None
    return _job_records(runs, work_dir, input_file)[1]


def job_run(work_dir: str, input_file: str) -> dict | None:
    """The fields of the jqmc run of the job *input_file* (:func:`merge_run`).

    *None* when the run did not end normally; :func:`job_run_problem` says
    why, and the completion check of the workflow reports it.
    """
    records, _ = _job_records(_read_job_runs(work_dir), work_dir, input_file)
    return merge_run(records) if records is not None else None


def finished_runs(work_dir: str) -> list[dict]:
    """The runs of the jobs of *work_dir* that are fetched or completed and ended normally, by step.

    The jobs come from ``workflow_state.toml`` ``[[jobs]]``, and the run of
    each from ``jqmc_output.jsonl`` (:func:`job_run`). Partial runs of
    cancelled, failed or still-submitted jobs, and runs without an end
    record, are never used.
    """
    state_path = os.path.join(work_dir, "workflow_state.toml")
    if not os.path.isfile(state_path):
        return []
    try:
        state = toml.load(state_path)
    except Exception:
        return []
    jobs = sorted(
        (job.get("step", 0), job["input_file"])
        for job in state.get("jobs", [])
        if job.get("status") in _DONE_STATUSES and job.get("input_file")
    )
    if not jobs:
        return []
    runs = _read_job_runs(work_dir)
    selected = []
    for _, input_file in jobs:
        records, _ = _job_records(runs, work_dir, input_file)
        if records is not None:
            selected.append(merge_run(records))
    return selected


def net_time_sec(run: dict | None) -> float | None:
    """The net sampling time (sec) of a run: the sum over the steps for VMC, the run's own time otherwise."""
    if run is None:
        return None
    if run["job_type"] == "vmc":
        times = [step["net_time_sec"] for step in run["steps"] if step["net_time_sec"] is not None]
        return sum(times) if times else None
    return run["net_time_sec"]


def tool_record_count(work_dir: str) -> int:
    """The number of records of ``jqmc_tool_output.jsonl`` in *work_dir* (0 when it is absent)."""
    path = os.path.join(work_dir, TOOL_OUTPUT_FILENAME)
    return len(read_tool_records(path)) if os.path.isfile(path) else 0


def new_tool_record(work_dir: str, count_before: int, command: str) -> dict:
    """The record that one ``jqmc-tool`` invocation of *command* appended in *work_dir*.

    Args:
        work_dir (str):
            Directory in which ``jqmc-tool`` ran.
        count_before (int):
            :func:`tool_record_count` of *work_dir* just before the invocation.
        command (str):
            The command, for example ``"mcmc compute-energy"``.

    Raises:
        RuntimeError:
            The file did not grow by exactly one record, its new record is
            of another command, or it is an ``error`` record.
    """
    path = os.path.join(work_dir, TOOL_OUTPUT_FILENAME)
    records = read_tool_records(path) if os.path.isfile(path) else []
    added = len(records) - count_before
    if added != 1:
        raise RuntimeError(f"jqmc-tool {command}: expected 1 new record in {path}, found {added}.")
    record = records[-1]
    if record.get("command") != command:
        raise RuntimeError(f"jqmc-tool {command}: the new record of {path} is of {record.get('command')!r}.")
    if record["record"] != "result":
        raise RuntimeError(f"jqmc-tool {command} failed: {record.get('exception')}")
    return record


# -- VMC parser ----------------------------------------------------


def _vmc_steps(run: dict) -> list[VMC_Step_Data]:
    """The optimization steps of a VMC run as :class:`VMC_Step_Data`."""
    names = set(VMC_Step_Data.__dataclass_fields__)
    return [VMC_Step_Data(**{k: v for k, v in step.items() if k in names}) for step in run["steps"]]


def _stderr_tail(work_dir: str) -> str:
    """The tail of the ``stderr`` (or ``err``) file of *work_dir*, or ``""``."""
    for name in ("stderr", "err"):
        text = _read_text(os.path.join(work_dir, name))
        if text:
            return _tail(text)
    return ""


def parse_vmc_output(work_dir: str) -> VMC_Diagnostic_Data:
    """Read the VMC optimization results of *work_dir*.

    The runs are those of the fetched or completed ``workflow_state.toml``
    ``[[jobs]]`` in ``jqmc_output.jsonl`` that ended normally, in job order;
    the optimized Hamiltonian is the ``hamiltonian_data_opt_step_*.h5`` with
    the largest step.

    Args:
        work_dir (str):
            Path to the VMC working directory.

    Returns:
        VMC_Diagnostic_Data:
            Structured result containing per-step data and metadata.
    """
    result = VMC_Diagnostic_Data()

    if not os.path.isdir(work_dir):
        logger.warning("parse_vmc_output: directory not found: %s", work_dir)
        return result

    runs = finished_runs(work_dir)
    result.steps = [step for run in runs for step in _vmc_steps(run)]

    if runs:
        # Run-level metadata (MPI, walkers, JAX) of the first run.
        _apply_run_metadata(result, runs[0])
        # total_opt_steps (the M in N/M) and the optimization timing of the last run.
        last = runs[-1]
        if last["total_opt_steps"] is not None:
            result.total_opt_steps = last["total_opt_steps"]
        if last["total_opt_time_sec"] is not None:
            result.total_opt_time_sec = last["total_opt_time_sec"]
        result.opt_timing_breakdown.update(last["opt_timing_breakdown"])

    # -- optimized hamiltonian --
    # Find hamiltonian_data_opt_step_*.h5 and sort numerically by step.
    h5_pattern = os.path.join(work_dir, "hamiltonian_data_opt_step_*.h5")
    h5_files = glob.glob(h5_pattern)
    if h5_files:

        def _h5_step_num(path: str) -> int:
            m = re.search(r"hamiltonian_data_opt_step_(\d+)\.h5$", path)
            return int(m.group(1)) if m else -1

        h5_files.sort(key=_h5_step_num)
        result.optimized_hamiltonian = h5_files[-1]
    else:
        logger.warning(
            "parse_vmc_output: no hamiltonian_data_opt_step_*.h5 found in %s; optimized_hamiltonian will be None.",
            work_dir,
        )

    # -- restart checkpoint: that of the last run that dumped one --
    for run in reversed(runs):
        if run["restart_checkpoint"] is not None:
            result.restart_checkpoint = run["restart_checkpoint"]
            break

    result.stderr_tail = _stderr_tail(work_dir)
    return result


# -- MCMC / LRDMC parsers ------------------------------------------


def _read_sampling_results(work_dir: str, result, names: tuple) -> None:
    """Fill *result* from the runs of *work_dir* and its ``workflow_state.toml`` result section.

    The run metadata come from the first run, the diagnostics *names* and
    the timing breakdown from the last run, the Hamiltonian file from the
    input TOML and the energy, MPC correction, forces, stress and pressure
    from the ``[result]`` section written by the workflow.
    """
    runs = finished_runs(work_dir)
    if runs:
        _apply_run_metadata(result, runs[0])
        last = runs[-1]
        for name in names:
            if last[name] is not None:
                setattr(result, name, last[name])
        result.timing_breakdown.update(last["timing_breakdown"])

    # -- hamiltonian_data_file from input TOML --
    result.hamiltonian_data_file = _find_hamiltonian_h5(work_dir)

    # -- Energy & forces from workflow_state.toml result section --
    state_path = os.path.join(work_dir, "workflow_state.toml")
    if os.path.isfile(state_path):
        try:
            state = toml.load(state_path)
            res = state.get("result", {})
            if "energy" in res:
                result.energy = float(res["energy"])
            if "energy_error" in res:
                result.energy_error = float(res["energy_error"])
            # MPC correction: absent for a run without MPC (the workflow
            # never writes the keys in that case).
            if "dE_mpc" in res:
                result.dE_mpc = float(res["dE_mpc"])
            if "dE_mpc_error" in res:
                result.dE_mpc_error = float(res["dE_mpc_error"])
            if "forces" in res and isinstance(res["forces"], list):
                result.atomic_forces = res["forces"]
            if "stress" in res and isinstance(res["stress"], dict):
                result.stress_tensor = res["stress"]
            if "pressure" in res and isinstance(res["pressure"], dict):
                result.pressure = res["pressure"]
        except Exception:
            pass

    result.stderr_tail = _stderr_tail(work_dir)


def parse_mcmc_output(work_dir: str) -> MCMC_Diagnostic_Data:
    """Read the MCMC sampling results of *work_dir*.

    Acceptance ratio, walker weights and times come from the last run of
    ``jqmc_output.jsonl`` that ended normally (see :func:`parse_vmc_output`).
    Energy/error come from the ``workflow_state.toml`` result section
    (populated by the ``jqmc-tool mcmc compute-energy`` post-processing),
    as does the MPC finite-size correction (``dE_mpc`` / ``dE_mpc_error``),
    which stays *None* for a run without MPC.

    Args:
        work_dir (str):
            Path to the MCMC working directory.

    Returns:
        MCMC_Diagnostic_Data:
            Structured result.
    """
    result = MCMC_Diagnostic_Data()

    if not os.path.isdir(work_dir):
        logger.warning("parse_mcmc_output: directory not found: %s", work_dir)
        return result

    names = (
        "avg_walker_weight",
        "acceptance_ratio",
        "total_time_sec",
        "precompilation_time_sec",
        "net_time_sec",
        "restart_checkpoint",
    )
    _read_sampling_results(work_dir, result, names)
    return result


def parse_lrdmc_output(work_dir: str) -> LRDMC_Diagnostic_Data:
    """Read the LRDMC results of *work_dir*.

    Survived walkers ratio, average number of projections and times come
    from the last run of ``jqmc_output.jsonl`` that ended normally (see
    :func:`parse_vmc_output`). Energy/error come from the
    ``workflow_state.toml`` result section, as does the MPC finite-size
    correction (``dE_mpc`` / ``dE_mpc_error``), which stays *None* for a
    run without MPC.

    Args:
        work_dir (str):
            Path to the LRDMC working directory.

    Returns:
        LRDMC_Diagnostic_Data:
            Structured result.
    """
    result = LRDMC_Diagnostic_Data()

    if not os.path.isdir(work_dir):
        logger.warning("parse_lrdmc_output: directory not found: %s", work_dir)
        return result

    names = (
        "survived_walkers_ratio",
        "avg_num_projections",
        "total_time_sec",
        "precompilation_time_sec",
        "net_time_sec",
        "restart_checkpoint",
    )
    _read_sampling_results(work_dir, result, names)
    return result


# -- LRDMC extrapolation parser ------------------------------------


def parse_lrdmc_ext_output(work_dir: str) -> LRDMC_Ext_Diagnostic_Data:
    """Read the LRDMC extrapolation results of *work_dir*.

    The extrapolated energy is that of the last ``lrdmc extrapolate-energy``
    record of ``jqmc_tool_output.jsonl`` in *work_dir*, the directory in
    which :class:`LRDMC_Ext_Workflow` runs ``jqmc-tool``.

    Args:
        work_dir (str):
            Path to the LRDMC extrapolation working directory.

    Returns:
        LRDMC_Ext_Diagnostic_Data:
            Structured result.
    """
    result = LRDMC_Ext_Diagnostic_Data()

    if not os.path.isdir(work_dir):
        logger.warning("parse_lrdmc_ext_output: directory not found: %s", work_dir)
        return result

    tool_path = os.path.join(work_dir, TOOL_OUTPUT_FILENAME)
    if os.path.isfile(tool_path):
        # The last extrapolation decides: after a failed one no value is shown,
        # even if an earlier one succeeded.
        for record in reversed(read_tool_records(tool_path)):
            if record["command"] == "lrdmc extrapolate-energy":
                if record["record"] == "result":
                    result.extrapolated_energy = record["extrapolated_energy"]
                    result.extrapolated_energy_error = record["extrapolated_energy_error"]
                break

    # -- per-alat results from workflow_state.toml --
    state_path = os.path.join(work_dir, "workflow_state.toml")
    if os.path.isfile(state_path):
        try:
            state = toml.load(state_path)
            res = state.get("result", {})
            if "per_alat_results" in res:
                result.per_alat_results = res["per_alat_results"]
        except Exception:
            pass

    result.stderr_tail = _stderr_tail(work_dir)
    return result


# -- Input parameters parser --------------------------------------


def _get_cli_defaults() -> dict:
    """Return a **deep copy** of ``cli_parameters`` from ``jqmc.jqmc_miscs``.

    Falls back to an empty dict if jqmc is not installed.
    """
    try:
        import copy

        from jqmc.jqmc_miscs import cli_parameters

        return copy.deepcopy(cli_parameters)
    except Exception:
        return {}


def parse_input_params(work_dir: str) -> Input_Parameters:
    """Extract key parameters from a workflow directory, **per input file**.

    For each ``[[jobs]]`` entry in ``workflow_state.toml``, the
    corresponding TOML input file is loaded and merged with the
    default values defined in ``jqmc.jqmc_miscs.cli_parameters``.
    The result is a list of per-input dicts stored in
    ``Input_Parameters.per_input``.

    ``actual_opt_steps`` is read from ``restart.h5`` when available
    (VMC only).

    Args:
        work_dir (str):
            Path to the workflow working directory.

    Returns:
        Input_Parameters:
            Structured parameter data with per-input detail.
    """
    result = Input_Parameters()

    if not os.path.isdir(work_dir):
        logger.warning("parse_input_params: directory not found: %s", work_dir)
        return result

    # -- 1) restart.h5 -> actual_opt_steps (VMC only) --
    restart_path = os.path.join(work_dir, "restart.h5")
    if os.path.isfile(restart_path):
        try:
            import h5py

            with h5py.File(restart_path, "r") as f:
                if "rank_0/driver_config" in f:
                    dc_attrs = dict(f["rank_0/driver_config"].attrs)
                    i_opt = dc_attrs.get("i_opt")
                    if i_opt is not None:
                        result.actual_opt_steps = int(i_opt)
        except Exception as exc:
            logger.warning(
                "parse_input_params: cannot read restart.h5 in %s: %s",
                work_dir,
                exc,
            )

    # -- 2) workflow_state.toml -> [[jobs]] --
    state_path = os.path.join(work_dir, "workflow_state.toml")
    jobs: list = []
    if os.path.isfile(state_path):
        try:
            state = toml.load(state_path)
            jobs = state.get("jobs", [])
        except Exception:
            pass

    # -- 3) Per-input parameter extraction --
    defaults = _get_cli_defaults()

    for job_rec in jobs:
        input_name = job_rec.get("input_file", "")
        output_name = job_rec.get("output_file", "")
        entry: dict = {
            "input_file": input_name,
            "output_file": output_name,
        }

        toml_path = os.path.join(work_dir, input_name) if input_name else ""
        if toml_path and os.path.isfile(toml_path):
            try:
                raw = toml.load(toml_path)
            except Exception:
                raw = {}
        else:
            raw = {}

        # -- [control] section (merge defaults) --
        ctrl_defaults = {k: v for k, v in defaults.get("control", {}).items()}
        ctrl_user = raw.get("control", {})
        ctrl_merged = {**ctrl_defaults, **ctrl_user}
        entry["control"] = ctrl_merged

        job_type = ctrl_merged.get("job_type", "")
        entry["job_type"] = job_type if job_type else ""

        # -- job-type section (merge defaults) --
        if job_type and job_type in defaults:
            jt_defaults = {k: v for k, v in defaults[job_type].items()}
            jt_user = raw.get(job_type, {})
            jt_merged = {**jt_defaults, **jt_user}
            entry[job_type] = jt_merged
        elif job_type:
            # No defaults known -- just use raw values
            entry[job_type] = raw.get(job_type, {})

        result.per_input.append(entry)

    return result
