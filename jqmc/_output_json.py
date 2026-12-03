"""Machine-readable output of ``jqmc``: ``jqmc_output.jsonl`` (issue #1145).

Every log line whose values a program reads is a :class:`Line`: a template
whose fields are named as the values are recorded, together with the place in
the JSON where the values go. Calling a :class:`Line` with the raw
values returns the text to log (a :class:`Printed` string that carries the
values); the text is rendered from the values exactly as they are recorded, so
the JSON holds the full-precision number that the log prints rounded.

When the ``jqmc`` command line runs, :meth:`Session.attach` adds a filter to
the handler that prints the log of MPI rank 0. The filter records the values of
each :class:`Printed` record that handler prints, so a value is in the JSON if
and only if its line is printed at the run's verbosity. The file is written by
rank 0 only, once the run is identified (:meth:`Session.activate`); this holds
for single-twist and twist-averaged runs, with and without MPC.

With a per-rank verbosity (``mpi-low``, ``mpi-high``, ``mpi-devel``) each MPI
rank N prints its own log, ``log_jqmc_mpirank_N.log``, and writes its own file,
``jqmc_output_mpirank_N.jsonl`` (:meth:`Session.own`), from the handler of that
log; ``jqmc_output.jsonl`` is not written. :func:`output_filename` gives the
file of a run from its verbosity.

File format (one JSON object per line, each with a ``"record"`` key):

``run``
    Everything printed before the first optimization step (VMC) or before the
    sampling starts (MCMC, LRDMC; twist-averaged runs: before the twist driver
    samples): environment, input parameters, system, run metadata, optimizer.
``step``
    One VMC optimization step: everything printed from its
    ``Optimization step`` header up to the next header (or the end of the run).
    MCMC and LRDMC runs have no step records.
``end``
    Written at normal completion: the top-level fields set or changed after
    the run record, with their final values.
``error``
    Written instead of ``end`` when a Python exception stops the run: the same
    fields as ``end`` plus ``exception``, ``type`` and ``message``.

:func:`merge_run` turns the records of one run into one dictionary of its
fields.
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

import copy
import datetime
import json
import logging
import os
import string
from collections.abc import Callable
from typing import Any, NamedTuple

logger = logging.getLogger("jqmc").getChild(__name__)

#: Written in the working directory of a ``jqmc`` run (by MPI rank 0).
OUTPUT_FILENAME = "jqmc_output.jsonl"

#: Written instead by each MPI rank of a run with a per-rank verbosity, as its log ``log_jqmc_mpirank_{rank}.log``.
RANK_OUTPUT_FILENAME = "jqmc_output_mpirank_{rank}.jsonl"

#: The log each MPI rank of a run with a per-rank verbosity prints, instead of stdout.
RANK_LOG_FILENAME = "log_jqmc_mpirank_{rank}.log"

#: Glob patterns that match the file of every rank (the number of ranks is not in the names).
PER_RANK_OUTPUT_PATTERN = RANK_OUTPUT_FILENAME.format(rank="*")
PER_RANK_LOG_PATTERN = RANK_LOG_FILENAME.format(rank="*")

#: ``control.verbosity`` values with which every MPI rank prints its own log, and so writes its own file.
PER_RANK_VERBOSITIES = ("mpi-low", "mpi-high", "mpi-devel")

#: Job types whose runs write the file (issue #1145): single-twist and twist-averaged, with and without MPC.
JOB_TYPES = ("vmc", "mcmc", "lrdmc-bra", "lrdmc-tau")


def output_filename(verbosity: str, rank: int = 0) -> str:
    """The file that holds the records of MPI rank ``rank`` of a run with ``control.verbosity = verbosity``.

    ``jqmc_output_mpirank_{rank}.jsonl`` with a per-rank verbosity, otherwise
    ``jqmc_output.jsonl`` (written by rank 0 only). A reader takes the file of
    rank 0 for the results of a run, and chooses it from the run's verbosity,
    never from which files exist.
    """
    if verbosity in PER_RANK_VERBOSITIES:
        return RANK_OUTPUT_FILENAME.format(rank=rank)
    return OUTPUT_FILENAME


def rank_log_filename(rank: int) -> str:
    """The log that MPI rank ``rank`` prints with a per-rank verbosity: ``log_jqmc_mpirank_{rank}.log``."""
    return RANK_LOG_FILENAME.format(rank=rank)


# -- Values ---------------------------------------------------------------


def to_json(value: Any) -> Any:
    """``value`` as plain JSON types: numpy/JAX scalars and arrays become Python numbers and lists.

    A TOML date or time (``datetime.datetime``, ``datetime.date``, ``datetime.time``)
    becomes the string the log prints for it, ``str(value)``.

    Raises:
        TypeError: for a value that has no faithful JSON form.
    """
    if value is None or type(value) in (bool, str):
        return value
    if isinstance(value, (datetime.date, datetime.time)):
        return str(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if hasattr(value, "tolist"):
        return to_json(value.tolist())
    raise TypeError(f"{OUTPUT_FILENAME}: no JSON form for a value of type {type(value).__name__}.")


def shape_text(value: Any, _values: dict | None = None) -> str:
    """A shape (list of ints) as Python prints the tuple, e.g. ``(200,)`` or ``(6, 7)``."""
    return str(tuple(value))


def optional_shape_text(value: Any, _values: dict | None = None) -> str:
    return "None" if value is None else str(tuple(value))


def value_error_decimals(error: float, min_decimals: int = 3) -> int:
    """Decimals of a ``value +- error`` pair: at least two significant digits of the error."""
    import numpy as np

    decimals = min_decimals
    if np.isfinite(error) and error > 0.0:
        decimals = max(min_decimals, 1 - int(np.floor(np.log10(error))))
    return decimals


class Field:
    """How one recorded value is printed in its line.

    ``spec`` is a ``format`` spec. ``to_text(value, values)`` replaces it when
    the printed form is not ``format(value, spec)``; ``values`` are the other
    values of the line.
    """

    __slots__ = ("spec", "to_text")

    def __init__(self, spec: str = "", to_text: Callable | None = None):
        self.spec = spec
        self.to_text = to_text

    def text(self, value: Any, values: dict) -> str:
        if self.to_text is not None:
            return self.to_text(value, values)
        return format(value, self.spec)


class Target(NamedTuple):
    """Where the values of a :class:`Line` go.

    ``scope`` is ``"top"`` (the run/end records) or ``"step"`` (the open
    optimization step; dropped while no step is open). ``key`` is the path of
    the dict (or list) that receives the values: a string is a dict key,
    ``"{name}"`` takes the key from the value ``name``, and ``-1`` is the last
    element of a list (dropped when the list is empty). ``mode``:

    * ``set`` / ``first``: each field into the dict at ``key`` (``first`` keeps
      a value already recorded);
    * ``update``: as ``set``, but only into a dict that already exists;
    * ``entry`` / ``entry_first``: ``dict[name] = value`` from the fields ``name`` and ``value``;
    * ``append``: the fields as one dict appended to the list at ``key``;
    * ``append_value``: the single field's value appended to the list at ``key``;
    * ``append_text``: ``text(printed line)`` appended to the list at ``key``
      (``append_unique_text``: unless it is there already).

    ``jobs`` limits the target to runs of these job types (for a line that
    several job types print but whose values only some of them record, or
    record with another format).
    """

    scope: str
    key: tuple = ()
    mode: str = "set"
    fields: tuple | None = None
    constants: dict | None = None
    rename: dict | None = None
    text: Callable | None = None
    jobs: tuple | None = None


class Printed(str):
    """A log line (``str``) that carries the values it prints."""

    __slots__ = ("line", "values")

    def __new__(cls, text: str, line: Line, values: dict):
        obj = super().__new__(cls, text)
        obj.line = line
        obj.values = values
        return obj

    def __add__(self, other: str) -> Printed:
        return Printed(str(self) + other, self.line, self.values)

    def __radd__(self, other: str) -> Printed:
        return Printed(other + str(self), self.line, self.values)


class Line:
    """A log line whose values are recorded in ``jqmc_output.jsonl``.

    ``template`` is a ``str.format`` template with named fields; a field whose
    name starts with ``_`` is printed but not recorded. ``fields`` overrides the
    :class:`Field` of a template field; a name of ``fields`` that is not in the
    template is a recorded value printed only through the text of another field
    (the error of a ``value(error)`` pair). Other values passed that do not
    appear in the template fill ``"{name}"`` components of a target key.
    """

    def __init__(self, template: str, *targets: Target, fields: dict | None = None, opens_step: bool = False):
        self.template = template
        self.targets = targets
        self.opens_step = opens_step
        self._parts = list(string.Formatter().parse(template))
        self._fields: dict[str, Field] = {}
        for _, name, spec, conversion in self._parts:
            if name is None:
                continue
            if conversion or not name.isidentifier():
                raise ValueError(f"unsupported field {name!r} in {template!r}.")
            self._fields[name] = (fields or {}).get(name) or Field(spec)
        for name, field in (fields or {}).items():
            self._fields.setdefault(name, field)

    def _recorded(self, target: Target) -> list[str]:
        """The recorded fields of ``target``: its ``fields``, or every template field not starting with ``_``."""
        if target.fields is not None:
            return list(target.fields)
        return [n for n in self._fields if not n.startswith("_")]

    def __call__(self, **values: Any) -> Printed:
        values = {name: to_json(value) for name, value in values.items()}
        missing = set(self._fields) - set(values)
        if missing:
            raise TypeError(f"{self.template!r}: missing values {sorted(missing)}.")
        text = "".join(
            literal + ("" if name is None else self._fields[name].text(values[name], values))
            for literal, name, _, _ in self._parts
        )
        return Printed(text, self, values)


# -- Record layout (keys and defaults) --------------------------------------


def _environment() -> dict:
    return {
        "jqmc_version": None,
        "git_commit": None,
        "library_versions": {},
        "device_info": None,
        "process_count": None,
        "platform": None,
        "xla_flags": None,
        "jax_environment_variables": {},
        "execution_backend": None,
        "rust_threads": None,
        "precision_mode": None,
        "precision_zones": {},
        "started": None,
        "ended": None,
        "memory": [],
    }


def _system() -> dict:
    return {
        "pbc": None,
        "atoms": [],
        "ecp": None,
        "num_electron_up": None,
        "num_electron_dn": None,
        "occupied_mo_rows": None,
        "time_reversal": None,
        "num_mos": None,
        "num_aos": None,
        "num_primitive_aos": None,
        "mo_coefficients_shape": None,
        "jastrow_2b_param": None,
        "jastrow_2b_type": None,
        "jastrow_3b_matrix_shape": None,
        "mo_orthonormality": [],
        "initial_walker_shapes": {},
        "lattice_vectors": None,
        "ewald": {},
        "bspline": None,
        "ao_images": None,
        "jastrow_1b_param": None,
        "jastrow_3b_symmetric": None,
        "jastrow_dtn": None,
        "lambda_matrix": None,
        "tiled_orbitals": [],
    }


def _common() -> dict:
    return {
        "program_ended": False,
        "stopped_by_max_time": False,
        "stopped_by_stop_flag": False,
        "incomplete_twists": [],
        "warnings": [],
        "restart_checkpoint": None,
        "energy": None,
        "energy_error": None,
        "variance": None,
        "variance_error": None,
        "dE_mpc": None,
        "dE_mpc_error": None,
        "energy_mpc": None,
        "energy_mpc_error": None,
        "twist_average": None,
        "twist_dispatch": None,
        "mpc_setup": None,
        "num_mpi_processes": None,
        "num_walkers_per_process": None,
        "jax_backend": None,
        "jax_devices": None,
        "environment": _environment(),
        "input_parameters": {"input_file": None, "explicit": {}, "defaults": {}, "restored": {}},
        "system": _system(),
    }


def _vmc() -> dict:
    top = _common()
    top.update(
        {
            "opt_step_counter": None,
            "total_opt_steps": None,
            "dumped_hamiltonians": [],
            "total_opt_time_sec": None,
            "opt_timing_breakdown": {},
            "optimizer": {"name": None, "mode": None, "hyperparameters": {}},
        }
    )
    return top


def _vmc_step() -> dict:
    return {
        "step": None,
        "energy": None,
        "energy_error": None,
        "max_force": None,
        "max_force_error": None,
        "signal_to_noise_ratio": None,
        "avg_walker_weight": None,
        "acceptance_ratio": None,
        "total_time_sec": None,
        "precompilation_time_sec": None,
        "net_time_sec": None,
        "timing_breakdown": {},
        "num_variational_parameters": None,
        "num_optimization_coordinates": None,
        "num_variational_parameters_all_twists": None,
        "num_optimization_coordinates_all_twists": None,
        "twist_local_max_signal_to_noise": [],
        "dumped_hamiltonian": None,
        "num_mcmc_steps": None,
        "num_mcmc_warmup_steps": None,
        "num_mcmc_bin_blocks": None,
        "optimization_batch": None,
        "derivative_sources": [],
        "asr": {},
        "lm": {},
        "diagnostics": {},
        "top_coordinates": [],
        "blocks": [],
        "sr_solver_path": None,
        "theta": {},
        "parameter_updates": [],
        "optimizer": None,
        "memory": [],
    }


def _mcmc() -> dict:
    top = _common()
    top.update(
        {
            "mcmc_counter": None,
            "mcmc_counter_target": None,
            "acceptance_ratio": None,
            "avg_walker_weight": None,
            "total_time_sec": None,
            "precompilation_time_sec": None,
            "net_time_sec": None,
            "timing_breakdown": {},
            "atomic_forces": None,
            "stress_tensor": None,
            "pressure": None,
        }
    )
    return top


def _lrdmc() -> dict:
    top = _common()
    top.update(
        {
            "gfmc_counter": None,
            "gfmc_counter_target": None,
            "survived_walkers_ratio": None,
            "avg_num_projections": None,
            "e_scf_history": [],
            "total_time_sec": None,
            "precompilation_time_sec": None,
            "net_time_sec": None,
            "timing_breakdown": {},
            "atomic_forces": None,
            "stress_tensor": None,
            "pressure": None,
        }
    )
    return top


# ``None``: a run that failed before its job type was accepted (``Session.fail`` before ``Session.activate``).
_TOP_LAYOUT = {None: _common, "vmc": _vmc, "mcmc": _mcmc, "lrdmc-bra": _lrdmc, "lrdmc-tau": _lrdmc}
_STEP_LAYOUT = {"vmc": _vmc_step}

# Parts of the system summary that exist only when their first line is printed: ``(anchors, defaults)``.
_SYSTEM_GROUPS = {
    "bspline": (("grid",), {}),
    "ao_images": (("num_image_cells",), {"num_image_cells": None, "max_image_index": None, "truncation_tolerance": None}),
    "jastrow_dtn": (
        ("terms",),
        {
            "terms": {},
            "cusp": None,
            "C": None,
            "orders": {},
            "cutoffs": {},
            "cutoff_ratios": {},
            "cutoff_ratio_policy": None,
            "independent_coefficients": {},
        },
    ),
    "lambda_matrix": (
        ("shape", "paired_shape", "unpaired_shape"),
        {"shape": None, "paired_shape": None, "unpaired_shape": None, "symmetric": None},
    ),
}

# Top-level fields that exist only when one of their anchor lines is printed (otherwise ``None``):
# ``(anchors, defaults)``. ``mpc_setup`` is anchored on each of its lines: a rank that does not build the
# tables prints only the broadcast and total-time lines (issue #1145).
_TOP_GROUPS = {
    "twist_dispatch": (("num_twists",), {"num_twists": None, "hamiltonian_file": None, "bz_weight_sum": None}),
    "twist_average": (
        ("energy",),
        {
            "energy": None,
            "energy_error": None,
            "s_twist": None,
            "dE_mpc": None,
            "dE_mpc_error": None,
            "energy_mpc": None,
            "energy_mpc_error": None,
            "per_twist": [],
        },
    ),
    "mpc_setup": (
        ("broadcast_ranks", "cutoff", "steps", "total_time_sec"),
        {
            "broadcast_ranks": None,
            "cutoff": None,
            "grid": None,
            "n_max": None,
            "note": None,
            "steps": [],
            "total_time_sec": None,
        },
    ),
}

# Top-level fields whose dicts the run record holds; later changes are written per member.
_NESTED_TOP = ("environment", "input_parameters", "system")


def _merge(base: Any, raw: Any) -> Any:
    """``raw`` (recorded values) over ``base`` (defaults): dicts merge key by key, anything else replaces."""
    if isinstance(base, dict) and isinstance(raw, dict):
        merged = dict(base)
        for key, value in raw.items():
            merged[key] = _merge(base.get(key), value)
        return merged
    return copy.deepcopy(raw)


def _materialize_system(raw: dict) -> dict:
    system = _merge(_system(), {k: v for k, v in raw.items() if k not in _SYSTEM_GROUPS and k != "lattice_vectors"})
    for name, (anchors, defaults) in _SYSTEM_GROUPS.items():
        values = raw.get(name, {})
        system[name] = _merge(defaults, values) if any(a in values for a in anchors) else None
    vectors = raw.get("lattice_vectors", {})
    system["lattice_vectors"] = [vectors[n] for n in "ABC"] if all(n in vectors for n in "ABC") else None
    first_per_spin: dict = {}
    for entry in system["tiled_orbitals"]:
        first_per_spin.setdefault(entry["spin"], entry)
    system["tiled_orbitals"] = list(first_per_spin.values())
    return system


# -- Recording session ----------------------------------------------------


def _drop_incomplete_last_line(path: str) -> None:
    """Truncate ``path`` after its last newline when it does not end with one (issue #1145).

    Every record ends with a newline, so a file that does not end with one ends
    with a record cut off by a run killed while writing it; no reader uses that
    line. Removing it keeps the record appended next on a line of its own.
    """
    try:
        f = open(path, "rb+")  # noqa: SIM115
    except FileNotFoundError:
        return
    with f:
        end = f.seek(0, os.SEEK_END)
        if end == 0:
            return
        f.seek(end - 1)
        if f.read(1) == b"\n":
            return
        keep = 0
        while end > 0:
            start = max(end - 65536, 0)
            f.seek(start)
            newline = f.read(end - start).rfind(b"\n")
            if newline >= 0:
                keep = start + newline + 1
                break
            end = start
        f.truncate(keep)
    logger.warning(f"{path}: removed an incomplete last line left by a run that stopped while writing it.")


class Session:
    """The records of one ``jqmc`` run, written to :attr:`filename` once the run is activated.

    Only the session of a writer opens, writes or finishes its file; on a
    non-writer all calls are no-ops. The writer of ``jqmc_output.jsonl`` is MPI
    rank 0 (issue #1145); with a per-rank verbosity every rank is the writer of
    its own file (:meth:`own`). A failure after :meth:`begin` and before
    :meth:`activate` (an input error, for example) is written as a run with ``job_type``
    ``None`` and its ``error`` record.
    """

    def __init__(self, *, writer: bool) -> None:
        self.writer = writer
        self.filename = OUTPUT_FILENAME
        self.job_type: str | None = None
        self._begun = False
        self._restart: bool | None = None
        self._file = None
        self._top: dict = {}
        self._step: dict | None = None
        self._run_written = False
        self._dirty: dict[tuple, None] = {}
        self._closed = False
        self._handler: logging.Handler | None = None
        self._filter = _RecordFilter(self)

    # .. called by the handler ..

    def record(self, printed: Printed) -> None:
        """Record the values of one printed line."""
        if self._closed:
            return
        line = printed.line
        if line.opens_step:
            self._open_step()
        for target in line.targets:
            self._apply(target, line, printed)

    def _apply(self, target: Target, line: Line, printed: Printed) -> None:
        if target.jobs is not None and self.job_type not in target.jobs:
            return
        values = dict(printed.values)
        if target.scope == "step":
            if self._step is None:
                return
            root = self._step
        elif target.scope == "top":
            root = self._top
        else:
            raise ValueError(f"unknown scope {target.scope!r}.")
        recorded = {(target.rename or {}).get(n, n): values[n] for n in line._recorded(target) if n in values}
        recorded.update(target.constants or {})
        key: list = []
        for component in target.key:
            if isinstance(component, str) and component.startswith("{"):
                name = component[1:-1]
                component = str(values[name])
                recorded.pop(name, None)
            key.append(component)
        list_mode = target.mode.startswith("append")
        container = _walk(root, key, create=target.mode != "update", last_is_list=list_mode)
        if container is None:
            return
        mode = target.mode
        if mode in ("set", "update"):
            container.update(recorded)
            names = list(recorded)
        elif mode == "first":
            names = [n for n, v in recorded.items() if container.get(n) is None]
            container.update({n: recorded[n] for n in names})
        elif mode in ("entry", "entry_first"):
            names = [recorded["name"]]
            if mode == "entry" or names[0] not in container:
                container[recorded["name"]] = recorded["value"]
        elif mode == "append":
            container.append(recorded)
            names = []
        elif mode == "append_value":
            (value,) = recorded.values()
            container.append(value)
            names = []
        elif mode in ("append_text", "append_unique_text"):
            text = target.text(str(printed)) if target.text else str(printed).strip()
            if mode == "append_text" or text not in container:
                container.append(text)
            names = []
        else:
            raise ValueError(f"unknown mode {mode!r}.")
        if target.scope == "top" and self._run_written:
            # A list changed at ``key``; a dict changed at the names recorded into it (none for a ``first``
            # line whose values are all recorded already, as when a twist-averaged VMC run prints the
            # optimization timing after each of its chunks).
            for path in [tuple(key)] if list_mode else [tuple(key) + (n,) for n in names]:
                path = tuple(k for k in path if not isinstance(k, int))
                self._dirty[path[:2] if path[0] in _NESTED_TOP else path[:1]] = None

    def _open_step(self) -> None:
        if self.job_type is None:
            return
        if not self._run_written:
            self._write_run()
        self._flush_step()
        self._step = {}

    # .. called by the CLI ..

    def attach(self, handler: logging.Handler) -> None:
        """Record the values of the :class:`Printed` lines that ``handler`` prints."""
        handler.addFilter(self._filter)
        self._handler = handler

    def detach(self) -> None:
        if self._handler is not None:
            self._handler.removeFilter(self._filter)
            self._handler = None
        if self._file is not None and not self._file.closed:
            self._file.close()

    def own(self, filename: str) -> None:
        """Make this session the writer of ``filename``: the file of one MPI rank with a per-rank verbosity.

        Raises:
            RuntimeError: when the run is activated already.
        """
        if self.job_type is not None or self._file is not None:
            raise RuntimeError(f"{self.filename}: the file cannot change after the run is activated.")
        self.writer = True
        self.filename = filename

    def begin(self) -> None:
        """The arguments are accepted: from now on a failure before :meth:`activate` writes its records."""
        self._begun = True

    def set_restart(self, restart: bool) -> None:
        """``control.restart`` as read: a failure before :meth:`activate` truncates the file when false.

        Until it is set such a failure appends, so that a failure that prevented
        reading the input never destroys the records of earlier runs.
        """
        self._restart = restart

    def activate(self, job_type: str, *, restart: bool) -> None:
        """Start writing: ``restart = false`` truncates the file now, ``restart = true`` appends from the first record."""
        if job_type not in JOB_TYPES:
            raise ValueError(f"{self.filename} is not written for job_type = {job_type!r}.")
        if not self.writer:
            return
        self.job_type = job_type
        if not restart:
            self._file = open(self.filename, "w", encoding="utf-8")  # noqa: SIM115

    def write_run(self) -> None:
        """Write the ``run`` record now, with everything recorded so far (MCMC and LRDMC: before sampling).

        Later values go into the ``end`` (or ``error``) record. Does nothing
        when the run is not written or its ``run`` record is written already.
        """
        if self.job_type is not None and not self._closed and not self._run_written:
            self._write_run()

    def finish(self) -> None:
        """Write the records of a run that completed normally."""
        self._finish({"record": "end"})

    def fail(self, exc: BaseException) -> None:
        """Write the records of a run stopped by ``exc``."""
        message = str(exc)
        name = type(exc).__name__
        self._finish(
            {
                "record": "error",
                "exception": f"{name}: {message}" if message else name,
                "type": name,
                "message": message,
            }
        )

    def _finish(self, record: dict) -> None:
        if self._closed:
            return
        self._closed = True
        if self.job_type is None:
            if record["record"] == "error" and self.writer and self._begun:
                self._write_input_error(record)
            return
        if not self._run_written:
            self._write_run()
        self._flush_step()
        top = self._materialize()
        for path in self._dirty:
            target = record
            for k in path[:-1]:
                target = target.setdefault(k, {})
            value = top
            for k in path:
                value = value[k]
            target[path[-1]] = value
        self._write(record)
        self._file.close()

    def _materialize(self) -> dict:
        raw = {k: v for k, v in self._top.items() if k != "system"}
        top = _merge(_TOP_LAYOUT[self.job_type](), raw)
        for name, (anchors, defaults) in _TOP_GROUPS.items():
            values = raw.get(name, {})
            top[name] = _merge(defaults, values) if any(a in values for a in anchors) else None
        top["system"] = _materialize_system(self._top.get("system", {}))
        return top

    def _write_run(self) -> None:
        self._write({"record": "run", "job_type": self.job_type, **self._materialize()})
        self._run_written = True

    def _flush_step(self) -> None:
        if self._step is not None:
            self._write({"record": "step", **_merge(_STEP_LAYOUT[self.job_type](), self._step)})
            self._step = None

    def _write(self, record: dict) -> None:
        if self._file is None:
            _drop_incomplete_last_line(self.filename)
            self._file = open(self.filename, "a", encoding="utf-8")  # noqa: SIM115
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._file.flush()

    def _write_input_error(self, record: dict) -> None:
        """A run stopped before :meth:`activate`: its run record (``job_type`` ``None``) and ``record``."""
        if self._restart is False:
            self._file = open(self.filename, "w", encoding="utf-8")  # noqa: SIM115
        self._write_run()
        self._write(record)
        self._file.close()


def _walk(root: dict, key: list, *, create: bool, last_is_list: bool):
    """The container at ``key``, created as needed when ``create``; ``None`` when it cannot be reached."""
    container: Any = root
    for index, component in enumerate(key):
        last = index == len(key) - 1
        if component == -1:
            if not isinstance(container, list) or not container:
                return None
            container = container[-1]
            continue
        value = container.get(component)
        if value is None:
            if not create or (not last and key[index + 1] == -1):
                return None
            value = [] if (last and last_is_list) else {}
            container[component] = value
        container = value
    return container


class _RecordFilter(logging.Filter):
    """Records the values of every :class:`Printed` record its handler prints; never blocks a record."""

    def __init__(self, session: Session):
        super().__init__()
        self.session = session

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, Printed):
            self.session.record(record.msg)
        return True


# -- Reading ------------------------------------------------------------------


def read_runs(path: str) -> list[list[dict]]:
    """The records of ``path``, one list per run (each run starts with its ``run`` record).

    A record is a line ending with a newline, as the writer ends every record.
    A last line without one is the incomplete record of a run killed while
    writing it, and is ignored: that run has no ``end`` record, so it did not
    finish. Every other line must be a record.
    """
    runs: list[list[dict]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break
            record = json.loads(line)
            if record["record"] == "run":
                runs.append([])
            if not runs:
                raise ValueError(f"{path}: the first record is {record['record']!r}, not 'run'.")
            runs[-1].append(record)
    return runs


def merge_run(records: list[dict]) -> dict:
    """The fields of one run: the run record updated with the end (or error) record, and ``steps`` (VMC)."""
    result: dict = {}
    steps = []
    for record in records:
        kind = record["record"]
        fields = {k: v for k, v in record.items() if k != "record"}
        if kind == "step":
            steps.append(fields)
        elif kind == "error":
            for name in ("exception", "type", "message"):
                fields.pop(name)
            result = _merge(result, fields)
        else:
            result = _merge(result, fields)
    if result.get("job_type") in _STEP_LAYOUT:
        result["steps"] = steps
    return result


# -- The lines ----------------------------------------------------------------
#
# Grouped by the part of the output they belong to. The templates are the log
# text; changing one changes the printed line.

_ENV = ("environment",)
_SYS = ("system",)


def _strip_asr_prefix(text: str) -> str:
    return text.strip()[len("aSR: ") :]


def _asr_note(text: str) -> str:
    note = _strip_asr_prefix(text)
    return note[:-1] if note.endswith(".") else note


def _max_force_text(value: float, values: dict) -> str:
    return format(value, f".{value_error_decimals(values['max_force_error'])}f")


def _vector_text(value: list, _values: dict) -> str:
    import numpy as np

    return str(np.asarray(value, dtype=np.float64))


_MAX_FORCE = Field(to_text=_max_force_text)
_SHAPE = Field(to_text=shape_text)

# Header and environment.
PROGRAM_STARTS = Line("Program starts {started}", Target("top", _ENV))
PROGRAM_ENDS = Line("Program ends {ended}", Target("top", _ENV), Target("top", fields=(), constants={"program_ended": True}))
BUILD_VERSION = Line("version = {jqmc_version}", Target("top", _ENV))
BUILD_GIT_COMMIT = Line("git commit = {git_commit}", Target("top", _ENV))
JAX_DISTRIBUTED_SKIPPED = Line(
    "Running on CPUs or single GPU. JAX distributed initialization is skipped.",
    Target("top", mode="first", constants={"jax_backend": "cpu"}),
)
JAX_GLOBAL_DEVICES = Line(
    "{jax_devices}", Target("top"), fields={"jax_devices": Field(to_text=lambda v, _: "[" + ", ".join(v) + "]")}
)
# ``jax.print_environment_info`` (verbosity = "high"): its text is printed as JAX formats it,
# and the value of each line is the text after its label.
JAX_ENVIRONMENT = Line(
    "{_text}",
    Target(
        "top",
        _ENV,
        fields=("library_versions", "device_info", "process_count", "platform", "xla_flags", "jax_environment_variables"),
    ),
)
INPUT_FILE = Line("Input file = {input_file}", Target("top", ("input_parameters",)))
INPUT_SECTION = Line("**section:{section}**", Target("top", ("input_parameters", "explicit", "{section}")))
INPUT_ITEM = Line("  {name}={value}", Target("top", ("input_parameters", "explicit", "{section}"), "entry"))
DEFAULT_VALUE = Line("The default value of {name} = {value}.", Target("top", ("input_parameters", "defaults"), "entry"))
RESTORED_VALUE = Line(
    "The value of {name} = {value} (restored from the checkpoint).",
    Target("top", ("input_parameters", "restored"), "entry"),
)
RESTORED_NONSCALAR = Line(
    "[{_section}] {name} is restored from the checkpoint.",
    Target("top", ("input_parameters", "restored"), "entry", constants={"value": None}),
)
JAX_BACKEND = Line("JAX backend = {jax_backend}.", Target("top"))
EXECUTION_BACKEND = Line("Execution backend = {execution_backend}.", Target("top", _ENV))
RUST_THREADS = Line("Rust rayon threads = {rust_threads} (per MPI rank).", Target("top", _ENV))
MPI_PROCESSES = Line("The number of MPI process = {num_mpi_processes}.", Target("top"))
WALKERS_PER_PROCESS = Line("The number of walkers assigned for each MPI process = {num_walkers_per_process}.", Target("top"))
PRECISION = Line("Precision: {precision_mode}", Target("top", _ENV))
PRECISION_ZONE = Line("  {name}: {value}", Target("top", ("environment", "precision_zones"), "entry"))
MEMORY = Line(
    "[memory] stage={stage}, RSS_peak_max={rss_peak_max_gb:.2f} GB",
    Target("top", ("environment", "memory"), "append"),
    Target("step", ("memory",), "append"),
)
MEMORY_WITH_DEVICE = Line(
    "[memory] stage={stage}, RSS_peak_max={rss_peak_max_gb:.2f} GB, JAX_peak_max={jax_peak_max_gb:.2f} GB",
    Target("top", ("environment", "memory"), "append"),
    Target("step", ("memory",), "append"),
)

# Run outcome.
RESTART_CHECKPOINT = Line("Dump restart checkpoint file(s) to {restart_checkpoint}.", Target("top"))
OPT_STOP_MAX_TIME = Line(
    "Stopping... max_time = {_max_time} sec. exceeds.", Target("top", constants={"stopped_by_max_time": True})
)
MCMC_STOP_MAX_TIME = Line(
    "  Stopping... max_time = {_max_time} sec. exceeds.", Target("top", constants={"stopped_by_max_time": True})
)
OPT_STOP_FLAG = Line("Stopping... stop_flag in {_file} is true.", Target("top", constants={"stopped_by_stop_flag": True}))
MCMC_STOP_FLAG = Line("  Stopping... stop_flag in {_file} is true.", Target("top", constants={"stopped_by_stop_flag": True}))
WARNING_MCMC_COUNTER = Line(
    "mcmc_counter should be larger than num_mcmc_warmup_steps", Target("top", ("warnings",), "append_unique_text")
)

# System (the Hamiltonian summary; the first summary printed wins).
PBC_FLAG = Line("  PBC flag = {pbc}", Target("top", _SYS, "first"))
LATTICE_VECTOR = Line(
    "  vec {name} = {value} Bohr",
    Target("top", ("system", "lattice_vectors"), "entry_first"),
    fields={"value": Field(to_text=_vector_text)},
)
ATOM = Line(
    "  {element:s}, {label:s}, {Z:.1f}, {position}",
    Target("top", ("system", "atoms"), "append"),
    fields={"position": Field(to_text=lambda p, _: f"{p[0]:.8f}, {p[1]:.8f}, {p[2]:.8f}")},
)
ECP_FLAG = Line("  ecp_flag = {ecp}", Target("top", _SYS, "first"))
EWALD_ETA = Line("  eta = {eta:.6f} Bohr^-1", Target("top", ("system", "ewald"), "first"))
EWALD_R_REAL_CUT = Line("  r_real_cut = {r_real_cut:.4f} Bohr", Target("top", ("system", "ewald"), "first"))
EWALD_G_MAX = Line("  g_max = {g_max:.4f} Bohr^-1", Target("top", ("system", "ewald"), "first"))
EWALD_N_REAL_IMAGES = Line("  N_real_images = {N_real_images}", Target("top", ("system", "ewald"), "first"))
EWALD_N_G = Line("  N_g = {N_g}", Target("top", ("system", "ewald"), "first"))
EWALD_II_ENERGY = Line("  ii_energy = {ii_energy:.10f} Ha", Target("top", ("system", "ewald"), "first"))
OCCUPIED_MO_ROWS = Line(
    "  occupied MO rows (up, dn) = {occupied_mo_rows}",
    Target("top", _SYS, "first"),
    fields={"occupied_mo_rows": _SHAPE},
)
NUM_ELECTRON_UP = Line("  num_electron_up = {num_electron_up}", Target("top", _SYS))
NUM_ELECTRON_DN = Line("  num_electron_dn = {num_electron_dn}", Target("top", _SYS))
TIME_REVERSAL = Line("  time_reversal = {time_reversal}", Target("top", _SYS, "first"))
NUM_MOS = Line("  Number of MOs = {num_mos}", Target("top", _SYS, "first"))
MO_COEFFICIENTS_SHAPE = Line(
    "  dim. of MOs coeff = {mo_coefficients_shape}", Target("top", _SYS, "first"), fields={"mo_coefficients_shape": _SHAPE}
)
NUM_AOS = Line("  Number of AOs = {num_aos}", Target("top", _SYS, "first"))
NUM_COMPLEX_PW_AOS = Line("  Number of AOs (complex plane waves) = {num_aos}", Target("top", _SYS, "first"))
NUM_PRIMITIVE_AOS = Line("  Number of primitive AOs = {num_primitive_aos}", Target("top", _SYS, "first"))
AO_IMAGE_CELLS = Line("  Number of lattice image cells = {num_image_cells}", Target("top", ("system", "ao_images"), "first"))
AO_IMAGE_INDEX = Line(
    "  max |n_a|, |n_b|, |n_c| over image indices = {max_image_index}", Target("top", ("system", "ao_images"), "first")
)
AO_IMAGE_TOLERANCE = Line(
    "  image truncation tolerance = {truncation_tolerance:.3e}", Target("top", ("system", "ao_images"), "first")
)
BSPLINE_GRID = Line(
    "  spline grid shape (N0, N1, N2) = {grid}", Target("top", ("system", "bspline"), "first"), fields={"grid": _SHAPE}
)
BSPLINE_ORDER = Line("  spline order (degree) = {order}", Target("top", ("system", "bspline"), "first"))
BSPLINE_CONTROL_POINTS = Line(
    "  control points per AO = {control_points_per_ao}", Target("top", ("system", "bspline"), "first")
)
BSPLINE_TOTAL_COEFFICIENTS = Line(
    "  total stored coefficients (num_ao * cp_per_ao) = {total_coefficients}",
    Target("top", ("system", "bspline"), "first"),
)
COMPLEX_PATH = Line("  complex (k != 0) path = {complex_path}", Target("top", ("system", "bspline"), "first"))
JASTROW_1B_PARAM = Line("  Jastrow 1b param = {jastrow_1b_param}", Target("top", _SYS, "first"))
JASTROW_2B_PARAM = Line("  Jastrow 2b param = {jastrow_2b_param}", Target("top", _SYS, "first"))
JASTROW_2B_TYPE = Line("  2b Jastrow functional form is the {jastrow_2b_type} type.", Target("top", _SYS, "first"))
JASTROW_3B_SHAPE = Line(
    "  dim. of jastrow_3b_matrix = {jastrow_3b_matrix_shape}",
    Target("top", _SYS, "first"),
    fields={"jastrow_3b_matrix_shape": _SHAPE},
)
JASTROW_3B_SYMMETRIC = Line(
    "  j3 part of the jastrow_3b_matrix is symmetric? = {jastrow_3b_symmetric}", Target("top", _SYS, "first")
)
_DTN = ("system", "jastrow_dtn")
JASTROW_DTN_TERMS = Line(
    "  terms: use_u={use_u}, use_chi={use_chi}, use_f={use_f}; {cusp}; C={C}",
    Target("top", (*_DTN, "terms"), "first", fields=("use_u", "use_chi", "use_f")),
    Target("top", _DTN, "first", fields=("cusp", "C")),
)
JASTROW_DTN_ORDERS = Line(
    "  orders: N_u={N_u}, N_chi={N_chi}, N_eN={N_eN}, N_ee={N_ee}", Target("top", (*_DTN, "orders"), "first")
)
JASTROW_DTN_CUTOFFS = Line("  cutoffs: L_u={L_u:.4f}, L_chi={L_chi}, L_f={L_f}", Target("top", (*_DTN, "cutoffs"), "first"))
JASTROW_DTN_CUTOFF_RATIOS = Line(
    "  cutoff ratios: u={u:.4f}, chi={chi}, f={f} ({cutoff_ratio_policy})",
    Target("top", (*_DTN, "cutoff_ratios"), "first", fields=("u", "chi", "f")),
    Target("top", _DTN, "first", fields=("cutoff_ratio_policy",)),
)
JASTROW_DTN_COEFFICIENTS = Line(
    "  indep coefs: alpha={alpha}, beta={beta}, gamma={gamma}",
    Target("top", (*_DTN, "independent_coefficients"), "first"),
    fields={"alpha": _SHAPE, "beta": _SHAPE, "gamma": _SHAPE},
)
_LAMBDA = ("system", "lambda_matrix")
LAMBDA_SHAPE = Line("  dim. of lambda_matrix = {shape}", Target("top", _LAMBDA, "first"), fields={"shape": _SHAPE})
LAMBDA_SYMMETRIC = Line("  lambda_matrix is symmetric? = {symmetric}", Target("top", _LAMBDA, "first"))
LAMBDA_PAIRED_SHAPE = Line(
    "  lambda_matrix_paired.shape = {paired_shape}", Target("top", _LAMBDA, "first"), fields={"paired_shape": _SHAPE}
)
LAMBDA_UNPAIRED_SHAPE = Line(
    "  lambda_matrix_unpaired.shape = {unpaired_shape}", Target("top", _LAMBDA, "first"), fields={"unpaired_shape": _SHAPE}
)
_TILED = ("system", "tiled_orbitals")
TILED_SPIN = Line(
    "  spin={spin}, supertwist={supertwist}, tiling={tiling}",
    Target("top", _TILED, "append"),
    fields={
        "supertwist": Field(to_text=shape_text),
        "tiling": Field(to_text=lambda v, _: str(tuple(tuple(row) for row in v))),
    },
)
TILED_BLOCKS = Line(
    "  primitive k blocks={num_k_blocks}, occupied orbitals={num_occupied_orbitals}", Target("top", (*_TILED, -1))
)
TILED_BASIS_SIZES = Line(
    "  local basis sizes={local_basis_sizes}", Target("top", (*_TILED, -1)), fields={"local_basis_sizes": _SHAPE}
)
TILED_OFFSETS = Line(
    "  orbital offsets={orbital_offsets}, normalization={normalization}",
    Target("top", (*_TILED, -1)),
    fields={"orbital_offsets": _SHAPE},
)
MO_ORTHONORMALITY = Line(
    "MO orthonormality ({data} spin-{spin}): max|M_ii - 1| = {max_diag_deviation:.3e}, "
    "max_(i!=j) |M_ij|/sqrt(M_ii M_jj) = {max_offdiag:.3e}.",
    Target("top", ("system", "mo_orthonormality"), "append"),
)
INITIAL_WALKER_SHAPE = Line(
    "  initial r_{name}_carts.shape = {value}",
    Target("top", ("system", "initial_walker_shapes"), "entry"),
    fields={"value": _SHAPE},
)

# VMC optimization: once per run.
OPTIMIZER_NAME = Line("The chosen optimizer is '{name}'.", Target("top", ("optimizer",)))
OPTIMIZER_MODE = Line("  {mode}", Target("top", ("optimizer",)))
OPTIMIZER_HYPERPARAMETERS = Line(
    "  Hyperparameters: {hyperparameters}",
    Target("top", ("optimizer",)),
    fields={"hyperparameters": Field(to_text=lambda d, _: ", ".join(f"{k}={v}" for k, v in sorted(d.items())))},
)
DUMPED_HAMILTONIAN = Line(
    "Hamiltonian data is dumped as an HDF5 file: {dumped_hamiltonian}.",
    Target("step"),
    Target("top", ("dumped_hamiltonians",), "append_value"),
)
TOTAL_OPT_TIME = Line(
    "Total elapsed time for optimization {_steps} steps. = {total_opt_time_sec:.6f} sec.", Target("top", mode="first")
)
_OPT_TIMING = Target("top", ("opt_timing_breakdown",), "first")
OPT_TIME_SAMPLING = Line("  Time for sampling = {sampling:.6f} sec.", _OPT_TIMING)
OPT_TIME_GET_E = Line("  Time for computing E = {get_E:.6f} sec.", _OPT_TIMING)
OPT_TIME_GET_GF = Line("  Time for computing generalized forces (gF) = {get_gF:.6f} sec.", _OPT_TIMING)
OPT_TIME_OPTIMIZER = Line("  Time for optimizer ({_method}) = {optimizer:.6f} sec.", _OPT_TIMING)
OPT_TIME_PARAM_UPDATE = Line("  Time for parameter update = {param_update:.6f} sec.", _OPT_TIMING)
OPT_TIME_MPI_BARRIER = Line("  Time for MPI barrier = {mpi_barrier:.6f} sec.", _OPT_TIMING)
OPT_TIME_MISC = Line("  Time for misc. (others) = {misc:.6f} sec.", _OPT_TIMING)

# VMC optimization: every step.
OPT_STEP = Line(
    "Optimization step = {step}/{total_opt_steps}.",
    Target("step", fields=("step",)),
    Target("top", rename={"step": "opt_step_counter"}),
    opens_step=True,
)
SAMPLING_STEPS = Line("Sampling steps this iteration = {num_mcmc_steps}.", Target("step"))
WARMUP_STEPS = Line("Warmup steps = {num_mcmc_warmup_steps}.", Target("step"))
BIN_BLOCKS = Line("Bin blocks = {num_mcmc_bin_blocks}.", Target("step"))
# The MCMC sampler prints these lines in VMC (into the open step) and in MCMC runs (into the top level).
_MCMC_JOB = ("mcmc",)
_MCMC_RESULT = Target("top", jobs=_MCMC_JOB)
MCMC_TOTAL_TIME = Line("Total elapsed time for MCMC {_steps} steps. = {total_time_sec:.2f} sec.", Target("step"), _MCMC_RESULT)
MCMC_PRECOMPILATION_TIME = Line(
    "Pre-compilation time for MCMC = {precompilation_time_sec:.2f} sec.", Target("step"), _MCMC_RESULT
)
MCMC_NET_TIME = Line("Net total time for MCMC = {net_time_sec:.2f} sec.", Target("step"), _MCMC_RESULT)
_MCMC_TIMING = (Target("step", ("timing_breakdown",)), Target("top", ("timing_breakdown",), jobs=_MCMC_JOB))
MCMC_TIME_UPDATE = Line("  Time for MCMC update = {mcmc_update:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_E_L = Line("  Time for computing e_L = {e_L:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_DE_L_DR = Line("  Time for computing de_L/dR and de_L/dr = {de_L_dR_dr:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_DLN_PSI_DR = Line("  Time for computing dln_Psi/dR and dln_Psi/dr = {dln_Psi_dR_dr:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_DLN_PSI_DC = Line("  Time for computing dln_Psi/dc = {dln_Psi_dc:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_DE_L_DC = Line("  Time for computing de_L/dc = {de_L_dc:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_STRESS = Line("  Time for computing de_L/deps and dln_Psi/deps = {stress:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_MPI_BARRIER = Line("  Time for MPI barrier after MCMC update = {mpi_barrier:.2f} msec.", *_MCMC_TIMING)
MCMC_TIME_MISC = Line("  Time for misc. (others) = {misc:.2f} msec.", *_MCMC_TIMING)
AVG_WALKER_WEIGHT = Line(
    "Average of walker weights is {avg_walker_weight:.3f}. Ideal is ~ 0.800. Adjust epsilon_AS.",
    Target("step"),
    _MCMC_RESULT,
)
ACCEPTANCE_RATIO = Line(
    "Acceptance ratio is {acceptance_ratio} %.  Ideal is ~ 50.00%. Adjust Dt.",
    Target("step"),
    _MCMC_RESULT,
    # Printed in percent, recorded as a fraction.
    fields={"acceptance_ratio": Field(to_text=lambda v, _: format(v * 100, ".2f"))},
)
ENERGY = Line("E = {energy:.5f} +- {energy_error:.5f} Ha", Target("step"))
NUM_VARIATIONAL_PARAMETERS = Line("Number of variational parameters = {num_variational_parameters}.", Target("step"))
NUM_OPTIMIZATION_COORDINATES = Line("Number of real optimization coordinates = {num_optimization_coordinates}.", Target("step"))
MAX_FORCE = Line(
    "Max generalized force = {max_force} +- {max_force_error} Ha/a.u.",
    Target("step"),
    fields={
        "max_force": _MAX_FORCE,
        "max_force_error": Field(to_text=lambda v, _: format(v, f".{value_error_decimals(v)}f")),
    },
)
MAX_SIGNAL_TO_NOISE = Line("Max generalized force signal-to-noise = {signal_to_noise_ratio:.3f}.", Target("step"))
SR_SOLVER_PATH = Line(
    "SR solver path: regime={regime}, method={method}, backend={backend}", Target("step", ("sr_solver_path",))
)
THETA_SIZE = Line("theta.size = {size}.", Target("step", ("theta",)))
THETA_NONZERO = Line("np.count_nonzero(theta) = {nonzero}.", Target("step", ("theta",)))
THETA_RANGE = Line("max. and min. of |theta| are {max_abs} and {min_abs}.", Target("step", ("theta",)))
PARAMETER_UPDATE = Line(
    "  [{method} update] - block={block} size={size}  ||delta_p||={delta_p_norm:.3e}  "
    "max|delta_p|={max_abs_delta_p:.3e}  max|applied update|={max_abs_applied_update:.3e}",
    Target("step", ("parameter_updates",), "append"),
)
PARAMETER_NO_UPDATE = Line(
    "  [{method} update] - block={block} size={size}  theta=ALL ZERO (no update)",
    Target(
        "step",
        ("parameter_updates",),
        "append",
        constants={"delta_p_norm": 0.0, "max_abs_delta_p": 0.0, "max_abs_applied_update": 0.0},
    ),
)
UPDATING_PARAMETERS = Line("Updating parameters with optimizer '{optimizer}'.", Target("step"))

# Optimizer details of a step (most at verbosity = "high").
OPTIMIZATION_BATCH = Line(
    "Optimization batch: route={route}, local samples={local_samples}, sampler ranks={sampler_ranks}, "
    "real coordinates={real_coordinates}, storage parameters={storage_parameters}.",
    Target("step", ("optimization_batch",)),
)
DERIVATIVE_SOURCE = Line(
    "  Derivative source {block}: O shape={O_shape}, D shape={D_shape}, policy={policy}, tangent={tangent}.",
    Target("step", ("derivative_sources",), "append"),
    fields={"O_shape": _SHAPE, "D_shape": Field(to_text=optional_shape_text)},
)
_ASR = ("asr",)
ASR_GAMMAS = Line("aSR: gamma+ = {gamma_plus:.6f}, gamma- = {gamma_minus:.6f}.", Target("step", _ASR))
ASR_SELECTED = Line("aSR: selected gamma{selected_root} = {selected_gamma:.6f} ({selection_rule}).", Target("step", _ASR))
ASR_FINAL_GAMMA = Line("aSR: final gamma = {final_gamma:.6f}.", Target("step", _ASR))
ASR_NOTE_DESCENT = Line(
    "aSR: selected root is in the steepest-descent direction.", Target("step", (*_ASR, "notes"), "append_text", text=_asr_note)
)
ASR_NOTE_NEGATIVE = Line(
    "aSR: selected root is NEGATIVE (anti-SR direction): the non-symmetric "
    "model detects the covariance direction to be uphill; stepping backward.",
    Target("step", (*_ASR, "notes"), "append_text", text=_asr_note),
)
_FALLBACKS = (*_ASR, "fallbacks")
ASR_FALLBACK_ROOT = Line(
    "aSR: selected root is not finite/nonzero (gamma={root_gamma:.6f}); falling back to plain SR (gamma={gamma:.6f}).",
    Target("step", _FALLBACKS, "append", constants={"reason": "root_not_finite_or_zero"}),
    Target("step", (*_ASR, "notes"), "append_text", text=lambda t: _strip_asr_prefix(t).rstrip(".")),
)
ASR_FALLBACK_GAMMA_MAX = Line(
    "aSR: selected reference-connected root gamma={root_gamma:.6f} exceeds |gamma_max|={gamma_max:.6f}; "
    "falling back to plain SR with the model's sign (gamma={gamma:.6f}).",
    Target("step", _FALLBACKS, "append", constants={"reason": "root_exceeds_gamma_max"}),
)
ASR_FALLBACK_NEGATIVE_METRIC = Line(
    "aSR: centered metric contraction S_2={S_2:.6e} is negative; falling back to plain SR (gamma={gamma:.6f}).",
    Target("step", _FALLBACKS, "append", constants={"reason": "negative_centered_metric"}),
)
ASR_FALLBACK_DEGENERATE = Line(
    "aSR: denom = -2*H_1*S_2 ~ 0 (H_1={H_1:.3e}, S_2={S_2:.3e}); no meaningful optimization direction. Returning gamma = 0.",
    Target("step", _FALLBACKS, "append", constants={"reason": "degenerate_denominator", "gamma": 0.0}),
)
ASR_FALLBACK_INVALID_DENOMINATOR = Line(
    "aSR: selected gamma produced an invalid model denominator; using gamma = 0.",
    Target("step", _FALLBACKS, "append", constants={"reason": "invalid_model_denominator", "gamma": 0.0}),
)
ASR_CLIPPED_DISCRIMINANT = Line(
    "aSR: discriminant is negative ({clipped_discriminant:.3e}); setting it to zero.", Target("step", _ASR)
)
ASR_DECISION = Line("  aSR decision: scale={scale:.6e}, model_fallback={model_fallback}.", Target("step", _ASR))
DIAGNOSTICS_COORDINATES = Line(
    "  Coordinates: real={real}, storage={storage}, active={active}, frozen={frozen} in {atomic_groups} atomic group(s).",
    Target("step", ("diagnostics", "coordinates")),
)
DIAGNOSTICS_METRIC = Line(
    "  SR metric diagonal: all[min={all_min:.6e}, max={all_max:.6e}], active[min={active_min:.6e}, max={active_max:.6e}].",
    Target("step", ("diagnostics", "metric_diagonal")),
)
DIAGNOSTICS_SR_SOLVE = Line(
    "  SR solve: regime={regime}, method={method}, iterations={iterations}, residual={residual:.6e}, "
    "tolerance={tolerance:.6e}, converged={converged}.",
    Target("step", ("diagnostics", "sr_solve")),
)
DIAGNOSTICS_SR_DIRECTION = Line(
    "  SR direction: ||q_SR||={norm:.6e}, max|q_SR|={max_abs:.6e}.", Target("step", ("diagnostics", "sr_direction"))
)
TOP_COORDINATE = Line(
    "    {coordinate}: force={force:+.6e} +- {force_error:.6e}, signal-to-noise={signal_to_noise:.6e}, "
    "metric_diag={metric_diag:.6e}.",
    Target("step", ("top_coordinates",), "append"),
)
_LM = ("lm",)
LM_CONDITIONING_INPUT = Line(
    "  LM conditioning input: coordinates={coordinates}, cutoff={cutoff:.6e}, diag[min={diag_min:.6e}, max={diag_max:.6e}].",
    Target("step", (*_LM, "conditioning_input")),
)
LM_CONDITIONING = Line(
    "  LM conditioning: active={active}/{coordinates}, tiny-diagonal removed={tiny_diagonal_removed}, "
    "correlation removed={correlation_removed}, "
    "min correlation eigenvalue of the active set={min_correlation_eigenvalue:.6e} (cutoff={cutoff:.3e}).",
    Target("step", (*_LM, "conditioning")),
)
LM_SELECTED_STATE = Line(
    "  LM selected state: reference weight={reference_weight:.8f}, ||q||={q_norm:.6e}, max|q|={max_abs_q:.6e}.",
    Target("step", (*_LM, "selected_state")),
)
LM_SUBSPACE = Line(
    "  LM subspace: SR collective + {coordinates} coordinate(s) in {atomic_groups} atomic group(s).",
    Target("step", (*_LM, "subspace")),
)
LM_ACCEPTED = Line(
    "  LM decision: accepted (reference weight={reference_weight:.8f}).",
    Target("step", (*_LM, "decision"), constants={"accepted": True}),
)
LM_REJECTED = Line(
    "  LM decision: rejected; fallback scale={fallback_scale:.6e} ({reason}).",
    Target("step", (*_LM, "decision"), constants={"accepted": False}),
)
LM_REJECTED_WEIGHT = Line(
    "  Rejected LM candidate reference weight={reference_weight:.8f}.", Target("step", (*_LM, "decision"), "update")
)
LN_PSI_CHANGE = Line("  Change in linearized ln|Psi| norm = {ln_psi_change_norm:.6e}.", Target("step", ("diagnostics",)))
FINAL_UPDATE = Line(
    "  Final real-coordinate update: ||delta_q||={norm:.6e}, max|delta_q|={max_abs:.6e}.",
    Target("step", ("diagnostics", "final_update")),
)
OPTIMIZER_BLOCK = Line(
    "  [optimizer block] {block}: ||force||={force_norm:.6e}, max|force|={max_abs_force:.6e}, "
    "max(S/N)={max_signal_to_noise:.6e}, metric_diag[min={metric_diag_min:.6e}, max={metric_diag_max:.6e}].",
    Target("step", ("blocks",), "append", constants={"update": None}),
)
OPTIMIZER_BLOCK_UPDATE = Line(
    "    update: ||delta_q||={delta_q_norm:.6e}, max|delta_q|={max_abs_delta_q:.6e}, "
    "||delta_p||={delta_p_norm:.6e}, max|delta_p|={max_abs_delta_p:.6e}.",
    Target("step", ("blocks", -1, "update")),
)
OPTIMIZER_BLOCK_ORBITAL_TANGENT_STEP = Line(
    "    Orbital tangent step: ||delta_C S^(1/2)||_F={frobenius_norm:.6e}, ||delta_C S^(1/2)||_2={spectral_norm:.6e}.",
    Target("step", ("blocks", -1, "orbital_tangent_step")),
)


# -- MCMC / LRDMC ------------------------------------------------------------
#
# The lines of job_type = "mcmc", "lrdmc-bra" and "lrdmc-tau". These runs have
# no step records: their values are top-level fields of the run (see
# ``Session.write_run``). The sampler lines that VMC prints as well are above
# (``MCMC_TOTAL_TIME`` ... ``ACCEPTANCE_RATIO``).

_LRDMC_JOBS = ("lrdmc-bra", "lrdmc-tau")


def _short_form(value: float, error: float) -> str:
    """``value(error)`` as the final output prints it (``uncertainties`` ``+2uS``, e.g. ``+0.0114(14)``)."""
    from uncertainties import ufloat

    return f"{ufloat(value, error):+2uS}"


def _short_form_value(error_name: str, width: int = 0) -> Field:
    """The value of a ``value(error)`` token whose error is the recorded field ``error_name``."""
    return Field(to_text=lambda v, values: _short_form(v, values[error_name]).ljust(width))


def _short_form_error(value_name: str) -> Field:
    """The error of a ``value(error)`` token whose value is the recorded field ``value_name``."""
    return Field(to_text=lambda v, values: _short_form(values[value_name], v))


# Printed in percent, recorded as a fraction.
_PERCENT = Field(to_text=lambda v, _: format(v * 100, ".2f"))

# MCMC sampling.
MCMC_PROGRESS = Line(
    "  Progress: MCMC step = {mcmc_counter}/{mcmc_counter_target}: {_progress:.1f} %. Elapsed time = {_elapsed:.1f} sec.",
    Target("top", jobs=_MCMC_JOB),
)

# LRDMC sampling: lrdmc-bra (GFMC_n) and lrdmc-tau (GFMC_t).
_LRDMC_RESULT = Target("top", jobs=_LRDMC_JOBS)
GFMC_PROGRESS = Line(
    "  Progress: GFMC step = {gfmc_counter}/{gfmc_counter_target}: {_progress:.1f} %. Elapsed time = {_elapsed:.1f} sec.",
    _LRDMC_RESULT,
)
GFMC_BRANCHING_PROGRESS = Line(
    "  branching step = {gfmc_counter}/{gfmc_counter_target}: {_progress:.1f} %. Elapsed time = {_elapsed:.1f} sec.",
    _LRDMC_RESULT,
)
GFMC_STOP_MAX_TIME = Line(
    "  Stopping... Max_time = {_max_time} sec. exceeds.", Target("top", constants={"stopped_by_max_time": True})
)
GFMC_STOP_FLAG = MCMC_STOP_FLAG
E_SCF = Line(
    "    E_scf = {energy:.5f} +- {energy_error:.5f} Ha.", Target("top", ("e_scf_history",), "append", jobs=_LRDMC_JOBS)
)
GFMC_TOTAL_TIME = Line("Total GFMC time for {_steps} branching steps = {total_time_sec: .3f} sec.", _LRDMC_RESULT)
GFMC_PRECOMPILATION_TIME = Line("Pre-compilation time for GFMC = {precompilation_time_sec: .3f} sec.", _LRDMC_RESULT)
GFMC_NET_TIME = Line("Net GFMC time without pre-compilations = {net_time_sec: .3f} sec.", _LRDMC_RESULT)
_GFMC_TIMING = Target("top", ("timing_breakdown",), jobs=_LRDMC_JOBS)
GFMC_TIME_PROJECTION = Line("  Projection between branching = {projection: .3f} msec.", _GFMC_TIMING)
GFMC_TIME_PROJECTION_PER_BRANCHING = Line("  Projection time per branching = {projection: .3f} msec.", _GFMC_TIMING)
GFMC_TIME_OBSERVABLE = Line("  Time for Observable measurement time per branching = {observable: .3f} msec.", _GFMC_TIMING)
GFMC_TIME_E_L = Line("  Time for computing e_L = {e_L:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_DE_L_DR = Line("  Time for computing de_L/dR and de_L/dr = {de_L_dR_dr:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_DLN_PSI_DR = Line("  Time for computing dln_Psi/dR and dln_Psi/dr = {dln_Psi_dR_dr:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_DLN_PSI_DC = Line("  Time for computing dln_Psi/dc = {dln_Psi_dc:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_DE_L_DC = Line("  Time for computing de_L/dc = {de_L_dc:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_STRESS = Line("  Time for computing de_L/deps and dln_Psi/deps = {stress:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_MPI_BARRIER = Line("  Time for MPI barrier before branching = {mpi_barrier:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_COLLECTION = Line(
    "  Time for walker observable collections time per branching = {collection: .3f} msec.", _GFMC_TIMING
)
GFMC_TIME_RECONFIGURATION = Line(
    "  Time for walker reconfiguration time per branching = {reconfiguration: .3f} msec.", _GFMC_TIMING
)
GFMC_TIME_UPDATE_E_SCF = Line("  Time for updating E_scf = {update_E_scf:.2f} msec.", _GFMC_TIMING)
GFMC_TIME_MISC = Line("  Time for misc. (others) = {misc:.2f} msec.", _GFMC_TIMING)
SURVIVED_WALKERS = Line(
    "Survived walkers ratio = {survived_walkers_ratio} %. Ideal is ~ 98 %. Adjust num_mcmc_per_measurement.",
    _LRDMC_RESULT,
    fields={"survived_walkers_ratio": _PERCENT},
)
SURVIVED_WALKERS_TAU = Line(
    "Survived walkers ratio = {survived_walkers_ratio} %", _LRDMC_RESULT, fields={"survived_walkers_ratio": _PERCENT}
)
AVG_NUM_PROJECTIONS = Line("Average of the number of projections  = {avg_num_projections:.0f}", _LRDMC_RESULT)

# Sample-size warnings of the estimators (the ``warnings`` list keeps each text once).
_WARNINGS = Target("top", ("warnings",), "append_unique_text")
WARNING_GFMC_WARMUP = Line("num_mcmc_warmup_steps should be larger than {_minimum}", _WARNINGS)
WARNING_GFMC_BIN_BLOCKS = Line("num_mcmc_bin_blocks should be larger than {_minimum}", _WARNINGS)
WARNING_GFMC_COLLECT_STEPS = Line("num_gfmc_collect_steps should be larger than {_minimum}", _WARNINGS)

# Final output.
FINAL_ENERGY = Line("  Total Energy: E = {energy:.5f} +- {energy_error:.5f} Ha.", Target("top"))
FINAL_VARIANCE = Line("  Variance: Var = {variance:.5f} +- {variance_error:.5f} Ha^2.", Target("top"))
_FORCE_ROW = Target("top", ("atomic_forces",), "append", fields=("label", "Fx", "Fx_err", "Fy", "Fy_err", "Fz", "Fz_err"))
_FORCE_FIELDS = {
    "label": Field(to_text=lambda v, _: v.ljust(8)),
    **{c: _short_form_value(f"{c}_err", 12) for c in ("Fx", "Fy", "Fz")},
    **{f"{c}_err": _short_form_error(c) for c in ("Fx", "Fy", "Fz")},
}
FORCE_ROW = Line("  {label}{Fx} {Fy} {Fz}", _FORCE_ROW, fields=_FORCE_FIELDS)


def _table_row(label: str, key: str, table: str) -> Line:
    """A row ``label  value(error)`` of the stress or pressure table, recorded as ``key`` and ``key_err``."""
    return Line(
        f"  {label.ljust(10)}  {{{key}}}",
        Target("top", (table,)),
        fields={key: _short_form_value(f"{key}_err"), f"{key}_err": _short_form_error(key)},
    )


#: ``label -> Line`` of the rows of the stress table (key = label).
STRESS_ROWS = {
    label: _table_row(label, label, "stress_tensor")
    for label in ("sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy", "sigma_xz", "sigma_yz")
}
#: ``label -> Line`` of the rows of the pressure table (``P_x`` is recorded as ``Px``, ...).
PRESSURE_ROWS = {
    label: _table_row(label, key, "pressure")
    for label, key in (("P_x", "Px"), ("P_y", "Py"), ("P_z", "Pz"), ("P_hydro", "P_hydro"))
}


def jax_environment(text: str) -> Printed:
    """The ``jax.print_environment_info`` block, printed unchanged, with the value of each of its lines.

    JAX formats this block, so its values are the text after each line's label:
    ``name: value`` for the versions and the device and platform lines, and
    ``NAME=value`` for each ``JAX_*``/``XLA_*`` variable.
    """
    values: dict = {"library_versions": {}, "jax_environment_variables": {}}
    for line in text.splitlines():
        label, colon, rest = line.partition(":")
        if colon and label in ("jax", "jaxlib", "numpy", "python"):
            values["library_versions"][label] = rest.strip()
        elif line.startswith("device info: "):
            values["device_info"] = line[len("device info: ") :].rstrip().removesuffix('"')
        elif line.startswith("process_count: "):
            values["process_count"] = int(line[len("process_count: ") :])
        elif line.startswith("platform: "):
            values["platform"] = line[len("platform: ") :].rstrip()
        elif line.startswith(("JAX_", "XLA_")) and "=" in line:
            name, _, value = line.partition("=")
            if name.isidentifier():
                values["jax_environment_variables"][name] = value.rstrip()
                if name == "XLA_FLAGS":
                    values["xla_flags"] = value.rstrip()
    return Printed(text, JAX_ENVIRONMENT, values)


# -- twist / MPC -----------------------------------------------------------
#
# The lines that only twist-averaged runs (any job type) and runs with
# [coulomb] mpc = true print. Per-twist values are fields of the same records:
# ``twist_dispatch``, ``incomplete_twists`` and ``twist_average`` at the top
# level, the ``*_all_twists`` counts and ``twist_local_max_signal_to_noise`` in
# the VMC steps. The twist-labelled top coordinates and optimizer blocks of a
# twist-decomposed step are printed with ``TOP_COORDINATE`` and
# ``OPTIMIZER_BLOCK``.

TWIST_DISPATCH = Line(
    "Twist-averaged dispatch: {num_twists} twists detected in {hamiltonian_file} (BZ sum w = {bz_weight_sum:.6f}).",
    Target("top", ("twist_dispatch",), "first"),
)
# The stop report of the twist drivers, one line per stop reason (``_unit``: "measurements" or
# "branching steps"; ``_file``: the stop file). The twist sampler returns the reason. Each reported
# twist is an ``incomplete_twists`` entry with its reason in ``stopped_by`` and sets the top-level
# flag of that reason, also when the twist was sampled on another rank than the one that writes.
TWIST_STOP_REASONS = ("max_time", "stop_flag")


def _twist_stopped_lines(consequence: str) -> dict[str, Line]:
    causes = {"max_time": "max_time", "stop_flag": "stop = true in {_file}"}
    return {
        reason: Line(
            f"Twist {{twist}} stopped on {causes[reason]} after {{steps}} of {{requested_steps}} {{_unit}}: {consequence}",
            Target("top", ("incomplete_twists",), "append", constants={"stopped_by": reason}),
            Target("top", fields=(), constants={f"stopped_by_{reason}": True}),
        )
        for reason in TWIST_STOP_REASONS
    }


TWIST_STOPPED_NO_AVERAGE = _twist_stopped_lines("it is not complete, no BZ average is formed, and a restart reruns it.")
TWIST_STOPPED_IN_AVERAGE = _twist_stopped_lines(
    "it is not complete, the BZ average below uses it as is, and a restart reruns it."
)

# Twist-averaged VMC: every step.
NUM_VARIATIONAL_PARAMETERS_ALL_TWISTS = Line(
    "Number of variational parameters (all twists) = {num_variational_parameters_all_twists}.", Target("step")
)
NUM_OPTIMIZATION_COORDINATES_ALL_TWISTS = Line(
    "Number of real optimization coordinates (all twists) = {num_optimization_coordinates_all_twists}.", Target("step")
)
TWIST_LOCAL_MAX_SIGNAL_TO_NOISE = Line(
    "  Twist {twist} local max generalized force signal-to-noise = {signal_to_noise:.3f}.",
    Target("step", ("twist_local_max_signal_to_noise",), "append"),
)
DIAGNOSTICS_COORDINATES_ALL_TWISTS = Line(
    "  Coordinates (all twists): real={real}, storage={storage}, active={active}, frozen={frozen} "
    "in {atomic_groups} atomic group(s).",
    Target("step", ("diagnostics", "coordinates_all_twists")),
)
TWIST_DUMPED_HAMILTONIAN = Line(
    "Twist-averaged Hamiltonian data ({_num_twists} twists) is dumped as an HDF5 file: {dumped_hamiltonian}.",
    Target("step"),
    Target("top", ("dumped_hamiltonians",), "append_value"),
)


def _k_point_text(k: list | None, _values: dict) -> str:
    return ("Gamma" if k is None else f"({k[0]:+.3f},{k[1]:+.3f},{k[2]:+.3f})").ljust(22)


# Twist-averaged final output (MCMC, LRDMC).
_TWIST_AVERAGE = Target("top", ("twist_average",))
TWIST_AVERAGE_ENERGY = Line(
    "  BZ-averaged Energy: E_TA = {energy:.5f} +- {energy_error:.5f} Ha (s_twist = {s_twist:.5f} Ha).", _TWIST_AVERAGE
)
TWIST_AVERAGE_MPC_CORRECTION = Line(
    "  BZ-averaged MPC correction: dE_MPC = {dE_mpc:+.5f} +- {dE_mpc_error:.5f} Ha (cutoff = {_cutoff} Ha).",
    _TWIST_AVERAGE,
)
TWIST_AVERAGE_MPC_ENERGY = Line(
    "  BZ-averaged Total Energy (MPC-corrected): E_MPC = {energy_mpc:.5f} +- {energy_mpc_error:.5f} Ha.", _TWIST_AVERAGE
)
TWIST_ENERGY_ROW = Line(
    "  {twist:5d}  {k_point}  {energy}",
    Target("top", ("twist_average", "per_twist"), "append", fields=("twist", "k_point", "energy", "energy_error")),
    fields={
        "k_point": Field(to_text=_k_point_text),
        "energy": _short_form_value("energy_error"),
        "energy_error": _short_form_error("energy"),
    },
)
# A row of the BZ-averaged force table: the atom index is its label.
TWIST_FORCE_ROW = Line(
    "  {label}    {Fx} {Fy} {Fz}",
    _FORCE_ROW,
    fields={**_FORCE_FIELDS, "label": Field(to_text=lambda v, _: format(int(v), "4d"))},
)

# MPC: the final output of a single-twist run.
MPC_CORRECTION = Line(
    "  MPC correction: dE_MPC = {dE_mpc:+.5f} +- {dE_mpc_error:.5f} Ha (cutoff = {_cutoff} Ha).", Target("top")
)
MPC_ENERGY = Line("  Total Energy (MPC-corrected): E_MPC = {energy_mpc:.5f} +- {energy_mpc_error:.5f} Ha.", Target("top"))

# MPC: the setup of the tables (each build prints its lines; the first grid line is kept).
_MPC_SETUP = ("mpc_setup",)
MPC_SETUP_BROADCAST = Line(
    "MPC setup: building the tables on rank 0 and broadcasting them to {broadcast_ranks} ranks.", Target("top", _MPC_SETUP)
)
MPC_SETUP_GRID = Line(
    "MPC setup: cutoff = {cutoff} Ha, grid = {grid}, n_max = {n_max}; g_G is extrapolated from the N, 2N and 4N grids.",
    Target("top", _MPC_SETUP, "first", constants={"note": "g_G is extrapolated from the N, 2N and 4N grids."}),
    fields={"grid": _SHAPE},
)
MPC_SETUP_STEP = Line("  MPC setup: {step} done in {time_sec:.1f} sec.", Target("top", (*_MPC_SETUP, "steps"), "append"))
MPC_SETUP_DONE = Line("MPC setup: done in {total_time_sec:.1f} sec.", Target("top", _MPC_SETUP))


__all__ = [
    "OUTPUT_FILENAME",
    "PER_RANK_VERBOSITIES",
    "RANK_OUTPUT_FILENAME",
    "Field",
    "Line",
    "Printed",
    "Session",
    "Target",
    "merge_run",
    "output_filename",
    "read_runs",
]
