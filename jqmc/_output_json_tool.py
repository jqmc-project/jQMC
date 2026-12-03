"""Machine-readable output of ``jqmc-tool``: ``jqmc_tool_output.jsonl`` (issue #1145, stage d).

Each covered command (:data:`COMMANDS`) appends one record to
``jqmc_tool_output.jsonl`` in the working directory when it ends: ``result``
when it completes, ``error`` when an exception (or a non-zero exit) stops it
after the command name was recognized. The record holds the command, its
arguments as given on the command line, the build information printed on
stderr (``environment``) and the fields of the command's results; a field
whose line is not printed is null.

The values are recorded as in ``jqmc_output.jsonl`` (:mod:`jqmc._output_json`):
every result line is a :class:`~jqmc._output_json.Line` whose template is the
printed text, and :func:`echo` prints it and records its values, so a number
is stored at full precision and, formatted as its line formats it, gives the
printed number. The lines of the Hamiltonian summary (``show-info``) and the
build information are the :mod:`jqmc._output_json` lines; their values are
routed by a private :class:`~jqmc._output_json.Session` that is never
activated or attached, so it writes no file. The ``jqmc`` session and its file
are not touched.

jqmc-tool is a serial program and does not initialize MPI; every process that
runs a covered command appends its record.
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

import json
import os
from collections.abc import Callable
from typing import Any

import click
import typer
from typer.core import TyperCommand

from ._output_json import (
    Field,
    Line,
    Printed,
    Session,
    Target,
    _environment,
    _materialize_system,
    _merge,
    _walk,
)

#: Written (appended to) in the working directory of a ``jqmc-tool`` command.
OUTPUT_FILENAME = "jqmc_tool_output.jsonl"

#: ``ctx.meta`` key under which the ``jqmc-tool`` group stores the build lines it printed.
BANNER_KEY = "jqmc_tool_output.banner"

#: Target scope of the jqmc-tool lines (kept apart from the ``top``/``step`` fields of jqmc_output.jsonl).
SCOPE = "tool"

_EXITS = (click.exceptions.Exit, typer.Exit)


# -- The lines ----------------------------------------------------------------


def _force_token(component: str) -> Callable:
    """The printed short-form token of the force ``component`` with its error, e.g. ``+0.0114(14)``, padded to 12."""

    def text(value: Any, values: dict) -> str:
        from uncertainties import ufloat

        return f"{ufloat(value, values[f'{component}_err']):+2uS}".ljust(12)

    return text


NUM_MPI_RANKS = Line("Found {num_mpi_ranks} MPI ranks.", Target(SCOPE))
NUM_BINNED_SAMPLES = Line("Total number of binned samples = {num_binned_samples}", Target(SCOPE))
NUM_TWISTS = Line("Found {num_twists} twist checkpoints.", Target(SCOPE))
ENERGY = Line("E = {energy} +- {energy_error} Ha.", Target(SCOPE))
MPC_CORRECTION = Line("MPC correction: dE_MPC = {dE_mpc} +- {dE_mpc_error} Ha.", Target(SCOPE))
MPC_ENERGY = Line("Total Energy (MPC-corrected): E_MPC = {energy_mpc} +- {energy_mpc_error} Ha.", Target(SCOPE))
_FORCE_COMPONENTS = ("Fx", "Fy", "Fz")
# A row of the force table. jqmc-tool formats each value with its error as one short-form token;
# the record holds the unrounded ``Fx`` and ``Fx_err`` that give the token.
FORCE_ROW = Line(
    "{label}{Fx} {Fy} {Fz}",
    Target(
        SCOPE, ("atomic_forces",), "append", fields=("label", *(f"{c}{s}" for c in _FORCE_COMPONENTS for s in ("", "_err")))
    ),
    fields={
        "label": Field(to_text=lambda v, _: v.ljust(8)),
        **{c: Field(to_text=_force_token(c)) for c in _FORCE_COMPONENTS},
        **{f"{c}_err": Field() for c in _FORCE_COMPONENTS},
    },
)
# The BZ-averaged hydrostatic pressure that compute-force prints for a twist checkpoint directory; the record holds
# it under the keys of the ``P_hydro`` row of ``jqmc_output.jsonl`` (``PRESSURE_ROWS``).
PRESSURE = Line("P_hydro = {P_hydro} +- {P_hydro_err} Ha/bohr^3.", Target(SCOPE, ("pressure",)))
PER_ALAT_ENERGY = Line(
    "  For a = {alat} bohr: {quantity} = {energy} +- {energy_error} Ha.", Target(SCOPE, ("per_alat_results",), "append")
)
# The cutoff of the MPC correction of the checkpoints, printed when lrdmc extrapolate-energy also extrapolates E_MPC.
MPC_CUTOFF = Line("Extrapolating both E and E_MPC (mpc_cutoff = {mpc_cutoff} Ha).", Target(SCOPE))
# The MPI ranks and binned samples of one checkpoint that lrdmc extrapolate-energy reads (two printed lines).
CHECKPOINT_SAMPLES = Line(
    "Found {num_mpi_ranks} MPI ranks in {checkpoint}.\n  Total number of binned samples = {num_binned_samples}",
    Target(SCOPE, ("checkpoints",), "append", fields=("checkpoint", "num_mpi_ranks", "num_binned_samples")),
)
POLYNOMIAL_ORDER = Line("  Polynomial order = {polynomial_order}.", Target(SCOPE))
EXTRAPOLATED_ENERGY = Line("  For a -> 0 bohr: E = {extrapolated_energy} +- {extrapolated_energy_error} Ha.", Target(SCOPE))
EXTRAPOLATED_ENERGY_MPC = Line(
    "  For a -> 0 bohr: E_MPC = {extrapolated_energy_mpc} +- {extrapolated_energy_mpc_error} Ha.", Target(SCOPE)
)
#: The message a command prints before it exits with a non-zero status; it is the ``message`` of the error record.
ERROR = Line("Error: {message}")


# -- Record layout (keys and defaults) --------------------------------------


def _energy(values: dict, _system: dict) -> dict:
    keys = ("energy", "energy_error", "dE_mpc", "dE_mpc_error", "energy_mpc", "energy_mpc_error")
    return _merge(dict.fromkeys((*keys, "num_mpi_ranks", "num_binned_samples", "num_twists")), values)


def _force(values: dict, _system: dict) -> dict:
    return _merge(dict.fromkeys(("atomic_forces", "pressure", "num_mpi_ranks", "num_binned_samples")), values)


def _extrapolation(values: dict, _system: dict) -> dict:
    keys = ("extrapolated_energy", "extrapolated_energy_error", "extrapolated_energy_mpc", "extrapolated_energy_mpc_error")
    layout = {**dict.fromkeys((*keys, "polynomial_order", "mpc_cutoff")), "per_alat_results": [], "checkpoints": []}
    return _merge(layout, values)


def _system_info(_values: dict, system: dict) -> dict:
    return _materialize_system(system)


def _build_only(_values: dict, _system: dict) -> dict:
    return {}


#: Covered command -> its fields: the energy estimates, the force table, the extrapolation or the
#: Hamiltonian summary (the ``system`` object of ``jqmc_output.jsonl``); none for the commands whose
#: result is a file they write, and for ``vmc analyze-output``, which tabulates values already in
#: ``jqmc_output.jsonl``.
COMMANDS: dict[str, Callable[[dict, dict], dict]] = {
    "mcmc compute-energy": _energy,
    "lrdmc compute-energy": _energy,
    "mcmc compute-force": _force,
    "lrdmc compute-force": _force,
    "lrdmc extrapolate-energy": _extrapolation,
    "trexio show-info": _system_info,
    "hamiltonian show-info": _system_info,
    "trexio convert-to": _build_only,
    "qe": _build_only,
    "hamiltonian to-xyz": _build_only,
    "hamiltonian conv-wf": _build_only,
    "vmc analyze-output": _build_only,
    "vmc average-wf": _build_only,
}


# -- One invocation -----------------------------------------------------------


class _JqmcLines(Session):
    """Routes the values of the jqmc lines (build information, Hamiltonian summary) as jqmc does; opens no file."""

    def __init__(self) -> None:
        super().__init__(writer=False)

    def values(self) -> dict:
        return self._top


class _Invocation:
    """The record of one covered command, appended to the file when the command ends."""

    def __init__(self, command: str, arguments: list[str], banner) -> None:
        self.command = command
        self.arguments = arguments
        self._path = os.path.abspath(OUTPUT_FILENAME)
        self._values: dict = {}
        self._jqmc_lines = _JqmcLines()
        self._error_message: str | None = None
        for line in banner:
            self.record(line)

    def record(self, printed: Printed) -> None:
        line = printed.line
        if line is ERROR:
            self._error_message = printed.values["message"]
            return
        if not any(target.scope == SCOPE for target in line.targets):
            self._jqmc_lines.record(printed)
            return
        for target in line.targets:
            recorded = {name: printed.values[name] for name in line._recorded(target)}
            container = _walk(self._values, list(target.key), create=True, last_is_list=target.mode == "append")
            if target.mode == "append":
                container.append(recorded)
            else:
                container.update(recorded)

    def finish(self) -> None:
        self._write(self._record("result"))

    def fail(self, exc: BaseException) -> None:
        message = str(exc) or self._error_message or ""
        name = type(exc).__name__
        record = self._record("error")
        record.update({"exception": f"{name}: {message}" if message else name, "type": name, "message": message})
        self._write(record)

    def _record(self, kind: str) -> dict:
        jqmc = self._jqmc_lines.values()
        return {
            "record": kind,
            "command": self.command,
            "arguments": self.arguments,
            "environment": _merge(_environment(), jqmc.get("environment", {})),
            **COMMANDS[self.command](self._values, jqmc.get("system", {})),
        }

    def _write(self, record: dict) -> None:
        # The record is an additional output: a directory the user cannot write (issue #1212) must not
        # fail a command that succeeded, nor replace the error of one that failed.
        line = json.dumps(record, separators=(",", ":")) + "\n"
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError as exc:
            typer.echo(f"jqmc-tool: could not write {OUTPUT_FILENAME}: {exc}", err=True)


_current: _Invocation | None = None


def echo(text: str, *, err: bool = False) -> None:
    """Print ``text`` as ``typer.echo`` does and record its values in the running command's record."""
    typer.echo(text, err=err)
    if _current is not None and isinstance(text, Printed):
        _current.record(text)


def _exit_code(exc: BaseException) -> int | None:
    return exc.exit_code if isinstance(exc, _EXITS) else None


class _RecordedCommand(TyperCommand):
    """A typer command that appends the record of each invocation (see :func:`command`)."""

    tool_command = ""

    def make_context(self, info_name, args, parent=None, **extra):
        banner = parent.meta.get(BANNER_KEY, ()) if parent is not None else ()
        invocation = _Invocation(self.tool_command, list(args), banner)
        try:
            ctx = super().make_context(info_name, args, parent=parent, **extra)
        except BaseException as exc:
            # ``--help`` exits with status 0 while the arguments are parsed: no result, no record.
            if _exit_code(exc) != 0:
                invocation.fail(exc)
            raise
        ctx.meta[_INVOCATION_KEY] = invocation
        return ctx

    def invoke(self, ctx):
        global _current
        invocation = ctx.meta[_INVOCATION_KEY]
        _current = invocation
        try:
            result = super().invoke(ctx)
        except BaseException as exc:
            if _exit_code(exc) == 0:
                invocation.finish()
            else:
                invocation.fail(exc)
            raise
        finally:
            _current = None
        invocation.finish()
        return result


_INVOCATION_KEY = "jqmc_tool_output.invocation"


def command(name: str) -> type[TyperCommand]:
    """The ``cls`` of the typer command ``name`` (a key of :data:`COMMANDS`), e.g. ``"mcmc compute-energy"``."""
    if name not in COMMANDS:
        raise ValueError(f"{OUTPUT_FILENAME}: no record layout for the command {name!r}.")
    return type("RecordedCommand", (_RecordedCommand,), {"tool_command": name})


def read_tool_records(path: str) -> list[dict]:
    """The records of ``path`` (a ``jqmc_tool_output.jsonl``), one per invocation, in the order they were appended.

    A record is a line ending with a newline, as the writer ends every record.
    A last line without one is a record still being written, or cut off by a
    killed command, and is ignored. Every other line must be a record.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


__all__ = ["BANNER_KEY", "COMMANDS", "OUTPUT_FILENAME", "command", "echo", "read_tool_records"]
