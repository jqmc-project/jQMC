"""The result files of jqmc and jqmc-tool for the workflow tests.

:func:`write_jqmc_run` appends one run to ``jqmc_output.jsonl`` with the
record layout of the jqmc writer (``jqmc._output_json``): every field the
writer writes, ``None`` or empty unless given. :func:`write_tool_record`
appends one record to ``jqmc_tool_output.jsonl``.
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
from pathlib import Path

from jqmc._output_json import _STEP_LAYOUT, _TOP_LAYOUT, OUTPUT_FILENAME, _merge
from jqmc_workflow.output_parser import TOOL_OUTPUT_FILENAME


def _append(path: Path, records: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def write_jqmc_run(directory, input_file, job_type="mcmc", *, final="end", steps=(), **fields) -> None:
    """Append one run of the jqmc job *input_file* to ``jqmc_output.jsonl`` in *directory*.

    *fields* are top-level fields of the run and *steps* the fields of its
    VMC steps. *final* is the last record: ``"end"``, ``"error"`` (a
    ``FloatingPointError``) or ``None`` (the run was killed).
    """
    top = _merge(_TOP_LAYOUT[job_type](), {"input_parameters": {"input_file": input_file}, **fields})
    records = [{"record": "run", "job_type": job_type, **top}]
    records += [{"record": "step", **_merge(_STEP_LAYOUT["vmc"](), step)} for step in steps]
    if final == "end":
        records.append({"record": "end", "program_ended": True})
    elif final == "error":
        message = "MCMC restart state rebuild: ln_abs_det"
        records.append(
            {"record": "error", "exception": f"FloatingPointError: {message}", "type": "FloatingPointError", "message": message}
        )
    Path(directory).mkdir(parents=True, exist_ok=True)
    _append(Path(directory) / OUTPUT_FILENAME, records)


def write_tool_record(directory, command, *, record_kind="result", **fields) -> None:
    """Append the record (``"result"`` or ``"error"``) of one ``jqmc-tool`` *command* to ``jqmc_tool_output.jsonl`` in *directory*."""
    record = {"record": record_kind, "command": command, "arguments": [], "environment": {}, **fields}
    _append(Path(directory) / TOOL_OUTPUT_FILENAME, [record])
