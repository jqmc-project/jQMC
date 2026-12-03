"""Reading the machine-readable output of ``jqmc`` and ``jqmc-tool``.

``jqmc`` writes ``jqmc_output.jsonl`` (or, with a per-rank verbosity,
``jqmc_output_mpirank_N.jsonl``) and ``jqmc-tool`` appends to
``jqmc_tool_output.jsonl``; the format is described in the manual page
"Machine-readable output". This module is the public reader API for both files:

* :data:`OUTPUT_FILENAME`, :data:`PER_RANK_VERBOSITIES` and
  :func:`output_filename` name the file of a ``jqmc`` run.
* :func:`rank_log_filename` names the log of one MPI rank with a per-rank
  verbosity; :data:`PER_RANK_OUTPUT_PATTERN` and :data:`PER_RANK_LOG_PATTERN`
  are glob patterns that match the files of every rank.
* :func:`read_runs` returns its records, one list per run, and
  :func:`merge_run` the fields of one run.
* :data:`TOOL_OUTPUT_FILENAME` names the ``jqmc-tool`` file and
  :func:`read_tool_records` returns its records, one per invocation.

They are the objects the writers use, so the files have one definition.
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

from ._output_json import (
    OUTPUT_FILENAME,
    PER_RANK_LOG_PATTERN,
    PER_RANK_OUTPUT_PATTERN,
    PER_RANK_VERBOSITIES,
    merge_run,
    output_filename,
    rank_log_filename,
    read_runs,
)
from ._output_json_tool import OUTPUT_FILENAME as TOOL_OUTPUT_FILENAME
from ._output_json_tool import read_tool_records

__all__ = [
    "OUTPUT_FILENAME",
    "PER_RANK_LOG_PATTERN",
    "PER_RANK_OUTPUT_PATTERN",
    "PER_RANK_VERBOSITIES",
    "TOOL_OUTPUT_FILENAME",
    "merge_run",
    "output_filename",
    "rank_log_filename",
    "read_runs",
    "read_tool_records",
]
