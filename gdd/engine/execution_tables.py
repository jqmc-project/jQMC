"""Execution lanes of a governed pytest node, read from declarations by table.

The precision lanes come from the two session-eligibility markers
(``skip_mixed_precision`` / ``skip_full_precision``) on the test, its classes
and the module ``pytestmark``, or on one ``pytest.param`` case. The MPI
execution profile is the registration's authored
``required_execution_profiles`` (default: one serial process). The MPI-world
markers (``skip_serial``, ``mpi_only``, ``skip_mpi``) are eligibility
declarations checked against that profile. Nothing here reads a test name, a
file name, a reason text or a call.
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
from typing import Any


SERIAL_PROFILES = ({"name": "serial", "world_size": 1},)
MPI2_PROFILES = ({"name": "mpi", "world_size": 2},)
#: The declared execution profiles the table admits.
ALLOWED_PROFILES = (SERIAL_PROFILES, MPI2_PROFILES)
MIXED_SKIP_ADMISSION_ERROR = "skip_mixed_precision needs alternative_guarantee_ref or a reviewed full-only entry"


def marker_precision_modes(skip_mixed: bool, skip_full: bool) -> list[str]:
    """Precision lanes owed by a node or case, by table over its two precision markers.

    | skip_mixed_precision | skip_full_precision | lanes         |
    |----------------------|---------------------|---------------|
    | no                   | no                  | full, mixed   |
    | yes                  | no                  | full          |
    | no                   | yes                 | mixed         |
    | yes                  | yes                 | error         |
    """
    if skip_mixed and skip_full:
        raise ValueError("skip_mixed_precision and skip_full_precision together exclude every precision lane")
    if skip_mixed:
        return ["full"]
    if skip_full:
        return ["mixed"]
    return ["full", "mixed"]


def declared_profiles(value: Any) -> list[dict[str, Any]]:
    """The registration's execution profiles: the authored field, or the serial default.

    Only the rows of ``ALLOWED_PROFILES`` are admitted.
    """
    if value is None:
        return copy.deepcopy(list(SERIAL_PROFILES))
    if not isinstance(value, list) or tuple(value) not in ALLOWED_PROFILES:
        raise ValueError(
            f"required_execution_profiles must be [{{name: serial, world_size: 1}}] or "
            f"[{{name: mpi, world_size: 2}}], got {value!r}"
        )
    return copy.deepcopy(value)


def profile_marker_errors(profiles: list[dict[str, Any]], *, skip_serial: bool, mpi_only: bool, skip_mpi: bool) -> list[str]:
    """Check the MPI-world markers against the declared profile, by table.

    | declared profile | refused markers          |
    |------------------|--------------------------|
    | serial/1         | skip_serial, mpi_only    |
    | mpi/2            | skip_mpi                 |
    """
    errors = []
    if tuple(profiles) == MPI2_PROFILES:
        if skip_mpi:
            errors.append("skip_mpi excludes the declared execution profile mpi/2")
    elif skip_serial or mpi_only:
        present = [name for name, flag in (("skip_serial", skip_serial), ("mpi_only", mpi_only)) if flag]
        errors.append(f"{'/'.join(present)} requires required_execution_profiles: [{{name: mpi, world_size: 2}}]")
    return errors
