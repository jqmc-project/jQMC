"""Execution lanes come from declarations, checked by table."""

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

import ast
from pathlib import Path

import pytest

from gdd.engine.case_binding_inventory import _declared_marks
from gdd.engine.execution_tables import declared_profiles, marker_precision_modes, profile_marker_errors
from gdd.engine.precision_exclusions import document_exclusion_errors
from scripts.check_gdd_required_cases import execution_profile_declaration_errors

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

SERIAL = [{"name": "serial", "world_size": 1}]
MPI2 = [{"name": "mpi", "world_size": 2}]


def test_precision_markers_map_to_lanes_and_both_markers_are_refused():
    """Each marker combination has one row; both markers together exclude every lane."""
    assert marker_precision_modes(False, False) == ["full", "mixed"]
    assert marker_precision_modes(True, False) == ["full"]
    assert marker_precision_modes(False, True) == ["mixed"]
    with pytest.raises(ValueError, match="exclude every precision lane"):
        marker_precision_modes(True, True)


def test_profile_table_admits_only_its_rows_and_checks_the_mpi_markers():
    """The default is serial; only serial/1 and mpi/2 are admitted; markers must agree with the profile."""
    assert declared_profiles(None) == SERIAL
    assert declared_profiles(MPI2) == MPI2
    with pytest.raises(ValueError, match="required_execution_profiles"):
        declared_profiles([{"name": "mpi", "world_size": 4}])
    assert profile_marker_errors(MPI2, skip_serial=True, mpi_only=True, skip_mpi=False) == []
    assert profile_marker_errors(SERIAL, skip_serial=False, mpi_only=False, skip_mpi=True) == []
    assert profile_marker_errors(SERIAL, skip_serial=True, mpi_only=False, skip_mpi=False)
    assert profile_marker_errors(SERIAL, skip_serial=False, mpi_only=True, skip_mpi=False)
    assert profile_marker_errors(MPI2, skip_serial=False, mpi_only=False, skip_mpi=True)


def test_marks_are_read_by_exact_name_including_a_module_level_alias():
    """A decorator bound to a module-level ``pytest.mark`` name counts; a longer marker name does not."""
    tree = ast.parse(
        "import pytest\n"
        "world = pytest.mark.skip_serial(reason='two ranks')\n"
        "pytestmark = [pytest.mark.mpi_only]\n"
        "@world\n"
        "@pytest.mark.skip_serial_extra(reason='other')\n"
        "def test_x():\n"
        "    pass\n"
    )
    test = tree.body[-1]
    assert _declared_marks([test], tree, "skip_serial") == [{"reason": "two ranks"}]
    assert _declared_marks([test], tree, "mpi_only") == [{}]
    assert _declared_marks([test], tree, "skip_mpi") == []


def test_mpi_profiles_need_the_mpi_lane_and_one_value_per_node():
    """An MPI profile outside MPI2_FILES, or two registrations disagreeing, is refused."""
    node = "tests/test_jqmc_kernel/test_x_mpi.py::test_x"
    contracts = [("A / x", {"pytest_node": node, "required_execution_profiles": MPI2}, {})]
    assert execution_profile_declaration_errors(contracts, frozenset({"test_x_mpi"})) == []
    assert "MPI2_FILES" in execution_profile_declaration_errors(contracts, frozenset())[0]
    contracts.append(("B / x", {"pytest_node": node}, {}))
    errors = execution_profile_declaration_errors(contracts, frozenset({"test_x_mpi"}))
    assert len(errors) == 1 and "different execution profiles" in errors[0]


def _exclusion_documents(reference, target_modes):
    excluded = {
        "pytest_node": "tests/test_a.py::test_fd",
        "case_binding": {
            "execution": {
                "precision_modes": ["full"],
                "precision_exclusion": {
                    "mode": "mixed",
                    "disposition": "not-applicable",
                    "kind": "finite-difference-or-numerical-oracle-not-applicable",
                    "reason": "FD oracle",
                    "alternative_guarantee_refs": [reference],
                },
            },
            "fixture": {"concrete_cases": [{"case": 0}]},
        },
    }
    target = {
        "pytest_node": "tests/test_a.py::test_ad",
        "case_binding": {"execution": {"precision_modes": target_modes}, "fixture": {"concrete_cases": [{"case": 0}]}},
    }
    guarantees = [
        {"id": "G-FD", "required_evidence": [{"nodes": [excluded]}]},
        {"id": "G-AD", "required_evidence": [{"nodes": [target]}]},
    ]
    return [(Path("a.yaml"), {"guarantees": guarantees})]


def test_a_mixed_skip_reference_must_exist_and_owe_mixed():
    """The alternative guarantee of a mixed skip exists and has a mixed obligation."""
    assert document_exclusion_errors(_exclusion_documents("G-AD", ["full", "mixed"])) == []
    assert "does not exist" in document_exclusion_errors(_exclusion_documents("G-NONE", ["full", "mixed"]))[0]
    assert "no blocking mixed obligation" in document_exclusion_errors(_exclusion_documents("G-AD", ["full"]))[0]
