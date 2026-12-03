"""Orphan tests are found by fully qualified definition, and row markers are classified."""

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

import pytest
import yaml

from tests._gdd_ssot_layout import write_ssot_text

import scripts.check_gdd_orphan_tests as orphan_tests

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_HEADER = "import pytest\n\n"
_CLASSIFIED = "@pytest.mark.light\n@pytest.mark.with_chdir\n"


def _errors(tmp_path, monkeypatch, source, registered=()):
    """Run the check on a tree with one test file and the given registered nodes."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_component.py").write_text(_HEADER + source, encoding="utf-8")
    guarantees = tmp_path / "gdd/ssot/guarantees"
    guarantees.mkdir(parents=True)
    rows = [{"pytest_node": node} for node in registered]
    write_ssot_text(
        guarantees / "component.yaml",
        yaml.safe_dump({"guarantees": [{"id": "G", "required_evidence": [{"nodes": rows}]}]}),
    )
    registry = tmp_path / "gdd/ssot/test_registry.yaml"
    registry.write_text(yaml.safe_dump({"exempt_roots": [], "exempt_files": [], "pending_unregistered": []}), encoding="utf-8")
    monkeypatch.setattr(orphan_tests, "ROOT", tmp_path)
    monkeypatch.setattr(orphan_tests, "REGISTRY", registry)
    return orphan_tests.check()


def test_registration_of_one_class_does_not_cover_the_same_name_in_another_class(tmp_path, monkeypatch):
    """``TestA::test_same`` registered leaves ``TestB::test_same`` of the same file an orphan."""
    source = "".join(f"{_CLASSIFIED}class {name}:\n    def test_same(self):\n        pass\n\n\n" for name in ("TestA", "TestB"))
    errors = _errors(tmp_path, monkeypatch, source, registered=["tests/test_component.py::TestA::test_same"])
    assert errors == [
        "orphan tests (register in a ledger or declare in the registry): 1",
        "  orphan: tests/test_component.py::TestB::test_same",
    ]


def test_async_test_is_an_orphan_and_is_classified(tmp_path, monkeypatch):
    """An ``async`` test definition is a test: unregistered it is an orphan, unmarked it has no tier."""
    errors = _errors(tmp_path, monkeypatch, "async def test_async():\n    pass\n")
    assert errors == [
        "missing light/heavy marker: tests/test_component.py::test_async",
        "missing with_chdir/without_chdir marker: tests/test_component.py::test_async",
        "orphan tests (register in a ledger or declare in the registry): 1",
        "  orphan: tests/test_component.py::test_async",
    ]


@pytest.mark.parametrize(
    ("definition_marks", "rows", "expected"),
    [
        ("", "pytest.param(1, marks=pytest.mark.light), pytest.param(2, marks=pytest.mark.heavy)", []),
        (
            "",
            "pytest.param(1, marks=pytest.mark.light), pytest.param(2, marks=pytest.mark.skip_mpi)",
            ["missing light/heavy marker"],
        ),
        (
            "@pytest.mark.light\n",
            "1, pytest.param(2, marks=[pytest.mark.heavy])",
            ["carries BOTH light and heavy (ambiguous tier)"],
        ),
    ],
    ids=["each-row-has-one-tier", "one-row-has-no-tier", "one-row-has-both-tiers"],
)
def test_parametrize_rows_with_marks_are_classified(tmp_path, monkeypatch, definition_marks, rows, expected):
    """Every row of a decorator carrying ``marks`` is read: a row without a tier, or with both, is reported."""
    node = "tests/test_component.py::test_rows"
    source = f"{definition_marks}@pytest.mark.with_chdir\n@pytest.mark.parametrize('value', [{rows}])\ndef test_rows(value):\n    pass\n"
    assert _errors(tmp_path, monkeypatch, source, registered=[node]) == [f"{message}: {node}" for message in expected]
