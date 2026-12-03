"""The in-run check of the ledger: an inner pytest session over toy test nodes, one per outcome."""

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

import textwrap
import json
import os
import subprocess
import sys
import shutil
from pathlib import Path

import pytest

from jqmc import _precision
from scripts.structure.ledger import TABLE_PATH
from tests.test_gdd_simplification.structure_toys import ledger_rows
from tests.test_gdd_simplification.structure_toys.ledger_rows import ROWS

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

INNER = "tests/test_inner.py"

CONFTEST = """
from pathlib import Path

from scripts.structure import ledger_plugin
from scripts.structure.comparator import Session
from scripts.structure.ledger import load_table, read_rows
from tests.test_gdd_simplification.structure_toys.ledger_rows import TOY_ZONES

HERE = Path(__file__).parent


def pytest_configure(config):
    table = load_table(HERE / "tolerances.toml", zones=TOY_ZONES)
    ledger_plugin.register(config, Session(table, read_rows(table, HERE / "rows"), "full"))
"""

TESTS = """
import numpy as np
import pytest

from scripts.structure.comparator import compare
from tests.test_gdd_simplification.structure_toys import ledger_toy as toy


def case():
    return (np.array([1.0, 2.0]),), {}


def bad_sum():
    return (np.array([1e16, 1.0, -1e16, 1.0]), 2), {}


def compare_value():
    compare(toy._ledger_value_xla, toy._ledger_value_debug, case)


@pytest.fixture
def skipping():
    pytest.skip("toy")


def test_passes():
    compare_value()


def test_missing():
    pass


def test_extra():
    try:
        compare(toy._ledger_value_rust, toy._ledger_value_debug, case)
    except AssertionError:
        pass


@pytest.mark.skip(reason="toy")
def test_skip_marker():
    compare_value()


@pytest.mark.skipif(True, reason="toy")
def test_skipif():
    compare_value()


def test_skip_inside():
    pytest.skip("toy")


def test_skip_fixture(skipping):
    compare_value()


@pytest.mark.xfail(reason="toy")
def test_xfail():
    compare_value()
    raise AssertionError("toy")


def test_caught_failure():
    with pytest.raises(AssertionError):
        compare(toy._ledger_chain_xla, toy._ledger_chain_debug, bad_sum)


@pytest.mark.skip(reason="toy")
def test_skip_without_rows():
    pass


def test_without_rows():
    pass


def test_mixed_row_only():
    pass
"""

# The node of each outcome, the row it has, and the outcome the in-run check must give.
NODES = {
    "test_passes": ("value_xla", "passed"),
    "test_missing": ("value_xla", "failed"),
    "test_extra": (None, "failed"),
    "test_skip_marker": ("value_xla", "failed"),
    "test_skipif": ("value_xla", "failed"),
    "test_skip_inside": ("value_xla", "failed"),
    "test_skip_fixture": ("value_xla", "failed"),
    "test_xfail": ("value_xla", "failed"),
    "test_caught_failure": ("chain", "failed"),
    "test_skip_without_rows": (None, "skipped"),
    "test_without_rows": (None, "passed"),
    "test_mixed_row_only": ("value_mixed_direct", "deselected"),
}


class _Outcomes:
    def __init__(self):
        self.status = {}

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.split("::")[-1]
        if report.failed:
            self.status[name] = "failed"
        elif report.skipped and self.status.get(name) != "failed":
            self.status[name] = "skipped"
        else:
            self.status.setdefault(name, "passed")

    def pytest_deselected(self, items):
        for item in items:
            self.status[item.nodeid.split("::")[-1]] = "deselected"


def test_each_node_is_checked_against_its_rows_whatever_its_outcome(tmp_path):
    lane = "mixed" if _precision.is_mixed_precision_enabled() else "full"
    _precision.configure("full")  # the inner session is a full lane, whatever the lane of this run
    try:
        _run_inner(tmp_path)
    finally:
        _precision.configure(lane)


def _run_inner(tmp_path):
    by_name = {row["test"].split("::")[-1]: row for row in ROWS}
    rows = [dict(by_name[row], test=f"{INNER}::{name}") for name, (row, _outcome) in NODES.items() if row is not None]
    ledger_rows.load(tmp_path, rows)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(textwrap.dedent(CONFTEST))
    (tmp_path / "tests").mkdir()
    (tmp_path / INNER).write_text(textwrap.dedent(TESTS))
    outcomes = _Outcomes()
    pytest.main(
        [
            str(tmp_path / INNER),
            "-c",
            str(tmp_path / "pytest.ini"),
            "--rootdir",
            str(tmp_path),
            "-p",
            "no:cacheprovider",
            "--import-mode=importlib",
            "-q",
        ],
        plugins=[outcomes],
    )
    assert outcomes.status == {name: outcome for name, (_row, outcome) in NODES.items()}


def test_each_process_writes_its_measurement_file_at_the_absolute_directory(tmp_path):
    rows = [dict(ROWS[3], test="tests/test_inner.py::test_compare")]
    ledger_rows.load(tmp_path, rows)
    shutil.copyfile(TABLE_PATH, tmp_path / "tolerances.toml")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            from scripts.structure import ledger_plugin

            HERE = Path(__file__).parent

            def pytest_addoption(parser):
                parser.addoption("--precision-mode", default="full")
                parser.addoption("--ledger-measure")

            def pytest_configure(config):
                ledger_plugin.register_from_options(config, HERE / "rows", HERE / "tolerances.toml")
            """
        )
    )
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_inner.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            import os
            import numpy as np
            from scripts.structure.comparator import compare
            from tests.test_gdd_simplification.structure_toys import ledger_toy as toy

            def test_compare(tmp_path):
                os.chdir(tmp_path)
                compare(toy._ledger_value_xla, toy._ledger_value_debug, lambda: ((np.array([1.0, 2.0]),), {}))

            def test_without_comparison():
                pass
            """
        )
    )
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "GITHUB_SHA": "head"}
    for node in ("test_compare", "test_without_comparison"):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"tests/test_inner.py::{node}",
                "-c",
                "pytest.ini",
                "--ledger-measure=measure",
                "-q",
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    files = sorted((tmp_path / "measure").glob("measure-*.jsonl"))
    assert len(files) == 2
    lines = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["test"] == "tests/test_inner.py::test_compare"
