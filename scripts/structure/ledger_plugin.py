"""The in-run check of the ledger: the comparisons of each test node against its rows.

The plugin holds one :class:`scripts.structure.comparator.Session` (the table,
the rows, the lane of the run and, in measuring mode, the measurement file). A
hook wraps the run protocol of every test node, so the comparator records into
that node; a hook on the report of every phase notes whether the node was
skipped, xfailed or failed, and at the teardown report, which pytest makes for
every outcome, it compares the records with the node's rows of the lane:

* a node with rows in the lane that is reported skipped (a skip marker, a
  ``skipif``, a skip inside the test or a fixture) or xfailed fails;
* otherwise, unless the node already failed, every row of the lane is compared
  exactly once and passes, and no comparison of the node matches no row (a
  comparison with no row, or a failure the test caught itself, fails).

A failing node gets a failed teardown report. No file, artifact or fingerprint
is written, except the measurement lines in measuring mode.

What it proves: for each test node that the run reaches, the comparisons made
through the comparator are exactly the node's rows of the lane, each judged by
its row (the zone entry over the zones of the compared functions' marks, the
named bound, or exact) with no tolerance chosen by the test; a node with rows
that does not make them is red, whatever its outcome; a mixed row compares a
function's mixed result with the same function in full on the case rebuilt in
full; an api is compared under the backend its row declares.

What it does not prove: that the case builds the input kind the row's meaning
claims; that the test makes no assertion outside the comparator (an assertion
outside it is not seen, and is not measured); that the functions called inside
a compared function are the ones its name suggests; that the declared zones are
the zones the computation crosses; anything about nodes that the run does not
reach (deselected or not collected): the selection of every row's node by a lane
of its precision is checked by the validator, not here; that the output map
parameters (k, L, the permutation) given by a test are those of its transform.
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

import os
from pathlib import Path

import pytest

from scripts.structure.comparator import Session, activate, deactivate
from scripts.structure.ledger import ROWS_DIR, TABLE_PATH, load_table, read_rows

PLUGIN_NAME = "jqmc-ledger"


class LedgerPlugin:
    """The pytest hooks of the in-run check, over one session."""

    def __init__(self, session: Session) -> None:
        """Hold ``session``; :func:`register` activates it."""
        self.session = session

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        """Record the comparisons of ``item`` into its own node."""
        self.session.begin(item.nodeid)
        try:
            return (yield)
        finally:
            self.session.end()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        """Note the outcome of each phase; at teardown, fail the node whose records are not its rows."""
        report = yield
        run = self.session.current
        if run is None or run.nodeid != item.nodeid:
            return report
        if report.skipped:
            run.outcomes.add("xfailed" if hasattr(report, "wasxfail") else "skipped")
        elif report.failed:
            run.outcomes.add("failed")
        if report.when == "teardown" and not report.failed:
            problems = run.problems()
            if problems:
                report.outcome = "failed"
                report.longrepr = "ledger in-run check of " + item.nodeid + ":\n" + "\n".join(f"  - {p}" for p in problems)
        return report

    def pytest_unconfigure(self, config) -> None:
        """Deactivate the session."""
        deactivate(self.session)

    def pytest_collection_modifyitems(self, config, items) -> None:
        """Deselect nodes whose ledger rows exist only in the other precision lane."""
        selected = []
        deselected = []
        for item in items:
            rows = self.session._rows.get(item.nodeid, {}).values()
            if rows and not any(row.precision == self.session.lane for row in rows):
                deselected.append(item)
            else:
                selected.append(item)
        if deselected:
            items[:] = selected
            config.hook.pytest_deselected(items=deselected)


def register(config, session: Session) -> LedgerPlugin:
    """Activate ``session`` and register its plugin on ``config``."""
    plugin = LedgerPlugin(session)
    activate(session)
    config.pluginmanager.register(plugin, PLUGIN_NAME)
    return plugin


def register_from_options(config, rows_dir: Path = ROWS_DIR, table_path: Path = TABLE_PATH) -> LedgerPlugin:
    """Register the plugin of the repository ledger for this run.

    The lane is ``--precision-mode``. With ``--ledger-measure=DIR`` the run is in measuring
    mode and every process appends its measurement lines to ``DIR/measure-<pid>.jsonl``,
    labelled with the precision, the JAX platform and the JAX version of the lane.
    """
    table = load_table(table_path)
    rows = read_rows(table, rows_dir)
    lane = config.getoption("--precision-mode")
    measure_dir = config.getoption("--ledger-measure")
    measure_path = None
    if measure_dir is not None:
        absolute_measure_dir = Path(measure_dir).resolve()
        absolute_measure_dir.mkdir(parents=True, exist_ok=True)
        measure_path = absolute_measure_dir / f"measure-{os.getpid()}.jsonl"
        measure_path.touch()
    return register(config, Session(table, rows, lane, measure_path))
