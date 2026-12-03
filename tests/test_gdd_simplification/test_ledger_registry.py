"""The ledger rules that read the mark registry, on the toy module: the positive case and one negative case per rule."""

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

import pytest

from scripts.structure.ledger_registry import check_rows
from tests.test_gdd_simplification.structure_toys import ledger_rows
from tests.test_gdd_simplification.structure_toys.ledger_rows import ROWS, TOY

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def _findings(tmp_path, rows, modules=(TOY,)):
    _table, parsed = ledger_rows.load(tmp_path, rows)
    return check_rows(parsed, list(modules))


def _index(name):
    return next(i for i, row in enumerate(ROWS) if row["test"] == ledger_rows.node(name))


def _changed(name, **changes):
    rows = [dict(row) for row in ROWS]
    row = rows[_index(name)]
    for key, value in changes.items():
        if value is None:
            row.pop(key)
        else:
            row[key] = f"{TOY}:{value}" if key in ("a", "b") else value
    return rows


def _without(*names):
    return [row for row in ROWS if row["test"] not in {ledger_rows.node(n) for n in names}]


def test_the_toy_rows_follow_every_registry_rule(tmp_path):
    assert _findings(tmp_path, ROWS) == []


def test_an_empty_ledger_on_an_empty_migrated_list_has_no_finding():
    assert check_rows([], []) == []


@pytest.mark.parametrize(
    ("rows", "finding"),
    [
        (_changed("value_xla", a="_ledger_value_absent"), "does not exist"),
        (_changed("value_xla", a="_ledger_unmarked"), "is not a marked function"),
        (_changed("value_xla", b="ledger_value_alias"), "is another name of"),
        (_changed("cube", a="_ledger_cube_jvp"), "is a derivative rule"),
        (_changed("value_xla", a="_ledger_value_helper"), "is a support"),
        (_changed("value_xla", b="_ledger_det_debug"), "is of quantity 'ledger_det'"),
        (_changed("value_xla", a="_ledger_value_debug", b="_ledger_value_xla"), "does not compare a debug with a production"),
        (_changed("value_mixed_direct", b="_ledger_value_rust"), "names one function on both sides"),
        (_changed("value_debugs", b="_ledger_value_debug"), "compares two different debugs"),
        (_changed("value_api_xla", backend=None), "declares a backend it names"),
        (_changed("value_xla", backend="xla"), "only a row naming an api declares a backend"),
        (_changed("value_mixed", backend="rust"), "a mixed row names a Rust production"),
        (
            _without("value_rust", "value_api_rust"),
            "production tests.test_gdd_simplification.structure_toys.ledger_toy:_ledger_value_rust has no production-vs-debug row",
        ),
        (_without("value_debugs", "value_debugs_bound", "value_debugs_underived"), "the comparison graph is not connected"),
        (_without("det_mixed"), "_ledger_det_xla has no mixed-vs-full row"),
    ],
)
def test_each_registry_rule_finds_its_violation(tmp_path, rows, finding):
    findings = _findings(tmp_path, rows)
    assert any(finding in f for f in findings), findings


def test_a_production_of_a_migrated_module_without_rows_is_found():
    findings = check_rows([], [TOY])
    assert (
        "quantity 'ledger_det': production tests.test_gdd_simplification.structure_toys.ledger_toy:_ledger_det_xla has no production-vs-debug row"
        in findings
    )
