"""The ledger tolerance table and rows accept only the forms the ledger defines."""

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

import json

import numpy as np
import pytest

from scripts.structure.ledger import (
    BOUND_SOURCES,
    HOST_FP64_ZONE,
    LedgerError,
    load_rows,
    load_table,
    table_zones,
    within_normwise,
    zone_entry,
)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

TOY_ZONES = frozenset({"za", "zb", HOST_FP64_ZONE})

TOY_TABLE = """
schema = "jqmc-tolerances/1"

[zone.za]
owner = "ao"
fp64 = 1e-14
mixed = 2e-6

[zone.zb]
owner = "mo"
fp64 = 5e-13
mixed = "unmeasured"

[zone.host_fp64]
owner = "unassigned"
fp64 = "unmeasured"
mixed = "unmeasured"

[bound.fd]
source = "finite-difference"
value = "underived"
derivation = "central difference of order 2"

[bound.mc]
source = "statistics"
value = 1e-3
derivation = "k sigma / sqrt(N)"
"""

NODE_FULL = "tests/test_toy.py::test_full"
NODE_MIXED = "tests/test_toy.py::test_mixed"
SELECTED = {"full": frozenset({NODE_FULL}), "mixed": frozenset({NODE_MIXED})}

BASE_ROWS = {
    "production-vs-debug": {
        "quantity": "q",
        "kind": "production-vs-debug",
        "a": "toy:_q_xla",
        "b": "toy:_q_debug",
        "precision": "full",
        "tolerance": "zone",
        "pole_order": 0,
        "test": NODE_FULL,
        "meaning": "production against its reference",
    },
    "debug-vs-debug": {
        "quantity": "q",
        "kind": "debug-vs-debug",
        "a": "toy:_q_debug",
        "b": "toy:_q_fd_debug",
        "precision": "full",
        "tolerance": "bound",
        "bound": "fd",
        "pole_order": 1,
        "test": NODE_FULL,
        "meaning": "autodiff reference against finite differences",
    },
    "mixed-vs-full": {
        "quantity": "q",
        "kind": "mixed-vs-full",
        "a": "toy:_q_xla",
        "b": "toy:_q_xla",
        "precision": "mixed",
        "tolerance": "zone",
        "pole_order": 2,
        "test": NODE_MIXED,
        "meaning": "mixed against the same function in full",
    },
    "history": {
        "quantity": "chain",
        "kind": "history",
        "history": "restart",
        "a": "toy:run",
        "b": "toy:run",
        "precision": "mixed",
        "tolerance": "exact",
        "backend": "xla",
        "test": NODE_MIXED,
        "meaning": "resumed run equals the uninterrupted run",
    },
    "invariance": {
        "quantity": "q",
        "kind": "invariance",
        "a": "toy:_q_xla",
        "b": "toy:_q_xla",
        "precision": "full",
        "tolerance": "exact",
        "pole_order": 0,
        "test": NODE_FULL,
        "meaning": "relabeling the electrons of one spin leaves the value unchanged",
    },
}


def _toml_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {_toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def _toml_rows(rows):
    """Write rows as TOML (strings, integers, booleans and inline tables)."""
    lines = ['schema = "jqmc-ledger-rows/1"']
    for row in rows:
        lines.append("\n[[row]]")
        lines += [f"{key} = {_toml_value(value)}" for key, value in row.items()]
    return "\n".join(lines) + "\n"


@pytest.fixture
def toy_table(tmp_path):
    path = tmp_path / "tolerances.toml"
    path.write_text(TOY_TABLE)
    return load_table(path, zones=TOY_ZONES)


def _rows_dir(tmp_path, rows):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "toy.toml").write_text(_toml_rows(rows))
    return rows_dir


def test_repository_table_and_rows_are_valid():
    table = load_table()
    assert set(table.zones) == table_zones()
    assert all(zone.fp64 is None and zone.mixed is None for zone in table.zones.values())
    assert {bound.source for bound in table.bounds.values()} == BOUND_SOURCES
    assert load_rows(table, {"full": frozenset(), "mixed": frozenset()}) == []


def test_toy_table_is_read(toy_table):
    assert toy_table.zones["za"].fp64 == 1e-14
    assert toy_table.zones["zb"].mixed is None
    assert toy_table.zones[HOST_FP64_ZONE].owner is None
    assert toy_table.bounds["fd"].value is None
    assert toy_table.bounds["mc"].value == 1e-3


@pytest.mark.parametrize(
    ("old", "new", "finding"),
    [
        ('schema = "jqmc-tolerances/1"', 'schema = "jqmc-tolerances/2"', "schema must be"),
        ('schema = "jqmc-tolerances/1"', 'schema = "jqmc-tolerances/1"\natol = 1e-8', "unknown key 'atol'"),
        ("[zone.zb]", "[zone.zc]", "zone 'zb' is missing"),
        ('owner = "mo"', 'owner = "mo"\nrtol = 1e-6', "unknown key 'rtol'"),
        ('owner = "mo"', 'owner = "orbitals"', "owner must be one of"),
        ('owner = "mo"', 'owner = "unassigned"', "owner must be one of"),
        ('owner = "unassigned"\nfp64 = "unmeasured"', 'owner = "unassigned"\nfp64 = 1e-14', "needs the owning layer"),
        ("fp64 = 5e-13", "fp64 = 3e-13", "1-2-5 step"),
        ("fp64 = 5e-13", "fp64 = -5e-13", "1-2-5 step"),
        ("fp64 = 5e-13", "fp64 = -0.0", "1-2-5 step"),
        ("fp64 = 5e-13", "fp64 = 1", "1-2-5 step"),
        ('mixed = "unmeasured"\n\n[zone.host', 'mixed = "open"\n\n[zone.host', "1-2-5 step"),
        ('source = "statistics"', 'source = "quadrature"', "source must be one of"),
        ("value = 1e-3", "value = 0.0", "value must be"),
        ('derivation = "k sigma / sqrt(N)"', 'derivation = " "', "derivation must be"),
    ],
)
def test_table_rejects_forms_it_does_not_define(tmp_path, old, new, finding):
    assert TOY_TABLE.count(old) == 1
    path = tmp_path / "tolerances.toml"
    path.write_text(TOY_TABLE.replace(old, new))
    with pytest.raises(LedgerError, match=finding):
        load_table(path, zones=TOY_ZONES)


def test_a_measured_entry_of_zero_is_exact(tmp_path):
    path = tmp_path / "tolerances.toml"
    path.write_text(TOY_TABLE.replace("fp64 = 5e-13", "fp64 = 0.0"))
    table = load_table(path, zones=TOY_ZONES)
    assert table.zones["zb"].fp64 == 0.0
    assert zone_entry(table, {"zb"}, "fp64") == 0.0
    assert within_normwise([1.0], [1.0], 0.0)
    assert not within_normwise([np.nextafter(1.0, 2.0)], [1.0], 0.0)


def test_zone_entry_is_the_loosest_entry_over_the_crossed_zones(toy_table):
    assert zone_entry(toy_table, {"za"}, "fp64") == 1e-14
    assert zone_entry(toy_table, {"za", "zb"}, "fp64") == 5e-13
    assert zone_entry(toy_table, {"za"}, "mixed") == 2e-6


@pytest.mark.parametrize(
    ("zones", "entry", "finding"),
    [
        ({"za", "zb"}, "mixed", "'zb': the mixed entry is unmeasured"),
        ({"zc"}, "fp64", "'zc' is not in the tolerance table"),
        (set(), "fp64", "crosses no zone"),
        ({"za"}, "full", "entry must be one of"),
    ],
)
def test_zone_entry_refuses_what_it_cannot_judge(toy_table, zones, entry, finding):
    with pytest.raises(LedgerError, match=finding):
        zone_entry(toy_table, zones, entry)


def test_normwise_rule_uses_atol_equal_to_rtol():
    t = 0.5
    assert within_normwise([2.0, 1.0], [1.0, 1.0], t)  # 1.0 <= 0.5 + 0.5 * 1.0
    assert not within_normwise([np.nextafter(2.0, 3.0), 1.0], [1.0, 1.0], t)
    assert within_normwise([0.5], [0.0], t)  # 0.5 <= 0.5 + 0.5 * 0.0
    assert not within_normwise([np.nextafter(0.5, 1.0)], [0.0], t)
    assert not within_normwise([np.nan], [np.nan], t)
    assert not within_normwise([1.0], [1.0, 1.0], t)


def test_rows_of_every_kind_are_read(tmp_path, toy_table):
    rows = load_rows(toy_table, SELECTED, _rows_dir(tmp_path, BASE_ROWS.values()))
    assert [row.kind for row in rows] == list(BASE_ROWS)
    assert rows[1].bound == "fd" and rows[3].pole_order is None and rows[3].backend == "xla"


def _with(base, **changes):
    row = dict(BASE_ROWS[base])
    for key, value in changes.items():
        if value is None:
            row.pop(key)
        else:
            row[key] = value
    return base, row


@pytest.mark.parametrize(
    ("case", "finding"),
    [
        (_with("production-vs-debug", **{"atol": 1e-8}), "unknown key 'atol'"),
        (_with("production-vs-debug", meaning=None), "missing key 'meaning'"),
        (_with("production-vs-debug", kind="cache-vs-fresh"), "kind must be one of"),
        (_with("production-vs-debug", precision="mixed", test=NODE_MIXED), "runs in \\['full'\\]"),
        (_with("debug-vs-debug", precision="mixed", test=NODE_MIXED), "runs in \\['full'\\]"),
        (_with("invariance", precision="mixed", test=NODE_MIXED), "runs in \\['full'\\]"),
        (_with("mixed-vs-full", precision="full", test=NODE_FULL), "runs in \\['mixed'\\]"),
        (_with("production-vs-debug", tolerance="exact"), "is judged by"),
        (_with("history", tolerance="zone"), "is judged by"),
        (_with("history", history="cache-vs-fresh"), "history must be one of"),
        (_with("history", history="mpi-rank-layout"), "history must be one of"),
        (_with("history", history="chunk-layout"), "history must be one of"),
        (_with("history", history=None), "needs its history kind"),
        (_with("history", pole_order=0), "has no pole order"),
        (_with("production-vs-debug", history="repeated-run"), "only a history row has a history kind"),
        (_with("production-vs-debug", pole_order=None), "missing key 'pole_order'"),
        (_with("production-vs-debug", pole_order=3), "pole_order must be"),
        (_with("production-vs-debug", pole_order=True), "pole_order must be"),
        (_with("debug-vs-debug", bound="fd-order-6"), "bound 'fd-order-6' is not in the tolerance table"),
        (_with("debug-vs-debug", bound=None), "names the bound"),
        (_with("production-vs-debug", bound="mc"), "only by a row with tolerance 'bound'"),
        (_with("mixed-vs-full", tolerance="bound", bound="fd"), "finite-difference bound runs in full only"),
        (_with("history", backend="gpu"), "backend must be one of"),
        (_with("production-vs-debug", a="_q_xla"), "must name a function"),
        (_with("production-vs-debug", test="test_toy.py::test_full"), "must be a pytest node id"),
        (_with("production-vs-debug", test="tests/test_toy.py::test_other"), "not selected by a full lane"),
        (_with("mixed-vs-full", test=NODE_FULL), "not selected by a mixed lane"),
        (_with("production-vs-debug", map="conjugation"), "only an invariance row has an output map"),
        (_with("invariance", map="rotation"), "map must be one of"),
        (_with("production-vs-debug", pole_order={"value": 3}), "pole_order must be"),
        (_with("production-vs-debug", pole_order={"value": {"x": 0}}), "pole_order must be"),
    ],
)
def test_rows_reject_forms_they_do_not_define(tmp_path, toy_table, case, finding):
    kind, broken = case
    rows = [broken if name == kind else row for name, row in BASE_ROWS.items()]
    with pytest.raises(LedgerError, match=finding):
        load_rows(toy_table, SELECTED, _rows_dir(tmp_path, rows))


def test_rows_with_a_pole_order_per_leaf_and_an_output_map_are_read(tmp_path, toy_table):
    rows = [
        dict(BASE_ROWS["production-vs-debug"], pole_order={"positions": 0, "weights": 1}),
        dict(BASE_ROWS["invariance"], map="conjugation"),
    ]
    parsed = load_rows(toy_table, SELECTED, _rows_dir(tmp_path, rows))
    assert parsed[0].pole_order == {"positions": 0, "weights": 1} and parsed[1].map == "conjugation"


def test_two_rows_of_a_node_are_not_the_same_comparison(tmp_path, toy_table):
    rows = [BASE_ROWS["production-vs-debug"], dict(BASE_ROWS["production-vs-debug"], meaning="again")]
    with pytest.raises(LedgerError, match="the same comparison as"):
        load_rows(toy_table, SELECTED, _rows_dir(tmp_path, rows))


def test_rows_directory_accepts_only_row_files(tmp_path, toy_table):
    rows_dir = _rows_dir(tmp_path, BASE_ROWS.values())
    (rows_dir / "extra.yaml").write_text("row: []\n")
    with pytest.raises(LedgerError, match="not a row file"):
        load_rows(toy_table, SELECTED, rows_dir)
    (rows_dir / "extra.yaml").unlink()
    (rows_dir / "toy.toml").write_text(_toml_rows(BASE_ROWS.values()).replace("jqmc-ledger-rows/1", "jqmc-ledger-rows/0"))
    with pytest.raises(LedgerError, match="schema must be"):
        load_rows(toy_table, SELECTED, rows_dir)
    with pytest.raises(LedgerError, match="exactly the precisions"):
        load_rows(toy_table, {"full": frozenset()}, rows_dir)
