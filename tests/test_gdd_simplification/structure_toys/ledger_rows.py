"""Toy tolerance table and ledger rows over :mod:`.ledger_toy`: one test node per comparison."""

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

from scripts.structure.ledger import Row, Table, load_table, read_rows

TOY = "tests.test_gdd_simplification.structure_toys.ledger_toy"
TOY_ZONES = frozenset({"ao_eval", "ao_bloch_eval", "det_eval", "host_fp64"})

TABLE = """
schema = "jqmc-tolerances/1"

[zone.ao_eval]
owner = "ao"
fp64 = 1e-15
mixed = 1e-6

[zone.ao_bloch_eval]
owner = "ao"
fp64 = 1e-14
mixed = 1e-6

[zone.det_eval]
owner = "determinant-and-jastrow"
fp64 = 1e-15
mixed = 1e-3

[zone.host_fp64]
owner = "layer-0"
fp64 = 0.0
mixed = 0.0

[bound.toy-fd]
source = "finite-difference"
value = 1e-10
derivation = "toy"

[bound.toy-statistics]
source = "statistics"
value = "underived"
derivation = "toy"
"""


def node(name: str) -> str:
    """The toy test node of the comparison ``name``."""
    return f"tests/toy_ledger.py::{name}"


def _row(name, quantity, kind, a, b=None, precision="full", tolerance="zone", **extra):
    row = {
        "quantity": quantity,
        "kind": kind,
        "a": f"{TOY}:{a}",
        "b": f"{TOY}:{b or a}",
        "precision": precision,
        "tolerance": tolerance,
        "test": node(name),
        "meaning": f"toy comparison {name}",
    }
    if kind != "history" and "pole_order" not in extra:
        row["pole_order"] = 0
    row.update(extra)
    return row


ROWS = [
    # ledger_value
    _row("value_api_xla", "ledger_value", "production-vs-debug", "ledger_value", "_ledger_value_debug", backend="xla"),
    _row("value_api_rust", "ledger_value", "production-vs-debug", "ledger_value", "_ledger_value_debug", backend="rust"),
    _row("value_rust", "ledger_value", "production-vs-debug", "_ledger_value_rust", "_ledger_value_debug"),
    _row("value_xla", "ledger_value", "production-vs-debug", "_ledger_value_xla", "_ledger_value_debug"),
    _row("value_debugs", "ledger_value", "debug-vs-debug", "_ledger_value_debug", "_ledger_value_scaled_debug"),
    _row(
        "value_debugs_bound",
        "ledger_value",
        "debug-vs-debug",
        "_ledger_value_debug",
        "_ledger_value_scaled_debug",
        tolerance="bound",
        bound="toy-fd",
    ),
    _row(
        "value_debugs_underived",
        "ledger_value",
        "debug-vs-debug",
        "_ledger_value_debug",
        "_ledger_value_scaled_debug",
        tolerance="bound",
        bound="toy-statistics",
    ),
    _row("value_mixed", "ledger_value", "mixed-vs-full", "ledger_value", precision="mixed", backend="xla"),
    _row("value_mixed_direct", "ledger_value", "mixed-vs-full", "_ledger_value_xla", precision="mixed"),
    _row("value_pole", "ledger_value", "production-vs-debug", "_ledger_value_xla", "_ledger_value_debug", pole_order=1),
    # ledger_det
    _row("det", "ledger_det", "production-vs-debug", "_ledger_det_xla", "_ledger_det_debug"),
    _row("det_mixed", "ledger_det", "mixed-vs-full", "_ledger_det_xla", precision="mixed"),
    _row("det_parity", "ledger_det", "invariance", "_ledger_det_xla", tolerance="exact", map="permutation-parity"),
    # ledger_leaky
    _row("leaky", "ledger_leaky", "production-vs-debug", "_ledger_leaky_xla", "_ledger_leaky_debug"),
    _row("leaky_mixed", "ledger_leaky", "mixed-vs-full", "_ledger_leaky_xla", precision="mixed"),
    # ledger_chain
    _row("chain", "ledger_chain", "production-vs-debug", "_ledger_chain_xla", "_ledger_chain_debug"),
    _row("chain_mixed", "ledger_chain", "mixed-vs-full", "_ledger_chain_xla", precision="mixed"),
    _row("chain_restart", "ledger_chain", "history", "_ledger_chain_xla", tolerance="exact", history="restart"),
    _row(
        "chain_restart_mixed",
        "ledger_chain",
        "history",
        "_ledger_chain_xla",
        precision="mixed",
        tolerance="exact",
        history="restart",
    ),
    _row("chain_repeated", "ledger_chain", "history", "_ledger_chain_xla", tolerance="exact", history="repeated-run"),
    _row("chain_cli", "ledger_chain", "history", "_ledger_chain_xla", tolerance="exact", history="cli-vs-driver"),
    # ledger_wave, ledger_log_wave
    _row("wave", "ledger_wave", "production-vs-debug", "_ledger_wave_xla", "_ledger_wave_debug"),
    _row("wave_mixed", "ledger_wave", "mixed-vs-full", "_ledger_wave_xla", precision="mixed"),
    _row("wave_bloch", "ledger_wave", "invariance", "_ledger_wave_xla", map="bloch-phase"),
    _row("wave_conjugation", "ledger_wave", "invariance", "_ledger_wave_xla", tolerance="exact", map="conjugation"),
    _row("log_wave", "ledger_log_wave", "production-vs-debug", "_ledger_log_wave_xla", "_ledger_log_wave_debug"),
    _row("log_wave_mixed", "ledger_log_wave", "mixed-vs-full", "_ledger_log_wave_xla", precision="mixed"),
    _row("log_wave_bloch", "ledger_log_wave", "invariance", "_ledger_log_wave_xla", map="bloch-phase-log"),
    # ledger_square
    _row("square", "ledger_square", "production-vs-debug", "_ledger_square_xla", "_ledger_square_debug"),
    _row("square_mixed", "ledger_square", "mixed-vs-full", "_ledger_square_xla", precision="mixed"),
    _row("square_relabel", "ledger_square", "invariance", "_ledger_square_xla", tolerance="exact", map="output-permutation"),
    # ledger_pair
    _row("pair", "ledger_pair", "production-vs-debug", "_ledger_pair_xla", "_ledger_pair_debug", pole_order={"0": 0, "1": 0}),
    _row("pair_mixed", "ledger_pair", "mixed-vs-full", "_ledger_pair_xla", precision="mixed"),
    _row("pair_exact_pole", "ledger_pair", "invariance", "_ledger_pair_xla", tolerance="exact", pole_order={"0": 1, "1": 2}),
    _row("pair_leaf_pole", "ledger_pair", "invariance", "_ledger_pair_xla", pole_order={"0": 0, "1": 1}),
    _row("pair_wrong_leaves", "ledger_pair", "invariance", "_ledger_pair_xla", tolerance="exact", pole_order={"value": 0}),
    # ledger_cube
    _row("cube", "ledger_cube", "production-vs-debug", "_ledger_cube_xla", "_ledger_cube_debug"),
    _row("cube_mixed", "ledger_cube", "mixed-vs-full", "_ledger_cube_xla", precision="mixed"),
]


def toml_rows(rows: list[dict]) -> str:
    """Write rows as TOML (strings, integers and tables of integers)."""
    lines = ['schema = "jqmc-ledger-rows/1"']
    for row in rows:
        lines.append("\n[[row]]")
        for key, value in row.items():
            if isinstance(value, dict):
                value = "{ " + ", ".join(f"{json.dumps(k)} = {v}" for k, v in value.items()) + " }"
            else:
                value = json.dumps(value)
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


def load(directory: Path, rows: list[dict] = ROWS, table: str = TABLE) -> tuple[Table, list[Row]]:
    """Write the toy table and ``rows`` under ``directory`` and read them back through the validator."""
    table_path = directory / "tolerances.toml"
    table_path.write_text(table)
    rows_dir = directory / "rows"
    rows_dir.mkdir(exist_ok=True)
    (rows_dir / "toy.toml").write_text(toml_rows(rows))
    parsed = load_table(table_path, zones=TOY_ZONES)
    return parsed, read_rows(parsed, rows_dir)
