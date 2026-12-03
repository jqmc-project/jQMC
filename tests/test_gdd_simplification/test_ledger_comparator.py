"""The ledger comparator on the toy module: each kind, its judgement, its refusals and the measuring mode."""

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
import shutil
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest
from flax import struct
from flax.core import FrozenDict

from jqmc import _precision
from jqmc.jastrow_factor import Jastrow_data, Jastrow_one_body_data, Jastrow_two_body_data
from scripts.structure import comparator
from scripts.structure.comparator import (
    BlochPhase,
    BlochPhaseLog,
    Conjugation,
    LedgerComparisonError,
    OutputPermutation,
    PermutationParity,
    Session,
    compare,
    compare_history,
    compare_invariance,
    compare_mixed,
)
from scripts.structure.ledger import HOST_FP64_ZONE, TABLE_PATH, LedgerError, load_table
from scripts.structure.measure import entry_from_max, merge, read_lines, roundup_125, write_table
from tests.test_gdd_simplification.structure_toys import ledger_rows, ledger_toy
from tests.test_gdd_simplification.structure_toys.ledger_rows import ROWS, TABLE, node

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def case(*args):
    """A case that builds ``args`` (fresh numpy copies) and no keyword arguments."""
    return lambda: (tuple(np.array(a) if isinstance(a, list) else a for a in args), {})


@pytest.fixture
def full_mode():
    """Run the test in full precision whatever the lane of this run, and restore the lane's mode."""
    lane = "mixed" if _precision.is_mixed_precision_enabled() else "full"
    _precision.configure("full")
    try:
        yield
    finally:
        _precision.configure(lane)


@pytest.fixture
def session(tmp_path, full_mode):
    table, rows = ledger_rows.load(tmp_path)
    return Session(table, rows, "full")


@pytest.fixture
def mixed_session(tmp_path, full_mode):
    table, rows = ledger_rows.load(tmp_path)
    _precision.configure("mixed")
    yield Session(table, rows, "mixed")


def _strict(tmp_path, old, new, lane="full", rows=ROWS):
    assert TABLE.count(old) == 1
    directory = tmp_path / "strict"
    directory.mkdir()
    table, parsed = ledger_rows.load(directory, rows, TABLE.replace(old, new))
    return Session(table, parsed, lane)


def test_production_and_api_against_the_debug(session):
    for name, function, backend in [
        ("value_api_xla", ledger_toy.ledger_value, "xla"),
        ("value_api_rust", ledger_toy.ledger_value, "rust"),
        ("value_rust", ledger_toy._ledger_value_rust, None),
        ("value_xla", ledger_toy._ledger_value_xla, None),
    ]:
        with session.node(node(name)) as run:
            compare(function, ledger_toy._ledger_value_debug, case([1.0, 2.0]), backend=backend)
        assert run.problems() == []
        assert [(r.backend, r.passed) for r in run.records] == [(backend, True)]


def test_debugs_are_judged_by_the_fp64_entry(session, tmp_path):
    with session.node(node("value_debugs")) as run:  # difference 6 * 2**-50 / 7 < 1e-15
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))
    assert run.problems() == []
    strict = _strict(tmp_path, "fp64 = 1e-15\nmixed = 1e-6", "fp64 = 1e-16\nmixed = 1e-6")
    with strict.node(node("value_debugs")) as run, pytest.raises(LedgerComparisonError, match="max\\|x - ref\\|"):
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))
    assert [r.passed for r in run.records] == [False]


def test_a_measured_entry_of_zero_judges_exactly(session):
    with session.node(node("chain")) as run:  # host_fp64 fp64 = 0.0; integer-valued sums are exact
        compare(ledger_toy._ledger_chain_xla, ledger_toy._ledger_chain_debug, case([1.0, 2.0, 3.0], 2))
    assert run.problems() == []
    with session.node(node("chain")), pytest.raises(LedgerComparisonError, match="total"):
        compare(ledger_toy._ledger_chain_xla, ledger_toy._ledger_chain_debug, case([1e16, 1.0, -1e16, 1.0], 2))


def test_a_named_bound_judges_instead_of_the_entry(session):
    with session.node(node("value_debugs_bound")) as run:
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))
    assert run.problems() == []
    with session.node(node("value_debugs_underived")), pytest.raises(LedgerComparisonError, match="underived"):
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))


def test_mixed_is_compared_with_the_same_function_in_full(mixed_session, tmp_path):
    for name, function, backend in [
        ("value_mixed", ledger_toy.ledger_value, "xla"),
        ("value_mixed_direct", ledger_toy._ledger_value_xla, None),
    ]:
        with mixed_session.node(node(name)) as run:  # fp32 rounding of 0.1, 0.2: relative 1e-8 < 1e-6
            compare_mixed(function, case([0.1, 0.2]), backend=backend)
        assert run.problems() == []
    assert _precision.is_mixed_precision_enabled()
    strict = _strict(tmp_path, "fp64 = 1e-15\nmixed = 1e-6", "fp64 = 1e-15\nmixed = 1e-9", lane="mixed")
    with strict.node(node("value_mixed_direct")), pytest.raises(LedgerComparisonError, match="max\\|x - ref\\|"):
        compare_mixed(ledger_toy._ledger_value_xla, case([0.1, 0.2]))


def test_a_function_of_fp64_zones_only_is_exact_in_mixed(mixed_session):
    with mixed_session.node(node("det_mixed")) as run:
        compare_mixed(ledger_toy._ledger_det_xla, case([[0.1, 0.2], [0.3, 0.7]]))
    assert run.problems() == []
    # Its zone's mixed entry is 1e-3, but a function of fp64 zones only is judged exactly:
    # an undeclared fp32 rounding (relative 1e-8) fails.
    with mixed_session.node(node("leaky_mixed")), pytest.raises(LedgerComparisonError, match="t = 0.0"):
        compare_mixed(ledger_toy._ledger_leaky_xla, case([0.1, 0.2]))


def test_mixed_comparisons_run_only_in_the_mixed_lane_and_never_on_rust(session, tmp_path):
    with session.node(node("value_mixed_direct")), pytest.raises(LedgerComparisonError, match="no row"):
        compare_mixed(ledger_toy._ledger_value_xla, case([0.1, 0.2]))
    rust_row = dict(ROWS[7], test=node("value_mixed_rust"), backend="rust")
    directory = tmp_path / "rust"
    directory.mkdir()
    table, rows = ledger_rows.load(directory, [*ROWS, rust_row])
    _precision.configure("mixed")  # restored by full_mode
    with Session(table, rows, "mixed").node(node("value_mixed_rust")), pytest.raises(LedgerComparisonError, match="Rust"):
        compare_mixed(ledger_toy.ledger_value, case([0.1, 0.2]), backend="rust")


def test_history_calls_the_function_under_both_cases_and_compares_exactly(session):
    chain = ledger_toy._ledger_chain_xla
    steps = [1.0, 2.0, 3.0, 4.0]
    for name, kind, case_a, case_b in [
        ("chain_restart", "restart", case(steps, 4), case(steps, 3)),  # uninterrupted against split
        ("chain_repeated", "repeated-run", case(steps, 4), case(steps, 4)),
        ("chain_cli", "cli-vs-driver", case(steps, 4), case(steps, 4)),
    ]:
        with session.node(node(name)) as run:
            compare_history(chain, kind, case_a, case_b)
        assert run.problems() == []
    with session.node(node("chain_restart")), pytest.raises(LedgerComparisonError, match="total"):
        compare_history(chain, "restart", case([1e16, 1.0, -1e16, 1.0], 1), case([1e16, 1.0, -1e16, 1.0], 2))
    for kind in ("mpi-rank-layout", "chunk-layout", "rerun"):
        with session.node(node("chain_restart")), pytest.raises(LedgerComparisonError, match="history kind is one of"):
            compare_history(chain, kind, case([1.0], 1), case([1.0], 1))


def test_a_mixed_history_row_compares_two_mixed_runs_exactly(mixed_session):
    with mixed_session.node(node("chain_restart_mixed")) as run:
        compare_history(ledger_toy._ledger_chain_xla, "restart", case([1.0, 2.0], 1), case([1.0, 2.0], 2))
    assert run.problems() == []


def test_invariance_compares_f_of_tx_with_the_mapped_f_of_x(session):
    r, k, translation = [0.3, -0.2, 0.5], (0.7, 0.1, -0.4), (2.0, 0.0, 0.0)
    shifted = list(np.add(r, translation))
    checks = [
        ("wave_bloch", ledger_toy._ledger_wave_xla, case(r, k), case(shifted, k), BlochPhase(k, translation)),
        ("wave_conjugation", ledger_toy._ledger_wave_xla, case(r, k), case(r, tuple(-v for v in k)), Conjugation()),
        ("log_wave_bloch", ledger_toy._ledger_log_wave_xla, case(r, k), case(shifted, k), BlochPhaseLog(k, translation)),
        (
            "det_parity",
            ledger_toy._ledger_det_xla,
            case([[0.1, 0.2], [0.3, 0.7]]),
            case([[0.3, 0.7], [0.1, 0.2]]),
            PermutationParity((1, 0)),
        ),
        (
            "square_relabel",
            ledger_toy._ledger_square_xla,
            case([1.0, 2.0, 3.0]),
            case([3.0, 1.0, 2.0]),
            OutputPermutation((2, 0, 1)),
        ),
    ]
    for name, function, x, tx, output_map in checks:
        with session.node(node(name)) as run:
            compare_invariance(function, x, tx, output_map)
        assert run.problems() == []
    with session.node(node("wave_bloch")), pytest.raises(LedgerComparisonError, match="max\\|x - ref\\|"):
        compare_invariance(ledger_toy._ledger_wave_xla, case(r, k), case(shifted, k), BlochPhase(k, (1.0, 0.0, 0.0)))
    with session.node(node("square_relabel")), pytest.raises(LedgerComparisonError, match="no row"):
        compare_invariance(ledger_toy._ledger_square_xla, case([1.0, 2.0]), case([2.0, 1.0]), PermutationParity((1, 0)))
    with session.node(node("square_relabel")), pytest.raises(LedgerComparisonError, match="output map is one of"):
        compare_invariance(ledger_toy._ledger_square_xla, case([1.0, 2.0]), case([2.0, 1.0]), np.flip)
    with pytest.raises(TypeError, match="permutation"):
        PermutationParity((0, 0))


def test_pole_orders_are_refused_until_the_determinant_state_is_supplied_except_on_exact_rows(session):
    with session.node(node("value_pole")), pytest.raises(LedgerComparisonError, match="pole order 1 or 2"):
        compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, case([1.0]))
    with session.node(node("pair_leaf_pole")), pytest.raises(LedgerComparisonError, match="pole order 1 or 2"):
        compare_invariance(ledger_toy._ledger_pair_xla, case([1.0]), case([1.0]))
    with session.node(node("pair_exact_pole")) as run:
        compare_invariance(ledger_toy._ledger_pair_xla, case([1.0]), case([1.0]))
    with session.node(node("pair")) as run_pair:
        compare(ledger_toy._ledger_pair_xla, ledger_toy._ledger_pair_debug, case([1.0, 3.0]))
    assert run.problems() == [] and run_pair.problems() == []
    with session.node(node("pair_wrong_leaves")), pytest.raises(LedgerComparisonError, match="pole orders name the leaves"):
        compare_invariance(ledger_toy._ledger_pair_xla, case([1.0]), case([1.0]))


@pytest.mark.parametrize(
    ("call", "finding", "name"),
    [
        (
            lambda: compare(ledger_toy._ledger_unmarked, ledger_toy._ledger_value_debug, case([1.0])),
            "not a marked",
            "value_xla",
        ),
        (lambda: compare(ledger_toy._ledger_value_helper, ledger_toy._ledger_value_debug, case([1.0])), "support", "value_xla"),
        (
            lambda: compare(ledger_toy._ledger_cube_jvp, ledger_toy._ledger_cube_debug, case([1.0])),
            "derivative rule",
            "value_xla",
        ),
        (
            lambda: compare(ledger_toy.ledger_value, ledger_toy._ledger_value_debug, case([1.0])),
            "names its backend",
            "value_xla",
        ),
        (
            lambda: compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, case([1.0]), backend="xla"),
            "only for an api",
            "value_xla",
        ),
        (
            lambda: compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_xla, case([1.0])),
            "compare takes",
            "value_xla",
        ),
        (lambda: compare_mixed(ledger_toy._ledger_value_debug, case([1.0])), "production or an api", "value_xla"),
        (
            lambda: compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, lambda: ([1.0], {})),
            "args tuple",
            "value_xla",
        ),
        (
            lambda: compare(
                ledger_toy.ledger_value, ledger_toy._ledger_value_debug, lambda: ((1.0,), {"backend": "xla"}), backend="xla"
            ),
            "not an input of the case",
            "value_api_xla",
        ),
    ],
)
def test_the_comparator_refuses_forms_it_does_not_define(session, call, finding, name):
    with session.node(node(name)), pytest.raises(LedgerComparisonError, match=finding):
        call()


def test_outside_a_session_node_the_comparator_refuses(monkeypatch):
    monkeypatch.setattr(comparator, "_SESSIONS", [])
    with pytest.raises(LedgerComparisonError, match="inside a test node"):
        compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, case([1.0]))


@pytest.mark.parametrize(
    ("value", "reference", "finding"),
    [
        ((np.zeros(2), np.zeros(2)), [np.zeros(2), np.zeros(2)], "different structures"),
        ({"a": np.zeros(2)}, {"b": np.zeros(2)}, "different structures"),
        (np.zeros(2), np.zeros(3), "shapes"),
        (np.array([1, 2]), np.array([1, 3]), "integer leaves differ"),
        (np.array([1, 2]), np.array([1.0, 2.0]), "integer leaf is compared with a floating leaf"),
        (np.array([1.0]), np.array([1.0 + 0j]), "is compared with a"),
        (np.array([np.nan]), np.array([np.nan]), "not finite"),
    ],
)
def test_outputs_are_judged_leaf_by_leaf_in_their_own_forms(session, value, reference, finding):
    row = session._rows[node("value_xla")][next(iter(session._rows[node("value_xla")]))]
    failures, _e = comparator._judge(row, value, reference, 1.0)
    assert any(finding in f for f in failures), failures


@pytest.mark.parametrize("leaf", [None, "1.0", object(), np.array(["a"])])
def test_an_output_leaf_that_is_not_a_number_is_refused(leaf):
    with pytest.raises(LedgerComparisonError, match="output leaf"):
        comparator._flatten((np.zeros(1), leaf))


def test_jqmc_pytree_outputs_are_compared_leaf_by_leaf_and_foreign_pytrees_are_refused(session):
    row = next(iter(session._rows[node("value_xla")].values()))
    reference = Jastrow_data(Jastrow_one_body_data(jastrow_1b_param=1.0), Jastrow_two_body_data(jastrow_2b_param=2.0))
    equal = Jastrow_data(Jastrow_one_body_data(jastrow_1b_param=1.0), Jastrow_two_body_data(jastrow_2b_param=2.0))
    failures, measured = comparator._judge(row, equal, reference, 1e-8)
    assert failures == [] and measured == 0.0

    different = equal.replace(jastrow_one_body_data=equal.jastrow_one_body_data.replace(jastrow_1b_param=1.0 + 1e-5))
    failures, _measured = comparator._judge(row, different, reference, 1e-8)
    assert any("jastrow_one_body_data/jastrow_1b_param" in finding for finding in failures)
    wrong_poles = replace(row, pole_order={"another/leaf": 0})
    failures, _measured = comparator._judge(wrong_poles, equal, reference, 1e-8)
    assert failures and "pole orders name the leaves" in failures[0]

    @struct.dataclass
    class Foreign:
        value: object

    for foreign in (Foreign(np.array([1.0])), FrozenDict({"value": np.array([1.0])})):
        with pytest.raises(LedgerComparisonError, match=r"not an array or a number|not a jqmc dataclass"):
            comparator._flatten(foreign)

    structure, leaves = comparator._flatten(reference)
    rebuilt = comparator._rebuild(structure, iter(Conjugation().apply(leaf) for _path, leaf in leaves))
    rebuilt_structure, rebuilt_leaves = comparator._flatten(rebuilt)
    assert rebuilt_structure == structure and type(rebuilt) is Jastrow_data
    assert all(np.array_equal(actual, np.conj(original)) for (_path, actual), (_other, original) in zip(rebuilt_leaves, leaves))


def test_the_in_run_records_are_the_rows_of_the_node(session):
    with session.node(node("value_xla")) as run:
        pass
    assert run.problems() == [
        f"missing comparison of row toy.toml row 3 (production-vs-debug {ROWS[3]['a']} vs {ROWS[3]['b']})"
    ]
    with session.node(node("value_xla")) as run:
        compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, case([1.0]))
        compare(ledger_toy._ledger_value_xla, ledger_toy._ledger_value_debug, case([1.0]))
    assert any("made 2 times" in p for p in run.problems())
    with session.node(node("value_xla")) as run, pytest.raises(LedgerComparisonError, match="no row"):
        compare(ledger_toy._ledger_value_rust, ledger_toy._ledger_value_debug, case([1.0]))
    assert any("comparison with no row" in p for p in run.problems())
    with session.node(node("chain")) as run:
        with pytest.raises(LedgerComparisonError):  # a failure the test catches itself is still red
            compare(ledger_toy._ledger_chain_xla, ledger_toy._ledger_chain_debug, case([1e16, 1.0, -1e16, 1.0], 2))
    assert any("failed comparison" in p for p in run.problems())
    for outcome in ("skipped", "xfailed"):
        with session.node(node("value_xla")) as run:
            run.outcomes.add(outcome)
        assert run.problems() == [f"has 1 ledger row(s) in the full lane and was reported {outcome}"]
    with session.node(node("value_mixed")) as run:  # its only row is of the mixed lane
        run.outcomes.add("skipped")
    assert run.problems() == []


def test_measuring_mode_measures_the_unmeasured_zones_and_judges_the_measured_ones(tmp_path, full_mode):
    path = tmp_path / "measure.jsonl"
    text = TABLE.replace('[zone.ao_eval]\nowner = "ao"\nfp64 = 1e-15', '[zone.ao_eval]\nowner = "ao"\nfp64 = "unmeasured"')
    text = text.replace(
        '[zone.ao_bloch_eval]\nowner = "ao"\nfp64 = 1e-14',
        '[zone.ao_bloch_eval]\nowner = "ao"\nfp64 = "unmeasured"',
    )
    directory = tmp_path / "measuring"
    directory.mkdir()
    table, rows = ledger_rows.load(directory, ROWS, text)
    measuring = Session(table, rows, "full", path)
    with measuring.node(node("value_debugs")):  # its ao_eval entry is unmeasured
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))
    with measuring.node(node("value_debugs_bound")):  # a named bound: judged, not measured
        compare(ledger_toy._ledger_value_debug, ledger_toy._ledger_value_scaled_debug, case([1.0, 2.0]))
    with measuring.node(node("wave_bloch")):  # unmeasured zone invariance: recorded for later judgement, not population
        k, translation = (0.7,), (2.0,)
        compare_invariance(ledger_toy._ledger_wave_xla, case([0.3], k), case([2.3], k), BlochPhase(k, translation))
    with measuring.node(node("chain")), pytest.raises(LedgerComparisonError, match=r"t = 0.0"):  # measured entry is judged
        compare(ledger_toy._ledger_chain_xla, ledger_toy._ledger_chain_debug, case([1e16, 1.0, -1e16, 1.0], 2))
    with measuring.node(node("chain_restart")), pytest.raises(LedgerComparisonError):  # an exact row is still judged
        compare_history(
            ledger_toy._ledger_chain_xla, "restart", case([1e16, 1.0, -1e16, 1.0], 1), case([1e16, 1.0, -1e16, 1.0], 2)
        )
    lines = read_lines([path])
    assert [line["test"] for line in lines] == [node("value_debugs"), node("wave_bloch")]
    assert lines[0]["test"] == node("value_debugs")
    first = lines[0]
    assert (first["entry"], first["zones"], first["module"]) == ("fp64", ["ao_eval"], ledger_rows.TOY)
    assert first["e"] == (6 * 2.0**-50) / (1.0 + 6 * (1 + 2.0**-50))
    assert first["lane"]["precision"] == "full" and set(first["lane"]) == {"precision", "platform", "jax", "commit"}


def test_the_entry_is_ten_times_the_maximum_rounded_up_to_a_125_step():
    assert roundup_125(Decimal("3.1e-14")) == Decimal("5e-14")
    assert roundup_125(Decimal("1e-13")) == Decimal("1e-13")
    assert roundup_125(Decimal("5.000001e-7")) == Decimal("1e-6")
    assert entry_from_max(3.1e-15) == 5e-14
    assert entry_from_max(1e-14) == 1e-13
    assert entry_from_max(1.5e-16) == 2e-15
    assert entry_from_max(0.0) == 0.0


def _line(module, zones, e, entry="fp64", lane=("cpu", "0.7.2"), commit="head"):
    return {
        "lane": {
            "precision": "full" if entry == "fp64" else "mixed",
            "platform": lane[0],
            "jax": lane[1],
            "commit": commit,
        },
        "entry": entry,
        "zones": zones,
        "module": module,
        "test": "tests/t.py::x",
        "kind": "production-vs-debug" if entry == "fp64" else "mixed-vs-full",
        "a": f"{module}:f",
        "b": f"{module}:g",
        "backend": None,
        "e": e,
    }


def test_the_merge_takes_the_maximum_over_lanes_from_the_owning_layer_only(tmp_path):
    table_path = tmp_path / "tolerances.toml"
    table_path.write_text(
        TABLE.replace(
            'owner = "layer-0"\nfp64 = 0.0\nmixed = 0.0', 'owner = "unassigned"\nfp64 = "unmeasured"\nmixed = "unmeasured"'
        )
    )
    table = load_table(table_path, zones=ledger_rows.TOY_ZONES)
    layer_of = {"m.ao": "ao", "m.det": "determinant-and-jastrow"}
    lines = [
        _line("m.ao", ["ao_eval"], 3.1e-16),
        _line("m.ao", ["ao_eval"], 1.2e-15, lane=("gpu", "0.7.2")),  # the maximum over lanes
        _line("m.det", ["ao_eval", "det_eval"], 9e-13),  # a later layer: does not raise ao_eval
        _line("m.ao", ["ao_eval"], 4e-8, entry="mixed"),
        _line("m.det", ["det_eval", HOST_FP64_ZONE], 0.0),
        _line("m.ao", [HOST_FP64_ZONE], 0.0),  # the lowest layer crossing the unassigned host zone owns it
    ]
    path = tmp_path / "lanes.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result = merge(read_lines([tmp_path]), table, layer_of)
    assert result["ao_eval"]["fp64"]["count"] == 2 and result["ao_eval"]["fp64"]["max"] == 1.2e-15
    assert result["ao_eval"]["fp64"]["value"] == 2e-14 and len(result["ao_eval"]["fp64"]["lanes"]) == 2
    assert result["ao_eval"]["fp64"]["by_lane"] == [
        {"lane": {"precision": "full", "platform": "cpu", "jax": "0.7.2"}, "max": 3.1e-16},
        {"lane": {"precision": "full", "platform": "gpu", "jax": "0.7.2"}, "max": 1.2e-15},
    ]
    assert result["ao_eval"]["mixed"]["value"] == 5e-7
    assert result["det_eval"]["fp64"]["value"] == 1e-11
    assert result[HOST_FP64_ZONE]["fp64"] == {
        **result[HOST_FP64_ZONE]["fp64"],
        "owner": "ao",
        "owner_assigned": False,
        "count": 1,
        "value": 0.0,
    }
    # Layer-scoped calibration proposes only entries explicitly reset to unmeasured;
    # the unscoped report above still includes the already-measured ao_eval entries.
    assert set(merge(lines, table, layer_of, layer="ao")) == {HOST_FP64_ZONE, "without_measurement"}
    with pytest.raises(ValueError, match="not on the migrated list"):
        merge(lines, table, {"m.ao": "ao"})
    path.write_text(json.dumps({**lines[0], "e": -1.0}) + "\n")
    with pytest.raises(ValueError, match="finite float"):
        read_lines([path])


def test_the_write_fills_only_the_unmeasured_entries_of_the_layer_and_refuses_what_it_cannot_prove(tmp_path):
    import tomlkit

    table_path = tmp_path / "tolerances.toml"
    shutil.copyfile(TABLE_PATH, table_path)
    zones = ("ao_eval", "ao_bloch_eval", "ao_grad_lap", HOST_FP64_ZONE)
    lines = [
        _line("jqmc.atomic_orbital", [zone], 1e-15 if entry == "fp64" else 1e-7, entry=entry)
        for zone in zones
        for entry in ("fp64", "mixed")
    ]
    layer_of = {"jqmc.atomic_orbital": "ao"}
    merged = merge(lines, load_table(table_path), layer_of, layer="ao")
    before = load_table(table_path)
    original_bytes = table_path.read_bytes()
    write_table(table_path, merged, lines, "ao", "head")
    after = load_table(table_path)
    assert after.zones[HOST_FP64_ZONE].owner == "ao"
    assert all(getattr(after.zones[zone], entry) is not None for zone in zones for entry in ("fp64", "mixed"))
    assert after.zones["det_eval"] == before.zones["det_eval"] and after.bounds == before.bounds
    assert table_path.read_text().index("[zone.ao_eval]") < table_path.read_text().index("[zone.mo_eval]")
    written_bytes = table_path.read_bytes()
    with pytest.raises(LedgerError, match="already measured"):
        write_table(table_path, merged, lines, "ao", "head")
    assert table_path.read_bytes() == written_bytes

    partial = tmp_path / "partial-reset.toml"
    shutil.copyfile(TABLE_PATH, partial)
    partial_document = tomlkit.parse(partial.read_text())
    for zone in ("ao_eval", "ao_bloch_eval", "ao_grad_lap"):
        partial_document["zone"][zone]["fp64"] = 2e-14
        partial_document["zone"][zone]["mixed"] = 5e-7
    partial_document["zone"]["ao_eval"]["mixed"] = "unmeasured"
    partial.write_text(tomlkit.dumps(partial_document))
    partial_lines = [line for line in lines if line["zones"] == ["ao_eval"]]
    partial_merged = merge(partial_lines, load_table(partial), layer_of, layer="ao")
    assert set(partial_merged["ao_eval"]) == {"mixed"}
    write_table(partial, partial_merged, partial_lines, "ao", "head")
    partial_after = load_table(partial)
    assert partial_after.zones["ao_eval"].fp64 == 2e-14
    assert partial_after.zones["ao_eval"].mixed is not None

    fabricated = {**partial_merged, "ao_eval": {"fp64": merged["ao_eval"]["fp64"]}}
    with pytest.raises(LedgerError, match="already measured"):
        write_table(partial, fabricated, partial_lines, "ao", "head")

    missing = tmp_path / "missing-owned.toml"
    shutil.copyfile(TABLE_PATH, missing)
    missing_lines = [line for line in lines if line["zones"] != ["ao_grad_lap"]]
    missing_merged = merge(missing_lines, load_table(missing), layer_of, layer="ao")
    with pytest.raises(LedgerError, match="has no measurement line"):
        write_table(missing, missing_merged, missing_lines, "ao", "head")
    assert missing.read_bytes() == original_bytes

    for bad_lines, finding in [
        ([{**lines[0], "lane": {**lines[0]["lane"], "commit": ""}}, *lines[1:]], "branch HEAD"),
        ([{**lines[0], "lane": {**lines[0]["lane"], "commit": "foreign"}}, *lines[1:]], "branch HEAD"),
    ]:
        fresh = tmp_path / f"{finding.replace(' ', '-')}-{bad_lines[0]['lane']['commit'] or 'missing'}.toml"
        shutil.copyfile(TABLE_PATH, fresh)
        bad_merged = merge(bad_lines, load_table(fresh), layer_of, layer="ao")
        with pytest.raises(LedgerError, match=finding):
            write_table(fresh, bad_merged, bad_lines, "ao", "head")
        assert fresh.read_bytes() == TABLE_PATH.read_bytes()

    fresh = tmp_path / "invariance.toml"
    shutil.copyfile(TABLE_PATH, fresh)
    invariance = {**lines[0], "kind": "invariance", "e": 1e-3}
    all_lines = [*lines, invariance]
    with pytest.raises(LedgerError, match="exceeds"):
        write_table(fresh, merge(all_lines, load_table(fresh), layer_of, layer="ao"), all_lines, "ao", "head")
    assert fresh.read_bytes() == TABLE_PATH.read_bytes()

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(LedgerError, match="contains no"):
        read_lines([empty])
    nested = tmp_path / "nested" / "lane"
    nested.mkdir(parents=True)
    (nested / "measure.jsonl").write_text(json.dumps(lines[0]) + "\n")
    assert read_lines([nested.parent]) == [lines[0]]
