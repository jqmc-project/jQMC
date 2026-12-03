"""Block-mean history rows and the selection of their length, on hand-evaluated integers."""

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

import math

import numpy as np
import pytest

from jqmc import _block_history
from jqmc._block_history import RestartSizeTerms
from jqmc._setting import (
    ATOL_REDUCTION_ORDER,
    MCMC_MAX_WARMUP_UNIT_FRACTION,
    RESTART_CHK_BYTES_PER_GB,
    RTOL_REDUCTION_ORDER,
)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

# Fixed part 1000 bytes; a row is 100 bytes, or 150 bytes once blocks are longer than one step.
_TERMS = RestartSizeTerms(fixed_nbytes=1000, row_nbytes=100, blocked_row_nbytes=100)
_TERMS_WIDER_BLOCKS = RestartSizeTerms(fixed_nbytes=1000, row_nbytes=100, blocked_row_nbytes=150)

# case -> (terms, history bytes allowed, stored steps, requested steps, stored block length, expected block length)
_SELECTION_CASES = {
    "per-step-fits-exactly": (_TERMS, 5000, 0, 50, 1, 1),
    "one-byte-short-doubles": (_TERMS, 4999, 0, 50, 1, 2),
    "two-does-not-fit-takes-ten": (_TERMS, 2400, 0, 50, 1, 10),
    "ten-does-not-fit-takes-twenty": (_TERMS, 400, 0, 50, 1, 20),
    "twenty-does-not-fit-takes-hundred": (_TERMS, 200, 0, 50, 1, 100),
    "stored-length-is-a-floor": (_TERMS, 10**9, 40, 10, 10, 10),
    "lower-limit-on-restart-merges": (_TERMS, 500, 40, 10, 2, 10),
    "partial-block-counts-as-a-row": (_TERMS, 2500, 0, 51, 1, 10),
    "wider-blocked-row-still-two": (_TERMS_WIDER_BLOCKS, 4900, 0, 50, 1, 2),
    "wider-blocked-row-forces-ten": (_TERMS_WIDER_BLOCKS, 3000, 0, 50, 1, 10),
    "no-steps-keeps-stored-length": (_TERMS, 0, 0, 0, 2, 2),
}


@pytest.mark.parametrize("case", sorted(_SELECTION_CASES))
def test_block_length_is_smallest_ladder_value_that_fits(case):
    """The block length is the smallest of 1, 2, 10, 20, 100 that fits, never below the stored one.

    Hand-evaluated integer byte counts: fixed part 1000 bytes and 100 bytes
    per row (150 where a blocked row is wider). The limit is the fixed part
    plus the listed history bytes; the rows at the end of the run are the
    stored plus requested steps divided by the block length, rounded up.
    The cases cover an exact fit, one byte short of it, each ladder step,
    the stored length as a floor under a very large limit, a lower limit on
    a restart, a trailing partial block and the wider blocked row. Exact
    integer comparison; no wavefunction, positions or random draw.
    """
    terms, history_nbytes, stored, requested, current, expected = _SELECTION_CASES[case]
    block_length = _block_history.select_block_length(
        limit_nbytes=terms.fixed_nbytes + history_nbytes,
        terms=terms,
        num_stored_steps=stored,
        num_requested_steps=requested,
        current_block_length=current,
    )
    assert block_length == expected
    assert _block_history.is_ladder_value(block_length)


def test_block_length_ladder_and_limit_conversion():
    """The ladder is 1, 2, 10, 20, 100, 200, 1000 and one GB is 10**9 bytes.

    A limit printed by a message (rounded up to six digits) converts back to
    at least the bytes it was printed for. Values that are not a finite real
    number above zero are refused.
    """
    ladder = _block_history.block_length_ladder()
    assert [next(ladder) for _ in range(7)] == [1, 2, 10, 20, 100, 200, 1000]
    assert [value for value in range(1, 25) if _block_history.is_ladder_value(value)] == [1, 2, 10, 20]
    assert _block_history.restart_limit_nbytes(10.0) == 10 * RESTART_CHK_BYTES_PER_GB
    for nbytes in (1, 123457, 1234567891, 98765432109876):
        printed = float(_block_history.gb_text(nbytes, round_up=True))
        assert _block_history.restart_limit_nbytes(printed) >= nbytes
    for invalid in (True, "10", float("nan"), float("inf"), 0, -1.0):
        with pytest.raises(ValueError, match="max_restart_chk_size_gb"):
            _block_history.restart_limit_nbytes(invalid)


def _two_block_steps():
    """The smallest number of steps for which block length 2 is within the allowed fraction."""
    return math.ceil(2 / MCMC_MAX_WARMUP_UNIT_FRACTION)


def _plan_refusal_cases():
    steps = _two_block_steps()
    half = steps // 2
    fits_blocks = dict(limit_nbytes=1000 + 100 * half, terms=_TERMS, current_block_length=1)
    return {
        "fixed-part-above-limit": (
            dict(limit_nbytes=999, terms=_TERMS, num_stored_steps=0, num_requested_steps=steps, current_block_length=1),
            "below the part of the restart checkpoint that does not grow with the steps: 0.000001 GB",
        ),
        "one-row-above-limit": (
            dict(limit_nbytes=1050, terms=_TERMS, num_stored_steps=0, num_requested_steps=steps, current_block_length=1),
            r"and one history row \(0.0000001 GB\)",
        ),
        "block-above-fraction": (
            dict(fits_blocks, num_stored_steps=0, num_requested_steps=steps - 2),
            rf"history block length L = 2 for {steps - 2} measurement steps.*must not exceed {MCMC_MAX_WARMUP_UNIT_FRACTION:g} "
            rf"of the number of steps.*at least {_block_history.gb_text(1000 + 100 * (steps - 2), round_up=True)} "
            r"\(block length 1\)",
        ),
        "stored-block-above-fraction": (
            dict(limit_nbytes=10**9, terms=_TERMS, num_stored_steps=10, num_requested_steps=10, current_block_length=2),
            rf"stored history has block length L = 2, which cannot be lowered.*Request at least {steps - 10} steps",
        ),
        "optimization-needs-blocks": (
            dict(fits_blocks, num_stored_steps=0, num_requested_steps=steps, for_optimization=True),
            rf"Wavefunction optimization needs one history row per measurement step, but {steps} measurement steps "
            rf".*block length L = 2.*at least {_block_history.gb_text(1000 + 100 * steps, round_up=True)}",
        ),
        "optimization-on-blocked-checkpoint": (
            dict(
                limit_nbytes=10**9,
                terms=_TERMS,
                num_stored_steps=steps,
                num_requested_steps=steps,
                current_block_length=2,
                for_optimization=True,
            ),
            "the checkpoint history has block length L = 2. Start the optimization from the Hamiltonian file",
        ),
        "warmup-off-block-boundary": (
            dict(fits_blocks, num_stored_steps=0, num_requested_steps=steps, num_warmup_steps=41, num_bin_blocks=10),
            r"num_mcmc_warmup_steps = 41 is not a multiple of the history block length L = 2 of this run.*"
            r"nearest valid values are 40 and 42",
        ),
        "bins-above-blocks": (
            dict(fits_blocks, num_stored_steps=0, num_requested_steps=steps, num_warmup_steps=40, num_bin_blocks=half - 19),
            rf"num_mcmc_bin_blocks = {half - 19} is larger than the number of history blocks after the warmup: "
            rf"{half - 20} blocks of L = 2.*largest valid value is {half - 20}",
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "fixed-part-above-limit",
        "one-row-above-limit",
        "block-above-fraction",
        "stored-block-above-fraction",
        "optimization-needs-blocks",
        "optimization-on-blocked-checkpoint",
        "warmup-off-block-boundary",
        "bins-above-blocks",
    ],
)
def test_run_plan_refuses_before_sampling_and_names_valid_values(case):
    """Each rule that depends on the block length is a refusal that names the valid values.

    The step count is the smallest one that allows block length 2, computed
    from MCMC_MAX_WARMUP_UNIT_FRACTION; the limit holds half as many
    100-byte rows over a 1000-byte fixed part, so the plan needs block
    length 2. Refused: a fixed part, or one row, above the limit; a block
    length above the fraction (naming the limit for block length 1); a
    stored block length above the fraction (naming the additional steps);
    an optimization that would need blocks, and one continued from a blocked
    checkpoint; a warmup off a block boundary (naming both neighbours); more
    bins than blocks (naming the largest count). The same inputs with a
    valid warmup and bin count return block length 2.
    """
    steps = _two_block_steps()
    accepted = _block_history.plan_mcmc_block_length(
        limit_nbytes=1000 + 100 * (steps // 2),
        terms=_TERMS,
        num_stored_steps=0,
        num_requested_steps=steps,
        current_block_length=1,
        num_warmup_steps=40,
        num_bin_blocks=steps // 2 - 20,
    )
    assert accepted == 2
    arguments, message = _plan_refusal_cases()[case]
    with pytest.raises(ValueError, match=f"(?s){message}.*Nothing was sampled"):
        _block_history.plan_mcmc_block_length(**arguments)


def test_warmup_rows_and_stored_layout_checks():
    """The warmup maps to a row index; analysis-time violations and bad stored attributes are named.

    A history of 201 steps with block length 2 has 101 rows, the last one a
    partial block: a warmup of 40 steps starts at row 20 and leaves 81
    blocks. A warmup of 41 and 82 bins are refused. Stored attributes are
    consistent only for a ladder value with partial = steps modulo length.
    """
    layout = dict(num_steps=201, block_length=2, source="the stored history")
    assert _block_history.num_history_rows(201, 2) == 101
    assert _block_history.warmup_rows(40, 81, **layout) == 20
    assert _block_history.warmup_rows(7, 3, num_steps=10, block_length=1, source="the stored history") == 7
    with pytest.raises(ValueError, match="L = 2 of the stored history.*nearest valid values are 40 and 42"):
        _block_history.warmup_rows(41, 10, **layout)
    with pytest.raises(ValueError, match="81 blocks of L = 2.*largest valid value is 81"):
        _block_history.warmup_rows(40, 82, **layout)
    assert _block_history.history_layout_problems(2, 1, 201) == []
    assert _block_history.history_layout_problems(1, 0, 7) == []
    assert len(_block_history.history_layout_problems(5, 1, 201)) == 1
    assert len(_block_history.history_layout_problems(2, 0, 201)) == 1
    assert len(_block_history.history_layout_problems(2, True, 201)) == 1


def _dyadic_steps(num_steps, block_length, complex_values):
    """Integer values and weights whose block means are exact binary fractions.

    Within a block the weights are 1, 1, 2, 4, ...: each later step then
    contributes exactly one half of the block weight after it. The second
    walker carries four times the weight of the first.
    """
    position = np.arange(num_steps) % block_length
    weights = np.where(position == 0, 1.0, 2.0 ** np.maximum(position - 1, 0))[:, None] * np.array([1.0, 4.0])
    step = np.arange(num_steps, dtype=np.float64)[:, None, None]
    walker = np.arange(2, dtype=np.float64)[None, :, None]
    leaf = np.arange(3, dtype=np.float64)[None, None, :]
    values = 3.0 * step - 5.0 * walker + step * leaf - 7.0
    if complex_values:
        values = values + 1j * (2.0 * step + walker - leaf)
    return weights, values


def _block_sums(weights, values, block_length):
    starts = np.arange(0, weights.shape[0], block_length)
    return np.add.reduceat(weights, starts, axis=0), np.add.reduceat(weights[:, :, None] * values, starts, axis=0)


@pytest.mark.parametrize("block_length", [1, 2, 10])
@pytest.mark.parametrize("complex_values", [False, True])
def test_writer_rows_hold_block_weight_sums_and_weighted_means(block_length, complex_values):
    """Steps written in uneven slabs give rows whose weight times mean is the block sum.

    Twenty-three steps of two walkers with a three-component leaf are written
    in slabs of 1, 4, 7 and 11 steps, so slab boundaries fall inside blocks,
    and a list-backed store receives the same values one step at a time.
    Block lengths 2 and 10 leave a trailing partial block of one and three
    steps. Weights 1, 1, 2, 4, ... make every block mean an exact binary
    fraction, so the comparison with the directly summed blocks is exact.
    With block length 1 the stored bytes are the input bytes.
    """
    num_steps = 23
    weights, values = _dyadic_steps(num_steps, block_length, complex_values)
    writer = _block_history.BlockHistoryWriter(block_length=block_length, num_stored_steps=0)
    num_rows = writer.num_new_rows(num_steps)
    stored_weights = np.zeros((num_rows, 2))
    stored_values = np.zeros((num_rows, 2, 3), dtype=values.dtype)
    start = 0
    for size in (1, 4, 7, 11):
        writer.begin_steps(weights[start : start + size], stored_weights)
        writer.write_steps(stored_values, values[start : start + size])
        writer.write_weights(stored_weights, weights[start : start + size])
        writer.end_steps()
        start += size
    one_step_writer = _block_history.BlockHistoryWriter(block_length=block_length, num_stored_steps=0)
    list_weights = np.zeros((num_rows, 2))
    row_list = []
    for step in range(num_steps):
        one_step_writer.begin_steps(weights[step : step + 1], list_weights)
        one_step_writer.write_weights(list_weights, weights[step : step + 1])
        row_list.append(np.array(values[step]))
        one_step_writer.end_steps([row_list])

    expected_weights, expected_sums = _block_sums(weights, values, block_length)
    assert writer.num_steps == num_steps
    assert writer.num_rows == num_rows == math.ceil(num_steps / block_length)
    assert writer.partial_steps == num_steps % block_length
    np.testing.assert_array_equal(stored_weights, expected_weights)
    np.testing.assert_array_equal(stored_weights[:, :, None] * stored_values, expected_sums)
    np.testing.assert_array_equal(list_weights, expected_weights)
    np.testing.assert_array_equal(np.asarray(row_list), stored_values)
    if block_length == 1:
        assert stored_values.tobytes() == values.tobytes()
        assert stored_weights.tobytes() == weights.tobytes()


@pytest.mark.parametrize("as_list", [False, True])
def test_merging_rows_keeps_every_weighted_sum(as_list):
    """Merging five rows into one keeps the weight sums and the weighted sums, with a short last group.

    Twelve rows of two walkers: two whole groups of five and a last group of
    two, which is the new partial block. Row weights 1, 1, 2, 4, 8 within a
    group (sum 16) and integer row means make the merged means exact. The
    second walker of the first group has zero weight: its merged weight is
    zero and its merged mean is the first row of the group.
    """
    position = np.arange(12) % 5
    weights = np.where(position == 0, 1.0, 2.0 ** np.maximum(position - 1, 0))[:, None] * np.array([1.0, 2.0])
    weights[:5, 1] = 0.0
    means = (np.arange(12 * 2 * 3, dtype=np.float64).reshape(12, 2, 3) - 20.0) * (1.0 + 2.0j)
    merged_weights = _block_history.merge_weights(weights, 5)
    merged = _block_history.merge_rows(list(means) if as_list else means, weights, 5)
    assert isinstance(merged, list) == as_list
    merged = np.asarray(merged)
    starts = np.arange(0, 12, 5)
    np.testing.assert_array_equal(merged_weights, np.add.reduceat(weights, starts, axis=0))
    expected_sums = np.add.reduceat(weights[:, :, None] * means, starts, axis=0)
    np.testing.assert_array_equal(merged_weights[:, :, None] * merged, expected_sums)
    assert merged.shape == (3, 2, 3)
    assert merged_weights[0, 1] == 0.0
    np.testing.assert_array_equal(merged[0, 1], means[0, 1])


# --------------------------------------------------------------------------------------
# Seeded synthetic data against a contraction written here (plain NumPy sums per block).
# --------------------------------------------------------------------------------------

_NUM_WALKERS = 3
# Trailing shapes of the stored arrays: a scalar, (atoms, 3), (3, 3) and a parameter-block vector.
_TRAILING_SHAPES = ((), (4, 3), (3, 3), (7,))
_LADDER_LENGTHS = (1, 2, 10, 20)


def _synthetic_steps(seed, num_steps, trailing, values_kind):
    """Seeded weights in (0, 1] and values of one stored dtype; one walker has a zero-weight stretch."""
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.05, 1.0, (num_steps, _NUM_WALKERS))
    # A whole block of zero weight (for every block length used here) and an isolated zero step.
    weights[20:40, 1] = 0.0
    weights[num_steps - 2, 2] = 0.0
    shape = (num_steps, _NUM_WALKERS, *trailing)
    values = rng.standard_normal(shape)
    if values_kind == "complex128":
        values = values + 1j * rng.standard_normal(shape)
    return weights, values.astype(values_kind)


def _direct_contraction(weights, values, block_length):
    """Block weight sums and block sums of ``w * x``, formed directly; does not call the component."""
    num_steps = weights.shape[0]
    weight_sums, weighted_sums = [], []
    for start in range(0, num_steps, block_length):
        block_weights = np.asarray(weights[start : start + block_length], dtype=np.float64)
        block_values = np.asarray(values[start : start + block_length])
        expanded = block_weights.reshape(block_weights.shape + (1,) * (block_values.ndim - 2))
        weight_sums.append(block_weights.sum(axis=0))
        weighted_sums.append((expanded * block_values).sum(axis=0))
    return np.asarray(weight_sums), np.asarray(weighted_sums)


def _assert_rows_are_contraction(stored_weights, stored_values, weights, values, block_length, label):
    """Stored rows against the direct contraction: weight sums, weighted sums and weighted means."""
    weight_sums, weighted_sums = _direct_contraction(weights, values, block_length)
    stored_values = np.asarray(stored_values)
    assert stored_weights.shape == weight_sums.shape, label
    assert stored_values.shape == weighted_sums.shape, label
    expanded = weight_sums.reshape(weight_sums.shape + (1,) * (stored_values.ndim - 2))
    tolerance = dict(atol=ATOL_REDUCTION_ORDER, rtol=RTOL_REDUCTION_ORDER, equal_nan=False, err_msg=label)
    np.testing.assert_allclose(stored_weights, weight_sums, **tolerance)
    np.testing.assert_allclose(expanded * stored_values, weighted_sums, **tolerance)
    nonzero = np.broadcast_to(expanded != 0, weighted_sums.shape)
    means = np.divide(weighted_sums, expanded, out=np.zeros_like(weighted_sums), where=nonzero)
    np.testing.assert_allclose(np.where(nonzero, stored_values, 0), means, **tolerance)
    assert np.all(np.isfinite(stored_values)), label


def _slab_plans(block_length, num_steps):
    """Slab sizes whose cuts fall at every position of a block, plus one step at a time and one slab."""
    plans = {"one-step": [1], "whole": [num_steps], "block": [block_length], "block-plus-one": [block_length + 1]}
    plans["uneven"] = [3, 1, block_length + 2, 2 * block_length, 5]
    for offset in range(1, block_length):
        plans[f"first-cut-at-{offset}"] = [offset, block_length]
    return plans


def _write_in_slabs(writer, stores, weights, values_by_name, plan, first_step, stop_step):
    """Write the steps ``first_step <= step < stop_step`` through the writer, cycling over ``plan``."""
    step, index = first_step, 0
    while step < stop_step:
        size = min(plan[index % len(plan)], stop_step - step)
        index += 1
        writer.begin_steps(weights[step : step + size], stores["weights"])
        for name, values in values_by_name.items():
            writer.write_steps(stores[name], values[step : step + size])
        writer.write_weights(stores["weights"], weights[step : step + size])
        writer.end_steps()
        step += size


@pytest.mark.parametrize("values_kind", ["float64", "complex128"])
@pytest.mark.parametrize("block_length", _LADDER_LENGTHS)
def test_array_rows_equal_direct_contraction_for_every_slab_cut(block_length, values_kind):
    """Array-backed rows equal the direct per-block contraction however the steps are cut into slabs.

    Seeded synthetic steps of three walkers, weights in (0, 1] as the driver
    produces them, with a twenty-step stretch and one isolated step of zero
    weight; values of the stored dtype with trailing shapes (), (4, 3),
    (3, 3) and (7,). For each block length the step count leaves a trailing
    partial block. Every slab plan is written through the component: one
    step at a time, one slab, whole blocks, and for every position inside a
    block a plan whose first cut falls there, so the chunk route is covered
    at every cut. The reference is formed here by plain NumPy sums over each
    block and never calls the component. Weight sums, weighted sums and
    weighted means agree at the reduction-order tolerance; a zero-weight
    block stays finite.
    """
    num_steps = 3 * block_length + max(1, block_length // 2) + 40
    weights, _ = _synthetic_steps(2026, num_steps, (), values_kind)
    values_by_name = {
        f"trailing-{trailing}": _synthetic_steps(2026 + index, num_steps, trailing, values_kind)[1]
        for index, trailing in enumerate(_TRAILING_SHAPES)
    }
    for plan_name, plan in _slab_plans(block_length, num_steps).items():
        writer = _block_history.BlockHistoryWriter(block_length=block_length, num_stored_steps=0)
        num_rows = writer.num_new_rows(num_steps)
        stores = {"weights": np.zeros((num_rows, _NUM_WALKERS))}
        for name, values in values_by_name.items():
            stores[name] = np.zeros((num_rows, *values.shape[1:]), dtype=values.dtype)
        _write_in_slabs(writer, stores, weights, values_by_name, plan, 0, num_steps)
        assert writer.num_steps == num_steps and writer.partial_steps == num_steps % block_length
        for name, values in values_by_name.items():
            label = f"L={block_length} {values_kind} plan={plan_name} {name}"
            assert stores[name].dtype == values.dtype, label
            _assert_rows_are_contraction(stores["weights"], stores[name], weights, values, block_length, label)


@pytest.mark.parametrize("values_kind", ["float64", "complex128"])
@pytest.mark.parametrize("block_length", _LADDER_LENGTHS)
def test_list_rows_equal_direct_contraction(block_length, values_kind):
    """List-backed rows, appended one step at a time and folded, equal the direct contraction.

    The derivative stores of the driver are lists of per-step arrays. The
    same seeded steps as for the arrays, with parameter-block trailing
    shapes (), (7,) and (4, 5), in float64 and complex128 (the dtypes the
    driver stores in both precision modes). Each step is appended and the
    component folds it into the block. A row shared between two lists (the driver aliases a folded entry
    and its restored source) is replaced, not modified: the alias keeps its
    value. The reference is the direct per-block contraction of the stored
    values; with block length 1 the rows are the appended arrays themselves.
    """
    num_steps = 3 * block_length + max(1, block_length // 2) + 40
    weights, _ = _synthetic_steps(2026, num_steps, (), "float64")
    for index, trailing in enumerate(((), (7,), (4, 5))):
        values = _synthetic_steps(3000 + index, num_steps, trailing, values_kind)[1]
        writer = _block_history.BlockHistoryWriter(block_length=block_length, num_stored_steps=0)
        stored_weights = np.zeros((writer.num_new_rows(num_steps), _NUM_WALKERS))
        rows, aliased_first_row = [], None
        for step in range(num_steps):
            writer.begin_steps(weights[step : step + 1], stored_weights)
            writer.write_weights(stored_weights, weights[step : step + 1])
            rows.append(np.array(values[step]))
            if step == 0:
                aliased_first_row = rows[0]
            writer.end_steps([rows])
        label = f"L={block_length} {values_kind} trailing={trailing}"
        _assert_rows_are_contraction(stored_weights, rows, weights, values, block_length, label)
        np.testing.assert_array_equal(aliased_first_row, values[0], err_msg=label)
        if block_length == 1:
            assert all(row.dtype == values.dtype for row in rows), label
            np.testing.assert_array_equal(np.asarray(rows), values, err_msg=label)


@pytest.mark.parametrize("values_kind", ["float64", "complex128"])
def test_chained_merges_and_continued_writing_equal_direct_contraction(values_kind):
    """Merging 1 -> 2 -> 10 -> 20 with ragged tails, then writing on, equals the direct contraction.

    Ninety-seven seeded steps (so every merge leaves a short last group) are
    stored with one row per step, as arrays with trailing shapes () and
    (4, 3) and as a list with trailing shape (7,). The rows are merged by 2,
    by 5 and by 2 again; after each merge they are compared with the direct
    contraction of the per-step data at that block length. After each merge
    twenty-six more steps are written through the component, continuing the
    partial block the merge left, and the comparison is repeated on all
    steps written so far. A stretch of zero weight spans whole blocks.
    """
    total_steps = 97 + 3 * 26
    weights, scalars = _synthetic_steps(515, total_steps, (), values_kind)
    forces = _synthetic_steps(516, total_steps, (4, 3), values_kind)[1]
    derivatives = _synthetic_steps(517, total_steps, (7,), values_kind)[1]
    num_steps = 97
    stored_weights = weights[:num_steps].copy()
    arrays = {"scalar": scalars[:num_steps].copy(), "force": forces[:num_steps].copy()}
    row_list = [np.array(row) for row in derivatives[:num_steps]]
    sources = {"scalar": scalars, "force": forces}
    block_length = 1
    for new_length in (2, 10, 20):
        factor = new_length // block_length
        arrays = {name: _block_history.merge_rows(rows, stored_weights, factor) for name, rows in arrays.items()}
        row_list = _block_history.merge_rows(row_list, stored_weights, factor)
        stored_weights = _block_history.merge_weights(stored_weights, factor)
        block_length = new_length
        for name, rows in arrays.items():
            label = f"{values_kind} merged to L={block_length} {name}"
            assert rows.dtype == sources[name].dtype, label
            _assert_rows_are_contraction(
                stored_weights, rows, weights[:num_steps], sources[name][:num_steps], block_length, label
            )
        label = f"{values_kind} merged to L={block_length} list"
        _assert_rows_are_contraction(
            stored_weights, row_list, weights[:num_steps], derivatives[:num_steps], block_length, label
        )

        writer = _block_history.BlockHistoryWriter(block_length=block_length, num_stored_steps=num_steps)
        assert writer.num_rows == stored_weights.shape[0] and writer.partial_steps == num_steps % block_length
        new_rows = writer.num_new_rows(26)
        stored_weights = np.concatenate([stored_weights, np.zeros((new_rows, _NUM_WALKERS))])
        arrays = {
            name: np.concatenate([rows, np.zeros((new_rows, *rows.shape[1:]), dtype=rows.dtype)])
            for name, rows in arrays.items()
        }
        for step in range(num_steps, num_steps + 26):
            writer.begin_steps(weights[step : step + 1], stored_weights)
            for name, rows in arrays.items():
                writer.write_steps(rows, sources[name][step : step + 1])
            writer.write_weights(stored_weights, weights[step : step + 1])
            row_list.append(np.array(derivatives[step]))
            writer.end_steps([row_list])
        num_steps += 26
        for name, rows in arrays.items():
            label = f"{values_kind} continued at L={block_length} {name}"
            _assert_rows_are_contraction(
                stored_weights, rows, weights[:num_steps], sources[name][:num_steps], block_length, label
            )
        label = f"{values_kind} continued at L={block_length} list"
        _assert_rows_are_contraction(
            stored_weights, row_list, weights[:num_steps], derivatives[:num_steps], block_length, label
        )


# case -> (block length, stored steps, warmup steps, bins, whether the final statistics exist), evaluated by hand:
# rows = ceil(steps / L) (a trailing partial block is a row), rows after the warmup = rows - warmup / L.
_FINAL_OUTPUT_GATE_CASES = {
    "per-step-bins-equal-rows": (1, 40, 0, 40, True),  # 40 rows, 40 bins
    "per-step-one-row-short": (1, 40, 0, 41, False),
    "per-step-warmup-bins-equal-rows": (1, 40, 10, 30, True),  # 40 - 10 = 30 rows
    "per-step-warmup-one-row-short": (1, 40, 10, 31, False),  # 40 rows reach 31 only if the warmup is ignored
    "two-partial-warmup-bins-equal-rows": (2, 221, 40, 91, True),  # 111 rows (the last one 1 step) - 20 = 91
    "two-partial-warmup-one-row-short": (2, 221, 40, 92, False),
    "ten-bins-equal-rows": (10, 1000, 0, 100, True),  # 100 rows
    "ten-one-row-short": (10, 1000, 0, 101, False),
    "ten-warmup-bins-equal-rows": (10, 1040, 40, 100, True),  # 104 rows - 4 = 100
    "ten-warmup-one-row-short": (10, 1040, 40, 101, False),  # 104 rows reach 101 only if the warmup is ignored
    "ten-partial-warmup-bins-equal-rows": (10, 1041, 40, 101, True),  # 105 rows (the last one 1 step) - 4 = 101
    "ten-partial-warmup-one-row-short": (10, 1041, 40, 102, False),
}


def _stored_history_driver(num_steps, block_length):
    """An MCMC driver that carries a fixed history of ``num_steps`` steps with ``block_length``, without sampling.

    Two walkers; positive weights that vary between rows and integer energies.
    """
    from mpi4py import MPI

    from jqmc.jqmc_mcmc import MCMC

    driver = MCMC.__new__(MCMC)
    driver._mpi_comm, driver._mpi_rank, driver._mpi_size = MPI.COMM_SELF, 0, 1
    rows = math.ceil(num_steps / block_length)
    grid = np.arange(rows * 2, dtype=np.float64).reshape(rows, 2)
    driver._MCMC__history_block_length = block_length
    driver._MCMC__mcmc_counter = num_steps
    driver._MCMC__num_walkers = 2
    driver._MCMC__stored_w_L = 1.0 + grid % 3
    driver._MCMC__stored_e_L = -1.0 - grid % 5
    driver._MCMC__stored_e_L2 = driver._MCMC__stored_e_L**2
    return driver


@pytest.mark.parametrize("case", sorted(_FINAL_OUTPUT_GATE_CASES))
def test_final_output_gate_accepts_exactly_what_the_energy_estimator_accepts(case):
    """The job drivers' final-output gate is true exactly when the energy estimator of the same history returns.

    ``has_enough_history_rows`` decides, after a run's checkpoint is written,
    whether the final statistics exist yet. At each boundary point (bins
    equal to the rows after the warmup, and one more bin) for block lengths
    1, 2 and 10, with and without a warmup and with a trailing partial block,
    it must equal the hand-evaluated count of whole rows after the warmup and
    the public outcome of the real ``MCMC.get_E`` on a history of that shape
    (it returns finite values, or refuses with ``ValueError``).
    """
    block_length, num_steps, warmup, bins, expected = _FINAL_OUTPUT_GATE_CASES[case]
    driver = _stored_history_driver(num_steps, block_length)
    assert driver.history_block_length == block_length and driver.mcmc_counter == num_steps
    try:
        estimates = driver.get_E(num_mcmc_warmup_steps=warmup, num_mcmc_bin_blocks=bins)
    except ValueError:
        estimator_returns = False
    else:
        assert np.all(np.isfinite(estimates)), case
        estimator_returns = True
    assert estimator_returns is expected, case
    assert _block_history.has_enough_history_rows(num_steps, block_length, warmup, bins) is expected, case
