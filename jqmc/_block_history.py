"""Block-mean histories and the restart-checkpoint size limit.

The MCMC driver stores each per-sample quantity as one row per block of ``L``
consecutive measurement steps: the weight row holds the block sum of the
weights ``W = sum(w)``, and every other row holds the weighted block mean
``m = sum(w x) / W``. Then ``W * m = sum(w x)``, which is the only form the
estimators use. ``L`` is chosen once per ``run()`` call so that the restart
checkpoint at the end of the run stays within ``max_restart_chk_size_gb``;
it takes the values 1, 2, 10, 20, 100, 200, ... so that a block of one length
is a whole number of blocks of every shorter length.

A block of one step holds the step itself: the first step of every block is
stored by assignment, and only the later steps of a block are folded in with
``m += (w / W) * (x - m)``. With ``L = 1`` no arithmetic is applied, and the
stored arrays are those of a history with one row per step.

This module is plain NumPy. It holds the parts shared by the MCMC driver, the
LRDMC drivers (size prediction and force/stress estimators; one history row per step),
the checkpoint reader and ``jqmc-tool``, and the condition under which the
delete-one jackknife over binned samples is defined.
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

import math
from collections.abc import Iterable, Iterator
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ._setting import MCMC_MAX_WARMUP_UNIT_FRACTION, RESTART_CHK_BYTES_PER_GB

# Attribute names of the ``observables`` group of an MCMC checkpoint.
HISTORY_BLOCK_LENGTH_ATTR = "history_block_length"
HISTORY_PARTIAL_BLOCK_STEPS_ATTR = "history_partial_block_steps"

_NOTHING_SAMPLED = " Nothing was sampled."


class RestartSizeTerms(NamedTuple):
    """Array bytes of a restart checkpoint, split by how they grow with the steps.

    Attributes:
        fixed_nbytes: Bytes that do not grow with the steps (wavefunction and
            Hamiltonian data, walker and random-number state).
        row_nbytes: Bytes of one history row with one row per step.
        blocked_row_nbytes: Bytes of one history row with block length above 1
            (it can hold arrays that a per-step history does not need).
    """

    fixed_nbytes: int
    row_nbytes: int
    blocked_row_nbytes: int


def sum_restart_size_terms(terms: Iterable[RestartSizeTerms]) -> RestartSizeTerms:
    """Sum the terms of several ranks or twists."""
    fixed = row = blocked = 0
    for term in terms:
        fixed += int(term.fixed_nbytes)
        row += int(term.row_nbytes)
        blocked += int(term.blocked_row_nbytes)
    return RestartSizeTerms(fixed, row, blocked)


def block_length_ladder() -> Iterator[int]:
    """Yield the allowed block lengths 1, 2, 10, 20, 100, 200, ... in increasing order."""
    decade = 1
    while True:
        yield decade
        yield 2 * decade
        decade *= 10


def is_ladder_value(block_length: object) -> bool:
    """Whether ``block_length`` is one of 1, 2, 10, 20, 100, 200, ..."""
    if isinstance(block_length, bool) or not isinstance(block_length, (int, np.integer)) or block_length < 1:
        return False
    value = int(block_length)
    while value % 10 == 0:
        value //= 10
    return value in (1, 2)


def restart_limit_nbytes(max_restart_chk_size_gb: object) -> int:
    """Convert ``max_restart_chk_size_gb`` to bytes (1 GB = 10**9 bytes) after validating it.

    The decimal value as written is converted, so a limit printed by one of
    the messages of this module is large enough when it is given back.

    Raises:
        ValueError: If the value is not a finite real number above zero.
    """
    is_real = isinstance(max_restart_chk_size_gb, (int, float, np.integer, np.floating))
    if isinstance(max_restart_chk_size_gb, (bool, np.bool_)) or not is_real:
        raise ValueError(
            f"max_restart_chk_size_gb = {max_restart_chk_size_gb!r} must be a real number of GB (1 GB = 10^9 bytes)."
        )
    value = float(max_restart_chk_size_gb)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"max_restart_chk_size_gb = {max_restart_chk_size_gb!r} must be finite and above zero.")
    return int(Decimal(repr(value)) * RESTART_CHK_BYTES_PER_GB)


def gb_text(nbytes: int, *, round_up: bool = False) -> str:
    """``nbytes`` in GB with six significant digits; ``round_up`` never prints less than the value."""
    value = Decimal(int(nbytes)) / Decimal(RESTART_CHK_BYTES_PER_GB)
    if value == 0:
        return "0"
    quantum = Decimal(1).scaleb(value.adjusted() - 5)
    rounded = value.quantize(quantum, rounding=ROUND_CEILING if round_up else ROUND_HALF_EVEN)
    return format(rounded.normalize(), "f")


def num_history_rows(num_steps: int, block_length: int) -> int:
    """Rows of a history of ``num_steps`` steps: the complete blocks plus a trailing partial one."""
    return -(-int(num_steps) // int(block_length))


def has_enough_history_rows(num_steps: int, block_length: int, num_warmup_steps: int, num_bin_blocks: int) -> bool:
    """Whether a stored history can form ``num_bin_blocks`` bins after the warmup (the condition of the estimators).

    Bins are groups of whole rows and a trailing partial block is a row. A run
    stopped early may hold fewer rows than the run it was planned for: the job
    drivers decide with this rule, after the checkpoint is written, whether the
    final statistics exist yet.
    """
    rows_after_warmup = num_history_rows(num_steps, block_length) - int(num_warmup_steps) // int(block_length)
    return rows_after_warmup >= int(num_bin_blocks)


def history_row_slice(first_step: int, stop_step: int, block_length: int) -> slice:
    """The rows that hold the steps ``first_step <= step < stop_step``."""
    return slice(int(first_step) // int(block_length), num_history_rows(stop_step, block_length))


def smallest_limit_nbytes(terms: RestartSizeTerms, num_steps: int, block_length: int) -> int:
    """The smallest limit under which ``num_steps`` steps fit with ``block_length``."""
    fixed_nbytes = int(terms.fixed_nbytes)
    row_nbytes = terms.row_nbytes if block_length == 1 else terms.blocked_row_nbytes
    return fixed_nbytes + num_history_rows(num_steps, block_length) * int(row_nbytes)


def _fixed_part_message(limit_nbytes: int, terms: RestartSizeTerms, *, one_row: bool) -> str:
    fixed = gb_text(terms.fixed_nbytes, round_up=True)
    row = f" and one history row ({gb_text(terms.blocked_row_nbytes, round_up=True)} GB)" if one_row else ""
    return (
        f"max_restart_chk_size_gb = {gb_text(limit_nbytes)} is below the part of the restart checkpoint that does not "
        f"grow with the steps: {fixed} GB (wavefunction and Hamiltonian data, walker and random-number state of all "
        f"MPI processes and twists){row}. Set it above {fixed} GB plus the room for the history." + _NOTHING_SAMPLED
    )


def select_block_length(
    *,
    limit_nbytes: int,
    terms: RestartSizeTerms,
    num_stored_steps: int,
    num_requested_steps: int,
    current_block_length: int,
) -> int:
    """Return the block length of a run.

    It is the smallest value of 1, 2, 10, 20, 100, ... that is not below
    ``current_block_length`` (merged blocks cannot be split) and for which the
    fixed part plus the history rows at the end of the run fit
    ``limit_nbytes``.

    Args:
        limit_nbytes: The limit on the whole restart checkpoint.
        terms: Fixed part and row sizes, summed over all ranks and twists.
        num_stored_steps: Steps already in the history.
        num_requested_steps: Steps this run will add.
        current_block_length: Block length of the stored history.

    Raises:
        ValueError: If the fixed part, or the fixed part and one row, exceed the limit.
    """
    if not is_ladder_value(current_block_length):
        raise ValueError(f"history block length {current_block_length!r} is not one of 1, 2, 10, 20, 100, ...")
    if terms.fixed_nbytes > limit_nbytes:
        raise ValueError(_fixed_part_message(limit_nbytes, terms, one_row=False))
    num_steps = int(num_stored_steps) + int(num_requested_steps)
    for block_length in block_length_ladder():
        if block_length < current_block_length:
            continue
        if smallest_limit_nbytes(terms, num_steps, block_length) <= limit_nbytes:
            return block_length
        if block_length >= max(num_steps, 1):
            # One row holds every step and still does not fit.
            raise ValueError(_fixed_part_message(limit_nbytes, terms, one_row=True))
    raise AssertionError("unreachable: the ladder is unbounded")


def _within_unit_fraction(block_length: int, num_steps: int) -> bool:
    return block_length == 1 or block_length <= MCMC_MAX_WARMUP_UNIT_FRACTION * num_steps


def largest_block_length_within_fraction(num_steps: int) -> int:
    """The largest block length that does not exceed the allowed fraction of ``num_steps``."""
    largest = 1
    for block_length in block_length_ladder():
        if not _within_unit_fraction(block_length, num_steps):
            return largest
        largest = block_length
    raise AssertionError("unreachable: the ladder is unbounded")


def smallest_num_steps_for_block_length(block_length: int) -> int:
    """The smallest number of steps for which ``block_length`` is within the allowed fraction."""
    if block_length == 1:
        return 0
    num_steps = max(1, math.ceil(block_length / MCMC_MAX_WARMUP_UNIT_FRACTION))
    while not _within_unit_fraction(block_length, num_steps):
        num_steps += 1
    while num_steps > 1 and _within_unit_fraction(block_length, num_steps - 1):
        num_steps -= 1
    return num_steps


def warmup_rows(
    num_warmup_steps: int,
    num_bin_blocks: int | None,
    *,
    num_steps: int,
    block_length: int,
    source: str,
    before_sampling: bool = False,
) -> int:
    """Return the first history row after the warmup, refusing settings the blocks cannot represent.

    The warmup must be a multiple of the block length, and the number of bins
    must not exceed the number of blocks after the warmup (a trailing partial
    block counts as a block). Nothing is rounded.

    Args:
        num_warmup_steps: Measurement steps to discard.
        num_bin_blocks: Number of bins, or ``None`` when no bins are formed.
        num_steps: Steps in the history (at the end of the run when ``before_sampling``).
        block_length: Block length of the history.
        source: What holds the history, for the message.
        before_sampling: Whether a run is checking its input before sampling.

    Raises:
        ValueError: If one of the two conditions is violated.
    """
    block_length = int(block_length)
    first_row, remainder = divmod(int(num_warmup_steps), block_length)
    suffix = _NOTHING_SAMPLED if before_sampling else ""
    if remainder:
        lower = first_row * block_length
        raise ValueError(
            f"num_mcmc_warmup_steps = {num_warmup_steps} is not a multiple of the history block length "
            f"L = {block_length} of {source}. The history is stored as means over {block_length} consecutive "
            f"measurement steps to keep the restart checkpoint within max_restart_chk_size_gb, so the warmup must be "
            f"a multiple of {block_length}; the nearest valid values are {lower} and {lower + block_length}." + suffix
        )
    if num_bin_blocks is not None:
        num_blocks = max(num_history_rows(num_steps, block_length) - first_row, 0)
        if num_bin_blocks > num_blocks:
            raise ValueError(
                f"num_mcmc_bin_blocks = {num_bin_blocks} is larger than the number of history blocks after the "
                f"warmup: {num_blocks} blocks of L = {block_length} measurement steps remain in {source} after "
                f"discarding {num_warmup_steps} of {num_steps} steps. The largest valid value is {num_blocks}." + suffix
            )
    return first_row


def plan_mcmc_block_length(
    *,
    limit_nbytes: int,
    terms: RestartSizeTerms,
    num_stored_steps: int,
    num_requested_steps: int,
    current_block_length: int,
    for_optimization: bool = False,
    num_warmup_steps: int | None = None,
    num_bin_blocks: int | None = None,
) -> int:
    """Return the block length of an MCMC run, or refuse the run before any sampling.

    Besides :func:`select_block_length` this applies the rules that depend on
    the result: an optimization needs one row per step; the block length must
    not exceed ``MCMC_MAX_WARMUP_UNIT_FRACTION`` of the total number of steps;
    and the run's own warmup and number of bins must fit the blocks.

    Raises:
        ValueError: With a message that names the block length and the values that would be valid.
    """
    num_steps = int(num_stored_steps) + int(num_requested_steps)
    limit = gb_text(limit_nbytes)
    block_length = select_block_length(
        limit_nbytes=limit_nbytes,
        terms=terms,
        num_stored_steps=num_stored_steps,
        num_requested_steps=num_requested_steps,
        current_block_length=current_block_length,
    )
    if for_optimization and block_length > 1:
        prefix = "Wavefunction optimization needs one history row per measurement step, but "
        if current_block_length > 1:
            raise ValueError(
                f"{prefix}the checkpoint history has block length L = {current_block_length}. Start the optimization "
                "from the Hamiltonian file or from a checkpoint with block length 1." + _NOTHING_SAMPLED
            )
        needed = gb_text(smallest_limit_nbytes(terms, num_steps, 1), round_up=True)
        raise ValueError(
            f"{prefix}{num_steps} measurement steps per optimization step need block length L = {block_length} to "
            f"stay within max_restart_chk_size_gb = {limit}. Set max_restart_chk_size_gb to at least {needed}, or "
            "lower num_mcmc_steps." + _NOTHING_SAMPLED
        )
    if not _within_unit_fraction(block_length, num_steps):
        fraction = MCMC_MAX_WARMUP_UNIT_FRACTION
        counts = f"{num_stored_steps} stored, {num_requested_steps} requested"
        if not _within_unit_fraction(current_block_length, num_steps):
            more = smallest_num_steps_for_block_length(current_block_length) - int(num_stored_steps)
            raise ValueError(
                f"The stored history has block length L = {current_block_length}, which cannot be lowered, and the "
                f"block length, which is the unit of the warmup, must not exceed {fraction:g} of the number of "
                f"measurement steps ({counts}). Request at least {more} steps; a larger max_restart_chk_size_gb does "
                "not help." + _NOTHING_SAMPLED
            )
        allowed = largest_block_length_within_fraction(num_steps)
        needed = gb_text(smallest_limit_nbytes(terms, num_steps, allowed), round_up=True)
        raise ValueError(
            f"max_restart_chk_size_gb = {limit} requires a history block length L = {block_length} for {num_steps} "
            f"measurement steps ({counts}), but the block length, which is the unit of the warmup, must not exceed "
            f"{fraction:g} of the number of steps (here {fraction * num_steps:g}). Set max_restart_chk_size_gb to at "
            f"least {needed} (block length {allowed}), or request more steps." + _NOTHING_SAMPLED
        )
    if num_warmup_steps is not None:
        warmup_rows(
            num_warmup_steps,
            num_bin_blocks,
            num_steps=num_steps,
            block_length=block_length,
            source="this run",
            before_sampling=True,
        )
    return block_length


def refuse_oversized_step_history(
    *, limit_nbytes: int, terms: RestartSizeTerms, num_stored_rows: int, num_requested_steps: int
) -> None:
    """Refuse a run whose per-step history would exceed the limit (the LRDMC drivers).

    Raises:
        ValueError: With the predicted size and the limit that would be needed.
    """
    num_rows = int(num_stored_rows) + int(num_requested_steps)
    predicted = smallest_limit_nbytes(terms, num_rows, 1)
    if predicted > limit_nbytes:
        needed = gb_text(predicted, round_up=True)
        raise ValueError(
            f"The restart checkpoint of this run would hold {needed} GB: {num_rows} history rows after "
            f"{num_requested_steps} requested steps and {gb_text(terms.fixed_nbytes, round_up=True)} GB that do not "
            f"grow with the steps. This is above max_restart_chk_size_gb = {gb_text(limit_nbytes)}. The LRDMC history "
            f"has one row per step and is not merged. Set max_restart_chk_size_gb to at least {needed}, or request "
            "fewer steps." + _NOTHING_SAMPLED
        )


def missing_history_layout_message(source: str) -> str:
    """The refusal of an MCMC checkpoint written with one history row per step."""
    return (
        f"{source}: the MCMC checkpoint has no history block attributes ({HISTORY_BLOCK_LENGTH_ATTR}, "
        f"{HISTORY_PARTIAL_BLOCK_STEPS_ATTR}). It was written with one history row per measurement step, which this "
        "version does not read; there is no conversion. Run the calculation again from the Hamiltonian file."
    )


def history_layout_problems(block_length: object, partial_steps: object, num_steps: object) -> list[str]:
    """Return what is wrong with stored block attributes (empty when they are consistent)."""
    if not is_ladder_value(block_length):
        return [f"{HISTORY_BLOCK_LENGTH_ATTR} = {block_length!r} is not one of 1, 2, 10, 20, 100, ..."]
    counts = (partial_steps, num_steps)
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0 for value in counts):
        return [
            f"{HISTORY_PARTIAL_BLOCK_STEPS_ATTR} = {partial_steps!r} and mcmc_counter = {num_steps!r} must be non-negative integers"
        ]
    if int(partial_steps) != int(num_steps) % int(block_length):
        return [
            f"{HISTORY_PARTIAL_BLOCK_STEPS_ATTR} = {partial_steps} does not match mcmc_counter = {num_steps} "
            f"with {HISTORY_BLOCK_LENGTH_ATTR} = {block_length}"
        ]
    return []


JACKKNIFE_WEIGHT_PROBLEM = "a delete-one-bin weight sum is zero, negative or non-finite."


def jackknife_input_problem(num_samples: int, leave_one_out_weight_sums: npt.ArrayLike = ()) -> str | None:
    """Why a delete-one jackknife over binned samples is undefined, or ``None`` when it is defined.

    The delete-one estimate of bin ``m`` is ``(S - s_m) / (W - w_m)`` and its
    error bar is ``sqrt((M - 1) / M * sum_m (theta_m - mean)**2)``. Both need
    ``M >= 2`` binned samples, and every delete-one weight sum ``W - w_m`` must
    be finite and positive. Shared by the driver estimators, the ``jqmc`` input
    check and ``jqmc-tool``, so all three refuse with the same words.

    Args:
        num_samples: Total number of binned samples ``M`` (over every rank).
        leave_one_out_weight_sums: The values ``W - w_m`` the caller owns; empty
            when only the sample count is checked.
    """
    if num_samples < 2:
        return f"the jackknife needs at least 2 binned samples, got {num_samples}."
    leave_one_out = np.real(np.asarray(leave_one_out_weight_sums))
    if not np.all(np.isfinite(leave_one_out)) or np.any(leave_one_out <= 0.0):
        return JACKKNIFE_WEIGHT_PROBLEM
    return None


def _weighted_stress_bins(
    *,
    weights: npt.NDArray,
    energy: npt.NDArray,
    stress_hf: npt.NDArray,
    stress_pulay: npt.NDArray,
    energy_stress_pulay: npt.NDArray,
    num_bins: int,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Return weighted bin sums for the stress delete-one estimator.

    Weights and energy have shape (steps, walkers); the three stress moments
    have shape (steps, walkers, 3, 3). Split the step axis into ``num_bins``
    parts, sum each part, then flatten in (bin, walker) order. The returned
    weight and energy arrays have shape (num_bins * walkers,); HF, Pulay and
    energy-Pulay arrays have shape (num_bins * walkers, 3, 3), in that order.

    Preserve complex values and NumPy's existing sum dtypes; inputs are not
    mutated. Callers own history validation, global sums and jackknife formulas.
    """
    weight_splits = np.array_split(weights, num_bins, axis=0)
    energy_splits = np.array_split(weights * energy, num_bins, axis=0)
    hf_splits = np.array_split(np.einsum("iw,iwjk->iwjk", weights, stress_hf), num_bins, axis=0)
    pulay_splits = np.array_split(np.einsum("iw,iwjk->iwjk", weights, stress_pulay), num_bins, axis=0)
    energy_pulay_splits = np.array_split(np.einsum("iw,iwjk->iwjk", weights, energy_stress_pulay), num_bins, axis=0)

    weight_bins = np.array(list(np.ravel([np.sum(arr, axis=0) for arr in weight_splits])))
    energy_bins = np.array(list(np.ravel([np.sum(arr, axis=0) for arr in energy_splits])))

    def _bin_tensor(splits: list[np.ndarray]) -> np.ndarray:
        tensor_sum = np.array([np.sum(arr, axis=0) for arr in splits])
        return tensor_sum.reshape(tensor_sum.shape[0] * tensor_sum.shape[1], 3, 3)

    hf_bins = _bin_tensor(hf_splits)
    pulay_bins = _bin_tensor(pulay_splits)
    energy_pulay_bins = _bin_tensor(energy_pulay_splits)
    return weight_bins, energy_bins, hf_bins, pulay_bins, energy_pulay_bins


def _force_jackknife_replicates(
    *,
    weight_bins: npt.NDArray,
    weighted_energy_bins: npt.NDArray,
    weighted_hf_bins: npt.NDArray,
    weighted_pulay_bins: npt.NDArray,
    weighted_energy_pulay_bins: npt.NDArray,
    weight_sum: float,
    weighted_energy_sum: float | complex,
    weighted_hf_sum: npt.NDArray,
    weighted_pulay_sum: npt.NDArray,
    weighted_energy_pulay_sum: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Return delete-one-bin Hellmann-Feynman and Pulay force samples.

    Weight and weighted-energy bins have shape (local_bins,); the three
    weighted force-moment arrays have shape (local_bins, atoms, 3). Each
    corresponding sum covers the full ensemble, including other MPI ranks.
    The caller owns binning, input validation and collective reductions.

    Nonempty results have shape (local_bins, atoms, 3), with force signs -1
    and -2 applied to the HF mean and Pulay covariance respectively. Preserve
    complex values until the caller projects their sum to the real physical
    force. Inputs are not mutated and no additional conjugation is applied.
    """
    hf_replicates = -1.0 * np.array(
        [(weighted_hf_sum - weighted_hf_bins[j]) / (weight_sum - weight_bins[j]) for j in range(weight_bins.size)]
    )
    pulay_replicates = -2.0 * np.array(
        [
            (
                (weighted_energy_pulay_sum - weighted_energy_pulay_bins[j]) / (weight_sum - weight_bins[j])
                - (
                    (weighted_energy_sum - weighted_energy_bins[j])
                    / (weight_sum - weight_bins[j])
                    * (weighted_pulay_sum - weighted_pulay_bins[j])
                    / (weight_sum - weight_bins[j])
                )
            )
            for j in range(weight_bins.size)
        ]
    )
    return hf_replicates, pulay_replicates


def _expand(per_walker: np.ndarray, ndim: int) -> np.ndarray:
    """Append axes to a ``(..., walkers)`` factor so that it multiplies a ``(..., walkers, ...)`` array."""
    return per_walker.reshape(per_walker.shape + (1,) * (ndim - per_walker.ndim))


def merge_weights(weights: npt.NDArray, factor: int) -> np.ndarray:
    """Block weights after merging ``factor`` consecutive rows (the last group may be shorter)."""
    return np.add.reduceat(weights, np.arange(0, weights.shape[0], int(factor)), axis=0)


def merge_rows(values: npt.NDArray | list, weights: npt.NDArray, factor: int) -> np.ndarray | list:
    """Merge ``factor`` consecutive rows of weighted block means into one row each.

    The merged row is ``sum(W m) / sum(W)`` over its group, so every weighted
    sum is kept. A short last group is the new partial block. A group whose
    weight is zero keeps its first row.

    Args:
        values: ``(rows, walkers, ...)`` array, or a list of ``(walkers, ...)`` rows.
        weights: ``(rows, walkers)`` block weights of the same rows, before merging.
        factor: Number of rows per merged row.

    Returns:
        The merged rows, an array or a list as ``values``.
    """
    factor = int(factor)
    num_rows = int(weights.shape[0])
    if len(values) != num_rows:
        raise ValueError(f"history rows are inconsistent: {len(values)} rows of values for {num_rows} rows of weights.")
    as_list = isinstance(values, list)
    merged: list[np.ndarray] = []
    # Whole groups are merged in slabs, so the product W * m never exceeds a few rows of the history.
    row_size = int(np.size(values[0])) if num_rows else 1
    slab_groups = max(1, (1 << 22) // max(1, row_size * factor))
    start = 0
    while start < num_rows:
        whole_groups = min(slab_groups, (num_rows - start) // factor)
        stop = start + whole_groups * factor if whole_groups else num_rows
        num_groups = whole_groups if whole_groups else 1
        chunk = np.stack(values[start:stop]) if as_list else np.asarray(values[start:stop])
        chunk = chunk.reshape((num_groups, -1) + chunk.shape[1:])
        group_weights = np.asarray(weights[start:stop]).reshape((num_groups, -1) + weights.shape[1:])
        totals = np.sum(group_weights, axis=1)
        sums = np.sum(_expand(group_weights, chunk.ndim) * chunk, axis=1)
        first = np.array(chunk[:, 0], dtype=sums.dtype)
        merged.append(np.divide(sums, _expand(totals, sums.ndim), out=first, where=_expand(totals, sums.ndim) != 0))
        start = stop
    if as_list:
        return [row for slab in merged for row in slab]
    result = np.concatenate(merged) if merged else np.asarray(values)[:0]
    return result.astype(np.asarray(values).dtype, copy=False)


class BlockHistoryWriter:
    """Write measurement steps into block-mean history rows during one ``run()`` call.

    A slab is a consecutive batch of measurement steps. Slab arrays have
    shape ``(steps, walkers, ...)``; history arrays have shape
    ``(rows, walkers, ...)``, with one row per complete or partial block.
    Trailing axes describe the stored quantity and keep their original units.

    The owner allocates and retains the history arrays and lists. This writer
    holds the step count and temporary slab state; it does not allocate or
    resize history arrays. Before writing an array, the owner provides
    capacity for ``num_rows + num_new_rows(steps)`` rows, preserving existing
    rows, including any trailing partial block.

    For each slab, call :meth:`begin_steps` before updating the stored weights.
    Use :meth:`write_steps` once per array of means and :meth:`write_weights`
    once for the weight array, in either order. Finish with :meth:`end_steps`
    before beginning another slab. Writes mutate the owner's storage
    immediately; the step and row counters include the slab only after
    :meth:`end_steps`.

    The first step of a block is assigned; later steps are folded in. With
    block length 1, each stored row is the corresponding measurement step.

    Args:
        block_length: Measurement steps per row, matching the existing history.
            Must be one of 1, 2, 10, 20, 100, 200, ...
        num_stored_steps: Measurement steps already represented by the history,
            including those in a trailing partial block.
    """

    def __init__(self, *, block_length: int, num_stored_steps: int) -> None:
        if not is_ladder_value(block_length):
            raise ValueError(f"history block length {block_length!r} is not one of 1, 2, 10, 20, 100, ...")
        self._block_length = int(block_length)
        self._num_steps = int(num_stored_steps)
        self._slab_steps = 0
        self._slab_ratio: np.ndarray | None = None

    @property
    def block_length(self) -> int:
        """Block length of the history."""
        return self._block_length

    @property
    def num_steps(self) -> int:
        """Stored steps plus steps in completed slabs; excludes the active slab."""
        return self._num_steps

    @property
    def num_rows(self) -> int:
        """Rows representing :attr:`num_steps`, including a trailing partial block."""
        return num_history_rows(self._num_steps, self._block_length)

    @property
    def partial_steps(self) -> int:
        """Steps in the partial block of :attr:`num_steps`; 0 at a block boundary."""
        return self._num_steps % self._block_length

    def num_new_rows(self, num_new_steps: int) -> int:
        """Additional row capacity for ``num_new_steps`` steps after :attr:`num_steps`.

        An existing partial row is filled first, so the result may be zero
        for a nonempty slab. This reports capacity only; no storage is changed.
        """
        return num_history_rows(self._num_steps + int(num_new_steps), self._block_length) - self.num_rows

    def row_slice(self, first_step: int, stop_step: int) -> slice:
        """The rows that hold the steps ``first_step <= step < stop_step``."""
        return history_row_slice(first_step, stop_step, self._block_length)

    def begin_steps(self, weights: npt.NDArray, stored_weights: npt.NDArray) -> None:
        """Prepare weights for one slab without changing history storage or counters.

        Call before any :meth:`write_weights` for this slab. All subsequent
        writes must use this slab's step count, walker order and weights.

        Args:
            weights: ``(steps, walkers)`` per-measurement weights of the slab.
            stored_weights: ``(capacity, walkers)`` history of block weight
                sums, before adding this slab. If the history ends in a
                partial block, its row must hold the weights accumulated so far.
        """
        weights = np.asarray(weights)
        self._slab_steps = int(weights.shape[0])
        self._slab_ratio = None
        if self._block_length == 1:
            return
        # The fraction each later step of a block contributes: its weight over the block weight after it.
        ratio = np.zeros(weights.shape, dtype=np.float64)
        running = None
        for index in range(self._slab_steps):
            step = self._num_steps + index
            if step % self._block_length == 0:
                running = np.array(weights[index], dtype=np.float64)
                continue
            if running is None:
                running = np.array(stored_weights[step // self._block_length], dtype=np.float64)
            running = running + weights[index]
            np.divide(weights[index], running, out=ratio[index], where=running != 0)
        self._slab_ratio = ratio

    def _positions(self, position: int) -> tuple[slice, slice] | None:
        """Slab steps at ``position`` of their block, and the rows they belong to."""
        first = (position - self._num_steps) % self._block_length
        if first >= self._slab_steps:
            return None
        steps = slice(first, self._slab_steps, self._block_length)
        count = len(range(first, self._slab_steps, self._block_length))
        first_row = (self._num_steps + first) // self._block_length
        return steps, slice(first_row, first_row + count)

    def write_steps(self, dest: np.ndarray, values: npt.NDArray) -> None:
        """Update an owner's history array in place with this slab's weighted means.

        Call once per quantity between :meth:`begin_steps` and :meth:`end_steps`.
        The weights prepared by :meth:`begin_steps` apply across all trailing
        axes. This does not advance the step or row counters.

        Args:
            dest: Writable ``(capacity, walkers, ...)`` history, with capacity
                for ``num_rows + num_new_rows(steps)`` rows and any existing
                partial-block mean intact. Its dtype must hold the means.
            values: ``(steps, walkers, ...)`` unweighted measurement values,
                aligned with the slab's weights. Walker and trailing dimensions
                must match ``dest``.
        """
        assigned = self._positions(0)
        if assigned is not None:
            dest[assigned[1]] = values[assigned[0]]
        for position in range(1, self._block_length):
            folded = self._positions(position)
            if folded is None:
                continue
            steps, rows = folded
            ratio = _expand(self._slab_ratio[steps], dest.ndim)
            dest[rows] = dest[rows] + ratio * (values[steps] - dest[rows])

    def write_weights(self, dest: np.ndarray, weights: npt.NDArray) -> None:
        """Update an owner's weight history in place with this slab's block sums.

        Call once between :meth:`begin_steps` and :meth:`end_steps`; the step
        and row counters do not advance here.

        Args:
            dest: Writable ``(capacity, walkers)`` history of block weight
                sums, with capacity for ``num_rows + num_new_rows(steps)`` rows
                and any existing partial-block sum intact.
            weights: The same ``(steps, walkers)`` weights given to
                :meth:`begin_steps`, in the same order.
        """
        assigned = self._positions(0)
        if assigned is not None:
            dest[assigned[1]] = weights[assigned[0]]
        for position in range(1, self._block_length):
            folded = self._positions(position)
            if folded is None:
                continue
            steps, rows = folded
            dest[rows] = dest[rows] + weights[steps]

    def end_steps(self, lists: Iterable[list] = ()) -> None:
        """Finish list-backed writes, advance the counters and clear the active slab.

        Call after all array writes and list appends for the slab. After this
        call, :attr:`num_steps`, :attr:`num_rows` and :attr:`partial_steps`
        describe the updated history.

        Args:
            lists: Owner's lists of ``(walkers, ...)`` rows, with this slab's
                unweighted values already appended in step order. For block
                lengths above 1, lists require exactly one step per slab. If
                that step continues a partial block, its appended row is folded
                into the preceding row and removed. The preceding row is
                replaced, not modified in place, so aliases in other lists
                keep their original value. A step starting a new block keeps
                its appended row unchanged.
        """
        if self._slab_steps == 1 and self._num_steps % self._block_length != 0:
            num_rows = self.num_rows
            for rows in lists:
                if len(rows) != num_rows + 1:
                    raise ValueError(
                        f"history rows are inconsistent: a list holds {len(rows)} rows where {num_rows + 1} are expected."
                    )
                last = np.asarray(rows[-1])
                mean = np.asarray(rows[-2])
                rows[-2] = mean + _expand(self._slab_ratio[0], last.ndim) * (last - mean)
                del rows[-1]
        elif self._slab_steps != 1 and self._block_length != 1:
            if any(True for _ in lists):
                raise ValueError("history row lists can only be written one step at a time.")
        self._num_steps += self._slab_steps
        self._slab_steps = 0
        self._slab_ratio = None
