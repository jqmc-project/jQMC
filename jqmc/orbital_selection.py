"""Selection of the determinant orbitals from mean-field occupations.

QMC fixes the number of electrons of each spin at every twist, so a converted
determinant holds exactly ``N_up`` and ``N_dn`` orbitals per supercell twist.
The ``orbital_selection`` option names the rule that chooses them from the
source orbitals and their occupations:

``integer`` (default)
    The orbitals whose occupation is 1. Every occupation must be an integer
    within :data:`jqmc._setting.OCCUPATION_INTEGER_TOL`; fractional
    occupations are refused.

``occupation``
    For each spin, clip every source occupation to ``[0, 1]``
    (``min(max(f, 0), 1)``), sort the orbitals by the clipped occupation,
    largest first, with a stable sort, so that ties keep the source order
    (k index, then band index), and take the first ``N_up`` (or ``N_dn``).
    No energy key is used. This builds a canonical fixed-N twist-averaged
    trial state; it does not reproduce the fractional finite-temperature
    density matrix of the mean-field run.

The value is an enumerated string so that further rules can be added. The
QE and TREXIO converters call :func:`select_by_occupation` (one rule for the
untiled, twist-averaged and tiled routes) and persist an
:class:`OrbitalSelectionRecord` in the converted Hamiltonian HDF5 file.

Precision Zones: this module owns no Precision Zone; occupations are NumPy
float64.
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

from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger
from os import PathLike

import h5py
import numpy as np
import numpy.typing as npt

from ._setting import OCCUPATION_INTEGER_TOL

logger = getLogger("jqmc").getChild(__name__)

#: Accepted values of ``orbital_selection``; the first is the default.
ORBITAL_SELECTIONS: tuple[str, ...] = ("integer", "occupation")

#: Root group of the converted Hamiltonian HDF5 file holding the record.
ORBITAL_SELECTION_GROUP = "orbital_selection"


def check_orbital_selection(value: object) -> str:
    """Return ``value`` if it names a supported orbital-selection rule, else raise ``ValueError``."""
    if not isinstance(value, str) or value not in ORBITAL_SELECTIONS:
        raise ValueError(f"orbital_selection must be one of {', '.join(map(repr, ORBITAL_SELECTIONS))}; got {value!r}.")
    return value


@dataclass(frozen=True)
class TwistOrbitalSelection:
    """Source orbitals selected for one (supercell) twist.

    Attributes:
        source_k_indices: Zero-based source k index of each k block, strictly
            increasing (one block for an untiled twist, one per primitive k
            point of the coset for a tiled twist).
        up_band_indices: Per block, the increasing zero-based source band
            indices selected for the up spin.
        dn_band_indices: The same for the down spin.
        fractional_selected: Warning (a): a selected orbital has occupation
            below ``1 - OCCUPATION_INTEGER_TOL``.
        full_unselected: Warning (b): an orbital with occupation at least
            ``1 - OCCUPATION_INTEGER_TOL`` is not selected.
        ambiguous_boundary: Warning (c): the selection boundary separates
            orbitals with the same clipped occupation.
    """

    source_k_indices: tuple[int, ...]
    up_band_indices: tuple[tuple[int, ...], ...]
    dn_band_indices: tuple[tuple[int, ...], ...]
    fractional_selected: bool = False
    full_unselected: bool = False
    ambiguous_boundary: bool = False

    def __post_init__(self) -> None:
        n_block = len(self.source_k_indices)
        if n_block == 0 or any(b <= a for a, b in zip(self.source_k_indices, self.source_k_indices[1:])):
            raise ValueError("an orbital-selection twist needs strictly increasing source k indices.")
        for spin, blocks in (("up", self.up_band_indices), ("dn", self.dn_band_indices)):
            if len(blocks) != n_block:
                raise ValueError(f"orbital-selection twist: {spin} band indices need one entry per k block.")
            for bands in blocks:
                if any(b < 0 for b in bands) or any(b <= a for a, b in zip(bands, bands[1:])):
                    raise ValueError(f"orbital-selection twist: {spin} band indices must be nonnegative and increasing.")

    @property
    def num_electron_up(self) -> int:
        """Number of selected up-spin orbitals."""
        return sum(len(bands) for bands in self.up_band_indices)

    @property
    def num_electron_dn(self) -> int:
        """Number of selected down-spin orbitals."""
        return sum(len(bands) for bands in self.dn_band_indices)

    @property
    def warning_applied(self) -> bool:
        """Whether warning (a), (b) or (c) applied to this twist."""
        return self.fractional_selected or self.full_unselected or self.ambiguous_boundary


@dataclass(frozen=True)
class OrbitalSelectionRecord:
    """Provenance of the determinant orbitals of a converted Hamiltonian.

    Attributes:
        selection: The ``orbital_selection`` value.
        num_electron_up: Up-spin population of every twist.
        num_electron_dn: Down-spin population of every twist.
        twists: One :class:`TwistOrbitalSelection` per stored twist, in the
            twist order of the file.
    """

    selection: str
    num_electron_up: int
    num_electron_dn: int
    twists: tuple[TwistOrbitalSelection, ...]

    def __post_init__(self) -> None:
        check_orbital_selection(self.selection)
        if not self.twists:
            raise ValueError("an orbital-selection record needs at least one twist.")
        for index, twist in enumerate(self.twists):
            if (twist.num_electron_up, twist.num_electron_dn) != (self.num_electron_up, self.num_electron_dn):
                raise ValueError(
                    f"orbital-selection twist {index} selects ({twist.num_electron_up}, {twist.num_electron_dn}) "
                    f"orbitals, expected the spin populations ({self.num_electron_up}, {self.num_electron_dn})."
                )

    @property
    def warning_applied(self) -> bool:
        """Whether warning (a), (b) or (c) applied to any twist."""
        return any(twist.warning_applied for twist in self.twists)


@dataclass(frozen=True)
class SpinSelection:
    """Result of :func:`select_by_occupation` for one spin of one twist."""

    band_indices: tuple[tuple[int, ...], ...]
    fractional_selected: bool
    full_unselected: bool
    ambiguous_boundary: bool
    messages: tuple[str, ...]


def clip_occupations(occupations: npt.ArrayLike, upper: float = 1.0) -> npt.NDArray[np.float64]:
    """Return ``min(max(f, 0), upper)`` of finite occupations; non-finite values raise ``ValueError``."""
    values = np.asarray(occupations, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("source occupations must be a finite vector.")
    return np.clip(values, 0.0, upper)


def _orbital_list(items) -> str:
    return ", ".join(f"k {k} band {b} (occupation {f:.6g})" for k, b, f in items)


def select_by_occupation(
    keys: Sequence[npt.ArrayLike],
    occupations: Sequence[npt.ArrayLike],
    count: int,
    *,
    source_k_indices: Sequence[int],
    twist: str,
    spin: str,
) -> SpinSelection:
    """Apply the ``occupation`` rule to the orbitals of one spin of one twist.

    Args:
        keys: Per k block (in increasing source k index), the clipped
            occupation of every source band; the orbitals are sorted by it,
            largest first, with a stable sort over the source order
            (k index, then band index).
        occupations: Per k block, the occupation of this spin for every
            source band (the same values as ``keys`` except for a restricted
            source whose key counts both spins); warnings (a) and (b) read it.
        count: Number of orbitals to select (``N_up`` or ``N_dn``).
        source_k_indices: Zero-based source k index of each block.
        twist: Twist label used in the warning messages.
        spin: Spin label used in the warning messages.

    Returns:
        The selected band indices per block (increasing), the three warning
        flags and their messages. Nothing is logged here.

    Raises:
        ValueError: If the blocks are inconsistent or fewer than ``count``
            source orbitals exist.
    """
    key_blocks = [np.asarray(block, dtype=np.float64) for block in keys]
    occ_blocks = [np.asarray(block, dtype=np.float64) for block in occupations]
    ks = [int(k) for k in source_k_indices]
    if not key_blocks or len(occ_blocks) != len(key_blocks) or len(ks) != len(key_blocks):
        raise ValueError("orbital selection needs one key and one occupation vector per k block.")
    if any(b <= a for a, b in zip(ks, ks[1:])):
        raise ValueError("orbital selection needs the k blocks in increasing source k index.")
    for key, occ in zip(key_blocks, occ_blocks, strict=True):
        if key.ndim != 1 or occ.shape != key.shape or not (np.all(np.isfinite(key)) and np.all(np.isfinite(occ))):
            raise ValueError("orbital selection needs finite key and occupation vectors of equal length per k block.")
    count = int(count)
    total = sum(key.size for key in key_blocks)
    if not 0 <= count <= total:
        raise ValueError(f"{twist}, spin {spin}: {count} orbitals are required but the source has {total}.")
    block_of = np.concatenate([np.full(key.size, i, dtype=np.int64) for i, key in enumerate(key_blocks)])
    band_of = np.concatenate([np.arange(key.size, dtype=np.int64) for key in key_blocks])
    flat_key = np.concatenate(key_blocks)
    flat_occ = np.concatenate(occ_blocks)
    order = np.argsort(-flat_key, kind="stable")
    chosen = np.zeros(total, dtype=bool)
    chosen[order[:count]] = True
    selected = tuple(tuple(int(b) for b in band_of[chosen & (block_of == i)]) for i in range(len(key_blocks)))

    def describe(mask):
        return [(ks[block_of[i]], int(band_of[i]), float(flat_occ[i])) for i in np.flatnonzero(mask)]

    threshold = 1.0 - OCCUPATION_INTEGER_TOL
    messages = []
    fractional = chosen & (flat_occ < threshold)
    if np.any(fractional):
        messages.append(
            f"orbital_selection='occupation': {twist}, spin {spin}: selected source bands with occupation below "
            f"1 - {OCCUPATION_INTEGER_TOL:g}: {_orbital_list(describe(fractional))}. The determinant fills them "
            "although the mean-field state occupies them only partially."
        )
    full = ~chosen & (flat_occ >= threshold)
    if np.any(full):
        messages.append(
            f"orbital_selection='occupation': {twist}, spin {spin}: source bands with occupation at least "
            f"1 - {OCCUPATION_INTEGER_TOL:g} are not selected: {_orbital_list(describe(full))}. The determinant "
            "leaves them empty although the mean-field state fills them."
        )
    ambiguous = False
    if 0 < count < total:
        boundary = flat_key[order[count - 1]]
        if abs(flat_key[order[count]] - boundary) <= OCCUPATION_INTEGER_TOL:
            ambiguous = True
            tied = np.abs(flat_key - boundary) <= OCCUPATION_INTEGER_TOL
            messages.append(
                f"orbital_selection='occupation': {twist}, spin {spin}: the selection boundary separates source "
                f"bands with the same clipped occupation {boundary:.6g}: selected {_orbital_list(describe(tied & chosen))}; "
                f"not selected {_orbital_list(describe(tied & ~chosen))}. The choice is not unique and can change "
                "the nodal surface."
            )
    return SpinSelection(
        band_indices=selected,
        fractional_selected=bool(np.any(fractional)),
        full_unselected=bool(np.any(full)),
        ambiguous_boundary=ambiguous,
        messages=tuple(messages),
    )


def twist_selection_from_spins(
    source_k_indices: Sequence[int], up: SpinSelection, dn: SpinSelection, *, log: bool = True
) -> TwistOrbitalSelection:
    """Combine the up and down results of one twist; ``log`` logs their warnings."""
    if log:
        for message in up.messages + dn.messages:
            logger.warning(message)
    return TwistOrbitalSelection(
        source_k_indices=tuple(int(k) for k in source_k_indices),
        up_band_indices=up.band_indices,
        dn_band_indices=dn.band_indices,
        fractional_selected=up.fractional_selected or dn.fractional_selected,
        full_unselected=up.full_unselected or dn.full_unselected,
        ambiguous_boundary=up.ambiguous_boundary or dn.ambiguous_boundary,
    )


def _write_ragged(group: h5py.Group, name: str, blocks: tuple[tuple[int, ...], ...]) -> None:
    flat = [band for bands in blocks for band in bands]
    group.create_dataset(f"{name}_band_index", data=np.asarray(flat, dtype=np.int64))
    group.create_dataset(f"{name}_block_size", data=np.asarray([len(bands) for bands in blocks], dtype=np.int64))


def _read_ragged(group: h5py.Group, name: str) -> tuple[tuple[int, ...], ...]:
    flat = np.asarray(group[f"{name}_band_index"][()], dtype=np.int64)
    sizes = np.asarray(group[f"{name}_block_size"][()], dtype=np.int64)
    if np.any(sizes < 0) or int(sizes.sum()) != flat.size:
        raise ValueError(f"orbital-selection record: inconsistent {name} band-index blocks.")
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    return tuple(tuple(int(b) for b in flat[offsets[i] : offsets[i + 1]]) for i in range(sizes.size))


def write_orbital_selection(filepath: str | PathLike[str], record: OrbitalSelectionRecord) -> None:
    """Append ``record`` as the ``/orbital_selection`` group of an existing HDF5 file.

    Layout: root attributes ``selection``, ``num_electron_up``,
    ``num_electron_dn``, ``n_twist`` and ``warning_applied``; one subgroup
    ``twist_<index>`` per twist with the datasets ``source_k_index``,
    ``up_band_index`` / ``up_block_size`` and ``dn_band_index`` /
    ``dn_block_size`` (the selected bands of every k block, concatenated)
    and the attributes ``warning_fractional_selected``,
    ``warning_full_unselected`` and ``warning_ambiguous_boundary``.
    """
    with h5py.File(filepath, "a") as f:
        if ORBITAL_SELECTION_GROUP in f:
            raise ValueError(f"{filepath}: the /{ORBITAL_SELECTION_GROUP} group already exists.")
        group = f.create_group(ORBITAL_SELECTION_GROUP)
        group.attrs["selection"] = record.selection
        group.attrs["num_electron_up"] = int(record.num_electron_up)
        group.attrs["num_electron_dn"] = int(record.num_electron_dn)
        group.attrs["n_twist"] = len(record.twists)
        group.attrs["warning_applied"] = bool(record.warning_applied)
        for index, twist in enumerate(record.twists):
            sub = group.create_group(f"twist_{index:03d}")
            sub.create_dataset("source_k_index", data=np.asarray(twist.source_k_indices, dtype=np.int64))
            _write_ragged(sub, "up", twist.up_band_indices)
            _write_ragged(sub, "dn", twist.dn_band_indices)
            sub.attrs["warning_fractional_selected"] = bool(twist.fractional_selected)
            sub.attrs["warning_full_unselected"] = bool(twist.full_unselected)
            sub.attrs["warning_ambiguous_boundary"] = bool(twist.ambiguous_boundary)


def load_orbital_selection(filepath: str | PathLike[str]) -> OrbitalSelectionRecord:
    """Read the ``/orbital_selection`` record written by :func:`write_orbital_selection`."""
    with h5py.File(filepath, "r") as f:
        if ORBITAL_SELECTION_GROUP not in f:
            raise ValueError(f"{filepath} has no /{ORBITAL_SELECTION_GROUP} record.")
        group = f[ORBITAL_SELECTION_GROUP]
        selection = group.attrs["selection"]
        selection = selection.decode("utf-8") if isinstance(selection, bytes) else str(selection)
        n_twist = int(group.attrs["n_twist"])
        twists = []
        for index in range(n_twist):
            sub = group[f"twist_{index:03d}"]
            twists.append(
                TwistOrbitalSelection(
                    source_k_indices=tuple(int(k) for k in np.asarray(sub["source_k_index"][()], dtype=np.int64)),
                    up_band_indices=_read_ragged(sub, "up"),
                    dn_band_indices=_read_ragged(sub, "dn"),
                    fractional_selected=bool(sub.attrs["warning_fractional_selected"]),
                    full_unselected=bool(sub.attrs["warning_full_unselected"]),
                    ambiguous_boundary=bool(sub.attrs["warning_ambiguous_boundary"]),
                )
            )
        record = OrbitalSelectionRecord(
            selection=selection,
            num_electron_up=int(group.attrs["num_electron_up"]),
            num_electron_dn=int(group.attrs["num_electron_dn"]),
            twists=tuple(twists),
        )
        if bool(group.attrs["warning_applied"]) != record.warning_applied:
            raise ValueError(f"{filepath}: /{ORBITAL_SELECTION_GROUP} warning_applied disagrees with its twists.")
    return record
