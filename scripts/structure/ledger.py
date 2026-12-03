"""The ledger: its tolerance table and its rows, read and validated as data.

The tolerance table (``ledger/tolerances.toml``) and the rows
(``ledger/rows/*.toml``) accept only the forms defined here; every other form
is reported (closed world for data). This module decides only what the files
themselves and the CI lane selection show:

* the table: one zone per precision zone of :mod:`jqmc._precision` plus the
  host-fp64 zone, each with its owning layer, an fp64 and a mixed entry
  (``"unmeasured"``, a positive 1-2-5 step, or ``0.0``, a measured entry that
  judges exactly); the named bounds of the error
  sources other than implementation, route and precision mode, each with its
  source and derivation;
* the rows: the kind (and the history kind of a ``history`` row), the
  precision, the judgement (exact, zone entry or a named bound), the pole
  order (one order, or one per output leaf), the named bound, the output map
  of an ``invariance`` row, the test node, that no two rows of a node are the
  same comparison, and that the node is selected by a CI lane of the row's
  precision. No row holds a number other than the pole order.

It does not resolve the functions a row names. The rules that need the marks
of those functions (their roles and quantity, the comparison graph of a
quantity, that a mixed, history or invariance row names one function on both
sides, the backend of a row that names an api) are decided by
:mod:`scripts.structure.ledger_registry`.

The normwise rule and the derivative rule of the table are the two functions
:func:`zone_entry` and :func:`within_normwise`.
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
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from jqmc._marks import HOST_FP64_ZONE, MARK_ZONES

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_PATH = REPO_ROOT / "ledger" / "tolerances.toml"
ROWS_DIR = REPO_ROOT / "ledger" / "rows"

TABLE_SCHEMA = "jqmc-tolerances/1"
ROWS_SCHEMA = "jqmc-ledger-rows/1"

UNMEASURED = "unmeasured"
UNASSIGNED = "unassigned"
UNDERIVED = "underived"

# The layers in migration order (bottom-up).
LAYER_ORDER = (
    "layer-0",
    "ao",
    "mo",
    "determinant-and-jastrow",
    "wavefunction",
    "hamiltonian",
    "drivers",
)
LAYERS = frozenset(LAYER_ORDER)
ENTRIES = ("fp64", "mixed")
BOUND_SOURCES = frozenset(
    {
        "finite-difference",
        "statistics",
        "fit",
        "iterative-solver",
        "image-sum-truncation",
        "ewald-tolerance",
        "screen",
        "ecp-radial-cut",
        "screen-and-ecp-radial-cut",
    }
)

KINDS = frozenset({"production-vs-debug", "debug-vs-debug", "mixed-vs-full", "history", "invariance"})
# The history kinds (T4), all in process and exact: a repeated run; a split run against a
# checkpoint-and-load run; the CLI against the driver. The MPI rank layout is covered by
# production-vs-debug rows in an MPI lane; chunk layout, stream width and the Rust thread count
# have no history row.
HISTORY_KINDS = frozenset({"repeated-run", "restart", "cli-vs-driver"})
PRECISIONS = ("full", "mixed")
BACKENDS = frozenset({"xla", "rust"})
POLE_ORDERS = frozenset({0, 1, 2})
# The output maps U of an invariance row, f(Tx) = U[f(x)] (closed list); a row without one compares f(Tx) with f(x).
OUTPUT_MAPS = frozenset({"bloch-phase", "bloch-phase-log", "conjugation", "permutation-parity", "output-permutation"})

# Per kind: the precisions it may run in and the judgements it may use.
KIND_PRECISIONS: dict[str, frozenset[str]] = {
    "production-vs-debug": frozenset({"full"}),
    "debug-vs-debug": frozenset({"full"}),
    "mixed-vs-full": frozenset({"mixed"}),
    "history": frozenset({"full", "mixed"}),
    "invariance": frozenset({"full"}),
}
KIND_TOLERANCES: dict[str, frozenset[str]] = {
    "production-vs-debug": frozenset({"zone", "bound"}),
    "debug-vs-debug": frozenset({"zone", "bound"}),
    "mixed-vs-full": frozenset({"zone", "bound"}),
    "history": frozenset({"exact"}),
    "invariance": frozenset({"exact", "zone"}),
}
ROW_REQUIRED_KEYS = frozenset({"quantity", "kind", "a", "b", "precision", "tolerance", "test", "meaning"})
ROW_OPTIONAL_KEYS = frozenset({"pole_order", "history", "bound", "backend", "map"})

_FUNCTION_REF = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"
)
_TEST_NODE = re.compile(r"^tests/[^:\s]+\.py::\S+$")


class LedgerError(ValueError):
    """The ledger data is not in a form this module defines; the message lists every finding."""

    def __init__(self, findings: list[str]):
        """Keep the findings and join them into the message."""
        self.findings = list(findings)
        super().__init__("\n".join(self.findings))


@dataclass(frozen=True)
class Bound:
    """A named bound: its error source, its value (``None`` while underived) and its derivation."""

    name: str
    source: str
    value: float | None
    derivation: str


@dataclass(frozen=True)
class Zone:
    """One zone of the table: its owning layer (``None`` while unassigned) and its two entries.

    An entry is ``None`` while unmeasured; a measured entry of ``0.0`` judges exactly.
    """

    name: str
    owner: str | None
    fp64: float | None
    mixed: float | None


@dataclass(frozen=True)
class Table:
    """The validated tolerance table."""

    zones: Mapping[str, Zone]
    bounds: Mapping[str, Bound]


@dataclass(frozen=True)
class Row:
    """One validated ledger row (one comparison)."""

    source: str
    quantity: str
    kind: str
    a: str
    b: str
    precision: str
    tolerance: str
    test: str
    meaning: str
    pole_order: int | Mapping[str, int] | None
    history: str | None
    bound: str | None
    backend: str | None
    map: str | None

    @property
    def key(self) -> tuple:
        """What identifies the comparison inside its test node: no two rows of a node share it."""
        return (self.test, self.kind, self.a, self.b, self.backend, self.history, self.map)


def table_zones() -> frozenset[str]:
    """Return the zone names the table must have: the zones a mark may name (the precision zones and the host-fp64 zone)."""
    return MARK_ZONES


def _is_float(value: object) -> bool:
    return isinstance(value, float) and math.isfinite(value)


def _is_125_step(value: float) -> bool:
    """Whether ``value`` is ``m * 10**k`` with ``m`` in {1, 2, 5} and integer ``k``, read on its shortest decimal form."""
    if not (_is_float(value) and value > 0.0):
        return False
    digits = Decimal(repr(value)).normalize().as_tuple().digits
    return digits in ((1,), (2,), (5,))


def _read_toml(path: Path, findings: list[str]) -> dict | None:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        findings.append(f"{path}: cannot be read as TOML: {error}")
        return None


def _keys_exact(where: str, data: Mapping, required: Iterable[str], findings: list[str], optional: Iterable[str] = ()) -> None:
    required = frozenset(required)
    allowed = required | frozenset(optional)
    for key in sorted(required - data.keys()):
        findings.append(f"{where}: missing key {key!r}")
    for key in sorted(data.keys() - allowed):
        findings.append(f"{where}: unknown key {key!r}")


def _entry(where: str, value: object, findings: list[str]) -> float | None:
    if value == UNMEASURED:
        return None
    if isinstance(value, float) and (_is_125_step(value) or (value == 0.0 and math.copysign(1.0, value) > 0.0)):
        return value
    findings.append(
        f"{where}: must be {UNMEASURED!r}, a positive 1-2-5 step (m * 10^k, m in 1, 2, 5) or 0.0 (exact); got {value!r}"
    )
    return None


def load_table(path: Path = TABLE_PATH, zones: frozenset[str] | None = None) -> Table:
    """Read and validate the tolerance table; raise :class:`LedgerError` listing every finding.

    Args:
        path: The table file.
        zones: The zone names the table must have exactly; default :func:`table_zones`.

    Returns:
        The table.
    """
    zones = table_zones() if zones is None else zones
    findings: list[str] = []
    data = _read_toml(path, findings)
    if data is None:
        raise LedgerError(findings)
    _keys_exact(str(path), data, ("schema", "zone", "bound"), findings)
    if data.get("schema") != TABLE_SCHEMA:
        findings.append(f"{path}: schema must be {TABLE_SCHEMA!r}; got {data.get('schema')!r}")

    parsed_zones: dict[str, Zone] = {}
    raw_zones = data.get("zone", {})
    if not isinstance(raw_zones, dict):
        findings.append(f"{path}: 'zone' must be a table of zones")
        raw_zones = {}
    for name in sorted(zones - raw_zones.keys()):
        findings.append(f"{path}: zone {name!r} is missing")
    for name in sorted(raw_zones.keys() - zones):
        findings.append(f"{path}: zone {name!r} is not a precision zone")
    for name in sorted(raw_zones.keys() & zones):
        where = f"{path}: zone {name!r}"
        raw = raw_zones[name]
        if not isinstance(raw, dict):
            findings.append(f"{where}: must be a table")
            continue
        _keys_exact(where, raw, ("owner", *ENTRIES), findings)
        fp64 = _entry(f"{where} fp64", raw.get("fp64", UNMEASURED), findings)
        mixed = _entry(f"{where} mixed", raw.get("mixed", UNMEASURED), findings)
        owner = raw.get("owner")
        if owner == UNASSIGNED and name == HOST_FP64_ZONE:
            if raw.get("fp64") != UNMEASURED or raw.get("mixed") != UNMEASURED:
                findings.append(f"{where}: a measured entry needs the owning layer, not {UNASSIGNED!r}")
            owner = None
        elif owner not in LAYERS:
            findings.append(f"{where}: owner must be one of {sorted(LAYERS)}; got {owner!r}")
        parsed_zones[name] = Zone(name=name, owner=owner, fp64=fp64, mixed=mixed)

    parsed_bounds: dict[str, Bound] = {}
    raw_bounds = data.get("bound", {})
    if not isinstance(raw_bounds, dict):
        findings.append(f"{path}: 'bound' must be a table of bounds")
        raw_bounds = {}
    for name in sorted(raw_bounds):
        where = f"{path}: bound {name!r}"
        raw = raw_bounds[name]
        if not isinstance(raw, dict):
            findings.append(f"{where}: must be a table")
            continue
        _keys_exact(where, raw, ("source", "value", "derivation"), findings)
        source = raw.get("source")
        if source not in BOUND_SOURCES:
            findings.append(f"{where}: source must be one of {sorted(BOUND_SOURCES)}; got {source!r}")
        value = raw.get("value")
        if value == UNDERIVED:
            value = None
        elif not (_is_float(value) and value > 0.0):
            findings.append(f"{where}: value must be {UNDERIVED!r} or a positive finite float; got {value!r}")
            value = None
        derivation = raw.get("derivation")
        if not (isinstance(derivation, str) and derivation.strip()):
            findings.append(f"{where}: derivation must be a non-empty string")
        parsed_bounds[name] = Bound(name=name, source=source, value=value, derivation=derivation)

    if findings:
        raise LedgerError(findings)
    return Table(zones=parsed_zones, bounds=parsed_bounds)


def zone_entry(table: Table, zones: Iterable[str], entry: str) -> float:
    """The derivative rule: the loosest ``entry`` (``"fp64"`` or ``"mixed"``) over the zones a comparison crosses.

    Raises:
        LedgerError: When ``entry`` is unknown, ``zones`` is empty or names a zone not in the
            table, or an entry of a crossed zone is unmeasured.
    """
    if entry not in ENTRIES:
        raise LedgerError([f"entry must be one of {ENTRIES}; got {entry!r}"])
    zones = sorted(set(zones))
    if not zones:
        raise LedgerError(["a comparison judged by the zone entry crosses no zone"])
    findings = [f"zone {name!r} is not in the tolerance table" for name in zones if name not in table.zones]
    findings += [
        f"zone {name!r}: the {entry} entry is unmeasured"
        for name in zones
        if name in table.zones and getattr(table.zones[name], entry) is None
    ]
    if findings:
        raise LedgerError(findings)
    return max(getattr(table.zones[name], entry) for name in zones)


def within_normwise(value, reference, t: float) -> bool:
    """The normwise rule with atol = rtol = ``t``: ``max|value - reference| <= t + t * max|reference|``.

    A NaN or an infinity in either array makes the comparison fail.
    """
    value = np.asarray(value)
    reference = np.asarray(reference)
    if value.shape != reference.shape:
        return False
    if not (np.all(np.isfinite(value)) and np.all(np.isfinite(reference))):
        return False
    if value.size == 0:
        return True
    difference = float(np.max(np.abs(value - reference)))
    scale = float(np.max(np.abs(reference)))
    return difference <= t + t * scale


def _is_one_pole_order(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value in POLE_ORDERS


def _is_pole_order(value: object) -> bool:
    """One pole order (0, 1 or 2), or a non-empty table of output-leaf names to pole orders."""
    if isinstance(value, dict):
        return bool(value) and all(isinstance(leaf, str) and leaf and _is_one_pole_order(p) for leaf, p in value.items())
    return _is_one_pole_order(value)


def _validate_row(where: str, raw: object, table: Table, findings: list[str]) -> Row | None:
    if not isinstance(raw, dict):
        findings.append(f"{where}: must be a table")
        return None
    before = len(findings)
    _keys_exact(where, raw, ROW_REQUIRED_KEYS, findings, ROW_OPTIONAL_KEYS)

    for key in ("quantity", "meaning"):
        if key in raw and not (isinstance(raw[key], str) and raw[key].strip()):
            findings.append(f"{where}: {key} must be a non-empty string")
    for key in ("a", "b"):
        if key in raw and not (isinstance(raw[key], str) and _FUNCTION_REF.match(raw[key])):
            findings.append(f"{where}: {key} must name a function as 'module:qualname'; got {raw[key]!r}")
    if "test" in raw and not (isinstance(raw["test"], str) and _TEST_NODE.match(raw["test"])):
        findings.append(f"{where}: test must be a pytest node id 'tests/...py::name'; got {raw['test']!r}")

    kind = raw.get("kind")
    if "kind" in raw and kind not in KINDS:
        findings.append(f"{where}: kind must be one of {sorted(KINDS)}; got {kind!r}")
        kind = None
    precision = raw.get("precision")
    if "precision" in raw and precision not in PRECISIONS:
        findings.append(f"{where}: precision must be one of {list(PRECISIONS)}; got {precision!r}")
        precision = None
    tolerance = raw.get("tolerance")
    if "tolerance" in raw and tolerance not in {"exact", "zone", "bound"}:
        findings.append(f"{where}: tolerance must be 'exact', 'zone' or 'bound'; got {tolerance!r}")
        tolerance = None

    if kind is not None:
        if precision is not None and precision not in KIND_PRECISIONS[kind]:
            findings.append(f"{where}: a {kind} row runs in {sorted(KIND_PRECISIONS[kind])}; got precision {precision!r}")
        if tolerance is not None and tolerance not in KIND_TOLERANCES[kind]:
            findings.append(f"{where}: a {kind} row is judged by {sorted(KIND_TOLERANCES[kind])}; got tolerance {tolerance!r}")
        if kind == "history":
            if "history" not in raw:
                findings.append(f"{where}: a history row needs its history kind")
            elif raw["history"] not in HISTORY_KINDS:
                findings.append(f"{where}: history must be one of {sorted(HISTORY_KINDS)}; got {raw['history']!r}")
            if "pole_order" in raw:
                findings.append(f"{where}: a history row is exact and has no pole order")
        else:
            if "history" in raw:
                findings.append(f"{where}: only a history row has a history kind")
            if "pole_order" not in raw:
                findings.append(f"{where}: missing key 'pole_order'")

    if "pole_order" in raw and not _is_pole_order(raw["pole_order"]):
        findings.append(
            f"{where}: pole_order must be the integer 0, 1 or 2, or a table of output leaves to 0, 1 or 2; "
            f"got {raw['pole_order']!r}"
        )

    if "map" in raw:
        if kind is not None and kind != "invariance":
            findings.append(f"{where}: only an invariance row has an output map")
        elif raw["map"] not in OUTPUT_MAPS:
            findings.append(f"{where}: map must be one of {sorted(OUTPUT_MAPS)}; got {raw['map']!r}")

    if tolerance == "bound":
        name = raw.get("bound")
        if name is None:
            findings.append(f"{where}: a row judged by a bound names the bound")
        elif name not in table.bounds:
            findings.append(f"{where}: bound {name!r} is not in the tolerance table")
        elif table.bounds[name].source == "finite-difference" and precision != "full":
            findings.append(f"{where}: a finite-difference bound runs in full only; got precision {precision!r}")
    elif "bound" in raw:
        findings.append(f"{where}: a bound is named only by a row with tolerance 'bound'")

    if "backend" in raw and raw["backend"] not in BACKENDS:
        findings.append(f"{where}: backend must be one of {sorted(BACKENDS)}; got {raw['backend']!r}")

    if len(findings) > before:
        return None
    return Row(
        source=where,
        quantity=raw["quantity"],
        kind=raw["kind"],
        a=raw["a"],
        b=raw["b"],
        precision=raw["precision"],
        tolerance=raw["tolerance"],
        test=raw["test"],
        meaning=raw["meaning"],
        pole_order=raw.get("pole_order"),
        history=raw.get("history"),
        bound=raw.get("bound"),
        backend=raw.get("backend"),
        map=raw.get("map"),
    )


def read_rows(table: Table, rows_dir: Path = ROWS_DIR) -> list[Row]:
    """Read and validate every row file, without the lane selection; raise :class:`LedgerError` listing every finding.

    Args:
        table: The validated tolerance table (its bounds are the names a row may use).
        rows_dir: The directory of row files (``*.toml``; ``.gitkeep`` is the only other file allowed).

    Returns:
        The rows, in file and row order. No two rows of a test node are the same comparison
        (:attr:`Row.key`).
    """
    findings: list[str] = []
    if not rows_dir.is_dir():
        raise LedgerError([f"{rows_dir}: the rows directory does not exist"])
    rows: list[Row] = []
    seen: dict[tuple, str] = {}
    for path in sorted(rows_dir.iterdir()):
        if path.name == ".gitkeep":
            continue
        if path.suffix != ".toml" or not path.is_file():
            findings.append(f"{path}: not a row file (*.toml)")
            continue
        data = _read_toml(path, findings)
        if data is None:
            continue
        _keys_exact(str(path), data, ("schema", "row"), findings)
        if data.get("schema") != ROWS_SCHEMA:
            findings.append(f"{path}: schema must be {ROWS_SCHEMA!r}; got {data.get('schema')!r}")
        raw_rows = data.get("row", [])
        if not isinstance(raw_rows, list):
            findings.append(f"{path}: 'row' must be an array of tables ([[row]])")
            continue
        for index, raw in enumerate(raw_rows):
            row = _validate_row(f"{path.name} row {index}", raw, table, findings)
            if row is None:
                continue
            if row.key in seen:
                findings.append(f"{row.source}: the same comparison as {seen[row.key]} in test {row.test!r}")
                continue
            seen[row.key] = row.source
            rows.append(row)
    if findings:
        raise LedgerError(findings)
    return rows


def load_rows(table: Table, selected: Mapping[str, frozenset[str]], rows_dir: Path = ROWS_DIR) -> list[Row]:
    """Read and validate every row file (:func:`read_rows`) and the lane selection; raise :class:`LedgerError`.

    Args:
        table: The validated tolerance table (its bounds are the names a row may use).
        selected: For ``"full"`` and ``"mixed"``, the test node ids that the CI lanes of that
            precision select; every row's node must be selected by a lane of the row's precision.
        rows_dir: The directory of row files (``*.toml``; ``.gitkeep`` is the only other file allowed).

    Returns:
        The rows, in file and row order.
    """
    if set(selected) != set(PRECISIONS):
        raise LedgerError([f"the lane selection must have exactly the precisions {list(PRECISIONS)}; got {sorted(selected)}"])
    rows = read_rows(table, rows_dir)
    findings = [
        f"{row.source}: test {row.test!r} is not selected by a {row.precision} lane"
        for row in rows
        if row.test not in selected[row.precision]
    ]
    if findings:
        raise LedgerError(findings)
    return rows
