"""The ledger comparator: the one way a ledger test compares two jqmc computations.

A ledger test passes the compared functions themselves and a *case* (a function
of no argument that builds the inputs and returns ``(args, kwargs)``), never
results. The comparator calls the functions, finds the comparison's row among
the ledger rows of the running test node, and judges the two results by the
row (:mod:`scripts.structure.ledger`). No comparator function takes a tolerance.

* :func:`compare`: ``production-vs-debug`` (a production, or an api with the
  ``backend`` argument, against a debug) and ``debug-vs-debug``; the kind
  follows from the marks. Full lane. Judged by the fp64 entry over the zones
  the two functions cross, or by the row's named bound.
* :func:`compare_mixed`: ``mixed-vs-full`` (T3). The function in mixed, then
  the same function on the case rebuilt in full precision. Mixed lane. Judged
  by the mixed entry over its zones; a function whose zones are all fp64 in
  mixed is judged exactly.
* :func:`compare_history`: ``history`` (T4). One function called under two
  cases, judged exactly. The kinds are ``repeated-run``, ``restart`` (a split
  run against a checkpoint-and-load run) and ``cli-vs-driver``, all in process;
  any other kind fails.
* :func:`compare_invariance`: ``invariance`` (T13). One function at ``x`` and at
  ``Tx``; ``f(Tx)`` is compared with ``U[f(x)]``, ``U`` one of the output maps
  :class:`BlochPhase`, :class:`BlochPhaseLog`, :class:`Conjugation`,
  :class:`PermutationParity`, :class:`OutputPermutation` (the identity when no
  map is given). Full lane. Judged exactly or by the fp64 entry.

Judgement (T7) is per output leaf: an output is an array or a number, a tuple,
list or dict (string keys), or a registered non-leaf jqmc dataclass pytree;
any other form fails. Integer and boolean leaves are compared exactly; floating and complex leaves normwise,
``max|x - ref| <= t + t * max|ref|``, whatever their floating-point width; a
NaN or an infinity fails. A pole-order 1 or 2 comparison requires the
determinant-state scale ``s = 1 / X[p]``. The comparator does not yet receive
that state, so it refuses a non-exact pole row (W7.18 follows W7.16).

Each comparison is recorded in the running node (:class:`NodeRun`): the row it
matched (or none), the backend it ran under and its verdict. The in-run check
(:mod:`scripts.structure.ledger_plugin`) compares the records of every node with
its rows.

Measuring mode (T8): when the session has a measurement file, every
``production-vs-debug``, ``debug-vs-debug`` and ``mixed-vs-full`` comparison that
is not judged by a named bound writes one JSON line with the zones it crosses,
the module of its first function and ``e = max over floating leaves of
max|x - ref| / (1 + max|ref|)``, the smallest ``t`` the normwise rule accepts.
Only a comparison crossing an unmeasured entry is not judged against that
entry; comparisons crossing measured entries are judged normally.
:mod:`scripts.structure.measure` turns the lines of every lane into entries.

What this proves and what it does not: see :mod:`scripts.structure.ledger_plugin`.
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

import contextlib
import dataclasses
import functools
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import jax
import numpy as np

from jqmc import _precision
from jqmc._marks import HOST_FP64_ZONE, mark_of, production_of
from scripts.structure.ledger import HISTORY_KINDS, PRECISIONS, LedgerError, Row, Table, within_normwise, zone_entry

Case = Callable[[], tuple[tuple, dict]]

# The kinds a measurement records, with the entry each measures (T8).
MEASURED_KINDS = {
    "production-vs-debug": "fp64",
    "debug-vs-debug": "fp64",
    "mixed-vs-full": "mixed",
    "invariance": "fp64",
}


class LedgerComparisonError(AssertionError):
    """A comparison failed its judgement, or the comparator refused it."""


# --- output maps of invariance rows (T13, closed list) ---


def _vector(value: object, what: str) -> tuple[float, ...]:
    if type(value) is not tuple or not value or any(type(v) is not float or not math.isfinite(v) for v in value):
        raise TypeError(f"{what} is a non-empty tuple of finite floats, not {value!r}")
    return value


def _permutation(value: object) -> tuple[int, ...]:
    if type(value) is not tuple or any(type(v) is not int for v in value) or sorted(value) != list(range(len(value))):
        raise TypeError(f"a permutation is a tuple of the integers 0..n-1 in some order, not {value!r}")
    return value


def _complex_leaf(leaf: np.ndarray, name: str) -> np.ndarray:
    if leaf.dtype.kind != "c":
        raise LedgerComparisonError(f"the output map {name!r} applies to complex leaves, not {leaf.dtype}")
    return leaf


@dataclass(frozen=True)
class BlochPhase:
    """``U[f] = e^{i k.L} f``: the Bloch phase of the lattice translation ``L`` at the twist ``k``."""

    k: tuple[float, ...]
    translation: tuple[float, ...]
    name: ClassVar[str] = "bloch-phase"

    def __post_init__(self) -> None:
        if len(_vector(self.k, "k")) != len(_vector(self.translation, "translation")):
            raise TypeError("k and translation have the same length")

    def apply(self, leaf: np.ndarray) -> np.ndarray:
        """Multiply ``leaf`` by the phase."""
        return _complex_leaf(leaf, self.name) * np.exp(1j * math.fsum(a * b for a, b in zip(self.k, self.translation)))


@dataclass(frozen=True)
class BlochPhaseLog:
    """``U[f] = f + i k.L``: the Bloch phase of the lattice translation ``L`` on a logarithm (ln Psi)."""

    k: tuple[float, ...]
    translation: tuple[float, ...]
    name: ClassVar[str] = "bloch-phase-log"

    def __post_init__(self) -> None:
        if len(_vector(self.k, "k")) != len(_vector(self.translation, "translation")):
            raise TypeError("k and translation have the same length")

    def apply(self, leaf: np.ndarray) -> np.ndarray:
        """Add ``i k.L`` to ``leaf``."""
        return _complex_leaf(leaf, self.name) + 1j * math.fsum(a * b for a, b in zip(self.k, self.translation))


@dataclass(frozen=True)
class Conjugation:
    """``U[f] = conj(f)``: time reversal."""

    name: ClassVar[str] = "conjugation"

    def apply(self, leaf: np.ndarray) -> np.ndarray:
        """Conjugate ``leaf``."""
        return np.conj(leaf)


@dataclass(frozen=True)
class PermutationParity:
    """``U[f] = sign(P) f``: the parity of the permutation ``P`` of the relabeled electrons."""

    permutation: tuple[int, ...]
    name: ClassVar[str] = "permutation-parity"

    def __post_init__(self) -> None:
        _permutation(self.permutation)

    @property
    def sign(self) -> int:
        """The parity of the permutation: +1 or -1."""
        seen = [False] * len(self.permutation)
        transpositions = 0
        for start in range(len(self.permutation)):
            length = 0
            j = start
            while not seen[j]:
                seen[j] = True
                j = self.permutation[j]
                length += 1
            transpositions += max(length - 1, 0)
        return -1 if transpositions % 2 else 1

    def apply(self, leaf: np.ndarray) -> np.ndarray:
        """Multiply ``leaf`` by the parity."""
        return leaf * self.sign


@dataclass(frozen=True)
class OutputPermutation:
    """``U[f][..., i, ...] = f[..., permutation[i], ...]`` along ``axis``: a relabeling of output components."""

    permutation: tuple[int, ...]
    axis: int = 0
    name: ClassVar[str] = "output-permutation"

    def __post_init__(self) -> None:
        _permutation(self.permutation)
        if type(self.axis) is not int:
            raise TypeError(f"axis is an int, not {self.axis!r}")

    def apply(self, leaf: np.ndarray) -> np.ndarray:
        """Permute ``leaf`` along the axis."""
        if not -leaf.ndim <= self.axis < leaf.ndim or leaf.shape[self.axis] != len(self.permutation):
            raise LedgerComparisonError(f"the output permutation of length {len(self.permutation)} does not fit {leaf.shape}")
        return np.take(leaf, self.permutation, axis=self.axis)


OUTPUT_MAP_TYPES = (BlochPhase, BlochPhaseLog, Conjugation, PermutationParity, OutputPermutation)


# --- the session, its nodes and their records ---


@dataclass(frozen=True)
class Record:
    """One comparison made in a node: the row it matched (``None``: no row), its backend and its verdict."""

    key: tuple
    row: Row | None
    backend: str | None
    passed: bool
    message: str


@dataclass
class NodeRun:
    """The comparisons of one test node, and what the in-run check needs of its outcome."""

    nodeid: str
    lane: str
    rows: Mapping[tuple, Row]
    records: list[Record] = field(default_factory=list)
    outcomes: set[str] = field(default_factory=set)

    @property
    def expected(self) -> list[Row]:
        """The rows of this node in the session's lane."""
        return [row for row in self.rows.values() if row.precision == self.lane]

    def problems(self) -> list[str]:
        """What the in-run check reports for this node (empty when its records are its rows).

        ``outcomes`` holds ``"skipped"``, ``"xfailed"`` and ``"failed"`` as the phases of
        the node reported them. A node with rows in this lane that was skipped or xfailed
        fails. A node that already failed is not reported again. Otherwise every row of
        the lane is compared once and passes, and no comparison matches no row.
        """
        expected = self.expected
        if not expected and not self.records:
            return []
        not_run = sorted(self.outcomes & {"skipped", "xfailed"})
        if expected and not_run:
            return [f"has {len(expected)} ledger row(s) in the {self.lane} lane and was reported {' and '.join(not_run)}"]
        if "failed" in self.outcomes:
            return []
        problems = []
        counts = Counter(record.key for record in self.records if record.row is not None)
        for row in expected:
            if counts[row.key] == 0:
                problems.append(f"missing comparison of row {row.source} ({row.kind} {row.a} vs {row.b})")
        for key, count in sorted(counts.items(), key=repr):
            if count > 1:
                problems.append(f"comparison {key[1]} {key[2]} vs {key[3]} made {count} times; its row is one comparison")
        for record in self.records:
            if record.row is None:
                problems.append(f"comparison with no row: {record.message}")
            elif not record.passed:
                problems.append(f"failed comparison of row {record.row.source}: {record.message}")
        return problems


class Session:
    """The rows and the table of one test session, its lane and (in measuring mode) its measurement file."""

    def __init__(
        self,
        table: Table,
        rows: Iterable[Row],
        lane: str,
        measure_path: Path | None = None,
    ) -> None:
        """Index the rows by test node; ``lane`` is the session's precision mode."""
        if lane not in PRECISIONS:
            raise ValueError(f"lane is one of {PRECISIONS}, not {lane!r}")
        self.table = table
        self.lane = lane
        self.measure_path = measure_path
        self._lane_label: dict[str, str] | None = None
        self._rows: dict[str, dict[tuple, Row]] = {}
        for row in rows:
            self._rows.setdefault(row.test, {})[row.key] = row
        self.current: NodeRun | None = None

    @property
    def measuring(self) -> bool:
        """Whether the session is in measuring mode."""
        return self.measure_path is not None

    def begin(self, nodeid: str) -> NodeRun:
        """Start the records of the test node ``nodeid``."""
        self.current = NodeRun(nodeid, self.lane, dict(self._rows.get(nodeid, {})))
        return self.current

    def end(self) -> None:
        """End the records of the current node."""
        self.current = None

    @contextlib.contextmanager
    def node(self, nodeid: str) -> Iterator[NodeRun]:
        """Make this the active session with ``nodeid`` as its current node, for the duration of the block."""
        activate(self)
        run = self.begin(nodeid)
        try:
            yield run
        finally:
            self.end()
            deactivate(self)

    @property
    def lane_label(self) -> dict[str, str]:
        """The lane of the measurements: precision, platform, JAX and commit (read at the first measurement)."""
        if self._lane_label is None:
            self._lane_label = {
                "precision": self.lane,
                "platform": jax.default_backend(),
                "jax": jax.__version__,
                "commit": os.environ.get("GITHUB_SHA", ""),
            }
        return self._lane_label

    def measure(self, line: Mapping) -> None:
        """Append one measurement line."""
        with self.measure_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"lane": self.lane_label, **line}, sort_keys=True) + "\n")


_SESSIONS: list[Session] = []


def activate(session: Session) -> None:
    """Make ``session`` the session the comparator records into (sessions nest)."""
    _SESSIONS.append(session)


def deactivate(session: Session) -> None:
    """Undo :func:`activate` of ``session``, the innermost active session."""
    if not _SESSIONS or _SESSIONS[-1] is not session:
        raise RuntimeError("the ledger sessions are deactivated in the reverse order of activation")
    _SESSIONS.pop()


def _active() -> tuple[Session, NodeRun]:
    if not _SESSIONS or _SESSIONS[-1].current is None:
        raise LedgerComparisonError("the ledger comparator runs only inside a test node of a ledger session")
    session = _SESSIONS[-1]
    return session, session.current


# --- the compared functions, the cases and the outputs ---


@dataclass(frozen=True)
class _Side:
    name: str  # module:qualname, as a row names it
    role: str
    call: Callable
    zones: tuple[str, ...]
    module: str
    backend: str | None  # the backend that runs: the api's argument or the production's mark


def _side(obj: object, backend: str | None) -> _Side:
    entry = mark_of(obj)
    if entry is None:
        raise LedgerComparisonError(f"{obj!r} is not a marked jqmc function")
    mark, fn = entry
    name = f"{fn.__module__}:{fn.__qualname__}"
    if mark.owner is not None:
        raise LedgerComparisonError(f"{name} is a derivative rule of {mark.owner}; compare its owner")
    if mark.role == "support":
        raise LedgerComparisonError(f"{name} is a support; a support has no ledger row")
    if mark.role == "api":
        if backend is None:
            raise LedgerComparisonError(f"{name} is an api: the comparison names its backend")
        try:
            production = production_of(obj, backend)
        except (LookupError, ValueError) as error:
            raise LedgerComparisonError(str(error)) from None
        return _Side(name, "api", functools.partial(obj, backend=backend), mark_of(production)[0].zones, fn.__module__, backend)
    return _Side(name, mark.role, obj, mark.zones, fn.__module__, mark.backend)


def _sides(functions: Iterable[object], backend: str | None) -> list[_Side]:
    if backend is not None and backend not in ("xla", "rust"):
        raise LedgerComparisonError(f"backend is 'xla' or 'rust', not {backend!r}")
    sides = [_side(obj, backend) for obj in functions]
    if backend is not None and not any(side.role == "api" for side in sides):
        raise LedgerComparisonError("a backend is given only for an api; a production's backend is its mark's")
    return sides


def _call(side: _Side, case: Case) -> object:
    if not callable(case):
        raise LedgerComparisonError(f"a case is a function that builds (args, kwargs), not {case!r}")
    built = case()
    if type(built) is not tuple or len(built) != 2 or type(built[0]) is not tuple or type(built[1]) is not dict:
        raise LedgerComparisonError(f"a case returns (args tuple, kwargs dict), not {type(built).__name__}")
    args, kwargs = built
    if side.role == "api" and "backend" in kwargs:
        raise LedgerComparisonError("the backend of an api is the comparator's argument, not an input of the case")
    return side.call(*args, **kwargs)


_LEAF_TYPES = (bool, int, float, complex, np.ndarray, np.generic, jax.Array)


@dataclass(frozen=True)
class _PytreeNode:
    """The closed, rebuildable description of one jqmc dataclass pytree."""

    qualname: str
    names: tuple[str, ...]
    treedef: object = field(compare=False)


def _path_name(key: object) -> str:
    """Return the one path component admitted from JAX's closed key list."""
    if isinstance(key, jax.tree_util.GetAttrKey):
        return key.name
    if isinstance(key, jax.tree_util.DictKey) and type(key.key) is str:
        return key.key
    if isinstance(key, jax.tree_util.SequenceKey):
        return str(key.idx)
    if isinstance(key, jax.tree_util.FlattenedIndexKey):
        return str(key.key)
    raise LedgerComparisonError(f"a jqmc pytree output has an unsupported path key {key!r}")


def _numeric_leaf(tree: object, path: tuple[str, ...]) -> tuple[str, np.ndarray]:
    """Validate and convert one numeric output leaf."""
    where = "/".join(path)
    if not isinstance(tree, _LEAF_TYPES):
        raise LedgerComparisonError(f"output leaf {where or '<output>'} is a {type(tree).__name__}, not an array or a number")
    leaf = np.asarray(tree)
    if leaf.dtype.kind not in "biufc":
        raise LedgerComparisonError(f"output leaf {where or '<output>'} has dtype {leaf.dtype}, not a number")
    return where, leaf


def _flatten(tree: object, path: tuple = ()) -> tuple[object, list[tuple[str, np.ndarray]]]:
    """The structure of an output and its leaves with their paths (dict keys and indices joined by '/')."""
    if type(tree) in (tuple, list):
        parts = [_flatten(item, (*path, str(i))) for i, item in enumerate(tree)]
        return (type(tree).__name__, tuple(p[0] for p in parts)), [leaf for p in parts for leaf in p[1]]
    if type(tree) is dict:
        if any(type(key) is not str for key in tree):
            raise LedgerComparisonError(f"output dict at {'/'.join(path) or '<output>'} has a key that is not a str")
        keys = sorted(tree)
        parts = [_flatten(tree[key], (*path, key)) for key in keys]
        return ("dict", tuple(keys), tuple(p[0] for p in parts)), [leaf for p in parts for leaf in p[1]]
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        cls = type(tree)
        if cls.__module__.split(".", 1)[0] != "jqmc":
            raise LedgerComparisonError(f"output dataclass {cls.__module__}:{cls.__qualname__} is not a jqmc dataclass")
        keyed_leaves, treedef = jax.tree_util.tree_flatten_with_path(tree)
        if treedef == jax.tree_util.tree_structure(0):
            raise LedgerComparisonError(f"output jqmc dataclass {cls.__qualname__} is not registered as a non-leaf pytree")
        names: list[str] = []
        leaves: list[tuple[str, np.ndarray]] = []
        for key_path, leaf in keyed_leaves:
            relative = "/".join(_path_name(key) for key in key_path)
            names.append(relative)
            leaves.append(_numeric_leaf(leaf, (*path, *relative.split("/"))))
        return _PytreeNode(f"{cls.__module__}:{cls.__qualname__}", tuple(names), treedef), leaves
    return "leaf", [_numeric_leaf(tree, path)]


def _check_pole_order(row: Row) -> None:
    """Refuse pole rows because the comparator does not receive the determinant-state scale ``s = 1 / X[p]``."""
    orders = row.pole_order.values() if isinstance(row.pole_order, Mapping) else [row.pole_order or 0]
    if row.tolerance != "exact" and any(p >= 1 for p in orders):
        raise LedgerComparisonError(
            f"row {row.source} has pole order 1 or 2: the scale-free comparison requires determinant-state "
            "s = 1 / X[p], which the comparator does not yet receive; it refuses the row until W7.18"
        )


def _judge(row: Row, value: object, reference: object, t: float | None) -> tuple[list[str], float | None]:
    """Compare ``value`` with ``reference`` leaf by leaf at ``t`` (``None``: measure only); return failures and ``e``."""
    structure_x, leaves_x = _flatten(value)
    structure_r, leaves_r = _flatten(reference)
    if structure_x != structure_r:
        return [f"the two outputs have different structures: {structure_x} vs {structure_r}"], None
    if isinstance(row.pole_order, Mapping) and set(row.pole_order) != {path for path, _leaf in leaves_x}:
        return [f"the pole orders name the leaves {sorted(row.pole_order)}, the output has {[p for p, _ in leaves_x]}"], None
    failures: list[str] = []
    measured: float | None = None
    for (path, x), (_path, r) in zip(leaves_x, leaves_r):
        where = path or "<output>"
        if x.shape != r.shape:
            failures.append(f"{where}: shapes {x.shape} and {r.shape} differ")
            continue
        integer_x, integer_r = x.dtype.kind in "biu", r.dtype.kind in "biu"
        if integer_x or integer_r:
            if not (integer_x and integer_r):
                failures.append(f"{where}: an integer leaf is compared with a floating leaf ({x.dtype}, {r.dtype})")
            elif not np.array_equal(x, r):
                failures.append(f"{where}: integer leaves differ in {int(np.sum(x != r))} element(s)")
            continue
        if x.dtype.kind != r.dtype.kind:
            failures.append(f"{where}: a {x.dtype} leaf is compared with a {r.dtype} leaf")
            continue
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(r))):
            failures.append(f"{where}: not finite")
            continue
        if x.size == 0:
            continue
        difference = float(np.max(np.abs(x - r)))
        scale = float(np.max(np.abs(r)))
        e = difference / (1.0 + scale)
        measured = e if measured is None else max(measured, e)
        if t is not None and not within_normwise(x, r, t):
            failures.append(f"{where}: max|x - ref| = {difference!r} > t (1 + max|ref|) = {t * (1.0 + scale)!r} (t = {t!r})")
    return failures, measured


def _fp64_in_mixed(zone: str) -> bool:
    return zone == HOST_FP64_ZONE or _precision.get_dtype_np(zone) is np.float64


def _mode() -> str:
    return "mixed" if _precision.is_mixed_precision_enabled() else "full"


def _comparison(
    kind: str,
    sides: list[_Side],
    backend: str | None,
    history: str | None,
    output_map: object,
    evaluate: Callable[[Row], tuple[object, object]],
    entry: str,
) -> None:
    """Find the row, refuse what is not admitted, evaluate, judge, record and (in measuring mode) measure."""
    session, run = _active()
    a, b = sides[0], sides[-1]
    key = (run.nodeid, kind, a.name, b.name, backend, history, getattr(output_map, "name", None))
    described = f"{kind} {a.name} vs {b.name}" + (f" under backend {backend!r}" if backend else "")
    row = run.rows.get(key)
    if row is None or row.precision != session.lane:
        message = f"{described} has no row of test {run.nodeid!r} in the {session.lane} lane"
        run.records.append(Record(key, None, backend, False, message))
        raise LedgerComparisonError(message)

    try:
        if _mode() != row.precision:
            raise LedgerComparisonError(f"runs in {row.precision} precision; the precision mode is {_mode()}")
        if row.precision == "mixed" and any(side.backend == "rust" for side in sides):
            raise LedgerComparisonError("a mixed comparison of a Rust production; Rust computes in fp64 only")
        _check_pole_order(row)
        zones = tuple(sorted({zone for side in sides for zone in side.zones}))
        if row.tolerance == "exact" or (kind == "mixed-vs-full" and all(_fp64_in_mixed(z) for z in zones)):
            t: float | None = 0.0
        elif row.tolerance == "bound":
            t = session.table.bounds[row.bound].value
            if t is None:
                raise LedgerComparisonError(f"the named bound {row.bound!r} is underived")
        else:
            unknown = [zone for zone in zones if zone not in session.table.zones]
            if unknown:
                raise LedgerError([f"zone {zone!r} is not in the tolerance table" for zone in unknown])
            if session.measuring and any(getattr(session.table.zones[zone], entry) is None for zone in zones):
                t = None
            else:
                t = zone_entry(session.table, zones, entry)
        value, reference = evaluate(row)
        failures, e = _judge(row, value, reference, t)
        if failures:
            raise LedgerComparisonError("; ".join(failures))
    except (LedgerComparisonError, LedgerError) as error:
        run.records.append(Record(key, row, backend, False, str(error)))
        raise LedgerComparisonError(f"{row.source} ({described}): {error}") from None
    run.records.append(Record(key, row, backend, True, "passed"))
    if (
        session.measuring
        and kind in MEASURED_KINDS
        and row.tolerance == "zone"
        and e is not None
        and (kind != "invariance" or t is None)
    ):
        session.measure(
            {
                "entry": MEASURED_KINDS[kind],
                "zones": list(zones),
                "module": a.module,
                "test": run.nodeid,
                "kind": kind,
                "a": a.name,
                "b": b.name,
                "backend": backend,
                "e": e,
            }
        )


# --- the comparator ---


def compare(production: object, debug: object, inputs: Case, *, backend: str | None = None) -> None:
    """Compare a production (or an api under ``backend``) with a debug, or two debugs, on the same inputs.

    The kind is ``production-vs-debug`` when the first function is a production or an
    api, ``debug-vs-debug`` when both are debugs. ``inputs`` is called once per side.
    """
    a, b = _sides((production, debug), backend)
    if a.role in ("production", "api") and b.role == "debug":
        kind = "production-vs-debug"
    elif a.role == "debug" and b.role == "debug" and a.name != b.name:
        kind = "debug-vs-debug"
    else:
        raise LedgerComparisonError(f"compare takes a production or an api and a debug, or two debugs; got {a.role}, {b.role}")

    def evaluate(_row: Row) -> tuple[object, object]:
        return _call(a, inputs), _call(b, inputs)

    _comparison(kind, [a, b], backend, None, None, evaluate, "fp64")


def compare_mixed(f: object, inputs: Case, *, backend: str | None = None) -> None:
    """Compare ``f`` in mixed with ``f`` in full on the case rebuilt in full precision (T3)."""
    (side,) = _sides((f,), backend)
    if side.role not in ("production", "api"):
        raise LedgerComparisonError(f"a mixed-vs-full comparison is of a production or an api, not a {side.role}")

    def evaluate(_row: Row) -> tuple[object, object]:
        value = _call(side, inputs)
        _precision.configure("full")
        try:
            reference = _call(side, inputs)
        finally:
            _precision.configure("mixed")
        return value, reference

    _comparison("mixed-vs-full", [side], backend, None, None, evaluate, "mixed")


def compare_history(f: object, kind: str, case_a: Case, case_b: Case, *, backend: str | None = None) -> None:
    """Call ``f`` under ``case_a`` and under ``case_b`` (the history kind ``kind``) and compare exactly (T4)."""
    if kind not in HISTORY_KINDS:
        raise LedgerComparisonError(f"the history kind is one of {sorted(HISTORY_KINDS)}, not {kind!r}")
    (side,) = _sides((f,), backend)

    def evaluate(_row: Row) -> tuple[object, object]:
        return _call(side, case_b), _call(side, case_a)

    _comparison("history", [side], backend, kind, None, evaluate, "fp64")


def compare_invariance(
    f: object, inputs: Case, transformed_inputs: Case, output_map: object = None, *, backend: str | None = None
) -> None:
    """Compare ``f`` at ``Tx`` (``transformed_inputs``) with ``U[f(x)]`` (``inputs``; ``U = output_map``) (T13)."""
    if output_map is not None and type(output_map) not in OUTPUT_MAP_TYPES:
        raise LedgerComparisonError(f"the output map is one of {[t.name for t in OUTPUT_MAP_TYPES]}, not {output_map!r}")
    (side,) = _sides((f,), backend)

    def evaluate(_row: Row) -> tuple[object, object]:
        value = _call(side, transformed_inputs)
        reference = _call(side, inputs)
        if output_map is not None:
            structure, leaves = _flatten(reference)
            reference = _rebuild(structure, iter([output_map.apply(leaf) for _path, leaf in leaves]))
        return value, reference

    _comparison("invariance", [side], backend, None, output_map, evaluate, "fp64")


def _rebuild(structure: object, leaves: Iterator[np.ndarray]) -> object:
    if structure == "leaf":
        return next(leaves)
    if isinstance(structure, _PytreeNode):
        return jax.tree_util.tree_unflatten(structure.treedef, [next(leaves) for _name in structure.names])
    if structure[0] == "dict":
        return {key: _rebuild(child, leaves) for key, child in zip(structure[1], structure[2])}
    children = [_rebuild(child, leaves) for child in structure[1]]
    return tuple(children) if structure[0] == "tuple" else children
