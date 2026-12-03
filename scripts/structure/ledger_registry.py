"""The ledger rules that need the marks: the rows read against the mark registry.

After import, on the migrated modules and the modules the rows name, this module
decides (each a finding when it fails):

* every row's two functions exist (``module:qualname`` resolves to an object of
  the module), are marked, are named by their own module and qualified name (not
  an alias), carry the row's quantity, and are neither a support nor a derivative
  rule;
* the roles fit the kind: ``production-vs-debug`` names a production or an api,
  then a debug; ``debug-vs-debug`` two different debugs; ``mixed-vs-full`` a
  production or an api; ``history`` and ``invariance`` a production, an api or a
  debug;
* a ``mixed-vs-full``, ``history`` or ``invariance`` row names one function on
  both sides;
* a row that names an api declares a backend that the api names, and a row that
  names no api declares none (a production's backend is its mark's);
* a row of precision ``mixed`` names no Rust production, directly or through an
  api's ``rust`` backend (Rust computes in fp64 only);
* per quantity, over the productions and debugs of the modules read: every
  production (Rust productions included) has a ``production-vs-debug`` row to a
  debug (a row naming an api is an edge of the production the api calls for the
  row's backend), and the graph of the productions and debugs with the
  ``production-vs-debug`` and ``debug-vs-debug`` rows as edges is connected;
* every XLA production has a ``mixed-vs-full`` row (directly, or through an api
  with backend ``xla``). Rust productions have none: mixed on Rust is refused.

What it does not decide: that the roles, quantities and zones of the marks are
right; that a production of a module outside the modules read has rows; anything
the rows themselves do not name (see :mod:`scripts.structure.ledger` for the row
forms and :mod:`scripts.structure.ledger_plugin` for the run).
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

import importlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from jqmc._marks import Mark, mark_of, production_of
from scripts.structure.ledger import LedgerError, Row

# The roles each kind admits, per side.
KIND_ROLES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "production-vs-debug": (frozenset({"production", "api"}), frozenset({"debug"})),
    "debug-vs-debug": (frozenset({"debug"}), frozenset({"debug"})),
    "mixed-vs-full": (frozenset({"production", "api"}), frozenset({"production", "api"})),
    "history": (frozenset({"production", "api", "debug"}), frozenset({"production", "api", "debug"})),
    "invariance": (frozenset({"production", "api", "debug"}), frozenset({"production", "api", "debug"})),
}
ONE_FUNCTION_KINDS = frozenset({"mixed-vs-full", "history", "invariance"})


@dataclass(frozen=True)
class _Function:
    name: str
    mark: Mark
    obj: object


def _import(names: Iterable[str], findings: list[str]) -> dict[str, object]:
    modules = {}
    for name in dict.fromkeys(names):
        try:
            modules[name] = importlib.import_module(name)
        except Exception as error:  # an import failure of any kind is a finding
            findings.append(f"module {name!r} cannot be imported: {type(error).__name__}: {error}")
    return modules


def _resolve(row: Row, side: str, modules: dict[str, object], findings: list[str]) -> _Function | None:
    name = getattr(row, side)
    module_name, qualname = name.split(":")
    if module_name not in modules:
        return None  # reported by _import
    obj = modules[module_name]
    for part in qualname.split("."):
        if not hasattr(obj, part):
            findings.append(f"{row.source}: {side} = {name!r} does not exist")
            return None
        obj = getattr(obj, part)
    entry = mark_of(obj)
    if entry is None:
        findings.append(f"{row.source}: {side} = {name!r} is not a marked function")
        return None
    mark, fn = entry
    own = f"{fn.__module__}:{fn.__qualname__}"
    if own != name:
        findings.append(f"{row.source}: {side} = {name!r} is another name of {own!r}; a row names a function by its own name")
        return None
    if mark.owner is not None:
        findings.append(f"{row.source}: {side} = {name!r} is a derivative rule of {mark.owner}; a row names its owner")
        return None
    if mark.role == "support":
        findings.append(f"{row.source}: {side} = {name!r} is a support; a support has no ledger row")
        return None
    if mark.quantity != row.quantity:
        findings.append(f"{row.source}: {side} = {name!r} is of quantity {mark.quantity!r}, not {row.quantity!r}")
        return None
    return _Function(name, mark, obj)


def _production_name(row: Row, function: _Function, findings: list[str]) -> str | None:
    """The production a side stands for: itself, or the production an api calls for the row's backend."""
    if function.mark.role != "api":
        return function.name
    try:
        production = production_of(function.obj, row.backend)
    except (LookupError, ValueError) as error:
        findings.append(f"{row.source}: {error}")
        return None
    fn = mark_of(production)[1]
    return f"{fn.__module__}:{fn.__qualname__}"


def check_rows(rows: Sequence[Row], modules: Iterable[str]) -> list[str]:
    """The findings of the rules of this module, for ``rows`` and the migrated ``modules``."""
    findings: list[str] = []
    modules = list(modules)
    imported = _import([*modules, *(getattr(row, side).split(":")[0] for row in rows for side in ("a", "b"))], findings)

    # The productions and debugs of every quantity, over the modules read.
    nodes: dict[str, dict[str, Mark]] = {}
    for module in imported.values():
        for obj in vars(module).values():
            entry = mark_of(obj)
            if entry is None:
                continue
            mark, fn = entry
            if fn.__globals__ is not vars(module) or mark.owner is not None or mark.role not in ("production", "debug"):
                continue
            nodes.setdefault(mark.quantity, {})[f"{fn.__module__}:{fn.__qualname__}"] = mark

    edges: dict[str, list[tuple[str, str]]] = {}
    mixed_rows: set[str] = set()
    for row in rows:
        before = len(findings)
        a = _resolve(row, "a", imported, findings)
        b = _resolve(row, "b", imported, findings)
        if a is None or b is None:
            continue
        roles_a, roles_b = KIND_ROLES[row.kind]
        if a.mark.role not in roles_a or b.mark.role not in roles_b:
            findings.append(f"{row.source}: a {row.kind} row does not compare a {a.mark.role} with a {b.mark.role}")
        if row.kind in ONE_FUNCTION_KINDS and a.name != b.name:
            findings.append(f"{row.source}: a {row.kind} row names one function on both sides; got {a.name} and {b.name}")
        if row.kind == "debug-vs-debug" and a.name == b.name:
            findings.append(f"{row.source}: a debug-vs-debug row compares two different debugs")
        apis = [f for f in (a, b) if f.mark.role == "api"]
        if apis and row.backend not in apis[0].mark.backends:
            findings.append(
                f"{row.source}: a row naming the api {apis[0].name} declares a backend it names {apis[0].mark.backends}; "
                f"got {row.backend!r}"
            )
        elif not apis and row.backend is not None:
            findings.append(f"{row.source}: only a row naming an api declares a backend (a production's is its mark's)")
        if row.precision == "mixed" and any(
            f.mark.backend == "rust" or (f.mark.role == "api" and row.backend == "rust") for f in (a, b)
        ):
            findings.append(f"{row.source}: a mixed row names a Rust production; Rust computes in fp64 only")
        if len(findings) > before:
            continue
        if row.kind == "production-vs-debug":
            production = _production_name(row, a, findings)
            if production is not None:
                edges.setdefault(row.quantity, []).append((production, b.name))
        elif row.kind == "debug-vs-debug":
            edges.setdefault(row.quantity, []).append((a.name, b.name))
        elif row.kind == "mixed-vs-full":
            production = _production_name(row, a, findings)
            if production is not None:
                mixed_rows.add(production)

    for quantity, members in sorted(nodes.items()):
        quantity_edges = [(x, y) for x, y in edges.get(quantity, []) if x in members and y in members]
        for name, mark in sorted(members.items()):
            if mark.role != "production":
                continue
            if not any(x == name and members[y].role == "debug" for x, y in quantity_edges):
                findings.append(f"quantity {quantity!r}: production {name} has no production-vs-debug row")
            if mark.backend == "xla" and name not in mixed_rows:
                findings.append(f"quantity {quantity!r}: production {name} has no mixed-vs-full row")
        parent = {name: name for name in members}

        def root(name: str) -> str:
            while parent[name] != name:
                name = parent[name]
            return name

        for x, y in quantity_edges:
            parent[root(x)] = root(y)
        components: dict[str, list[str]] = {}
        for name in members:
            components.setdefault(root(name), []).append(name)
        if len(components) > 1:
            parts = "; ".join(", ".join(sorted(c)) for c in sorted(components.values()))
            findings.append(f"quantity {quantity!r}: the comparison graph is not connected: {parts}")
    return findings


def validate_rows(rows: Sequence[Row], modules: Iterable[str]) -> None:
    """Raise :class:`LedgerError` listing every finding of :func:`check_rows`."""
    findings = check_rows(rows, modules)
    if findings:
        raise LedgerError(findings)
