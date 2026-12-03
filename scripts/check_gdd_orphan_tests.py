#!/usr/bin/env python3
"""Static CI gate: every test function is registered in a GDD ledger or declared.

The orphan-test contract closes the last anti-vacuity hole of the module
ledgers: a test that exists but is registered nowhere proves nothing to the
contract, and a contract obligation whose test silently disappears must turn
the gate red. A test is identified by its fully qualified definition
``file::Class::function``, synchronous or ``async``; a registration of one
class never covers the same function name in another class. Every test
definition under ``tests/`` must therefore be

- registered as evidence in some ledger under ``gdd/ssot/guarantees/``, or
- inside a declared exempt root (out-of-scope packages), or
- inside a declared exempt file (derivative-contract evidence hosts and the
  GDD framework self-tests), or
- explicitly listed in ``pending_unregistered`` (the reviewed shrink-only
  backlog; an entry names ``Class::function`` under its ``path``).

Stale declarations are themselves errors: a pending entry that no longer
exists, or that became registered, must be removed from the registry.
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

import ast
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REGISTRY = ROOT / "gdd/ssot/test_registry.yaml"
TEST_ROOTS = ("tests",)


def _registered_nodes() -> set[str]:
    """Registered test definitions, as fully qualified ``file::Class::function`` ids.

    The registrations are the ones the mapping check reads. A pytest parameter
    id ``[...]`` names a case of the same definition. The class chain is part of
    the identity, so ``TestA::test_same`` never stands in for
    ``TestB::test_same`` of the same file.
    """
    from gdd.engine.mapping import authored_mapping

    return set().union(*authored_mapping(ROOT).values())


def _collected_nodes() -> dict[str, list[str]]:
    """Every test definition under the test roots, by file, fully qualified."""
    collected: dict[str, list[str]] = {}
    for root in TEST_ROOTS:
        for path in sorted((ROOT / root).rglob("test_*.py")):
            rel = path.relative_to(ROOT).as_posix()
            nodes = qualified_test_functions(path.read_text(encoding="utf-8"), rel)
            if nodes:
                collected[rel] = nodes
    return collected


def qualified_test_functions(source: str, relative: str) -> list[str]:
    """Static definition identities, not expanded pytest parameter cases."""
    tree = ast.parse(source, filename=relative)
    names: list[str] = []

    def walk(body: list[ast.stmt], chain: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                walk(node.body, chain + [node.name])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                names.append("::".join([relative] + chain + [node.name]))

    walk(tree.body, [])
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate test definition identity in {relative}")
    return sorted(names)


# --- Lane / CWD classification, enforced STATICALLY -------------------------
#
# tests/conftest.py already refuses an unclassified test, but only at COLLECTION
# time, and under xdist that refusal kills the worker: the failure then surfaces
# as ``INTERNALERROR> assert not crashitem`` naming whatever unrelated item that
# worker happened to hold. One unmarked test can therefore stop every light
# test of its module from running in ANY CI lane while the red job reads as a
# resource crash -- and if one of those tests is registered GDD evidence, the
# obligation is nominally covered by a test that cannot execute.
#
# This check enforces the same rule before commit instead of at runtime.
_TIER_MARKERS = ("light", "heavy")
_CWD_MARKERS = ("with_chdir", "without_chdir")


def _dotted_name(node: ast.expr) -> list[str]:
    """Parts of a dotted name (``pytest.mark.X`` or a call of it); empty for any other expression."""
    current = node.func if isinstance(node, ast.Call) else node
    parts: list[str] = []
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return []
    parts.append(current.id)
    parts.reverse()
    return parts


def _mark_names(nodes: list[ast.expr]) -> set[str]:
    """Marker names in a decorator list / pytestmark value (``pytest.mark.X``)."""
    names: set[str] = set()
    for node in nodes:
        parts = _dotted_name(node)
        if len(parts) >= 3 and parts[0] == "pytest" and parts[1] == "mark":
            names.add(parts[2])
    return names


def _pytestmark_names(body: list[ast.stmt]) -> set[str]:
    """Marker names contributed by a module- or class-level ``pytestmark``."""
    names: set[str] = set()
    for node in body:
        targets = node.targets if isinstance(node, ast.Assign) else ([node.target] if isinstance(node, ast.AnnAssign) else [])
        if not any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in targets):
            continue
        value = node.value
        if value is None:
            continue
        names |= _mark_names(list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value])
    return names


def _parametrize_row_marks(decorator: ast.Call) -> list[frozenset[str]] | None:
    """Marker names of each row of one ``pytest.mark.parametrize`` decorator.

    conftest allows the tier to come from ``pytest.param(..., marks=...)``. A
    ``pytest.param`` row written in the decorator contributes the
    ``pytest.mark.X`` names of its ``marks``; any other row contributes none.
    ``None`` means the row markers cannot be read from the decorator: the
    argvalues are not a list written there (a module-level table, a call), or a
    ``marks`` value is not a ``pytest.mark.X`` expression. Such a definition is
    classified only by the collection check of ``tests/conftest.py``.
    """
    arguments = list(decorator.args[1:2]) + [keyword.value for keyword in decorator.keywords if keyword.arg == "argvalues"]
    if len(arguments) != 1 or not isinstance(arguments[0], (ast.List, ast.Tuple)):
        return None
    rows: list[frozenset[str]] = []
    for row in arguments[0].elts:
        marks: list[ast.expr] = []
        if isinstance(row, ast.Call) and _dotted_name(row) == ["pytest", "param"]:
            for keyword in row.keywords:
                if keyword.arg == "marks":
                    marks = list(keyword.value.elts) if isinstance(keyword.value, (ast.List, ast.Tuple)) else [keyword.value]
        if any(not _mark_names([mark]) for mark in marks):
            return None
        rows.append(frozenset(_mark_names(marks)))
    # pytest collects an empty parameter list as one item without row marks.
    return rows or [frozenset()]


def _case_marks(function: ast.FunctionDef | ast.AsyncFunctionDef, inherited: set[str]) -> set[frozenset[str]] | None:
    """Distinct marker sets of the collected items of one test definition.

    An item takes one row from every ``parametrize`` decorator, so the sets are
    the product of the row marker sets on top of the markers of the definition,
    its classes and the module. ``None`` when the rows of a decorator cannot be
    read.
    """
    cases = {frozenset(inherited | _mark_names(function.decorator_list))}
    for decorator in function.decorator_list:
        if not isinstance(decorator, ast.Call) or _dotted_name(decorator) != ["pytest", "mark", "parametrize"]:
            continue
        rows = _parametrize_row_marks(decorator)
        if rows is None:
            return None
        cases = {case | row for case in cases for row in rows}
    return cases


def _classification_errors() -> list[str]:
    errors: list[str] = []
    for root in TEST_ROOTS:
        for path in sorted((ROOT / root).rglob("test_*.py")):
            rel = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            module_marks = _pytestmark_names(tree.body)

            def walk(body: list[ast.stmt], inherited: set[str], chain: list[str]) -> None:
                for node in body:
                    if isinstance(node, ast.ClassDef):
                        walk(
                            node.body,
                            inherited | _pytestmark_names(node.body) | _mark_names(node.decorator_list),
                            chain + [node.name],
                        )
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                        cases = _case_marks(node, inherited)
                        if cases is None:
                            continue
                        node_id = "::".join([rel] + chain + [node.name])
                        if any(not marks & set(_TIER_MARKERS) for marks in cases):
                            errors.append(f"missing light/heavy marker: {node_id}")
                        if any(set(_TIER_MARKERS) <= marks for marks in cases):
                            errors.append(f"carries BOTH light and heavy (ambiguous tier): {node_id}")
                        if any(not marks & set(_CWD_MARKERS) for marks in cases):
                            errors.append(f"missing with_chdir/without_chdir marker: {node_id}")

            walk(tree.body, module_marks, [])
    return errors


def check() -> list[str]:
    errors: list[str] = _classification_errors()
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    exempt_roots = [item["root"] for item in registry.get("exempt_roots", [])]
    exempt_files = {item["path"] for item in registry.get("exempt_files", [])}
    pending: set[str] = set()
    for item in registry.get("pending_unregistered", []):
        for name in item.get("functions", []):
            pending.add(f"{item['path']}::{name}")

    registered = _registered_nodes()
    collected = _collected_nodes()
    collected_nodes = {node for nodes in collected.values() for node in nodes}

    for path in exempt_files:
        if not (ROOT / path).is_file():
            errors.append(f"exempt file does not exist: {path}")
        registered_here = sorted(node for node in collected.get(path, []) if node in registered)
        if registered_here:
            errors.append(f"exempt file has registered evidence (move it out of exempt_files): {path}: {registered_here[:3]}")
    if len(exempt_files) != len(registry.get("exempt_files", [])):
        errors.append("duplicate exempt file declaration")
    for node in sorted(pending):
        if node not in collected_nodes:
            errors.append(f"stale pending entry (test no longer exists): {node}")
        if node in registered:
            errors.append(f"stale pending entry (test is now registered): {node}")

    orphans: list[str] = []
    for rel, nodes in sorted(collected.items()):
        if any(rel == root or rel.startswith(root + "/") for root in exempt_roots):
            continue
        if rel in exempt_files:
            continue
        orphans.extend(node for node in nodes if node not in registered and node not in pending)
    if orphans:
        errors.append(f"orphan tests (register in a ledger or declare in the registry): {len(orphans)}")
        errors.extend(f"  orphan: {node}" for node in orphans[:40])
    return errors


def main() -> int:
    try:
        errors = check()
    except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
        errors = [str(exc)]
    if errors:
        print("GDD orphan-test check failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    pending_total = sum(len(item.get("functions", [])) for item in registry.get("pending_unregistered", []))
    registered_total = len(_registered_nodes() & {node for nodes in _collected_nodes().values() for node in nodes})
    print(
        f"GDD orphan-test check passed ({registered_total} registered test definitions, {pending_total} reviewed pending, 0 orphans)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
