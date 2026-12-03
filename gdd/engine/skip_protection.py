"""Protect declared skips against an independently trusted base.

The skip declarations of a test source are compared exactly with the base:
the dotted names of ``SKIP_NAMES`` and the uses of a module-level name bound
to one of those marks. This is a change guard, not permission for an existing
skip to close an obligation. Runtime completion still requires every
obligated case to pass.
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
from collections import Counter, defaultdict
import json


#: Skip marker kinds, matched as exactly ``pytest.mark.<kind>``.
SKIP_MARKERS = ("skip", "skipif", "xfail", "skip_mixed_precision")
#: Exact dotted names whose every occurrence in a test source is a skip declaration.
SKIP_NAMES = frozenset(
    {"pytest.skip", "pytest.xfail", "pytest.importorskip", *(f"pytest.mark.{kind}" for kind in SKIP_MARKERS)}
)


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def _skip_name(node: ast.AST) -> str | None:
    """The table name of a skip mark or call expression, if it is one."""
    name = _dotted(node.func if isinstance(node, ast.Call) else node)
    return name if name in SKIP_NAMES else None


def _mark_aliases(tree: ast.Module) -> dict[str, ast.AST]:
    """Module-level names bound exactly once, to a skip mark of the table."""
    bound: dict[str, list[ast.AST | None]] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        bound.setdefault(name.id, []).append(statement.value if target is name else None)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            bound.setdefault(statement.target.id, []).append(statement.value)
    return {
        name: values[0]
        for name, values in bound.items()
        if len(values) == 1 and values[0] is not None and (_skip_name(values[0]) or "").startswith("pytest.mark.")
    }


def skip_inventory(source: str) -> Counter[tuple[str, str, str]]:
    """Count the skip declarations of one test source as ``(scope, name, expression)``.

    A declaration is (1) every occurrence of a dotted name of ``SKIP_NAMES``,
    with its call when it is called, and (2) every decorator, ``pytestmark``
    element or ``pytest.param`` mark that is a module-level name bound exactly
    once to a skip mark of the table. Names are matched exactly; nothing else
    is followed. The expression is the source text of the declaration, so a
    changed condition or reason is a changed declaration.
    """
    tree = ast.parse(source)
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    aliases = _mark_aliases(tree)

    def scope_of(node: ast.AST) -> str:
        names = []
        while (node := parents.get(id(node))) is not None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
        return ".".join(reversed(names)) or "<module>"

    def elements(value: ast.AST | None) -> list[ast.AST]:
        return list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [] if value is None else [value]

    inventory: Counter[tuple[str, str, str]] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _dotted(node) in SKIP_NAMES:
            parent = parents.get(id(node))
            site = parent if isinstance(parent, ast.Call) and parent.func is node else node
            inventory[(scope_of(node), _dotted(node), ast.unparse(site))] += 1
            continue
        marks: list[ast.AST] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            marks = list(node.decorator_list)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            marks = elements(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "pytestmark":
            marks = elements(node.value)
        elif isinstance(node, ast.Call) and _dotted(node.func) == "pytest.param":
            marks = [mark for keyword in node.keywords if keyword.arg == "marks" for mark in elements(keyword.value)]
        for mark in marks:
            if isinstance(mark, ast.Name) and mark.id in aliases:
                value = aliases[mark.id]
                inventory[(scope_of(mark), _skip_name(value), ast.unparse(value))] += 1
    return inventory


def skip_change_errors(before: str, after: str, path: str, *, baseline_exists: bool = True) -> list[str]:
    """Report every skip declaration of ``after`` that ``before`` does not hold.

    Callers must prove absence in the baseline before passing False. The
    default is deliberately conservative, including for an empty source.
    """
    added = skip_inventory(after) - skip_inventory(before)
    return [
        f"{path}::{scope}: added or changed skip declaration {expression} requires explicit review ({count} site(s))"
        for (scope, _name, expression), count in sorted(added.items())
    ]


def precision_inventory(derived: dict) -> Counter[tuple[str, str, str, str]]:
    """Read the trusted/realized numeric case universe, independently of skip prose.

    This is not approval of a derived binding: freshness, source hashes and
    authored minima are still checked by the ordinary materializer/contract
    gates. It prevents re-generation from deleting a previously owed mode.
    """
    result = Counter()
    if not isinstance(derived, dict) or not isinstance(derived.get("guarantees"), dict):
        raise ValueError("precision protection requires a guarantee mapping")
    for guarantee, payload in derived["guarantees"].items():
        if not isinstance(guarantee, str) or not isinstance(payload, dict) or not isinstance(payload.get("nodes"), dict):
            raise ValueError("precision protection requires named node mappings")
        for node, entry in payload["nodes"].items():
            if not isinstance(node, str) or not isinstance(entry, dict) or not isinstance(entry.get("case_binding"), dict):
                raise ValueError("precision protection requires named case bindings")
            binding = entry["case_binding"]
            execution = binding["execution"]
            cases = binding["fixture"]["concrete_cases"]
            if not isinstance(execution, dict) or not isinstance(cases, list) or not cases:
                raise ValueError(f"{node}: precision protection requires concrete cases")
            for case in cases:
                if not isinstance(case, dict) or not isinstance(case.get("selector"), dict):
                    raise ValueError(f"{node}: precision protection requires case selectors")
                selector = json.dumps(case["selector"], sort_keys=True, allow_nan=False, separators=(",", ":"))
                modes = case.get("precision_modes", execution["precision_modes"])
                if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes):
                    raise ValueError(f"{node}: malformed precision modes")
                for mode in modes:
                    if mode not in {"full", "mixed", "not-applicable"}:
                        raise ValueError(f"{node}: unknown precision mode {mode!r}")
                    if mode != "not-applicable":
                        result[(guarantee, node, selector, mode)] += 1
    return result


def precision_removal_errors(before: dict, after: dict, path: str) -> list[str]:
    """A marker reason, alternate guarantee or new pin cannot erase a trusted case/mode."""
    old, new = precision_inventory(before), precision_inventory(after)
    candidates = defaultdict(list)
    for (guarantee, node, selector, mode), count in new.items():
        candidates[(guarantee, node, mode)].extend([json.loads(selector)] * count)
    requests = defaultdict(list)
    for (guarantee, node, selector, mode), count in old.items():
        requests[(guarantee, node, mode)].extend([selector] * count)
    removed = Counter()
    for (guarantee, node, mode), selectors in requests.items():
        realized = candidates[(guarantee, node, mode)]
        # Adding an explicit axis for an already-implicit fixture setting is
        # strengthening, not deletion. Preserve every old tuple and mode with
        # an injective match; one realized case cannot cover duplicate demands.
        edges = []
        for encoded in selectors:
            required = json.loads(encoded)
            edges.append(
                [
                    index
                    for index, candidate in enumerate(realized)
                    if required.keys() <= candidate.keys()
                    and json.dumps(
                        {key: candidate[key] for key in required}, sort_keys=True, allow_nan=False, separators=(",", ":")
                    )
                    == encoded
                ]
            )
        assigned = {}

        def assign(request, seen):
            for candidate in edges[request]:
                if candidate in seen:
                    continue
                seen.add(candidate)
                if candidate not in assigned or assign(assigned[candidate], seen):
                    assigned[candidate] = request
                    return True
            return False

        for request, selector in enumerate(selectors):
            if not assign(request, set()):
                removed[(guarantee, node, selector, mode)] += 1
    return [
        f"{path}::{guarantee}::{node}: removed trusted {mode} obligation for {selector} ({count} case(s)); explicit review required"
        for (guarantee, node, selector, mode), count in sorted(removed.items())
    ]
