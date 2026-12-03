#!/usr/bin/env python3
"""Every authored numerical comparison is a live comparison at its bound site.

A guarantee node's ``executable_checks`` name the comparisons its verdict rests
on: the source site, the comparator and both operands. The derived case binding
records what the test source really asserts (``typed_observations``). Each
authored check must match exactly one recorded comparison site with the same
comparator and the same operands, and that site must be the test of an
``assert`` or a call statement, not a negative control expected to fail.

So a test edit that turns a bound comparison into a finiteness, shape or bare
bound assertion, deletes it, swaps its comparator or its operands, turns this
check red (issue 829: before it, such an edit kept every wired gate green).
Whether a test without authored checks asserts the right thing is judged by
the test itself and by review, not inferred here.
The derived bindings are refreshed from source before this check runs
(``gdd_sync --check`` and the preflight both rebuild them first).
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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdd.engine.ledger import iter_registered_nodes, load_ledger  # noqa: E402

GUARANTEE_DIR = Path("gdd/ssot/guarantees")
#: Statement forms of a positive verdict site: the test of an ``assert`` or a call statement.
VERDICT_STATEMENTS = frozenset({"assert", "expression"})


def _same_expression(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    try:
        return ast.dump(ast.parse(left, mode="eval")) == ast.dump(ast.parse(right, mode="eval"))
    except SyntaxError:
        return False


def node_errors(pytest_node: str, checks: Any, observations: Any) -> list[str]:
    """Match one node's authored checks to the comparisons its source records."""
    if checks is None:
        return []
    if not isinstance(checks, dict) or not checks:
        return [f"{pytest_node}: executable_checks must be a nonempty mapping"]
    sites: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for observation in observations:
        for comparison in (observation.get("tolerance_provenance") or {}).get("comparisons", ()):
            sites.setdefault(comparison.get("site"), []).append((comparison, observation))
    errors = []
    for identity, check in sorted(checks.items()):
        label = f"{pytest_node}: bound comparison {identity!r}"
        if not isinstance(check, dict) or not isinstance(check.get("site"), str):
            errors.append(f"{label} has no site")
            continue
        found = sites.get(check["site"], [])
        if len(found) != 1:
            errors.append(
                f"{label}: site {check['site']} is {'missing' if not found else 'ambiguous'} in the test source; "
                "a numerical verdict needs its comparison, not a finiteness or shape assertion"
            )
            continue
        comparison, observation = found[0]
        if (comparison.get("comparator") or {}).get("name") != check.get("comparator"):
            errors.append(f"{label}: the source comparator is not the declared {check.get('comparator')!r}")
        if observation.get("statement") not in VERDICT_STATEMENTS or observation.get("expected_rejection"):
            errors.append(f"{label}: the bound site is not an assert or call statement expected to pass")
        for operand in ("actual", "reference"):
            declared = (check.get(operand) or {}).get("expression") if isinstance(check.get(operand), dict) else None
            if not _same_expression(declared, observation.get(operand)):
                errors.append(f"{label}: the {operand} operand in the source differs from the declared {declared!r}")
    return errors


def validation_errors(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    for path in sorted((root / GUARANTEE_DIR).glob("*.yaml")):
        document = load_ledger(path, root=root)
        for _guarantee, _group, node in iter_registered_nodes(document, path):
            observations = node["case_binding"]["comparison"]["typed_observations"]
            errors.extend(node_errors(node["pytest_node"], node.get("executable_checks"), observations))
    return sorted(set(errors))


def main() -> int:
    try:
        errors = validation_errors()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        print("GDD bound-comparison contract failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print("GDD bound-comparison contract passed (every authored comparison is live at its bound site).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
