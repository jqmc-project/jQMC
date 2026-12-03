"""Hand-written numerical inequalities as source-described comparison sites.

A hand-written ``assert`` inequality is not a comparator call, so its operands
and tolerance are not described by a comparator signature. This module
recognizes a small, reviewed set of source forms and names their operands and
tolerance symbols. No test source is executed.

Recognized forms (``<=`` or ``<``; tolerances are local names; operands are
names, exact builtin-dict lookups with str/int keys, or numeric real/imag parts):

- ``abs-deviation``:      ``abs(A - B) <= atol + rtol * abs(B)``
- ``max-abs-deviation``:  ``np.abs(A - B).max() <= atol + rtol * np.abs(B).max()``
  (``np.max(np.abs(...))`` / ``np.amax`` spellings are the same form)
- ``scaled-*``: the same bound with ``max(1., magnitude(B))`` or the full
  complex reference magnitude when the deviation uses its real/imag part.

The source index may substitute an immediately preceding straight-line
deviation/scale alias. Other reference scales, slices and custom
mappings/properties are not recognized. Direct helper-call substitution retains
its names-only grammar.

``np.abs``/``np.absolute`` and builtin ``abs`` are accepted for the magnitude.
Every other spelling is left unrecognized: its site carries no comparison
description and cannot be registered as an executable comparison (fail
closed). This is not a claim that unrecognized inequalities are wrong.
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
from typing import Any
from collections.abc import Callable


COMPARATOR = "python.inequality"
SOURCE_COMPARATOR = {"kind": "python-inequality", "name": COMPARATOR}
SITE_CATEGORY = "inequality"
FORMS = ("abs-deviation", "max-abs-deviation", "scaled-abs-deviation", "scaled-max-abs-deviation")
_OPERATORS = {ast.Lt: "<", ast.LtE: "<="}
_ABS = {"numpy.abs", "numpy.absolute", "builtins.abs"}
_MAX = {"numpy.max", "numpy.amax"}


def _same(left: ast.AST, right: ast.AST) -> bool:
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def _call(node: ast.AST, names: set[str], resolve: Callable[[ast.AST], str | None]) -> ast.expr | None:
    """Return the single positional argument of a call to one of ``names``."""
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and not isinstance(node.args[0], ast.Starred)
        and resolve(node.func) in names
    ):
        return node.args[0]
    return None


def _magnitude(node: ast.AST, resolve) -> tuple[bool, ast.expr] | None:
    """``abs(X)`` -> (False, X); ``np.abs(X).max()`` or ``np.max(np.abs(X))`` -> (True, X)."""
    converted = _call(node, {"builtins.float"}, resolve)
    if converted is not None:
        return _magnitude(converted, resolve)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "max"
        and not node.args
        and not node.keywords
    ):
        inner = _call(node.func.value, _ABS, resolve)
        return None if inner is None else (True, inner)
    reduced = _call(node, _MAX, resolve)
    if reduced is not None:
        inner = _call(reduced, _ABS, resolve)
        return None if inner is None else (True, inner)
    inner = _call(node, _ABS, resolve)
    return None if inner is None else (False, inner)


def _operand(node: ast.AST) -> bool:
    """Restricted capture grammar; subscripts are exact builtin dictionaries at runtime."""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Attribute):
        return node.attr in {"real", "imag"} and _operand(node.value)
    return (
        isinstance(node, ast.Subscript)
        and _operand(node.value)
        and (
            isinstance(node.slice, ast.Name) or (isinstance(node.slice, ast.Constant) and type(node.slice.value) in (str, int))
        )
    )


def recognize(test: ast.AST, resolve: Callable[[ast.AST], str | None]) -> dict[str, Any] | None:
    """Recognize one reviewed inequality form, or return None (never a guess)."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or type(test.ops[0]) not in _OPERATORS:
        return None
    deviation = _magnitude(test.left, resolve)
    if deviation is None or not isinstance(deviation[1], ast.BinOp) or not isinstance(deviation[1].op, ast.Sub):
        return None
    actual, reference = deviation[1].left, deviation[1].right
    bound = test.comparators[0]
    if not (
        isinstance(bound, ast.BinOp)
        and isinstance(bound.op, ast.Add)
        and isinstance(bound.left, ast.Name)
        and isinstance(bound.right, ast.BinOp)
        and isinstance(bound.right.op, ast.Mult)
        and isinstance(bound.right.left, ast.Name)
    ):
        return None
    scale_node = bound.right.right
    floor = False
    if (
        isinstance(scale_node, ast.Call)
        and resolve(scale_node.func) == "builtins.max"
        and len(scale_node.args) == 2
        and not scale_node.keywords
        and isinstance(scale_node.args[0], ast.Constant)
        and type(scale_node.args[0].value) in (int, float)
        and scale_node.args[0].value == 1
    ):
        floor, scale_node = True, scale_node.args[1]
    scale = _magnitude(scale_node, resolve)
    if scale is None or scale[0] != deviation[0] or not _operand(scale[1]):
        return None
    same_reference = _same(scale[1], reference)
    component_reference = isinstance(reference, ast.Attribute) and _same(scale[1], reference.value)
    if not same_reference and not component_reference:
        return None
    atol, rtol = bound.left, bound.right.left
    if not _operand(actual) or not _operand(reference):
        return None
    names = [ast.unparse(node) for node in (actual, reference, atol, rtol)]
    if len(set(names)) != 4:
        return None
    result = {
        "form": "max-abs-deviation" if deviation[0] else "abs-deviation",
        "operator": _OPERATORS[type(test.ops[0])],
        "actual": actual,
        "reference": reference,
        "atol": atol,
        "rtol": rtol,
    }
    if _call(test.left, {"builtins.float"}, resolve) is not None:
        result["deviation_float"] = True
    if _call(scale_node, {"builtins.float"}, resolve) is not None:
        result["scale_float"] = True
    if floor or not same_reference:
        result["form"] = "scaled-" + result["form"]
        result["scale_reference"] = scale[1]
        result["scale_floor"] = floor
    return result
