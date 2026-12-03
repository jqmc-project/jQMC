"""Source-bound execution scopes of comparison sites.

Branch membership is observed from Python control flow, never by re-evaluating
the condition or guessing its outcome from a parameter label.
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


UNTRACED_COMPARISON_SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def function_scope(function: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> str:
    first = min([function.lineno, *(decorator.lineno for decorator in function.decorator_list)])
    return f"{source}:{first}:{function.name}"


def terminal_return(suite: list[ast.stmt]) -> bool:
    """A suite ending in a one-line ``return`` (bare or with a value).

    The runtime binds the exit to the return statement's line, so a return
    statement spanning several lines cannot name one source exit.
    """
    return bool(suite) and isinstance(suite[-1], ast.Return) and suite[-1].lineno == suite[-1].end_lineno


def assertion_guard(node: ast.AST) -> ast.Call | None:
    """``if not <comparator call>: raise AssertionError(...)`` -- an assertion written as a guard.

    Returns the comparator call. The guard's test is evaluated on every
    execution of the statement and its only suite fails it, exactly like
    ``assert <comparator call>, <message>``.
    """
    if (
        not isinstance(node, ast.If)
        or node.orelse
        or len(node.body) != 1
        or not isinstance(node.body[0], ast.Raise)
        or not isinstance(node.test, ast.UnaryOp)
        or not isinstance(node.test.op, ast.Not)
        or not isinstance(node.test.operand, ast.Call)
    ):
        return None
    exception = node.body[0].exc
    exception = exception.func if isinstance(exception, ast.Call) else exception
    if not isinstance(exception, ast.Name) or exception.id != "AssertionError":
        return None
    return node.test.operand


def nonrecovering_try(node: ast.AST) -> bool:
    """Recognize cleanup/diagnostic regions that cannot recover an exception.

    A normal invocation must complete the body, else and finally suites. An
    early return is still checked against their comparison obligations. More
    general recovery, exception groups and suspending handlers need explicit
    execution semantics, not an optimistic static approximation.
    """
    return isinstance(node, ast.Try) and all(
        handler.body
        and isinstance(handler.body[-1], ast.Raise)
        and not any(
            isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.Break, ast.Continue))
            for statement in handler.body
            for child in ast.walk(statement)
        )
        for handler in node.handlers
    )


def conditional_execution(
    node: ast.AST, parents: dict[int, ast.AST], source: str, test: ast.AST | None, *, allow_try_body: bool = False
) -> dict | None:
    """Describe enclosing if suites up to the actual containing function.

    Non-recovering cleanup/diagnostic regions preserve normal-call obligations.
    Recovering exception regions and suspending functions are not covered.
    """
    path = []
    cursor = node
    owner = None
    while (parent := parents.get(id(cursor))) is not None:
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = parent
            break
        if isinstance(parent, (ast.TryStar, ast.ExceptHandler, *UNTRACED_COMPARISON_SCOPES)):
            return None
        if isinstance(parent, ast.Try) and not nonrecovering_try(parent) and not (allow_try_body and cursor in parent.body):
            return None
        if isinstance(parent, ast.If):
            arm = "body" if cursor in parent.body else "orelse" if cursor in parent.orelse else None
            if arm is None and cursor is parent.test and assertion_guard(parent) is not None:
                # The comparator of an assertion guard is evaluated with its
                # statement; the guard is not a selected suite.
                cursor = parent
                continue
            if arm is None:
                return None
            path.append((parent, arm))
        cursor = parent
    if owner is None or not path or any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.Await)) for child in ast.walk(owner)):
        return None
    function = function_scope(owner, source)
    parent_scope = function
    conditions = []
    for condition, arm in reversed(path):
        identity = f"{source}:{condition.lineno}:{condition.col_offset}:if"
        descriptor = {
            "id": identity,
            "parent": parent_scope,
            "condition": [condition.lineno, condition.test.end_lineno],
            "body": [condition.body[0].lineno, condition.body[-1].end_lineno],
            "orelse": [condition.orelse[0].lineno, condition.orelse[-1].end_lineno] if condition.orelse else [],
        }
        # Only a terminal one-line return (bare or with a value) in a direct
        # function-level suite has the bounded reachability semantics below:
        # the selected suite still performs all of its own comparisons.
        # Nested/premature returns, cleanup regions and multi-line return
        # statements retain the strict contract.
        if parents.get(id(condition)) is owner:
            returns = {
                name: suite[-1].lineno
                for name, suite in (("body", condition.body), ("orelse", condition.orelse))
                if terminal_return(suite)
            }
            if returns:
                descriptor["terminal_returns"] = returns
        conditions.append(descriptor)
        parent_scope = f"{identity}/{arm}"
    return {"function": function, "test_scope": owner is test, "conditions": conditions, "scope": parent_scope}


EXECUTION_SCOPE_KEYS = ("required_in_invocation", "conditional_execution", "required_execution")
