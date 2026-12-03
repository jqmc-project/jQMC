"""Source-derived, reviewable fixture bindings for governed pytest nodes.

The generated bindings are materialized below ``gdd/derived``.  This module is
the deterministic authoring/checking implementation: it reads test syntax but
never imports pytest, jqmc, JAX, or a compiled extension.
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
from collections.abc import Iterator
import contextlib
import copy
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache, cache
from itertools import product
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "gdd/ssot/fixtures/sources.yaml"
sys.path.insert(0, str(ROOT / "scripts"))

from check_gdd_module_ledgers import _import_bindings, _literal, _module_constants, _ParamValue
from gdd.engine.comparison_paths import (
    EXECUTION_SCOPE_KEYS,
    UNTRACED_COMPARISON_SCOPES,
    assertion_guard,
    conditional_execution,
    function_scope,
    nonrecovering_try,
)
from gdd.engine.precision_exclusions import (
    ADVERSARIAL_CHAIN_FULL_ONLY_DECISION,
    ADVERSARIAL_CHAIN_FULL_ONLY_KIND,
    ADVERSARIAL_CHAIN_FULL_ONLY_REASON,
    EXTERNAL_FP64_FULL_ONLY_DECISION,
    EXTERNAL_FP64_FULL_ONLY_KIND,
    EXTERNAL_FP64_FULL_ONLY_REASON,
    adversarial_chain_full_only_case,
    external_fp64_full_only,
)
from gdd.engine.execution_tables import (
    MIXED_SKIP_ADMISSION_ERROR,
    declared_profiles,
    marker_precision_modes,
    profile_marker_errors,
)
from gdd.engine.pinned_fixtures import PIN_MANIFEST, QE_EXAMPLE_ROOT_HELPER, fixture_digest, fixture_exists
from gdd.engine.tolerance_provenance import ToleranceSourceIndex

_PATH_SUFFIXES = (".h5", ".xml", ".json", ".yaml", ".yml", ".toml", ".xyz", ".xsf", ".dat", ".txt", ".upf")


# Derivation-scoped memo tables.  Every table is keyed on the AST
# node objects themselves (identity hash, strong reference) or on exact,
# type-tagged frozen values, and is alive only inside ``derivation_cache()``.
# Outside such a scope nothing is memoized, so a caller that monkeypatches a
# helper between two derivations always observes the patched behaviour.
_DERIVATION_CACHE: dict[str, dict[Any, Any]] | None = None


@contextlib.contextmanager
def derivation_cache() -> Iterator[None]:
    """Memoize pure AST/source analyses for the duration of one derivation run.

    The repository files, the parsed module trees and every helper consulted
    are treated as immutable while the scope is open; the scope is therefore
    opened by a single derivation or by one materializer run, never across a
    caller that edits sources or patches helpers in between.  Nested scopes
    share the outermost table.
    """
    global _DERIVATION_CACHE
    if _DERIVATION_CACHE is not None:
        yield
        return
    _DERIVATION_CACHE = {}
    try:
        yield
    finally:
        _DERIVATION_CACHE = None


def _memo_table(name: str) -> dict[Any, Any] | None:
    if _DERIVATION_CACHE is None:
        return None
    return _DERIVATION_CACHE.setdefault(name, {})


class _Unfreezable(Exception):
    """A value without an exact hashable spelling; the call is not memoized."""


def _frozen(value: Any) -> Any:
    """Exact, type-tagged hashable spelling of a selector-like value.

    ``1``, ``1.0`` and ``True`` (and ``0.0``/``-0.0``) compare equal in Python
    but must never share a memo entry, so scalars are keyed by type and repr.
    """
    if value is None or isinstance(value, (str, int, float, complex, bool)):
        return (type(value), repr(value))
    if isinstance(value, dict):
        return (dict, tuple((_frozen(key), _frozen(item)) for key, item in value.items()))
    if type(value) in (list, tuple):
        return (type(value), tuple(_frozen(item) for item in value))
    raise _Unfreezable(type(value).__qualname__)


def _module_node(node: ast.AST) -> bool:
    """Nodes owned by a cached ``_ModuleIndex`` tree (long-lived, never mutated)."""
    return hasattr(node, "_gdd_source_path")


def _walk(node: ast.AST):
    """``ast.walk(node)`` (same order), memoized as a tuple for module-tree nodes."""
    table = _memo_table("walk")
    if table is None or not _module_node(node):
        return ast.walk(node)
    nodes = table.get(node)
    if nodes is None:
        nodes = tuple(ast.walk(node))
        table[node] = nodes
    return nodes


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return {name for child in node.elts for name in _target_names(child)}
    return set()


def _string_values(node: ast.AST) -> frozenset[str]:
    table = _memo_table("string_values") if _module_node(node) else None
    if table is not None and node in table:
        return table[node]
    values = frozenset(_string_values_uncached(node))
    if table is not None:
        table[node] = values
    return values


def _string_values_uncached(node: ast.AST) -> set[str]:
    docstrings: set[int] = set()
    for owner in ast.walk(node):
        if not isinstance(owner, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not owner.body:
            continue
        first = owner.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            docstrings.add(id(first.value))
    return {
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and id(child) not in docstrings and isinstance(child.value, str) and child.value
    }


class _StableAstNormalizer(ast.NodeTransformer):
    """Remove interpreter-owned AST details that have no source semantics."""

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.JoinedStr:  # noqa: N802 - AST visitor API
        self.generic_visit(node)
        # CPython 3.12.0--3.12.3 append an empty string to some nested f-string
        # format specifications.  Later CPython releases and 3.11 do not.  It
        # is a parser implementation detail and changes neither the expression
        # nor its formatting result.
        node.values = [value for value in node.values if not (isinstance(value, ast.Constant) and value.value == "")]
        return node


def _normalized_ast(node: ast.AST) -> ast.AST:
    return _StableAstNormalizer().visit(copy.deepcopy(node))


def _requires_normalization(node: ast.AST) -> bool:
    """Whether ``_StableAstNormalizer`` would change anything below ``node``."""
    return any(
        isinstance(child, ast.JoinedStr)
        and any(isinstance(value, ast.Constant) and value.value == "" for value in child.values)
        for child in ast.walk(node)
    )


def _normalized_ast_view(node: ast.AST) -> ast.AST:
    """Read-only normalized view: the node itself when normalization is a no-op.

    ``_StableAstNormalizer`` only drops empty f-string constants, so a subtree
    without one is structurally identical to its normalized deep copy.  Callers
    must not mutate the returned tree (unparsing and ``ast.dump`` do not).
    """
    return _normalized_ast(node) if _requires_normalization(node) else node


class _StableUnparser(ast._Unparser):  # type: ignore[attr-defined]
    """Use the Python 3.11 f-string spelling on every supported interpreter.

    Python 3.12's PEP 701 unparser may reuse a quote inside an f-string
    expression, while Python 3.11 necessarily chooses another outer quote.
    Both spellings are equivalent on 3.12, but only the latter is portable and
    stable.  This is the Python 3.11 ``JoinedStr`` algorithm, kept deliberately
    small so generated evidence does not depend on the CI patch release.
    """

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:  # noqa: N802 - AST visitor API
        self.write("f")
        # ``_avoid_backslashes`` was an implementation detail of
        # ``ast._Unparser`` through Python 3.12 and was removed in 3.13.
        # The compatibility branch is needed only when an older interpreter
        # explicitly enables it; absence therefore has the same meaning as
        # ``False``.
        if getattr(self, "_avoid_backslashes", False):
            with self.buffered() as buffer:
                self._write_fstring_inner(node)
            self._write_str_avoiding_backslashes("".join(buffer))
            return

        fstring_parts: list[tuple[str, bool]] = []
        for value in node.values:
            with self.buffered() as buffer:
                self._write_fstring_inner(value)
            fstring_parts.append(("".join(buffer), isinstance(value, ast.Constant)))

        new_fstring_parts: list[str] = []
        quote_types = list(ast._ALL_QUOTES)  # type: ignore[attr-defined]
        fallback_to_repr = False
        for value, is_constant in fstring_parts:
            value, new_quote_types = self._str_literal_helper(
                value,
                quote_types=quote_types,
                escape_special_whitespace=is_constant,
            )
            new_fstring_parts.append(value)
            if set(new_quote_types).isdisjoint(quote_types):
                fallback_to_repr = True
                break
            quote_types = new_quote_types

        if fallback_to_repr:
            quote_types = ["'''"]
            new_fstring_parts.clear()
            for value, _is_constant in fstring_parts:
                value = repr('"' + value)
                expected_prefix = "'\""
                if not value.startswith(expected_prefix):
                    raise ValueError(f"cannot render stable f-string part: {value!r}")
                new_fstring_parts.append(value[len(expected_prefix) : -1])

        value = "".join(new_fstring_parts)
        quote_type = quote_types[0]
        self.write(f"{quote_type}{value}{quote_type}")

    def _write_fstring_inner(self, node: ast.AST, is_format_spec: bool = False) -> None:
        # ``is_format_spec`` is accepted for Python 3.12's caller but ignored
        # intentionally: Python 3.11 used this same rendering for both paths.
        del is_format_spec
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                self._write_fstring_inner(value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            self.write(node.value.replace("{", "{{").replace("}", "}}"))
        elif isinstance(node, ast.FormattedValue):
            self.visit_FormattedValue(node)
        else:
            raise ValueError(f"unexpected node inside JoinedStr: {node!r}")


def _source_expression(node: ast.AST) -> str:
    table = _memo_table("source_expression") if _module_node(node) else None
    if table is not None and node in table:
        return table[node]
    rendered = _StableUnparser().visit(_normalized_ast_view(node)).replace("\n", " ")
    if table is not None:
        table[node] = rendered
    return rendered


def _is_parametrize(decorator: ast.AST) -> bool:
    return isinstance(decorator, ast.Call) and _dotted_name(decorator.func).endswith("parametrize")


def _parametrize_names(value: ast.AST) -> list[str]:
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return [part.strip() for part in value.value.split(",")]
    if isinstance(value, (ast.List, ast.Tuple)):
        return [item.value for item in value.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
    return [_source_expression(value)]


@dataclass(frozen=True)
class _SourceRecord:
    source_id: str
    path: str
    format: str


@lru_cache(maxsize=1)
def _source_records() -> tuple[_SourceRecord, ...]:
    document = yaml.safe_load(SOURCE_PATH.read_text(encoding="utf-8"))
    roots = document["roots"]
    return tuple(
        _SourceRecord(
            source_id=source_id,
            path=(Path(roots[row["root"]]["path"]) / row["path"]).as_posix(),
            format=row["format"],
        )
        for source_id, row in document["sources"].items()
    )


class _ModuleIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(self.tree):
            node._gdd_source_path = path.relative_to(ROOT)
        relative = path.relative_to(ROOT).with_suffix("")
        package = ".".join(relative.parts[:-1])
        imports = _import_bindings(self.tree, package=package)
        self.precision_constants: dict[str, dict[str, Any]] = {}
        for precision, mixed in (("full", False), ("mixed", True)):
            seed = dict(imports)
            # Test collection is allowed to choose different parameter values
            # in full and mixed precision.  Materialize both collections so the
            # SSoT records the union with a precision owner for every case.
            seed["is_mixed_precision_enabled"] = lambda value=mixed: value
            self.precision_constants[precision] = _module_constants(self.tree, seed=seed)
        self.constants = self.precision_constants["full"]
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.classes: dict[str, ast.ClassDef] = {}
        self.assignments: dict[str, ast.Assign | ast.AnnAssign] = {}
        self.imported_test_functions: dict[str, tuple[Path, str]] = {}
        # ``from tests import _cases as cases`` binds a repository test MODULE;
        # ``cases.build_case(...)`` must be followed like an imported helper.
        self.imported_test_modules: dict[str, Path] = {}
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[node.name] = node
            elif isinstance(node, ast.ClassDef):
                self.classes[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for name in _target_names(target):
                        self.assignments[name] = node
            elif isinstance(node, ast.ImportFrom):
                module_parts = package.split(".") if package else []
                if node.level:
                    module_parts = module_parts[: len(module_parts) - (node.level - 1)]
                else:
                    module_parts = []
                if node.module:
                    module_parts.extend(node.module.split("."))
                module_name = ".".join(module_parts)
                if module_name == "tests" or module_name.startswith("tests."):
                    for alias in node.names:
                        module_path = ROOT / (f"{module_name}.{alias.name}".replace(".", "/") + ".py")
                        if alias.name != "*" and module_path.is_file():
                            self.imported_test_modules[alias.asname or alias.name] = module_path
                imported_path = ROOT / (module_name.replace(".", "/") + ".py")
                if not module_name.startswith("tests.") or not imported_path.is_file():
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    self.imported_test_functions[alias.asname or alias.name] = (imported_path, alias.name)
        self.call_aliases = {
            name: _dotted_name(statement.value)
            for name, statement in self.assignments.items()
            if isinstance(statement.value, (ast.Name, ast.Attribute))
        }
        for statement in self.tree.body:
            if isinstance(statement, ast.ImportFrom) and statement.module in {"numpy", "numpy.testing", "pytest"}:
                for alias in statement.names:
                    if alias.name != "*":
                        self.call_aliases[alias.asname or alias.name] = f"{statement.module}.{alias.name}"

    def test(self, parts: list[str]) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.ClassDef]]:
        if len(parts) == 1:
            return self.functions[parts[0]], []
        body: list[ast.stmt] = self.tree.body
        class_nodes: list[ast.ClassDef] = []
        for class_name in parts[:-1]:
            matches = [node for node in body if isinstance(node, ast.ClassDef) and node.name == class_name]
            if len(matches) != 1:
                raise ValueError(f"cannot resolve {'::'.join(parts)} in {self.path.relative_to(ROOT)}")
            class_nodes.append(matches[0])
            body = matches[0].body
        matches = [
            node for node in body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[-1]
        ]
        if len(matches) != 1:
            raise ValueError(f"cannot resolve {'::'.join(parts)} in {self.path.relative_to(ROOT)}")
        return matches[0], class_nodes

    def reachable(
        self,
        test: ast.FunctionDef | ast.AsyncFunctionDef,
        class_nodes: list[ast.ClassDef],
    ) -> list[ast.AST]:
        table = _memo_table("reachable")
        key = (self, test, tuple(class_nodes))
        if table is not None and key in table:
            return list(table[key])
        result = self._reachable_uncached(test, class_nodes)
        if table is not None:
            table[key] = tuple(result)
        return result

    def _reachable_uncached(
        self,
        test: ast.FunctionDef | ast.AsyncFunctionDef,
        class_nodes: list[ast.ClassDef],
    ) -> list[ast.AST]:
        class_functions = {
            node.name: node
            for class_node in class_nodes
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        class_assignments: dict[str, ast.Assign | ast.AnnAssign] = {}
        for class_node in class_nodes:
            for node in class_node.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for name in _target_names(target):
                        class_assignments[name] = node
        queue: list[ast.AST] = [test]
        if class_nodes:
            queue.extend(node for name, node in class_functions.items() if name in {"setup_class", "setup_method", "setup"})
        seen: set[int] = set()
        result: list[ast.AST] = []
        while queue:
            node = queue.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            result.append(node)
            names = {child.id for child in _walk(node) if isinstance(child, ast.Name)}
            names.update(child.attr for child in _walk(node) if isinstance(child, ast.Attribute))
            calls = {_dotted_name(child.func) for child in _walk(node) if isinstance(child, ast.Call)}
            referenced = names | {name.rsplit(".", 1)[-1] for name in calls}
            for name in sorted(referenced):
                if name in class_functions:
                    queue.append(class_functions[name])
                elif name in class_assignments:
                    queue.append(class_assignments[name])
                elif name in self.functions:
                    queue.append(self.functions[name])
                elif name in self.assignments:
                    queue.append(self.assignments[name])
        return result

    def assertion_dependencies(self, nodes: list[ast.AST], *, include_callbacks: bool = True) -> list[ast.AST]:
        """Follow repository-local test helpers without importing test modules.

        Keep this graph separate from fixture inference: expanding a comparison
        helper must not accidentally change the fixture universe. Cycles and
        repeated imports have one source-owned entry.
        """
        result = list(nodes)
        seen = {id(node) for node in nodes}
        queue = [(self, node) for node in nodes]
        lexical_indices = {}
        while queue:
            index, owner = queue.pop()
            if index.path not in lexical_indices:
                parents, _, bindings = _comparison_lexical_index(index.tree, index.path.relative_to(ROOT))
                lexical_indices[index.path] = (parents, bindings)
            parents, contextual_bindings = lexical_indices[index.path]
            for child in _walk(owner):
                if not isinstance(child, ast.Call):
                    continue
                contexts = []
                cursor = child
                while (cursor := parents.get(id(cursor))) is not None:
                    if isinstance(cursor, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                        contexts.append(cursor)
                bindings = {}
                for context in reversed(contexts):
                    bindings.update(contextual_bindings.get(id(context), {}))
                # A comparison procedure passed as a callback must also be
                # discovered, so unsupported lazy calls cannot disappear.
                references = [child.func]
                if include_callbacks:
                    references.extend([*child.args, *(keyword.value for keyword in child.keywords)])
                for reference in references:
                    name = _expand_comparison_alias(_dotted_name(reference), bindings)
                    parts = name.split(".")
                    path, symbol = ROOT / ("/".join(parts[:-1]) + ".py"), parts[-1]
                    class_nodes: list[ast.ClassDef] = []
                    if len(parts) > 2 and not path.is_file():
                        # A forwarding entry may call a test method as Class.method
                        # (a forwarding entry): follow that method with its class context.
                        path = ROOT / ("/".join(parts[:-2]) + ".py")
                        if path.is_relative_to(ROOT / "tests") and path.is_file():
                            owner_class = _module_index(path).classes.get(parts[-2])
                            class_nodes = [owner_class] if owner_class is not None else []
                        if not class_nodes:
                            continue
                    if not path.is_relative_to(ROOT / "tests") or not path.is_file():
                        continue
                    imported = _module_index(path)
                    if class_nodes:
                        methods = [
                            node
                            for node in class_nodes[0].body
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol
                        ]
                        function = methods[0] if len(methods) == 1 else None
                    else:
                        function = imported.functions.get(symbol)
                    if function is None:
                        continue
                    for dependency in imported.reachable(function, class_nodes):
                        if id(dependency) not in seen:
                            seen.add(id(dependency))
                            result.append(dependency)
                            queue.append((imported, dependency))
        return result

    def parameter_cases(
        self,
        test: ast.FunctionDef | ast.AsyncFunctionDef,
        class_nodes: list[ast.ClassDef],
        pytest_fixtures: list[str],
        expected_cases: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        definitions: list[dict[str, Any]] = []
        parameter_axes: list[list[dict[str, Any]]] = []
        fixture_axes: list[list[dict[str, Any]]] = []
        decorators = [decorator for class_node in class_nodes for decorator in class_node.decorator_list]
        decorators.extend(test.decorator_list)
        # Pytest applies stacked decorators bottom-up.  Collection IDs and case
        # order therefore follow the reverse of source decorator order.
        for decorator in reversed(decorators):
            if not _is_parametrize(decorator) or len(decorator.args) < 2:
                continue
            names = _parametrize_names(decorator.args[0])
            source = _source_expression(decorator.args[1])
            definitions.append({"names": names, "values_source": source})
            ids_node = next((keyword.value for keyword in decorator.keywords if keyword.arg == "ids"), None)
            explicit_ids: list[Any] = []
            explicit_id_callable: Any | None = None
            if ids_node is not None:
                try:
                    id_provider = _literal(ids_node, self.constants)
                    if callable(id_provider):
                        explicit_id_callable = id_provider
                    else:
                        explicit_ids = list(id_provider)
                except Exception:  # Unsupported runtime IDs retain the deterministic fallback.
                    explicit_ids = []

            def resolve_explicit_id(value: Any, value_index: int) -> Any | None:
                if explicit_id_callable is not None:
                    try:
                        return explicit_id_callable(value)
                    except Exception:
                        return None
                return explicit_ids[value_index] if value_index < len(explicit_ids) else None

            rows_by_precision: dict[str, list[dict[str, Any]]] = {}
            for precision, constants in self.precision_constants.items():
                try:
                    values = list(_literal(decorator.args[1], constants))
                except Exception:
                    values = []
                precision_rows: list[dict[str, Any]] = []
                for value_index, value in enumerate(values):
                    # Imported-symbol shims synthesize arbitrary attributes;
                    # hasattr/getattr would invent pytest.param metadata and
                    # even override an explicitly authored collection ID.
                    is_pytest_param = isinstance(value, _ParamValue)
                    parameter_id = value.gdd_parameter_id if is_pytest_param else None
                    parameter_marks = list(value.gdd_marks) if is_pytest_param else []
                    if len(names) == 1:
                        if is_pytest_param and isinstance(value, tuple) and len(value) == 1:
                            value = value[0]
                        row = {names[0]: _yaml_value(value)}
                        selected_explicit_id = resolve_explicit_id(value, value_index)
                        row["__pytest_id_part__"] = (
                            parameter_id
                            if parameter_id is not None
                            else selected_explicit_id
                            if selected_explicit_id is not None
                            else _default_parameter_id(value, names[0], value_index)
                        )
                        if parameter_marks:
                            row["__pytest_marks__"] = parameter_marks
                        precision_rows.append(row)
                    elif isinstance(value, (tuple, list)) and len(value) >= len(names):
                        row = {name: _yaml_value(item) for name, item in zip(names, value, strict=False)}
                        explicit_row_id = resolve_explicit_id(value, value_index)
                        row["__pytest_id_part__"] = (
                            parameter_id
                            if parameter_id is not None
                            else explicit_row_id
                            if explicit_row_id is not None
                            else "-".join(
                                _default_parameter_id(item, name, value_index) for name, item in zip(names, value, strict=False)
                            )
                        )
                        if parameter_marks:
                            row["__pytest_marks__"] = parameter_marks
                        precision_rows.append(row)
                rows_by_precision[precision] = precision_rows

            if rows_by_precision["full"] == rows_by_precision["mixed"]:
                rows = rows_by_precision["full"]
            else:
                rows = []
                for precision in ("full", "mixed"):
                    for candidate in rows_by_precision[precision]:
                        match = next(
                            (
                                row
                                for row in rows
                                if {key: value for key, value in row.items() if key != "__precision_modes__"} == candidate
                            ),
                            None,
                        )
                        if match is None:
                            rows.append({**candidate, "__precision_modes__": [precision]})
                        else:
                            match["__precision_modes__"].append(precision)
            if rows:
                parameter_axes.append(rows)

        class_functions = {
            node.name: node
            for class_node in class_nodes
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for fixture_name in pytest_fixtures:
            fixture = class_functions.get(fixture_name, self.functions.get(fixture_name))
            if fixture is None:
                continue
            for decorator in fixture.decorator_list:
                if not isinstance(decorator, ast.Call) or not _dotted_name(decorator.func).endswith("fixture"):
                    continue
                params = next((kw.value for kw in decorator.keywords if kw.arg == "params"), None)
                if params is None:
                    continue
                source = _source_expression(params)
                definitions.append({"names": [fixture_name], "values_source": source})
                try:
                    values = list(_literal(params, self.constants))
                except Exception:
                    values = []
                if values:
                    ids_node = next((kw.value for kw in decorator.keywords if kw.arg == "ids"), None)
                    try:
                        id_provider = _literal(ids_node, self.constants) if ids_node is not None else None
                        explicit_ids = [] if id_provider is None or callable(id_provider) else list(id_provider)
                        if explicit_ids and len(explicit_ids) != len(values):
                            raise ValueError("ids length does not match params")
                        rows = []
                        for value_index, parameter in enumerate(values):
                            is_pytest_param = isinstance(parameter, _ParamValue)
                            parameter_id = parameter.gdd_parameter_id if is_pytest_param else None
                            value = parameter[0] if is_pytest_param else parameter
                            if parameter_id is None:
                                if callable(id_provider):
                                    parameter_id = id_provider(value)
                                elif explicit_ids:
                                    parameter_id = explicit_ids[value_index]
                            if parameter_id is not None and not isinstance(parameter_id, (str, int, float, complex, bool)):
                                raise ValueError("unsupported ID value")
                            row = {
                                fixture_name: _yaml_value(value),
                                "__pytest_id_part__": _default_parameter_id(
                                    value if parameter_id is None else parameter_id, fixture_name, value_index
                                ),
                            }
                            parameter_marks = list(parameter.gdd_marks) if is_pytest_param else []
                            if parameter_marks:
                                row["__pytest_marks__"] = parameter_marks
                            rows.append(row)
                    except Exception as exc:
                        raise ValueError(f"fixture {fixture_name}: cannot resolve exact pytest IDs: {exc}") from exc
                    fixture_axes.append(rows)

        # Pytest renders IDs from parametrized fixtures before IDs contributed
        # by ``@pytest.mark.parametrize`` on the test function.  Keeping the
        # two axis classes separate is essential for an exact collection-ID
        # contract (for example ``gamma-tall_cg``, not ``tall_cg-gamma``).
        axes = [*fixture_axes, *parameter_axes]
        selectors = [dict()]
        if axes:
            selectors = []
            for combination in product(*axes):
                constrained_modes = [set(row["__precision_modes__"]) for row in combination if "__precision_modes__" in row]
                precision_modes = set.intersection(*constrained_modes) if constrained_modes else set()
                if constrained_modes and not precision_modes:
                    continue
                selector = {
                    key: value
                    for row in combination
                    for key, value in row.items()
                    if key not in {"__pytest_id_part__", "__pytest_marks__", "__precision_modes__"}
                }
                id_parts = [row["__pytest_id_part__"] for row in combination if "__pytest_id_part__" in row]
                marks = [mark for row in combination for mark in row.get("__pytest_marks__", ())]
                if id_parts:
                    selector["__pytest_id_parts__"] = id_parts
                if marks:
                    selector["__pytest_marks__"] = marks
                if constrained_modes:
                    selector["__precision_modes__"] = [mode for mode in ("full", "mixed") if mode in precision_modes]
                selectors.append(selector)
        precision_counts = {
            mode: sum(mode in selector.get("__precision_modes__", ("full", "mixed")) for selector in selectors)
            for mode in ("full", "mixed")
        }
        precision_union_is_valid = any("__precision_modes__" in selector for selector in selectors) and all(
            count == expected_cases for count in precision_counts.values()
        )
        if len(selectors) != expected_cases and not precision_union_is_valid:
            if selectors and expected_cases % len(selectors) == 0:
                multiplier = expected_cases // len(selectors)
                selectors = [
                    {**selector, "fixture_case": fixture_case}
                    for selector in selectors
                    for fixture_case in range(1, multiplier + 1)
                ]
            else:
                selectors = [
                    {"collection_case": index, "selector_source": definitions or ["pytest collection"]}
                    for index in range(1, expected_cases + 1)
                ]
        concrete_cases = []
        for index, selector in enumerate(selectors, start=1):
            parameter_id_parts = selector.pop("__pytest_id_parts__", None)
            parameter_marks = selector.pop("__pytest_marks__", None)
            precision_modes = selector.pop("__precision_modes__", None)
            row: dict[str, Any] = {"case": index, "selector": selector}
            if parameter_id_parts is not None:
                row["parameter_id"] = "-".join(map(str, parameter_id_parts))
            if parameter_marks:
                row["markers"] = parameter_marks
            if precision_modes is not None:
                row["precision_modes"] = precision_modes
            concrete_cases.append(row)
        return definitions, concrete_cases


@cache
def _module_index(path: Path) -> _ModuleIndex:
    return _ModuleIndex(path)


def _imported_case_sources(
    index: _ModuleIndex,
    nodes: list[ast.AST],
    selector: dict[str, Any],
    *,
    seen: set[tuple[Path, str]] | None = None,
) -> list[dict[str, str]]:
    """Resolve committed sources used through repository-test helper imports.

    Test suites deliberately share expensive, reviewed Hamiltonian builders.
    Following only functions defined in the evidence module makes those
    runtime inputs invisible to the static ledger.  Follow direct ``from
    tests... import helper`` calls without importing or executing test code;
    case-local branch selection remains delegated to ``_case_strings``.
    """
    visited = set() if seen is None else seen
    selected: list[dict[str, str]] = []
    imported_functions = dict(index.imported_test_functions)
    package = ".".join(index.path.relative_to(ROOT).with_suffix("").parts[:-1])
    for owner in nodes:
        for import_node in _walk(owner):
            if not isinstance(import_node, ast.ImportFrom):
                continue
            module_parts = package.split(".") if package else []
            if import_node.level:
                module_parts = module_parts[: len(module_parts) - (import_node.level - 1)]
            else:
                module_parts = []
            if import_node.module:
                module_parts.extend(import_node.module.split("."))
            module_name = ".".join(module_parts)
            imported_path = ROOT / (module_name.replace(".", "/") + ".py")
            if not module_name.startswith("tests.") or not imported_path.is_file():
                continue
            for alias in import_node.names:
                if alias.name != "*":
                    imported_functions[alias.asname or alias.name] = (imported_path, alias.name)
    # Only call sites this concrete case can execute, each with the static
    # scope at the site (selector, bound locals, local-helper arguments).
    # Walking every call of every reachable node would attach the sources of
    # unselected dispatch entries and untaken branches to this case.
    calls = [
        (owner_name, child, scope, _dotted_name(child.func).rsplit(".", 1)[-1])
        for child, scope, owner_name in _case_reachable_calls(nodes, selector, index.constants)
    ]
    module_aliases = dict(getattr(index, "imported_test_modules", {}))
    for owner_name, call, scope, local_name in calls:
        dotted = _dotted_name(call.func)
        prefix = dotted.rsplit(".", 1)[0] if "." in dotted else None
        if prefix in module_aliases:
            imported_path, imported_name = module_aliases[prefix], local_name
        elif local_name in imported_functions:
            imported_path, imported_name = imported_functions[local_name]
        else:
            continue
        imported_index = _module_index(imported_path)
        helper = imported_index.functions.get(imported_name)
        if helper is None:
            continue
        reachable = imported_index.reachable(helper, [])
        referenced_classes = {
            child.id
            for owner_node in reachable
            for child in _walk(owner_node)
            if isinstance(child, ast.Name) and child.id in imported_index.classes
        }
        for class_name in sorted(referenced_classes):
            for node in imported_index.reachable(imported_index.classes[class_name], []):
                if node not in reachable:
                    reachable.append(node)
        nested_selector = dict(selector)
        formals = [*helper.args.posonlyargs, *helper.args.args]
        for formal, argument in zip(formals, call.args, strict=False):
            try:
                if _dotted_name(argument) == "request.param" and owner_name is not None:
                    nested_selector[formal.arg] = selector[owner_name]
                else:
                    nested_selector[formal.arg] = _yaml_value(_literal(argument, scope))
            except (KeyError, ValueError, TypeError, NameError, SyntaxError):
                continue
        for keyword in call.keywords:
            if keyword.arg is None:
                continue
            try:
                nested_selector[keyword.arg] = _yaml_value(_literal(keyword.value, scope))
            except (ValueError, TypeError, NameError, SyntaxError):
                continue
        # The same helper reached with different concrete arguments selects
        # different sources (``rs_ham("pbc_gamma...")`` vs ``rs_ham("twist...")``).
        try:
            key = (imported_path, imported_name, _frozen(nested_selector))
        except _Unfreezable:
            key = (imported_path, imported_name, repr(sorted(nested_selector.items(), key=lambda item: item[0])))
        if key in visited:
            continue
        visited.add(key)
        rows = _case_sources(nested_selector, imported_index.constants, reachable)
        if not rows:
            case_strings = _case_strings(reachable, nested_selector, imported_index.constants)
            rows = _case_sources(
                {**nested_selector, "reachable_strings": sorted(case_strings)},
                imported_index.constants,
                reachable,
            )
        for row in rows:
            if row not in selected:
                selected.append(row)
        if not rows:
            for row in _imported_case_sources(imported_index, reachable, nested_selector, seen=visited):
                if row not in selected:
                    selected.append(row)
    return sorted(selected, key=lambda row: row["source_id"])


def _yaml_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, (tuple, list)):
        return [_yaml_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_yaml_value(item) for item in value), key=lambda item: repr(item))
    if isinstance(value, dict):
        return {str(key): _yaml_value(item) for key, item in value.items()}
    if isinstance(getattr(value, "gdd_expression", None), str):
        return {"source_expression": value.gdd_expression}
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _default_parameter_id(value: Any, name: str, index: int) -> str:
    if isinstance(value, str):
        # Match pytest's default ``ascii_escaped`` ID rendering.  In
        # particular, a literal backslash in a string-valued parameter is
        # doubled in the collected node ID.
        return value.encode("unicode_escape").decode("ascii")
    if value is None or isinstance(value, (int, float, complex, bool)):
        return str(value)
    expression = getattr(value, "gdd_expression", None)
    if isinstance(expression, str):
        constant = _float_constant_expression(expression)
        if constant is not None:
            # pytest renders a float parameter as ``str(value)`` whatever
            # source spelled it, e.g. ``-np.inf`` collects as ``-inf`` (#200).
            return str(constant)
        if re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", expression):
            return expression.rsplit(".", 1)[-1]
        return f"{name}{index}"
    return f"{name}{index}"


# Float-valued module constants whose pytest ID is ``str(value)``.  Kept as a
# static table: this module never imports numpy (see the module docstring).
_FLOAT_MODULE_CONSTANTS = MappingProxyType(
    {
        "math.e": math.e,
        "math.inf": math.inf,
        "math.nan": math.nan,
        "math.pi": math.pi,
        "math.tau": math.tau,
        "numpy.e": math.e,
        "numpy.euler_gamma": 0.5772156649015329,
        "numpy.inf": math.inf,
        "numpy.nan": math.nan,
        "numpy.pi": math.pi,
    }
)


def _float_constant_expression(expression: str) -> float | None:
    """Realize ``[+-]<module constant>`` (any number of unary signs) as a float."""
    match = re.fullmatch(r"\s*((?:[+-]\s*)*)([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*", expression)
    if match is None or match.group(2) not in _FLOAT_MODULE_CONSTANTS:
        return None
    value = _FLOAT_MODULE_CONSTANTS[match.group(2)]
    return -value if match.group(1).count("-") % 2 else value


def _explicit_fixture_path(value: str) -> str | None:
    """Resolve inert Path/join suffixes without executing test code.

    A basename is not enough for UPF: the example tree contains both standalone
    files and same-named copies inside QE save directories.
    """
    table = _memo_table("explicit_fixture_path")
    if table is not None and value in table:
        return table[value]
    resolved = _explicit_fixture_path_uncached(value)
    if table is not None:
        table[value] = resolved
    return resolved


def _explicit_fixture_path_uncached(value: str) -> str | None:

    def parts(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return list(Path(node.value).parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return parts(node.left) + parts(node.right)
        if isinstance(node, ast.Call) and _dotted_name(node.func) in {"Path", "pathlib.Path", "os.path.join"}:
            return [part for arg in node.args for part in parts(arg)]
        if isinstance(node, ast.Call) and _dotted_name(node.func).rsplit(".", 1)[-1] == QE_EXAMPLE_ROOT_HELPER:
            # The test session's mirror of the committed QE example tree.
            return ["qe_example_files"]
        if isinstance(node, ast.Call) and _dotted_name(node.func) == "os.fspath" and len(node.args) == 1:
            return parts(node.args[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"resolve", "absolute"}:
            return parts(node.func.value)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            return parts(node.value)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
            return []
        if isinstance(node, ast.Name):
            return []
        raise ValueError("not an inert path expression")

    candidates = [list(Path(value).parts)]
    try:
        candidates.append(parts(ast.parse(value, mode="eval").body))
    except (SyntaxError, ValueError):
        pass
    for components in candidates:
        for marker in ("trexio_example_files", "qe_example_files"):
            if marker in components:
                tail = components[components.index(marker) :]
                if all(part not in {"..", "."} for part in tail):
                    return str(Path("tests", *tail))
    return None


def _registered_sources(strings: set[str]) -> list[dict[str, str]]:
    table = _memo_table("registered_sources")
    key = frozenset(strings) if table is not None else None
    if key is not None and key in table:
        return [dict(row) for row in table[key]]
    selected = _registered_sources_uncached(strings)
    if key is not None:
        table[key] = tuple(dict(row) for row in selected)
    return selected


def _source_needles(path: str) -> tuple[str, ...] | None:
    """Committed-root-relative components an inert path expression must name."""
    parts = Path(path).parts
    markers = {"trexio_example_files", "qe_example_files"}
    marker_index = next((index for index, part in enumerate(parts) if part in markers), None)
    if marker_index is None:
        return None
    return parts[marker_index:]


def _registered_sources_uncached(strings: set[str]) -> list[dict[str, str]]:
    def expression_names_source(value: str, needles: tuple[str, ...] | None) -> bool:
        """Recognize inert ``Path``/``os.path.join`` provenance expressions.

        The static collector intentionally does not execute test-module path
        constructors.  Their opaque expression still contains the committed
        fixture root and every relative path component, which is sufficient to
        identify one registry row without importing the test or consulting the
        filesystem.
        """
        if needles is None:
            return False
        normalized = value.replace("\\", "/")
        offset = 0
        for needle in needles:
            position = normalized.find(needle, offset)
            if position < 0:
                return False
            offset = position + len(needle)
        return True

    # Hoisted per-string and per-record path spellings; each predicate below
    # is the same pure function of (value, record) as before.
    values = list(strings)
    basenames = {value: Path(value).name for value in values}
    explicit_paths: dict[str, str | None] = {}

    def explicit_path(value: str) -> str | None:
        if value not in explicit_paths:
            explicit_paths[value] = _explicit_fixture_path(value)
        return explicit_paths[value]

    selected: list[dict[str, str]] = []
    for record in _source_records():
        basename = Path(record.path).name
        if record.format == "upf":
            if any(value == record.path or explicit_path(value) == record.path for value in values):
                selected.append({"source_id": record.source_id, "path": record.path, "format": record.format})
            continue
        needles = _source_needles(record.path)
        if any(
            value == record.path or basenames[value] == basename or expression_names_source(value, needles) for value in values
        ):
            selected.append({"source_id": record.source_id, "path": record.path, "format": record.format})
    return selected


@cache
def _rs_fixture_patterns() -> dict[str, Any]:
    fixture_path = ROOT / "tests/test_rs_kernel/_rs_fixtures.py"
    fixture_tree = ast.parse(fixture_path.read_text(encoding="utf-8"), filename=str(fixture_path))
    constants = _module_constants(fixture_tree, seed=_import_bindings(fixture_tree))
    patterns = constants.get("_PATTERNS", {})
    return patterns if isinstance(patterns, dict) else {}


@cache
def _generated_source_by_stem() -> dict[str, dict[str, str]]:
    """Committed source record behind each generated-matrix builder stem."""
    path = ROOT / "tests/test_jqmc_kernel/_generated_matrix_base.py"
    index = _module_index(path)
    mapping = index.constants.get("_GDD_SOURCE_ID_BY_STEM", {})
    records = {record.source_id: record for record in _source_records()}
    resolved: dict[str, dict[str, str]] = {}
    if not isinstance(mapping, dict):
        return resolved
    for stem, source_id in mapping.items():
        if not isinstance(stem, str) or not isinstance(source_id, str) or source_id not in records:
            continue
        record = records[source_id]
        resolved[stem] = {"source_id": record.source_id, "path": record.path, "format": record.format}
    return resolved


def _case_sources(
    selector: dict[str, Any],
    module_constants: dict[str, Any] | None = None,
    nodes: list[ast.AST] | None = None,
) -> list[dict[str, str]]:
    table = _memo_table("case_sources")
    key = None
    if table is not None:
        try:
            key = (_frozen(selector), id(module_constants), None if nodes is None else tuple(nodes))
        except _Unfreezable:
            key = None
    if key is not None and key in table and table[key][0] is module_constants:
        return [dict(row) for row in table[key][1]]
    selected = _case_sources_uncached(selector, module_constants, nodes)
    if key is not None:
        table[key] = (module_constants, tuple(dict(row) for row in selected))
    return selected


def _case_sources_uncached(
    selector: dict[str, Any],
    module_constants: dict[str, Any] | None = None,
    nodes: list[ast.AST] | None = None,
) -> list[dict[str, str]]:
    strings: set[str] = set()
    patterns: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, str):
            strings.add(value)
        elif isinstance(value, dict):
            pattern = value.get("pattern")
            if isinstance(pattern, str):
                patterns.add(pattern)
            source = value.get("src")
            if isinstance(source, list) and len(source) >= 2 and source[0] == "pattern" and isinstance(source[1], str):
                patterns.add(source[1])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(selector)
    # Some suites pass a named fixture pattern through a larger pytest axis so
    # that the production driver can consume both ordinary file names and
    # reviewed Rust fixture builders.  The prefix is a discriminator, not part
    # of the committed source identity.
    for value in tuple(strings):
        if value.startswith("RSPATTERN:"):
            patterns.add(value.removeprefix("RSPATTERN:"))

    # Resolve selector-indexed constant tables such as
    # ``_LEAVES[leaf_id]``.  Walking the table assignment as undifferentiated
    # syntax attaches every sibling source to every case; only the selected
    # value is reachable for this concrete pytest item.
    namespace = {**(module_constants or {}), **selector}
    for owner in nodes or ():
        for child in _walk(owner):
            if not isinstance(child, ast.Subscript):
                continue
            index_names = {name.id for name in ast.walk(child.slice) if isinstance(name, ast.Name)}
            if not index_names.intersection(selector):
                continue
            try:
                selected_value = _literal(child, namespace)
            except Exception:
                selected_value = None
            if selected_value is None:
                # The static constant evaluator leaves an entry unresolved when it
                # is built from a runtime root such as ``Path(__file__).parents[1]``
                # (``_SAVES[fixture] = (_QE / "Li_gamma" / "out" / "li.save", ...)``).
                # The selected entry's own literals still name exactly one source.
                strings.update(_selected_table_entry_strings(child, nodes or (), namespace))
                continue
            visit(_yaml_value(selected_value))
    pattern = selector.get("pattern")
    cell = selector.get("cell")
    cells = (module_constants or {}).get("_CELLS", {})
    references_cells = any(
        isinstance(child, ast.Name) and child.id == "_CELLS" for owner in nodes or () for child in _walk(owner)
    )
    if not isinstance(pattern, str) and isinstance(cell, str) and isinstance(cells, dict) and references_cells:
        cell_definition = cells.get(cell)
        if isinstance(cell_definition, dict):
            pattern = cell_definition.get("pattern")
    if isinstance(pattern, str):
        patterns.add(pattern)
    selected: list[dict[str, str]] = []
    fixture_patterns = _rs_fixture_patterns()
    generated_sources = _generated_source_by_stem()
    # A selected local builder may pass the reviewed pattern name as an
    # ordinary string (``rs_ham("bspline_gamma_jnone")``), without exposing a
    # selector field named ``pattern``.  Once branch resolution has made that
    # string case-local, it has the same authority as an explicit pattern
    # selector and must resolve to its committed input artifact.
    patterns.update(value for value in strings if value in fixture_patterns)
    # A selector may carry the generated-matrix stem directly instead of an
    # ``_rs_fixtures`` pattern name.  The stem is still only a builder
    # discriminator; the committed QE/TREXIO artifact behind it is the source
    # that belongs in the auditable case binding.
    for value in strings:
        if value in generated_sources and generated_sources[value] not in selected:
            selected.append(generated_sources[value])
    for selected_pattern in patterns:
        if isinstance(fixture_patterns, dict) and selected_pattern in fixture_patterns:
            stem = fixture_patterns[selected_pattern][0]
            if isinstance(stem, str):
                if stem in generated_sources:
                    if generated_sources[stem] not in selected:
                        selected.append(generated_sources[stem])
                else:
                    strings.add(stem)
    for row in _registered_sources(strings):
        if row not in selected:
            selected.append(row)
    return sorted(selected, key=lambda row: row["source_id"])


@cache
def _test_module_assignments(path: Path) -> dict[str, ast.expr]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments: dict[str, ast.expr] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                for name in _target_names(target):
                    assignments[name] = statement.value
    return assignments


def _imported_test_constant_strings(expression: Any, depth: int = 0) -> set[str]:
    """Literals behind an imported repository-test constant the evaluator left opaque.

    ``from tests.x import _QE_SAVE`` binds an inert token named
    ``tests.x._QE_SAVE`` when ``_QE_SAVE`` is built from a runtime root
    (``Path(__file__)...``). Its assignment's own literals (and those of the
    module-level names it is built from) still name the committed source.
    """
    if not isinstance(expression, str) or depth > 3 or not re.fullmatch(r"tests(?:\.\w+)+", expression):
        return set()
    module, _, name = expression.rpartition(".")
    path = ROOT / (module.replace(".", "/") + ".py")
    if not path.is_file():
        return set()
    value = _test_module_assignments(path).get(name)
    if value is None:
        return set()
    strings = set(_string_values(value))
    for child in ast.walk(value):
        if isinstance(child, ast.Name) and child.id != name:
            strings.update(_imported_test_constant_strings(f"{module}.{child.id}", depth + 1))
    return strings


def _selected_table_entry_strings(subscript: ast.Subscript, nodes: Any, namespace: dict[str, Any]) -> set[str]:
    """String literals of the one dict-literal entry a selector-indexed subscript selects.

    Only ``TABLE[key]`` on a reachable module-level ``TABLE = {...}`` literal with a
    constant key is resolved; every other form contributes nothing (never the union
    of all entries).
    """
    if not isinstance(subscript.value, ast.Name):
        return set()
    try:
        key = _literal(subscript.slice, namespace)
    except Exception:
        return set()
    for owner in nodes:
        if not isinstance(owner, (ast.Assign, ast.AnnAssign)) or not isinstance(owner.value, ast.Dict):
            continue
        targets = owner.targets if isinstance(owner, ast.Assign) else [owner.target]
        if subscript.value.id not in {name for target in targets for name in _target_names(target)}:
            continue
        for entry_key, entry_value in zip(owner.value.keys, owner.value.values, strict=True):
            if isinstance(entry_key, ast.Constant) and entry_key.value == key and isinstance(key, (str, int)):
                return set(_string_values(entry_value))
    return set()


def _selected_table_entry(subscript: ast.Subscript, nodes: Any, namespace: dict[str, Any]) -> ast.expr | None:
    """The value AST of the one dict-literal entry ``TABLE[key]`` selects (``None`` when unresolved)."""
    if not isinstance(subscript.value, ast.Name):
        return None
    try:
        key = _literal(subscript.slice, namespace)
    except Exception:
        return None
    if not isinstance(key, (str, int)):
        return None
    for owner in nodes:
        if not isinstance(owner, (ast.Assign, ast.AnnAssign)) or not isinstance(owner.value, ast.Dict):
            continue
        targets = owner.targets if isinstance(owner, ast.Assign) else [owner.target]
        if subscript.value.id not in {name for target in targets for name in _target_names(target)}:
            continue
        for entry_key, entry_value in zip(owner.value.keys, owner.value.values, strict=True):
            if isinstance(entry_key, ast.Constant) and entry_key.value == key:
                return entry_value
    return None


def _table_entries(subscript: ast.Subscript, nodes: Any) -> list[ast.expr]:
    """Every value AST of the reachable module-level dict literal ``TABLE`` that ``TABLE[...]`` subscripts."""
    if not isinstance(subscript.value, ast.Name):
        return []
    for owner in nodes:
        if not isinstance(owner, (ast.Assign, ast.AnnAssign)) or not isinstance(owner.value, ast.Dict):
            continue
        targets = owner.targets if isinstance(owner, ast.Assign) else [owner.target]
        if subscript.value.id in {name for target in targets for name in _target_names(target)}:
            return list(owner.value.values)
    return []


@dataclass(frozen=True, eq=False)
class _SelectedLambda:
    """A local bound by the case to a ``lambda`` of the dispatch-table row it selected.

    ``builder, flag = _CASES[case]`` (row ``(lambda d: build("x.h5"), True)``)
    binds ``builder`` to the row's lambda for this concrete case only. The
    lambda runs where the case calls the local (``builder(tmp)``); defining
    the table row does not run it, and the unselected rows' lambdas never run.
    """

    node: ast.Lambda


def _selected_row_bindings(statement: ast.stmt, nodes: Any, scope: dict[str, Any]) -> dict[str, Any]:
    """Names an executed ``name = TABLE[key]`` / ``a, b = TABLE[key]`` binds from the selected row.

    A row ``lambda`` binds a ``_SelectedLambda``; when the row is unpacked, a row
    element that is itself plain data (``"mol_ecp_sphe_j123"``, ``True``) binds its
    value for this concrete case even when a sibling element is a call the static
    evaluator cannot run (``(pattern, _ecp_call("kernel"), False, True)``), so the
    unpacked discriminator resolves the branches and table lookups that follow.
    Elements that are neither stay unbound, exactly as before.
    """
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return {}
    if not isinstance(statement.value, ast.Subscript):
        return {}
    entry = _selected_table_entry(statement.value, nodes, scope)
    if entry is None:
        return {}
    target = statement.targets[0]
    if isinstance(target, ast.Name):
        return {target.id: _SelectedLambda(entry)} if isinstance(entry, ast.Lambda) else {}
    if not (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(entry, (ast.Tuple, ast.List))
        and len(target.elts) == len(entry.elts)
        and not any(isinstance(item, ast.Starred) for item in (*target.elts, *entry.elts))
    ):
        return {}
    bindings: dict[str, Any] = {}
    for name, value in zip(target.elts, entry.elts, strict=True):
        if not isinstance(name, ast.Name):
            continue
        if isinstance(value, ast.Lambda):
            bindings[name.id] = _SelectedLambda(value)
            continue
        # Only a self-contained literal element (no name, no call) is bound: it
        # means the same thing at the table's definition and at this use.
        try:
            literal = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            continue
        if _plain_value(literal):
            bindings[name.id] = literal
    return bindings


def _alias_constant_expression(node: ast.AST, scope: dict[str, Any]) -> str | None:
    """``tests.x.NAME`` for ``alias.NAME`` where ``alias`` is an inert repository test-module token."""
    if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
        return None
    expression = getattr(scope.get(node.value.id), "gdd_expression", None)
    if isinstance(expression, str) and re.fullmatch(r"tests(?:\.\w+)+", expression):
        return f"{expression}.{node.attr}"
    return None


def _imported_constant_is_dict(expression: str) -> bool:
    module, _, name = expression.rpartition(".")
    path = ROOT / (module.replace(".", "/") + ".py")
    return path.is_file() and isinstance(_test_module_assignments(path).get(name), ast.Dict)


def _imported_table_entry_strings(subscript: ast.Subscript, scope: dict[str, Any]) -> set[str] | None:
    """Literals of the one entry ``alias.TABLE[key]`` selects in an imported test module's dict literal."""
    expression = _alias_constant_expression(subscript.value, scope)
    if expression is None:
        return None
    module, _, name = expression.rpartition(".")
    path = ROOT / (module.replace(".", "/") + ".py")
    if not path.is_file():
        return None
    table = _test_module_assignments(path).get(name)
    if not isinstance(table, ast.Dict):
        return None
    try:
        key = _literal(subscript.slice, scope)
    except Exception:
        return None
    for entry_key, entry_value in zip(table.keys, table.values, strict=True):
        if isinstance(entry_key, ast.Constant) and entry_key.value == key and isinstance(key, (str, int)):
            return set(_string_values(entry_value))
    return None


def _fixture_returned_function(function: ast.AST) -> ast.FunctionDef | None:
    """The nested function a ``@pytest.fixture`` factory returns as its value (``return get``)."""
    if not isinstance(function, ast.FunctionDef) or not function.body:
        return None
    if not any(
        _dotted_name(decorator.func if isinstance(decorator, ast.Call) else decorator).rsplit(".", 1)[-1] == "fixture"
        for decorator in function.decorator_list
    ):
        return None
    last = function.body[-1]
    if not isinstance(last, ast.Return) or not isinstance(last.value, ast.Name):
        return None
    nested = [
        statement for statement in function.body if isinstance(statement, ast.FunctionDef) and statement.name == last.value.id
    ]
    return nested[0] if len(nested) == 1 else None


def _inert_selector_value(value: Any) -> bool:
    """A selector entry that is only the YAML form of an inert runtime token."""
    return isinstance(value, dict) and set(value) == {"source_expression"}


def _calls_outside_lambdas(node: ast.AST) -> list[ast.Call]:
    """Call nodes of an expression that are not inside a ``lambda`` body."""
    found: list[ast.Call] = []
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Lambda):
            continue
        if isinstance(current, ast.Call):
            found.append(current)
        pending.extend(ast.iter_child_nodes(current))
    return found


def _inline_inert_path_roots(node: ast.AST, scope: dict[str, Any], nodes: Any = ()) -> str:
    """Source of a path expression with path-root names replaced by their defining expressions.

    ``_QE_ROOT / "Li.ccECP.upf"`` names its committed root only through the
    module constant ``_QE_ROOT = Path(__file__).resolve().parents[1] / "qe_example_files"``,
    which the constant evaluator leaves unresolved (a runtime ``Path`` root).
    A name is replaced by its inert expression or, failing that, by the value
    of its single reachable module-level assignment.
    """
    assignments: dict[str, list[ast.expr]] = {}
    for owner in nodes:
        if isinstance(owner, ast.Assign) and owner.value is not None:
            for target in owner.targets:
                if isinstance(target, ast.Name):
                    assignments.setdefault(target.id, []).append(owner.value)

    class _Inline(ast.NodeTransformer):
        def __init__(self) -> None:
            self.depth = 0

        def visit_Name(self, name: ast.Name) -> ast.AST:
            expression = getattr(scope.get(name.id), "gdd_expression", None)
            replacement: ast.AST | None = None
            if self.depth >= 4:
                return name
            if isinstance(expression, str):
                try:
                    replacement = ast.parse(expression, mode="eval").body
                except SyntaxError:
                    replacement = None
                if isinstance(replacement, (ast.Name, ast.Attribute)):
                    # An import token (``Path``, ``os.path``) is already its own spelling.
                    replacement = None
            elif name.id not in scope and len(assignments.get(name.id, ())) == 1:
                replacement = copy.deepcopy(assignments[name.id][0])
            if replacement is None:
                return name
            self.depth += 1
            try:
                return self.visit(replacement)
            finally:
                self.depth -= 1

    return ast.unparse(_Inline().visit(copy.deepcopy(node)))


def _names_upf_literal(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.lower().endswith(".upf")
        for child in ast.walk(node)
    )


def _repo_artifacts(strings: set[str], test_path: Path) -> list[str]:
    artifacts: set[str] = set()
    fixture_roots = (ROOT / "tests/trexio_example_files", ROOT / "tests/qe_example_files")
    strings = strings | {
        path for value in strings if (path := _explicit_fixture_path(value)) is not None and path.lower().endswith(".upf")
    }
    for value in strings:
        if not value.lower().endswith(_PATH_SUFFIXES):
            continue
        candidates = [ROOT / value, test_path.parent / value]
        candidates.extend(root / value for root in fixture_roots)
        basename_matches = [
            path for root in fixture_roots for path in root.rglob(Path(value).name) if path.is_file() and path != PIN_MANIFEST
        ]
        if value.lower().endswith(".upf") and len(Path(value).parts) == 1 and len(basename_matches) != 1:
            continue
        if len(basename_matches) == 1:
            candidates.append(basename_matches[0])
        for candidate in candidates:
            if fixture_exists(candidate):
                if candidate.suffix.lower() == ".upf":
                    parent = next(
                        (
                            record.path
                            for record in _source_records()
                            if record.format == "qe-save" and candidate.is_relative_to(ROOT / record.path)
                        ),
                        None,
                    )
                    if parent is not None:
                        artifacts.add(parent)
                        break
                artifacts.add(candidate.relative_to(ROOT).as_posix())
                break
    return sorted(artifacts)


# Node classes with a dedicated branch in ``_case_strings``' visitor.
_CASE_STRING_BRANCH_TYPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Assign,
    ast.AnnAssign,
    ast.Subscript,
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.Call,
    ast.Attribute,
    ast.BinOp,
    ast.Name,
    ast.Constant,
)


# Literal ``for`` loops are unrolled per value so that branches, table lookups
# and helper arguments that read the loop variable resolve per iteration.  A
# loop longer than this whose body reads its variable is visited once with the
# variable unbound instead (issue #153: ``for counter in range(400000)`` in a
# test helper made cold binding preparation exceed the CI job timeout).
_MAX_UNROLLED_LOOP_ITERATIONS = 1024
# Loop values that contribute no string when a store of the loop variable is
# visited (``collect_strings`` reads strings only).
_INERT_LOOP_VALUE_TYPES = (int, float, bool, type(None))


def _plain_value(value: Any, depth: int = 0) -> bool:
    """Whether a statically evaluated value is plain data or a bare function-name token.

    An inert token is plain only when it spells one identifier (``_fx_agp_mo_dtn``
    from a ``(builder, required)`` table row): calling it is resolved against the
    module's own functions, never evaluated.
    """
    if depth > 4:
        return False
    if value is None or type(value) in (str, int, float, complex, bool):
        return True
    expression = getattr(value, "gdd_expression", None)
    if isinstance(expression, str):
        return depth > 0 and expression.isidentifier()
    if isinstance(value, (tuple, list, set, frozenset)):
        return len(value) <= 64 and all(_plain_value(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return len(value) <= 64 and all(
            _plain_value(key, depth + 1) and _plain_value(item, depth + 1) for key, item in value.items()
        )
    return False


def _pure_plain_expression(node: ast.AST, scope: dict[str, Any]) -> bool:
    """No call in ``node`` except methods of names bound to plain data (``case.split("-")``)."""
    for child in ast.walk(node):
        if isinstance(child, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(child, ast.Call):
            func = child.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in scope
                and _plain_value(scope[func.value.id])
            ):
                return False
    return True


def _stored_names(statement: ast.AST) -> set[str]:
    """Every name a statement stores (any depth, nested scopes included: conservative)."""
    names = {
        child.id for child in ast.walk(statement) if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del))
    }
    names.update(
        child.name for child in ast.walk(statement) if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    return names


def _plain_assignment_bindings(statement: ast.stmt, scope: dict[str, Any]) -> dict[str, Any]:
    """Bindings of one executed ``name = value`` / ``a, b = value`` whose value is plain data."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return {}
    target = statement.targets[0]
    if isinstance(target, ast.Name):
        targets: list[str] | None = [target.id]
    elif isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(item, ast.Name) for item in target.elts):
        targets = [item.id for item in target.elts]
    else:
        return {}
    value_names = {child.id for child in ast.walk(statement.value) if isinstance(child, ast.Name)}
    if any(isinstance(getattr(scope.get(name), "gdd_expression", None), str) for name in value_names):
        return {}
    try:
        value = _literal(statement.value, scope)
    except Exception:
        return {}
    if not _plain_value(value):
        return {}
    if isinstance(target, ast.Name):
        return {target.id: value}
    if not isinstance(value, (tuple, list)) or len(value) != len(targets):
        return {}
    return dict(zip(targets, value, strict=True))


@cache
def _case_string_generic_only(node_type: type) -> bool:
    """True when no ``isinstance`` branch of the visitor can match ``node_type``."""
    return not issubclass(node_type, _CASE_STRING_BRANCH_TYPES)


def _child_nodes(node: ast.AST) -> tuple[ast.AST, ...]:
    """``ast.iter_child_nodes`` as a tuple, memoized for module-tree nodes."""
    table = _memo_table("child_nodes")
    if table is None:
        return tuple(ast.iter_child_nodes(node))
    children = table.get(node)
    if children is None:
        children = tuple(ast.iter_child_nodes(node))
        if _module_node(node):
            table[node] = children
    return children


def _case_strings(nodes: list[ast.AST], selector: dict[str, Any], constants: dict[str, Any]) -> set[str]:
    """String literals reachable for one simple selector-controlled branch."""
    table = _memo_table("case_strings")
    key = None
    if table is not None:
        try:
            key = (tuple(nodes), id(constants), _frozen(selector))
        except _Unfreezable:
            key = None
    if key is not None and key in table and table[key][0] is constants:
        return set(table[key][1])
    strings = _case_strings_uncached(nodes, selector, constants)
    if key is not None:
        table[key] = (constants, frozenset(strings))
    return strings


def _case_reachable_calls(
    nodes: list[ast.AST], selector: dict[str, Any], constants: dict[str, Any]
) -> list[tuple[ast.Call, dict[str, Any], str | None]]:
    """Calls on the selector-resolved path of one concrete case, with their static scope.

    The same branch, dispatch-table, local-helper and single-assignment
    resolution as ``_case_strings`` decides which call sites one concrete
    case can execute.  Each call is returned with the static scope in force
    at that site and the name of the function containing it.  Module-level
    statements execute at import, so they are included, but a lambda stored
    in a table is not executed by being defined: it is followed only where a
    case selects its entry.
    """
    calls: list[tuple[ast.Call, dict[str, Any], str | None]] = []
    _case_strings_uncached(nodes, selector, constants, calls_out=calls)
    return calls


def _case_strings_uncached(
    nodes: list[ast.AST],
    selector: dict[str, Any],
    constants: dict[str, Any],
    *,
    calls_out: list[tuple[ast.Call, dict[str, Any], str | None]] | None = None,
) -> set[str]:
    strings: set[str] = set()
    namespace = {**constants, **selector}

    # A parametrized pytest fixture commonly aliases ``request.param`` to a
    # local discriminator (``kind = request.param``).  Bind that local to the
    # concrete fixture selector so branches inside the fixture/builder are
    # resolved case by case rather than unioned across every parameter.
    for owner in nodes:
        if not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) or owner.name not in selector:
            continue
        fixture_value = selector[owner.name]
        for child in _walk(owner):
            if not isinstance(child, (ast.Assign, ast.AnnAssign)) or child.value is None:
                continue
            if _dotted_name(child.value) != "request.param":
                continue
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            for target in targets:
                for name in _target_names(target):
                    namespace[name] = fixture_value

    # Selector-indexed builder tables (``SYSTEMS[name]``,
    # ``_KIND_BUILDERS[kind]``) make all helper names statically reachable.
    # Identify the selected helper and suppress the unselected siblings while
    # retaining the table assignment itself as provenance.
    selector_values: set[str] = set()

    def collect_selector_values(value: Any) -> None:
        if isinstance(value, str):
            selector_values.add(value)
        elif isinstance(value, dict):
            for child in value.values():
                collect_selector_values(child)
        elif isinstance(value, list):
            for child in value:
                collect_selector_values(child)

    collect_selector_values(selector)
    dispatch_helpers: set[str] = set()
    selected_helpers: set[str] = set()

    def helper_expressions(candidate: Any) -> set[str]:
        expression = getattr(candidate, "gdd_expression", None)
        if isinstance(expression, str):
            return {expression}
        if isinstance(candidate, dict):
            return {item for child in candidate.values() for item in helper_expressions(child)}
        if isinstance(candidate, (tuple, list, set, frozenset)):
            return {item for child in candidate for item in helper_expressions(child)}
        return set()

    for value in constants.values():
        if not isinstance(value, dict):
            continue
        mapped_helpers = {key: helper_expressions(candidate) for key, candidate in value.items() if isinstance(key, str)}
        dispatch_helpers.update(item for items in mapped_helpers.values() for item in items)
        selected_helpers.update(item for key in selector_values for item in mapped_helpers.get(key, ()))

    selector_indexed_tables: set[str] = set()
    for owner in nodes:
        for child in _walk(owner):
            if not isinstance(child, ast.Subscript) or not isinstance(child.value, ast.Name):
                continue
            index_names = {name.id for name in ast.walk(child.slice) if isinstance(name, ast.Name)}
            if not index_names.intersection(selector):
                continue
            try:
                _literal(child, namespace)
            except Exception:
                continue
            selector_indexed_tables.add(child.value.id)

    def collect_strings(value: Any) -> None:
        if isinstance(value, str):
            strings.add(value)
        elif isinstance(value, dict):
            for key, child in value.items():
                collect_strings(key)
                collect_strings(child)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for child in value:
                collect_strings(child)

    functions = {node.name: node for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # Module-level path constants the evaluator leaves unresolved whose single
    # assignment spells a UPF file (``_UPF = _FIX / "Li.ccECP.upf"``).
    assignment_counts: Counter[str] = Counter(
        target.id
        for owner in nodes
        if isinstance(owner, ast.Assign) and owner.value is not None
        for target in owner.targets
        if isinstance(target, ast.Name)
    )
    upf_path_constants = {
        target.id
        for owner in nodes
        if isinstance(owner, ast.Assign) and owner.value is not None and _names_upf_literal(owner.value)
        for target in owner.targets
        if isinstance(target, ast.Name) and assignment_counts[target.id] == 1
    }
    called_helpers = {
        _dotted_name(child.func).rsplit(".", 1)[-1] for owner in nodes for child in _walk(owner) if isinstance(child, ast.Call)
    }

    called_entries: set[str] = set()
    # Names some node the visitor can reach reads (issue #153): a loop whose
    # variable is not among them cannot change between iterations.
    loaded_names = {
        child.id for owner in nodes for child in _walk(owner) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }
    # Depth of long literal loops visited once with their variable unbound
    # (issue #153).  Within one, an unresolved dispatch-table key may be any
    # key the per-value unrolling would have selected.
    symbolic_loop_depth = 0
    # Table lambdas whose body such a visit is following, so that an entry
    # subscripting its own table (``_T = {0: lambda: _T[i]()}``) is not
    # re-entered without bound.
    symbolic_entries: set[ast.Lambda] = set()

    def visit(node: ast.AST, scope: dict[str, Any], stack: tuple[str, ...] = ()) -> None:
        nonlocal symbolic_loop_depth
        if _case_string_generic_only(type(node)):
            # No branch below applies to this node class: same as falling
            # through every check to the final child loop.
            for child in _child_nodes(node):
                visit(child, scope, stack)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A dispatch-table helper runs for this case only when the case
            # selected it (selector key) or called the entry it selected; a
            # root visit (empty stack) never counts as such a call.
            if (
                node.name in dispatch_helpers
                and node.name not in selected_helpers
                and not (stack and node.name in called_entries)
            ):
                return
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            positional = [*node.args.posonlyargs, *node.args.args]
            positional_defaults = zip(positional[-len(node.args.defaults) :], node.args.defaults, strict=False)
            for argument, default in positional_defaults:
                if argument.arg not in scope:
                    visit(default, scope, stack)
            for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=False):
                if default is not None and argument.arg not in scope:
                    visit(default, scope, stack)
            visit_block(body, scope, (*stack, node.name), set())
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {name for target in targets for name in _target_names(target)}
            selected_tables = names.intersection(selector_indexed_tables)
            if selected_tables:
                for name in selected_tables:
                    table = constants.get(name)
                    if not isinstance(table, dict):
                        continue
                    for key in selector_values:
                        if key in table:
                            collect_strings(_yaml_value(table[key]))
                return
        if isinstance(node, ast.Subscript):
            imported_entry = _imported_table_entry_strings(node, scope)
            if imported_entry is not None:
                # ``module_alias.TABLE[key]``: only the selected entry of the
                # imported test table, never the whole table.
                strings.update(imported_entry)
                visit(node.slice, scope, stack)
                return
            try:
                selected_value = _literal(node, scope)
            except Exception:
                if symbolic_loop_depth:
                    # Inside a long loop visited with its variable unbound the
                    # key is unknown: every entry of a dict-literal table may be
                    # the one a pass selects, so each entry contributes as a
                    # selected one would (its literals; a lambda's body runs).
                    # A table bound in scope is read whole below via its name.
                    for entry in _table_entries(node, nodes):
                        if not isinstance(entry, ast.Lambda):
                            strings.update(_string_values(entry))
                        for child in ast.walk(entry):
                            if isinstance(child, ast.Lambda) and child not in symbolic_entries:
                                symbolic_entries.add(child)
                                try:
                                    visit(child.body, scope, stack)
                                finally:
                                    symbolic_entries.discard(child)
            else:
                if selected_value is None:
                    # Unresolved table entry (runtime path root): read the selected
                    # entry's own literals, never the whole table.
                    strings.update(_selected_table_entry_strings(node, nodes, scope))
                else:
                    collect_strings(_yaml_value(selected_value))
                # A selected ``lambda`` entry of a dict-literal dispatch table
                # (``_SYSTEMS[system]()``) runs only for this case: follow its body.
                entry = _selected_table_entry(node, nodes, scope)
                if isinstance(entry, ast.Lambda):
                    if not symbolic_loop_depth:
                        visit(entry.body, scope, stack)
                    elif entry not in symbolic_entries:
                        # Inside a symbolic long loop a resolved key may name a
                        # lambda whose body this traversal is already following
                        # (``1: lambda n: ... TABLE[1](n - 1)``): the same
                        # active-entry guard applies.
                        symbolic_entries.add(entry)
                        try:
                            visit(entry.body, scope, stack)
                        finally:
                            symbolic_entries.discard(entry)
                return
        if isinstance(node, ast.IfExp):
            try:
                condition_names = {name.id for name in ast.walk(node.test) if isinstance(name, ast.Name)}
                if any(isinstance(getattr(scope.get(name), "gdd_expression", None), str) for name in condition_names):
                    raise ValueError("condition depends on an inert runtime expression")
                chosen = [node.body if bool(_literal(node.test, scope)) else node.orelse]
            except Exception:  # unresolved runtime condition: retain both arms
                chosen = [node.test, node.body, node.orelse]
            for child in chosen:
                visit(child, scope, stack)
            return
        if isinstance(node, ast.Attribute):
            # ``module_alias.CONSTANT`` of a repository test module bound as an
            # inert import token: read that constant's own literals.
            # A dict table referenced as a whole (``monkeypatch.setitem(alias._PATTERNS, ...)``)
            # is a catalog, not a use of every entry; its entries count only
            # where a case subscripts them (see the ``ast.Subscript`` branch).
            constant = _alias_constant_expression(node, scope)
            if constant is not None and not _imported_constant_is_dict(constant):
                strings.update(_imported_test_constant_strings(constant))
        if isinstance(node, (ast.BinOp, ast.Call)) and _names_upf_literal(node):
            # A complete standalone UPF path expression (``_QE_ROOT / "Li.ccECP.upf"``):
            # its basename alone cannot distinguish the standalone file from
            # same-named copies inside QE save directories.
            path = _explicit_fixture_path(_inline_inert_path_roots(node, scope, nodes))
            if path is not None and path.lower().endswith(".upf"):
                strings.add(path)
        if isinstance(node, ast.If):
            try:
                condition_names = {name.id for name in ast.walk(node.test) if isinstance(name, ast.Name)}
                if any(isinstance(getattr(scope.get(name), "gdd_expression", None), str) for name in condition_names):
                    raise ValueError("condition depends on an inert runtime expression")
                branch = node.body if bool(_literal(node.test, scope)) else node.orelse
            except Exception:  # unresolved runtime condition: retain both branches
                branch = [*node.body, *node.orelse]
            for child in branch:
                visit(child, scope, stack)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            try:
                values = list(_literal(node.iter, scope))
            except Exception:
                values = []
            target_names = _target_names(node.target)
            if values and len(target_names) == 1:
                target_name = next(iter(target_names))
                if target_name not in loaded_names and all(type(value) in _INERT_LOOP_VALUE_TYPES for value in values):
                    # No visited node reads the loop variable, and a scalar
                    # value adds no string where a store visits it: every
                    # iteration repeats the same visit.  Only a dispatch entry
                    # first called in one pass can change the next pass, so
                    # repeat until a pass adds none (at most ``len(values)``).
                    for value in values:
                        nested = dict(scope)
                        nested[target_name] = value
                        entries_before = len(called_entries)
                        for child in node.body:
                            visit(child, nested, stack)
                        if len(called_entries) == entries_before:
                            break
                elif len(values) <= _MAX_UNROLLED_LOOP_ITERATIONS:
                    for value in values:
                        nested = dict(scope)
                        nested[target_name] = value
                        for child in node.body:
                            visit(child, nested, stack)
                else:
                    # A long literal loop whose body reads its variable: visit
                    # the iterable and the body once with the variable
                    # unbound, as for a runtime iterable.  Every branch or
                    # argument that depended on the value is then unresolved
                    # and retained: a helper formal it feeds is unbound, and a
                    # table subscript it keys visits every entry (a superset
                    # of the unrolled union).
                    visit(node.iter, scope, stack)
                    nested = {name: value for name, value in scope.items() if name != target_name}
                    symbolic_loop_depth += 1
                    try:
                        for child in node.body:
                            visit(child, nested, stack)
                    finally:
                        symbolic_loop_depth -= 1
                for child in node.orelse:
                    visit(child, scope, stack)
                return
        if isinstance(node, ast.Call):
            # Follow local helpers with concrete arguments.  This resolves
            # patterns such as ``_ham("mol_cart_sd_jdtn")`` inside an otherwise
            # unparameterized test, rather than unioning every branch of
            # ``_ham(pattern)`` into that one case.
            helper_name = _dotted_name(node.func).rsplit(".", 1)[-1]
            helper = functions.get(helper_name)
            selected_lambda = scope.get(node.func.id) if isinstance(node.func, ast.Name) else None
            if helper is None and isinstance(selected_lambda, _SelectedLambda):
                # The case calls the lambda of the table row it selected: its body
                # runs for this case, with its parameters bound to the call arguments.
                lambda_scope = dict(scope)
                parameters = [*selected_lambda.node.args.posonlyargs, *selected_lambda.node.args.args]
                for parameter in parameters:
                    lambda_scope.pop(parameter.arg, None)
                for parameter, argument in zip(parameters, node.args, strict=False):
                    try:
                        lambda_scope[parameter.arg] = _literal(argument, scope)
                    except Exception:
                        pass
                visit(selected_lambda.node.body, lambda_scope, stack)
            if helper is None and isinstance(node.func, ast.Name):
                # A local bound to a module function (``builder, _ = _FIXTURES[name]``; ``builder()``).
                target = getattr(scope.get(node.func.id), "gdd_expression", None)
                if isinstance(target, str) and target in functions:
                    helper, helper_name = functions[target], target
                    # The case selected this table entry by its key: it runs.
                    called_entries.add(target)
            # Calling a factory fixture's value (``basis_pairs(case)``) runs the
            # function the fixture returns, not the fixture body itself.
            factory = _fixture_returned_function(helper) if helper is not None else None
            if factory is not None:
                helper, helper_name = factory, f"{helper_name}.{factory.name}"
            if helper is not None and helper_name not in stack:
                nested = dict(scope)
                formals = [
                    *helper.args.posonlyargs,
                    *helper.args.args,
                ]
                if formals and formals[0].arg in {"self", "cls"} and isinstance(node.func, ast.Attribute):
                    formals = formals[1:]
                for formal, argument in zip(formals, node.args, strict=False):
                    try:
                        nested[formal.arg] = _literal(argument, scope)
                    except Exception:
                        # An unresolved argument leaves its formal unbound: the
                        # caller's own binding of that name is a different
                        # variable.
                        nested.pop(formal.arg, None)
                for keyword in node.keywords:
                    if keyword.arg is None:
                        continue
                    try:
                        nested[keyword.arg] = _literal(keyword.value, scope)
                    except Exception:
                        nested.pop(keyword.arg, None)
                visit_function(helper, nested, stack)
            if calls_out is not None:
                calls_out.append((node, scope, stack[-1] if stack else None))
            # The callee expression runs too when it is not a plain dotted name:
            # ``rs_ham("x").save_to_hdf5(path)``, ``_SYSTEMS[system]()``.
            callee = (node.func,) if any(isinstance(child, (ast.Call, ast.Subscript)) for child in ast.walk(node.func)) else ()
            for child in (*callee, *node.args, *(keyword.value for keyword in node.keywords)):
                visit(child, scope, stack)
            return
        if isinstance(node, ast.Name) and node.id not in scope and node.id in upf_path_constants:
            path = _explicit_fixture_path(_inline_inert_path_roots(node, scope, nodes))
            if path is not None and path.lower().endswith(".upf"):
                strings.add(path)
            return
        if isinstance(node, ast.Name) and node.id in scope:
            collect_strings(_yaml_value(scope[node.id]))
            expression = getattr(scope[node.id], "gdd_expression", None)
            strings.update(_imported_test_constant_strings(expression))
            if isinstance(expression, str) and ".upf" in expression.lower():
                path = _explicit_fixture_path(expression)
                if path is not None and path.lower().endswith(".upf"):
                    strings.add(path)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value:
            strings.add(node.value)
        for child in _child_nodes(node):
            visit(child, scope, stack)

    def resolved_condition(test: ast.expr, scope: dict[str, Any]) -> bool | None:
        condition_names = {name.id for name in ast.walk(test) if isinstance(name, ast.Name)}
        if any(isinstance(getattr(scope.get(name), "gdd_expression", None), str) for name in condition_names):
            return None
        try:
            return bool(_literal(test, scope))
        except Exception:
            return None

    def visit_block(
        statements: list[ast.stmt], scope: dict[str, Any], stack: tuple[str, ...], bound_names: set[str]
    ) -> tuple[dict[str, Any], bool]:
        """Visit statements in execution order along the case-resolved path.

        A plain-data assignment executed on this path (``family, method, kind =
        case.split("-")``, ``patterns = {...}``, ``case = "WF-PATTERN-016"`` in
        a selected branch) binds its names for the statements that follow, so
        later branches and table lookups resolve per case.  A store of such a
        name on a path that is not resolved (loop, ``with``, ``try``, an
        unresolved branch) unbinds it again.  A resolved branch that ends in
        ``return``/``raise`` ends the block: the statements after it do not run
        for this case.  Returns the scope after the block and whether the block
        terminated.
        """
        local = scope
        for child in statements:
            if isinstance(child, ast.If):
                taken = resolved_condition(child.test, local)
                if taken is not None:
                    local, terminated = visit_block(child.body if taken else child.orelse, local, stack, bound_names)
                    if terminated:
                        return local, True
                    continue
            if isinstance(child, (ast.Return, ast.Raise)):
                visit(child, local, stack)
                return local, True
            bound = _plain_assignment_bindings(child, local)
            if not bound or not _pure_plain_expression(child.value, local):
                visit(child, local, stack)
            if not bound:
                # ``builder, flag = _CASES[case]``: a row lambda (and every plain
                # literal element of an unpacked row) is bound for the statements
                # that follow (see ``_SelectedLambda`` / ``_selected_row_bindings``).
                bound = _selected_row_bindings(child, nodes, local)
            stale = _stored_names(child).intersection(bound_names) - set(bound)
            if stale:
                local = {name: value for name, value in local.items() if name not in stale}
                bound_names.difference_update(stale)
            # A bound literal (``patterns = {...}``) contributes its strings
            # where it is used (``patterns[fixture]`` selects one entry), not as
            # the union of every entry at its definition.
            if bound:
                local = {**local, **bound}
                bound_names.update(bound)
        return local, False

    # Memoized function visits.  Besides the fixed per-call context (nodes,
    # constants, selector-derived helper/table sets), ``visit(function, scope,
    # stack)`` reads only ``stack`` and the scope entries named by an
    # identifier (``ast.Name``/``ast.arg``) somewhere in ``function`` or in a
    # local helper it can call: the visitor never mutates a scope (it copies
    # one before binding) and ``_literal`` evaluates only names spelled in the
    # expression.  Equal keys therefore add exactly the same strings.
    visit_memo: dict[Any, tuple[frozenset[str], list[Any]]] | None = None
    relevant_names: dict[ast.AST, tuple[str, ...]] = {}
    # Call collection needs every visit to run (a memo hit would skip the
    # recorded call sites), so it bypasses the string memo.
    memo_tables = _memo_table("case_string_visits") if calls_out is None else None
    if memo_tables is not None:
        context = (
            tuple(nodes),
            id(constants),
            frozenset(selector_values),
            frozenset(dispatch_helpers),
            frozenset(selected_helpers),
            frozenset(selector_indexed_tables),
        )
        entry = memo_tables.get(context)
        if entry is None or entry[0] is not constants:
            entry = (constants, {})
            memo_tables[context] = entry
        _constants, visit_memo = entry
        # The identifier closure depends on ``functions`` (that is, on
        # ``nodes``) only, so it is shared by every case of the same nodes.
        relevant_names = _memo_table("case_string_names").setdefault(tuple(nodes), {})

    def function_names(function: ast.AST) -> tuple[str, ...]:
        names = relevant_names.get(function)
        if names is None:
            found: set[str] = set()
            pending = [function]
            seen: set[int] = set()
            while pending:
                current = pending.pop()
                if id(current) in seen:
                    continue
                seen.add(id(current))
                for child in _walk(current):
                    if isinstance(child, ast.Name):
                        found.add(child.id)
                    elif isinstance(child, ast.arg):
                        found.add(child.arg)
                    elif isinstance(child, ast.Call):
                        callee = functions.get(_dotted_name(child.func).rsplit(".", 1)[-1])
                        if callee is not None:
                            pending.append(callee)
            names = tuple(sorted(found))
            relevant_names[function] = names
        return names

    def visit_function(function: ast.AST, scope: dict[str, Any], stack: tuple[str, ...]) -> None:
        nonlocal strings
        if visit_memo is None:
            visit(function, scope, stack)
            return
        retained: list[Any] = []
        values = []
        for name in function_names(function):
            if name not in scope:
                values.append(None)
                continue
            value = scope[name]
            if value is None or type(value) in (str, int, float, complex, bool):
                values.append((type(value), repr(value)))
            else:
                # Identity of a value retained by the memo entry, so the id
                # cannot be reused by another object while the entry exists.
                values.append(id(value))
                retained.append(value)
        # A visit inside a long symbolic loop also adds every entry of an
        # unresolved table subscript, so it never shares a memo entry with one
        # outside such a loop.
        key = (function, stack, tuple(values), bool(symbolic_loop_depth))
        cached = visit_memo.get(key)
        if cached is not None:
            strings.update(cached[0])
            return
        outer = strings
        strings = set()
        try:
            visit(function, scope, stack)
            added = strings
        finally:
            strings = outer
        strings.update(added)
        visit_memo[key] = (frozenset(added), retained)

    roots = [
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (
            node.name not in called_helpers
            # A fixture selected by value (indirect parametrization) runs as a
            # root; an inert token forwarded under the fixture's name (a
            # forwarding test passing its ``basis_pairs`` fixture on) does not.
            or (node.name in selector and not _inert_selector_value(selector[node.name]))
        )
    ]
    for node in roots:
        visit_function(node, namespace, ())
    if calls_out is not None:
        # Module-level statements run at import for every case.  Their table
        # literals are skipped: a stored lambda runs only where a case selects
        # it, and a selector-indexed table contributes only its selected entry.
        for owner in nodes:
            if isinstance(owner, (ast.Assign, ast.AnnAssign)) and owner.value is not None:
                calls_out.extend((child, namespace, None) for child in _calls_outside_lambdas(owner.value))
    return strings


# Per-case finiteness-only evidence. ``smoke`` is admitted only under the
# smoke verdict method; ``stability`` (finite and bounded at a reviewed
# ill-conditioned point, never accuracy evidence) under any other.
_FINITENESS_EVIDENCE_MARK = "gdd_finiteness_evidence"
_FINITENESS_EVIDENCE_MODES = {"smoke": "VM-NUM-SMOKE-001", "stability": None}


def _case_finiteness_declarations(case: dict[str, Any]) -> list[dict[str, str]]:
    """``pytest.param(..., marks=pytest.mark.gdd_finiteness_evidence(mode=..., reason=...))`` on one case."""
    declarations: list[dict[str, str]] = []
    for mark in case.get("markers", ()):
        if _FINITENESS_EVIDENCE_MARK not in str(mark):
            continue
        try:
            expression = ast.parse(str(mark), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"unreadable per-case {_FINITENESS_EVIDENCE_MARK} mark {mark!r}") from exc
        declarations.extend(_marker_contracts([expression], _FINITENESS_EVIDENCE_MARK))
    return declarations


def _case_finiteness_evidence(pytest_node: str, verdict_method: str, concrete_cases: list[dict[str, Any]]) -> None:
    """Validate and record per-case finiteness-only declarations, by table.

    A declaration is one per-case mark with a known ``mode`` and a non-blank
    ``reason``; ``smoke`` is admitted exactly under the smoke verdict method and
    ``stability`` under any other; at least one case of the node keeps its
    numerical claim. What the case asserts is judged by the test and review.
    """
    declared = 0
    for case in concrete_cases:
        declarations = _case_finiteness_declarations(case)
        if not declarations:
            continue
        declared += 1
        where = f"{pytest_node}[{case.get('parameter_id', case['case'])}]"
        if len(declarations) > 1:
            raise ValueError(f"{where}: more than one per-case {_FINITENESS_EVIDENCE_MARK} mark is declared")
        declaration = declarations[0]
        mode, reason = declaration.get("mode"), declaration.get("reason")
        if mode not in _FINITENESS_EVIDENCE_MODES:
            raise ValueError(f"{where}: invalid {_FINITENESS_EVIDENCE_MARK} mode {mode!r}")
        if not reason or not reason.strip():
            raise ValueError(f"{where}: a finiteness-only declaration needs a reason")
        if mode == "smoke" and verdict_method != _FINITENESS_EVIDENCE_MODES["smoke"]:
            raise ValueError(f"{where}: finiteness-only smoke is admitted only under VM-NUM-SMOKE-001, not {verdict_method}")
        if mode == "stability" and verdict_method == _FINITENESS_EVIDENCE_MODES["smoke"]:
            raise ValueError(f"{where}: a smoke-method node declares finiteness-only smoke, not stability")
        case["finiteness_evidence"] = {
            "mode": mode,
            "reason": reason,
            "declared_by": f"pytest.param marks=pytest.mark.{_FINITENESS_EVIDENCE_MARK}",
        }
    if declared and declared == len(concrete_cases):
        raise ValueError(f"{pytest_node}: every case is finiteness-only; the node keeps no numerical claim")


#: The declared electron-configuration vocabulary of ``pytest.mark.gdd_electron_configuration``.
_ELECTRON_MARK = "gdd_electron_configuration"
_ELECTRON_MODES = ("required", "not-required")
_ELECTRON_POSITION_SOURCES = ("explicit", "seeded-random", "production-driver-generated")


def _electron_declaration(contracts: list[dict[str, str]], where: str, declared_by: str) -> dict[str, str] | None:
    """Validate one ``gdd_electron_configuration`` declaration by table; ``None`` when undeclared.

    At most one mark per node (test, classes, module ``pytestmark``) or per
    case; ``mode`` is required or not-required; ``position_source``, when
    given, is one of the declared vocabulary; not-required needs a reason and
    names no position source.
    """
    if not contracts:
        return None
    if len(contracts) > 1:
        raise ValueError(f"{where}: more than one {_ELECTRON_MARK} mark is declared")
    row = contracts[0]
    mode, source, reason = row.get("mode"), row.get("position_source"), row.get("reason")
    if mode not in _ELECTRON_MODES:
        raise ValueError(f"{where}: invalid {_ELECTRON_MARK} mode {mode!r}")
    if source is not None and source not in _ELECTRON_POSITION_SOURCES:
        raise ValueError(f"{where}: invalid {_ELECTRON_MARK} position_source {source!r}")
    if mode == "not-required" and (not reason or not reason.strip() or source is not None):
        raise ValueError(f"{where}: a not-required {_ELECTRON_MARK} needs a reason and no position_source")
    declaration = {"mode": mode}
    if source is not None:
        declaration["position_source"] = source
    if reason:
        declaration["reason"] = reason
    declaration["declared_by"] = f"{declared_by}.{_ELECTRON_MARK}"
    return declaration


def _test_summary(test: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    """Copy the test docstring; its absence is recorded, and the materializer refuses it."""
    docstring = ast.get_docstring(test, clean=True)
    if not docstring:
        return {"statement": None, "source": "absent"}
    return {"statement": docstring, "source": "test-docstring"}


def _claim_id(test_path: Path, parts: list[str]) -> str:
    """Stable, readable claim slug owned by one concrete pytest node."""
    tokens = [test_path.stem.removeprefix("test_"), *parts[:-1], parts[-1].removeprefix("test_")]
    slug = "-".join(re.sub(r"[^a-z0-9]+", "-", token.lower()).strip("-") for token in tokens)
    return slug.strip("-")


def _tolerance_arguments(call: ast.Call, call_name: str) -> dict[str, str]:
    explicit = {
        keyword.arg: _source_expression(keyword.value)
        for keyword in call.keywords
        if keyword.arg in {"atol", "rtol", "rel", "abs", "decimal", "maxulp"}
    }
    lowered = call_name.lower()
    if lowered.endswith("assert_array_max_ulp"):
        if "maxulp" in explicit:
            return {"maxulp": explicit["maxulp"]}
        return {"maxulp": _source_expression(call.args[2])} if len(call.args) > 2 else {}
    if explicit:
        return explicit
    forwarded = [keyword for keyword in call.keywords if keyword.arg is None]
    if forwarded:
        return {"forwarded_keywords": _source_expression(forwarded[0].value)}
    if lowered.endswith(("assert_almost_equal", "assert_array_almost_equal")):
        if len(call.args) > 2:
            return {"decimal": _source_expression(call.args[2])}
        return {"resolver": "numpy-almost-equal-default", "decimal": "6" if "array_almost" in lowered else "7"}
    if lowered.endswith("testing.assert_allclose"):
        return {"resolver": "numpy.testing.assert_allclose-default", "rtol": "1e-7", "atol": "0"}
    if lowered.endswith(("allclose", "isclose")):
        return {"resolver": "numpy-allclose-default", "rtol": "1e-5", "atol": "1e-8"}
    if lowered.endswith("approx"):
        return {"resolver": "pytest.approx-default", "rel": "1e-6", "abs": "1e-12"}
    return {}


def _is_assertion_call(call_name: str) -> bool:
    """Whether a call is itself a verdict operation, not an error value.

    Matched as a substring, ``assert`` would make ``AssertionError(...)`` on an
    unreachable failure branch a mandatory verdict site.  An exception constructor describes failure, whereas ``assert_allclose`` or
    ``pytest.raises`` performs the test's decision.
    """
    leaf = call_name.rsplit(".", 1)[-1].lower()
    if leaf.endswith(("error", "exception")):
        return False
    return leaf.lstrip("_").startswith("assert") or leaf in {"raises", "warns"}


def _expand_comparison_alias(name: str, bindings: dict[str, str]) -> str:
    """Resolve simple aliases once per binding; object self-rebinding is not a cycle to expand."""
    visited = set()
    while True:
        head, separator, tail = name.partition(".")
        if head in visited or head not in bindings:
            return name
        visited.add(head)
        name = bindings[head] + (separator + tail if separator else "")


@lru_cache(maxsize=256)
def _comparison_lexical_index(tree: ast.AST, source: Path):
    """Index names by lexical scope without borrowing sibling-local imports."""
    parents = {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    definitions = {}
    imported_names = {}
    for statement in ast.walk(tree):
        context = statement
        while (context := parents.get(id(context))) is not None:
            if isinstance(context, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                break
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault((id(context), statement.name), []).append(statement)
        bindings = imported_names.setdefault(id(context), {})
        if isinstance(statement, ast.ImportFrom):
            package = list(source.with_suffix("").parts[:-1])
            prefix = package[: len(package) - statement.level + 1] if statement.level else []
            module = ".".join([*prefix, *(statement.module or "").split(".")]).strip(".")
            for alias in statement.names:
                bindings[alias.asname or alias.name] = f"{module}.{alias.name}"
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                bindings[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(statement.value, (ast.Name, ast.Attribute)):
            for target in statement.targets if isinstance(statement, ast.Assign) else [statement.target]:
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, _dotted_name(statement.value))
    return parents, definitions, imported_names


def _tree_positions(tree: ast.AST):
    """Read-only ``(type, line, column) -> node`` index of one module tree."""
    table = _memo_table("tree_positions") if _module_node(tree) else None
    if table is not None and tree in table:
        return table[tree]
    positions = MappingProxyType(
        {(type(node), getattr(node, "lineno", None), getattr(node, "col_offset", None)): node for node in ast.walk(tree)}
    )
    if table is not None:
        table[tree] = positions
    return positions


def _comparison_function_graph(nodes: list[ast.AST], path: Path):
    """Resolve local/imported comparison procedures without importing their code."""
    functions = {}
    parents = {}
    trees = {}
    source_positions = {}
    definitions = {}
    imported_names = {}
    for owner in nodes:
        source = getattr(owner, "_gdd_source_path", path)
        if source not in trees:
            trees[source] = (
                _module_index(ROOT / source).tree
                if (ROOT / source).is_file()
                else ast.Module(
                    body=[node for node in nodes if getattr(node, "_gdd_source_path", path) == source], type_ignores=[]
                )
            )
            source_parents, source_definitions, source_imports = _comparison_lexical_index(trees[source], source)
            parents.update(source_parents)
            definitions.update(source_definitions)
            imported_names.update(source_imports)
            source_positions[source] = _tree_positions(trees[source])
        # Scratch inventories may have parsed the same file independently of
        # the cached module index. Preserve lexical ancestry by source position
        # while retaining the actual nodes used by assertion extraction.
        matching = source_positions[source].get(
            (type(owner), getattr(owner, "lineno", None), getattr(owner, "col_offset", None))
        )
        if matching is not None and id(matching) in parents:
            parents[id(owner)] = parents[id(matching)]
        parents.update({id(child): parent for parent in _walk(owner) for child in ast.iter_child_nodes(parent)})
        for function in _walk(owner):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[function_scope(function, source.as_posix())] = (source, function)

    def enclosing(node, kinds):
        while (node := parents.get(id(node))) is not None:
            if isinstance(node, kinds):
                return node
        return None

    module_prefixes: dict[Path, str] = {}

    def resolve(caller, call):
        source, function = functions[caller]
        name = _dotted_name(call.func)
        if name.startswith(("self.", "cls.")) and name.count(".") == 1:
            owner = enclosing(function, ast.ClassDef)
            matches = [
                child
                for child in getattr(owner, "body", ())
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == name.split(".")[1]
            ]
            return function_scope(matches[0], source.as_posix()) if len(matches) == 1 else None
        if "." not in name:
            context = function
            while context is not None:
                matches = definitions.get((id(context), name), ())
                if len(matches) == 1:
                    return function_scope(matches[0], source.as_posix())
                context = enclosing(context, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))

        # Imports in enclosing functions are lexical; imports in a sibling
        # function must never decide the target of this call.
        contexts = [function]
        context = function
        while (context := enclosing(context, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None:
            contexts.append(context)
        contexts.append(trees[source])
        bindings = {}
        for context in reversed(contexts):
            context = source_positions[source].get(
                (type(context), getattr(context, "lineno", None), getattr(context, "col_offset", None)), context
            )
            bindings.update(imported_names.get(id(context), {}))
        name = _expand_comparison_alias(name, bindings)
        for identity, (candidate_source, candidate) in functions.items():
            if candidate_source not in module_prefixes:
                module_prefixes[candidate_source] = ".".join(candidate_source.with_suffix("").parts)
            qualified = module_prefixes[candidate_source] + "." + candidate.name
            if name == qualified or (
                candidate_source == source
                and name == candidate.name
                and enclosing(candidate, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) is None
            ):
                return identity
        return None

    return functions, parents, enclosing, resolve


@lru_cache(maxsize=256)
def _tolerance_source_index(tree: ast.Module, path: Path) -> ToleranceSourceIndex:
    return ToleranceSourceIndex(tree, path.as_posix())


def _assertion_contract(nodes: list[ast.AST], path: Path, test: ast.AST | None = None) -> list[dict[str, Any]]:
    """Typed, source-addressed contractual observations reachable from a test."""
    observations: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, str]] = set()
    predicate_helpers = {
        _dotted_name(call.func)
        for parent in nodes
        for assertion in _walk(parent)
        if isinstance(assertion, ast.Assert)
        for call in ast.walk(assertion.test)
        if isinstance(call, ast.Call)
    }
    functions, call_parents, enclosing, resolve_helper = _comparison_function_graph(nodes, path)
    predicate_functions = set()
    for caller, (_, function) in functions.items():
        for child in _walk(function):
            if isinstance(child, ast.Call) and enclosing(child, ast.Assert) is not None:
                predicate_functions.add(resolve_helper(caller, child))
    unconditional: set[int] = set()
    invocation_required: dict[int, set[int]] = {}
    tolerance_indexes = {}

    def source_index(source: Path) -> ToleranceSourceIndex:
        if source not in tolerance_indexes:
            tree = (
                _module_index(ROOT / source).tree
                if (ROOT / source).is_file()
                else ast.Module(
                    body=[owner for owner in nodes if getattr(owner, "_gdd_source_path", path) == source], type_ignores=[]
                )
            )
            tolerance_indexes[source] = _tolerance_source_index(tree, source)
        return tolerance_indexes[source]

    def tolerance_source(node: ast.AST, source: Path) -> dict[str, Any]:
        return source_index(source).observation(node)

    def visit_required(node: ast.AST, destination: set[int], *, helper_call: bool = False) -> None:
        if isinstance(node, ast.Try):
            if nonrecovering_try(node):
                for statement in (*node.body, *node.orelse, *node.finalbody):
                    visit_required(statement, destination, helper_call=helper_call)
            elif helper_call:
                # Every attempted comparison procedure must return normally;
                # a handler swallowing its error cannot certify that call.
                for statement in node.body:
                    visit_required(statement, destination, helper_call=True)
            return
        if (guarded := assertion_guard(node)) is not None:
            # ``if not compare(...): raise AssertionError`` evaluates its
            # comparator whenever the statement runs, like an assertion.
            destination.add(id(node))
            destination.add(id(node.test))
            visit_required(guarded, destination, helper_call=helper_call)
            return
        if isinstance(
            node, (ast.If, ast.IfExp, ast.TryStar, ast.FunctionDef, ast.AsyncFunctionDef, *UNTRACED_COMPARISON_SCOPES)
        ):
            return
        destination.add(id(node))
        for child in ast.iter_child_nodes(node):
            visit_required(child, destination, helper_call=helper_call)

    if isinstance(test, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for statement in test.body:
            visit_required(statement, unconditional)

    def resolve_call(node: ast.AST, call_name: str) -> str:
        source_path = getattr(node, "_gdd_source_path", path)
        aliases = _module_index(ROOT / source_path).call_aliases if (ROOT / source_path).is_file() else {}
        visited: set[str] = set()
        while call_name in aliases and call_name not in visited:
            visited.add(call_name)
            call_name = aliases[call_name]
        return call_name

    def raises_contract(with_node: ast.AST, *, dynamic_match: bool = False) -> dict[str, Any] | None:
        """A single-item ``pytest.raises(<builtin>[, match=<str>])`` suite with one statement.

        ``dynamic_match`` admits a computed ``match`` (recorded as None): the
        raises context is completed only by pytest's own accepting exit, which
        applied the actual pattern to the actual exception; the closure then
        cannot re-check the message and keeps every reachable failure site.
        """
        import builtins

        if not isinstance(with_node, ast.With) or len(with_node.items) != 1 or len(with_node.body) != 1:
            return None
        context = with_node.items[0].context_expr
        if not isinstance(context, ast.Call) or resolve_call(context, _dotted_name(context.func)) != "pytest.raises":
            return None
        exception = context.args[0] if len(context.args) == 1 else None
        exception_class = getattr(builtins, exception.id, None) if isinstance(exception, ast.Name) else None
        keywords = {keyword.arg: keyword.value for keyword in context.keywords}
        match = keywords.get("match")
        if (
            not isinstance(exception_class, type)
            or not issubclass(exception_class, BaseException)
            or not set(keywords) <= {"match"}
            or match is not None
            and not (isinstance(match, ast.Constant) and isinstance(match.value, str))
            and not dynamic_match
        ):
            return None
        return {
            "context": context,
            "exception": exception.id,
            "class": exception_class,
            "match": match.value if isinstance(match, ast.Constant) else None,
            "end_lineno": with_node.end_lineno,
        }

    rejections: dict[str, dict[str, Any]] = {}
    observation_nodes: dict[str, ast.AST] = {}
    guard_messages: dict[str, ast.AST] = {}

    def rejection_context(node: ast.AST) -> dict[str, Any] | None:
        """The pytest.raises(AssertionError) suite whose only statement is this comparison."""
        statement = node if isinstance(node, ast.Assert) else parents.get(id(node))
        if isinstance(statement, ast.Expr) and statement.value is not node:
            return None
        if not isinstance(statement, (ast.Expr, ast.Assert)):
            return None
        with_node = parents.get(id(statement))
        contract = raises_contract(with_node, dynamic_match=True)
        if contract is None or with_node.body[0] is not statement or not issubclass(AssertionError, contract["class"]):
            return None
        return contract

    def statement_form(node: ast.AST, parent_of: dict[int, ast.AST]) -> str:
        """Where the site sits: an assert, a call statement, a raise guard, a return, a raises context or a nested call."""
        if isinstance(node, ast.Assert):
            return "assert"
        if isinstance(node, ast.Return):
            return "return"
        parent = parent_of.get(id(node))
        grandparent = parent_of.get(id(parent)) if parent is not None else None
        if grandparent is not None and assertion_guard(grandparent) is node:
            return "guard"
        if isinstance(parent, ast.Expr) and parent.value is node:
            return "expression"
        if isinstance(parent, ast.withitem):
            return "raises-context"
        return "nested-call"

    def add(
        node: ast.AST,
        expression: str,
        call_name: str = "",
        actual: str | None = None,
        reference: str | None = None,
        tolerance: dict[str, str] | None = None,
    ) -> None:
        source_path = getattr(node, "_gdd_source_path", path)
        key = (source_path.as_posix(), node.lineno, node.col_offset, expression)
        if key in seen:
            return
        seen.add(key)
        resolved_name = resolve_call(node, call_name)
        expression_node = ast.parse(expression, mode="eval").body
        # Operand slots by fixed rule: the first fixed-table comparator call in
        # the expression names its two positional operands (``x ==
        # pytest.approx(y)``: the compared side and the approx argument);
        # otherwise a single-operator comparison names its two sides.
        comparator_found = False
        for comparator in ast.walk(expression_node):
            if not isinstance(comparator, ast.Call):
                continue
            name = resolve_call(node, _dotted_name(comparator.func))
            if name.rsplit(".", 1)[-1] not in {"approx", "allclose", "isclose", "assert_allclose"}:
                continue
            if name.endswith("approx") and isinstance(expression_node, ast.Compare):
                actual = _source_expression(expression_node.left)
                reference = _source_expression(comparator.args[0]) if comparator.args else None
            elif len(comparator.args) >= 2:
                actual, reference = (_source_expression(argument) for argument in comparator.args[:2])
            tolerance = _tolerance_arguments(comparator, name)
            comparator_found = True
            break
        if not comparator_found and isinstance(expression_node, ast.Compare) and len(expression_node.ops) == 1:
            actual = _source_expression(expression_node.left)
            reference = _source_expression(expression_node.comparators[0])
        observation: dict[str, Any] = {
            **source_index(source_path).observation_address(node),
            "end_lineno": node.end_lineno,
            "statement": statement_form(node, parents),
            "expression": expression,
        }
        if isinstance(node, ast.Return):
            observation["truthy_return"] = True
        if resolved_name.endswith("assert_array_max_ulp") and not tolerance:
            observation["unsupported_execution"] = "declare the ULP comparison limit explicitly"
        if statement_lines[node.lineno] > 1:
            observation["unsupported_execution"] = "put each comparison statement on its own source line"
        ancestor = parents.get(id(node))
        while ancestor is not None and ancestor is not owner:
            if (
                isinstance(ancestor, (ast.If, ast.For, ast.While))
                and ancestor.lineno == node.lineno
                and assertion_guard(ancestor) is not node
            ):
                observation["unsupported_execution"] = "put the conditional comparison on its own source line"
            if isinstance(ancestor, (ast.BoolOp, ast.IfExp)):
                observation["unsupported_execution"] = "short-circuited comparator call needs an explicit assertion"
            ancestor = parents.get(id(ancestor))
        if id(node) in unconditional:
            observation["required_execution"] = True
        containing_function = parents.get(id(node))
        while containing_function is not None and not isinstance(containing_function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            containing_function = parents.get(id(containing_function))
        if containing_function is not None:
            identity = id(containing_function)
            if identity not in invocation_required:
                required_nodes: set[int] = set()
                if not any(isinstance(child, (ast.Yield, ast.YieldFrom, ast.Await)) for child in _walk(containing_function)):
                    for statement in containing_function.body:
                        visit_required(statement, required_nodes)
                invocation_required[identity] = required_nodes
            if id(node) in invocation_required[identity]:
                observation["required_in_invocation"] = function_scope(containing_function, source_path.as_posix())
        conditional = conditional_execution(node, parents, source_path.as_posix(), test)
        if conditional is not None:
            observation["conditional_execution"] = conditional
        provenance = tolerance_source(node, source_path)
        inequality = (
            source_index(source_path).inequality_observation(node)
            if isinstance(node, ast.Assert) and provenance["status"] != "source-described"
            else None
        )
        if provenance["status"] == "source-described" or inequality is not None:
            # A comparison site: a fixed-table comparator call, or a
            # hand-written inequality in a reviewed form.
            if source_index(source_path).unreachable_comparison(node):
                observation["unsupported_execution"] = "statically unreachable numerical comparison in a constant if arm"
            if not observation.get("required_in_invocation") and conditional is None:
                observation.setdefault(
                    "unsupported_execution",
                    "numerical comparison has no supported normal-call or selected-branch scope; "
                    "use an explicit synchronous comparison outside recovering handlers/lambdas",
                )
            elif (rejection := rejection_context(node)) is not None:
                # The comparator is the whole pytest.raises(AssertionError)
                # suite: it must reject. Its execution obligation moves to the
                # raises context, which only the accepting exit completes.
                context_id = source_index(source_path).observation_address(rejection["context"])["id"]
                moved = {key: observation.pop(key) for key in EXECUTION_SCOPE_KEYS if key in observation}
                observation["expected_rejection"] = context_id
                rejections[context_id] = {"scope": moved, "end_lineno": rejection["end_lineno"]}
        if inequality is not None:
            # A hand-written bound in a reviewed form names its two operands
            # and tolerance symbols.
            symbols = inequality["comparisons"][0]["symbols"]
            actual, reference = symbols["actual"], symbols["reference"]
        if actual is not None:
            observation["actual"] = actual
        if reference is not None:
            observation["reference"] = reference
        if (
            provenance["status"] == "source-described"
            and actual
            and reference
            and actual != reference
            and source_index(source_path).comparison_aliases(node, actual, reference)
        ):
            observation["unsupported_execution"] = "numerical comparison uses aliases of the same source value"
        if tolerance:
            observation["tolerance_arguments"] = tolerance
        if provenance["status"] == "source-described":
            observation["tolerance_provenance"] = provenance
        elif inequality is not None:
            observation["tolerance_provenance"] = inequality
        observation_nodes[observation["id"]] = node
        observations.append(observation)

    for owner in nodes:
        parents = {id(child): parent for parent in _walk(owner) for child in ast.iter_child_nodes(parent)}
        statement_lines = Counter(child.lineno for child in _walk(owner) if isinstance(child, ast.stmt))
        for child in _walk(owner):
            if (guarded := assertion_guard(child)) is not None:
                call_name = _dotted_name(guarded.func)
                raised = child.body[0].exc
                message = raised.args[0] if isinstance(raised, ast.Call) and raised.args else None
                before = len(observations)
                add(
                    guarded,
                    _source_expression(guarded),
                    call_name,
                    _source_expression(guarded.args[0]) if guarded.args else None,
                    _source_expression(guarded.args[1]) if len(guarded.args) > 1 else None,
                    _tolerance_arguments(guarded, call_name),
                )
                if len(observations) > before:
                    # The statement completes only past its raise suite.
                    observations[-1]["end_lineno"] = child.end_lineno
                    if message is not None:
                        guard_messages[observations[-1]["id"]] = message
            elif isinstance(child, ast.Assert):
                expression = _source_expression(child.test)
                call = child.test if isinstance(child.test, ast.Call) else None
                call_name = _dotted_name(call.func) if call is not None else ""
                actual = _source_expression(call.args[0]) if call is not None and call.args else None
                reference = _source_expression(call.args[1]) if call is not None and len(call.args) > 1 else None
                tolerance = _tolerance_arguments(call, call_name) if call is not None else None
                add(child, expression, call_name, actual, reference, tolerance)
            elif isinstance(child, ast.Return) and child.value is not None:
                # Boolean comparator helpers (assert _close(...)) often return
                # a bound instead of raising. The returned decision has its
                # own source site; calling the wrapper is not enough evidence.
                returning_function = enclosing(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                returning_scope = (
                    function_scope(returning_function, getattr(child, "_gdd_source_path", path).as_posix())
                    if returning_function is not None
                    else None
                )
                if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    owner.name in predicate_helpers or returning_scope in predicate_functions
                ):
                    # Every value returned by a predicate helper is its decision site.
                    if not (isinstance(child.value, ast.Constant) and child.value.value is None):
                        add(child, _source_expression(child.value))
            elif isinstance(child, ast.Call):
                call_name = resolve_call(child, _dotted_name(child.func))
                if not _is_assertion_call(call_name):
                    continue
                ancestor = parents.get(id(child))
                conditional_assertion = False
                while ancestor is not None:
                    if isinstance(ancestor, ast.Assert):
                        conditional_assertion = True
                        break
                    ancestor = parents.get(id(ancestor))
                if conditional_assertion:
                    # The containing assertion is the decision site. Nested
                    # predicates are not independently executed assertions,
                    # especially when boolean operators short-circuit them.
                    continue
                expression = _source_expression(child)
                actual = _source_expression(child.args[0]) if child.args else None
                reference = _source_expression(child.args[1]) if len(child.args) > 1 else None
                tolerance = _tolerance_arguments(child, call_name)
                add(child, expression, call_name, actual, reference, tolerance)
            elif isinstance(child, (ast.With, ast.AsyncWith)):
                for item in child.items:
                    context = item.context_expr
                    if isinstance(context, ast.Call) and _dotted_name(context.func).endswith("raises"):
                        add(context, _source_expression(context), _dotted_name(context.func))

    for context_id, rejection in rejections.items():
        context_observation = next((item for item in observations if item["id"] == context_id), None)
        scope = rejection["scope"]
        function = scope.get("required_in_invocation") or scope.get("conditional_execution", {}).get("function")
        if context_observation is None or function is None:
            continue
        for key in EXECUTION_SCOPE_KEYS:
            context_observation.pop(key, None)
        context_observation.update(copy.deepcopy(scope))
        context_observation["expected_error_context"] = {"function": function, "end_lineno": rejection["end_lineno"]}

    # A comparison procedure is a function holding an assert statement (or its
    # raise-guard and returned-decision forms) or a comparator-table call.
    def decision_site(row: dict[str, Any]) -> bool:
        return row["statement"] in {"assert", "guard", "return"} or "tolerance_provenance" in row

    numerical_functions = {
        row.get("required_in_invocation") or row.get("conditional_execution", {}).get("function")
        for row in observations
        if decision_site(row)
    }
    calls = []
    expected_calls = {}
    escaped_helpers = []
    predicates = set()
    for caller, (source, function) in functions.items():
        for call in _walk(function):
            if not isinstance(call, ast.Call) or enclosing(call, (ast.FunctionDef, ast.AsyncFunctionDef)) is not function:
                continue
            for argument in [*call.args, *(keyword.value for keyword in call.keywords)]:
                if isinstance(argument, (ast.Name, ast.Attribute)):
                    escaped = resolve_helper(caller, ast.Call(func=argument, args=[], keywords=[]))
                    if escaped in functions:
                        escaped_helpers.append((source, argument, escaped))
            target = resolve_helper(caller, call)
            if target not in functions:
                continue
            assertion = enclosing(call, ast.Assert)
            if assertion is not None:
                predicates.add(target)
            cursor = call
            expected_exception = False
            while (cursor := call_parents.get(id(cursor))) is not None and cursor is not function:
                if isinstance(cursor, ast.With) and any(
                    isinstance(item.context_expr, ast.Call) and _dotted_name(item.context_expr.func).endswith("raises")
                    for item in cursor.items
                ):
                    expected_exception = True
                    # A single-item pytest.raises suite whose only statement
                    # is this call has bounded exceptional-call semantics,
                    # wherever the suite sits (loops, branches, other with
                    # suites). More general recovering regions stay fail-closed.
                    contract = raises_contract(cursor, dynamic_match=True)
                    if contract is not None and isinstance(cursor.body[0], ast.Expr) and cursor.body[0].value is call:
                        expected_calls[id(call)] = {
                            "observation": source_index(source).observation_address(contract["context"])["id"],
                            "exception": contract["exception"],
                            "match": contract["match"],
                            "end_lineno": contract["end_lineno"],
                        }
            if not expected_exception or id(call) in expected_calls:
                calls.append((caller, source, function, call, target))
    procedures = {
        identity
        for identity, (_, function) in functions.items()
        if identity in predicates
        or not any(
            isinstance(child, ast.Return)
            and child.value is not None
            and not (isinstance(child.value, ast.Constant) and child.value.value is None)
            and enclosing(child, (ast.FunctionDef, ast.AsyncFunctionDef)) is function
            for child in _walk(function)
        )
    }
    relevant = numerical_functions & procedures
    while True:
        expanded = relevant | {caller for caller, _, _, _, target in calls if target in relevant and caller in procedures}
        if expanded == relevant:
            break
        relevant = expanded

    def message_fragments(node: ast.AST, identity: str) -> list[str]:
        messages = [node.msg] if isinstance(node, ast.Assert) else []
        if identity in guard_messages:
            messages.append(guard_messages[identity])
        if isinstance(node, ast.Call):
            messages.extend(keyword.value for keyword in node.keywords if keyword.arg == "err_msg")
        fragments = []
        for message in messages:
            parts = message.values if isinstance(message, ast.JoinedStr) else [message]
            fragments.extend(part.value for part in parts if isinstance(part, ast.Constant) and isinstance(part.value, str))
        return fragments

    def supported_expected_helper(target: str, expected: dict[str, Any]) -> bool:
        """Admit an expected-error call whose comparison-procedure closure declares numerical comparisons.

        The failure may occur in the helper itself or in a comparison
        procedure it calls normally, in any branch or loop iteration. The
        receipts bind the actual failing site, the prefix completed before it
        and every linked call the exception propagated through. A literal
        ``match`` narrows the declared failure sites to comparisons whose
        source message contains it, when any does.
        """
        reachable: set[str] = set()
        stack = [target]
        while stack:
            current = stack.pop()
            if current in reachable:
                continue
            reachable.add(current)
            stack.extend(
                callee
                for caller, _, _, call, callee in calls
                if caller == current and callee in relevant and id(call) not in expected_calls
            )
        numerical = [
            row
            for row in observations
            if decision_site(row)
            and (row.get("required_in_invocation") or row.get("conditional_execution", {}).get("function")) in reachable
        ]
        if not numerical:
            return False
        failure_sites = sorted(row["id"] for row in numerical)
        match = expected["match"]
        if isinstance(match, str) and match and not any(character in match for character in r".^$*+?{}[]\|()"):
            matching = sorted(
                row["id"]
                for row in numerical
                if any(
                    match in fragment for fragment in message_fragments(observation_nodes.get(row["id"], ast.Pass()), row["id"])
                )
            )
            failure_sites = matching or failure_sites
        expected["failure_sites"] = failure_sites
        return True

    calls = [
        row
        for row in calls
        if id(row[3]) not in expected_calls or supported_expected_helper(row[4], expected_calls[id(row[3])])
    ]
    # Unsupported expected-error calls were excluded before relevance discovery
    # historically; removing them must not leave a synthetic helper dependency.
    relevant = numerical_functions & procedures
    while True:
        expanded = relevant | {caller for caller, _, _, _, target in calls if target in relevant and caller in procedures}
        if expanded == relevant:
            break
        relevant = expanded
    for caller, source, function, call, target in calls:
        if target not in relevant and id(call) not in expected_calls:
            continue
        address = source_index(source).observation_address(call)
        identity = address["id"] + "-helper-call"
        row = {
            **address,
            "id": identity,
            "end_lineno": call.end_lineno,
            "statement": "assert" if enclosing(call, ast.Assert) is not None else statement_form(call, call_parents),
            "expression": _source_expression(call),
            "helper_call": {"callee": target, "position": [call.lineno, call.end_lineno, call.col_offset, call.end_col_offset]},
        }
        assertion = enclosing(call, ast.Assert)
        if (
            assertion is not None
            and isinstance(assertion.test, ast.UnaryOp)
            and isinstance(assertion.test.op, ast.Not)
            and assertion.test.operand is call
        ):
            # ``assert not predicate(...)``: the call expects a false return,
            # so the predicate's returned bound is not positive evidence.
            row["helper_call"]["negated"] = True
        if not isinstance(call_parents.get(id(call)), ast.Expr) and assertion is None:
            row["unsupported_execution"] = "comparison procedure must be called in an explicit statement or assertion"
        conditional = conditional_execution(call, call_parents, source.as_posix(), test, allow_try_body=True)
        required = set()
        for statement in function.body:
            visit_required(statement, required, helper_call=True)
        if id(call) in required:
            row["required_in_invocation"] = caller
            if function is test:
                row["required_execution"] = True
        elif conditional is not None:
            row["conditional_execution"] = conditional
        else:
            row["unsupported_execution"] = "comparison helper call has no supported normal-call or selected-branch scope"
        if (expected := expected_calls.get(id(call))) and ("required_in_invocation" in row or "conditional_execution" in row):
            # The raises context shares the call's execution scope; only its
            # accepting exit (the actual exception) completes it.
            row["helper_call"]["expected_error"] = expected
            context_observation = next(item for item in observations if item["id"] == expected["observation"])
            for key in EXECUTION_SCOPE_KEYS:
                context_observation.pop(key, None)
                if key in row:
                    context_observation[key] = copy.deepcopy(row[key])
            context_observation["expected_error_context"] = {"function": caller, "end_lineno": expected["end_lineno"]}
        cursor = call
        while (cursor := call_parents.get(id(cursor))) is not None and cursor is not function:
            if isinstance(cursor, (ast.BoolOp, ast.IfExp, *UNTRACED_COMPARISON_SCOPES)) or (
                isinstance(cursor, (ast.If, ast.For, ast.While)) and cursor.lineno == call.lineno
            ):
                row["unsupported_execution"] = "put the comparison helper call in an explicit synchronous statement"
        observations.append(row)
        described = source_index(source).helper_inequality_observation(call)
        if described is not None:
            numerical = {key: value for key, value in row.items() if key != "helper_call"}
            numerical.update(
                id=identity + "-value",
                actual=described["actual"],
                reference=described["reference"],
                tolerance_provenance=described["provenance"],
            )
            if described["actual"] == described["reference"] or source_index(source).comparison_aliases(
                call, described["actual"], described["reference"]
            ):
                numerical["unsupported_execution"] = "numerical comparison uses aliases of the same source value"
            observations.append(numerical)
    for source, reference, target in escaped_helpers:
        if target in relevant:
            observations.append(
                {
                    **source_index(source).observation_address(reference),
                    "id": source_index(source).observation_address(reference)["id"] + "-helper-reference",
                    "end_lineno": reference.end_lineno,
                    "statement": "callback-reference",
                    "expression": _source_expression(reference),
                    "unsupported_execution": "call the comparison procedure explicitly instead of passing an untraced callback",
                }
            )
    return sorted(observations, key=lambda row: (row["id"], row["expression"]))


def _is_mark(node: ast.AST, marker: str) -> bool:
    """The decorator or mark expression names exactly ``marker`` (its last dotted segment)."""
    target = node.func if isinstance(node, ast.Call) else node
    return isinstance(target, (ast.Name, ast.Attribute)) and _dotted_name(target).rsplit(".", 1)[-1] == marker


def _has_marker(nodes: list[ast.AST], marker: str) -> bool:
    return any(_is_mark(decorator, marker) for node in nodes for decorator in getattr(node, "decorator_list", ()))


def _marker_contracts(nodes: list[ast.AST], marker: str) -> list[dict[str, str]]:
    """Return the review fields carried by a pytest marker.

    ``reason`` remains human prose.  ``alternative_guarantee_ref`` is a stable
    SSoT identifier used only by finite-difference/numerical-oracle precision
    exclusions; it is deliberately not inferred from a neighbouring test.
    """
    contracts: list[dict[str, str]] = []
    for node in nodes:
        candidates = getattr(node, "decorator_list", None)
        children = candidates if candidates is not None else _walk(node)
        for child in children:
            if not isinstance(child, ast.Call) or not _is_mark(child, marker):
                continue
            contracts.append(_mark_contract(child))
    return contracts


def _mark_contract(mark: ast.AST) -> dict[str, str]:
    """The review keywords of one mark expression (none for a bare ``pytest.mark.name``)."""
    keywords = {keyword.arg: keyword.value for keyword in getattr(mark, "keywords", ()) if keyword.arg is not None}
    row: dict[str, str] = {}
    for field in ("reason", "alternative_guarantee_ref", "mode", "position_source"):
        value = keywords.get(field)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            row[field] = value.value
        elif value is not None:
            row[field] = _source_expression(value)
    return row


def _module_mark_aliases(tree: ast.Module) -> dict[str, ast.AST]:
    """Module-level names bound exactly once to a ``pytest.mark`` expression."""
    bound: dict[str, list[ast.AST]] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                for name in _target_names(target):
                    bound.setdefault(name, []).append(statement.value if isinstance(target, ast.Name) else None)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            bound.setdefault(statement.target.id, []).append(statement.value)
    aliases = {}
    for name, values in bound.items():
        if len(values) != 1 or values[0] is None:
            continue
        value = values[0]
        target = value.func if isinstance(value, ast.Call) else value
        if isinstance(target, ast.Attribute) and _dotted_name(target).startswith("pytest.mark."):
            aliases[name] = value
    return aliases


def _declared_marks(nodes: list[ast.AST], tree: ast.Module, marker: str) -> list[dict[str, str]]:
    """Exact-name ``marker`` marks declared on a test, its classes and the module ``pytestmark``.

    A decorator, or a top-level ``pytestmark`` element, that is a module-level
    name bound once to a ``pytest.mark`` expression is read through that
    binding. Each mark yields its review keywords.
    """
    aliases = _module_mark_aliases(tree)

    def resolved(node: ast.AST) -> ast.AST:
        return aliases.get(node.id, node) if isinstance(node, ast.Name) else node

    marks = [resolved(decorator) for node in nodes for decorator in getattr(node, "decorator_list", ())]
    for statement in tree.body:
        targets: list[ast.AST] = []
        value: ast.AST | None = None
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets, value = [statement.target], statement.value
        if value is None or not any("pytestmark" in _target_names(target) for target in targets):
            continue
        elements = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        marks.extend(resolved(element) for element in elements)
    return [_mark_contract(mark) for mark in marks if _is_mark(mark, marker)]


def _case_marks(case: dict[str, Any], marker: str) -> list[dict[str, str]]:
    """Exact-name ``marker`` marks on one ``pytest.param`` case."""
    contracts = []
    for mark in case.get("markers", ()):
        try:
            expression = ast.parse(str(mark), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"unreadable per-case mark {mark!r}") from exc
        if _is_mark(expression, marker):
            contracts.append(_mark_contract(expression))
    return contracts


def _mixed_precision_exclusion(contracts: list[dict[str, str]], where: str) -> dict[str, Any]:
    """The exclusion of an admitted ``skip_mixed_precision`` that names its alternative guarantee."""
    if any(not row.get("alternative_guarantee_ref") for row in contracts):
        raise ValueError(f"{where}: {MIXED_SKIP_ADMISSION_ERROR}")
    return {
        "mode": "mixed",
        "disposition": "not-applicable",
        "kind": "finite-difference-or-numerical-oracle-not-applicable",
        "reason": "; ".join(row.get("reason", "reason-not-declared") for row in contracts),
        "alternative_guarantee_refs": sorted({row["alternative_guarantee_ref"] for row in contracts}),
    }


def _execution_contract(
    *,
    pytest_node: str,
    test: ast.FunctionDef | ast.AsyncFunctionDef,
    class_nodes: list[ast.ClassDef],
    module_tree: ast.Module,
    execution_profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Precision lanes and execution profile of a node, read from declarations by table.

    The lanes come from the exact-name ``skip_mixed_precision`` /
    ``skip_full_precision`` marks on the test, its classes and the module
    ``pytestmark``. A mixed skip is either the reviewed external-fp64 entry or
    names its ``alternative_guarantee_ref``. The profile is the registration's
    authored ``required_execution_profiles`` (default serial/1), checked against
    the MPI-world markers.
    """
    decorators: list[ast.AST] = [*class_nodes, test]
    mixed = _declared_marks(decorators, module_tree, "skip_mixed_precision")
    full = _declared_marks(decorators, module_tree, "skip_full_precision")
    try:
        precision_modes = marker_precision_modes(bool(mixed), bool(full))
        profiles = declared_profiles(execution_profiles)
    except ValueError as exc:
        raise ValueError(f"{pytest_node}: {exc}") from exc
    profile_errors = profile_marker_errors(
        profiles,
        skip_serial=bool(_declared_marks(decorators, module_tree, "skip_serial")),
        mpi_only=bool(_declared_marks(decorators, module_tree, "mpi_only")),
        skip_mpi=bool(_declared_marks(decorators, module_tree, "skip_mpi")),
    )
    if profile_errors:
        raise ValueError(f"{pytest_node}: {'; '.join(profile_errors)}")
    execution: dict[str, Any] = {"precision_modes": precision_modes, "profiles": profiles}
    if external_fp64_full_only(pytest_node, mixed):
        execution["precision_exclusion"] = {
            "mode": "mixed",
            "disposition": "not-applicable",
            "kind": EXTERNAL_FP64_FULL_ONLY_KIND,
            "reason": EXTERNAL_FP64_FULL_ONLY_REASON,
            "decision": EXTERNAL_FP64_FULL_ONLY_DECISION,
            "alternative_guarantee_refs": [],
        }
    elif mixed:
        execution["precision_exclusion"] = _mixed_precision_exclusion(mixed, pytest_node)
    return execution


@cache
def _sha256(path: Path) -> str:
    # Committed bytes, or the pinned sha256 of a manifest-pinned pseudopotential.
    return fixture_digest(path)


def _stable_ast_dump(node: ast.AST) -> str:
    """Return an AST dump stable across the supported Python versions.

    Python 3.12 added an empty ``type_params`` field to function and class
    nodes, and early 3.12 patch releases emitted empty f-string constants that
    later releases omit.  Both are interpreter-owned defaults.  Non-empty type
    parameters cannot occur in source parsed by the oldest supported
    interpreter, so only the added empty field is removed after structural
    normalization.
    """
    normalized = _normalized_ast_view(node)
    try:
        # Python 3.13 changed ``ast.dump`` to hide empty optional fields by
        # default.  Request the pre-3.13 complete structural spelling so the
        # same source has one snapshot on every supported interpreter.
        dumped = ast.dump(normalized, include_attributes=False, show_empty=True)
    except TypeError:
        dumped = ast.dump(normalized, include_attributes=False)
    return dumped.replace(", type_params=[]", "")


def _reachable_ast_dump(node: ast.AST) -> str:
    table = _memo_table("stable_ast_dump") if _module_node(node) else None
    if table is not None and node in table:
        return table[node]
    dumped = _stable_ast_dump(node)
    if table is not None:
        table[node] = dumped
    return dumped


def _source_snapshot(test_path: Path, reachable: list[ast.AST]) -> str:
    payload = {
        "path": test_path.relative_to(ROOT).as_posix(),
        "file_sha256": _sha256(test_path),
        "reachable_ast": [_reachable_ast_dump(node) for node in reachable],
        "helper_sources": {
            path.as_posix(): _sha256(ROOT / path)
            for path in sorted({getattr(node, "_gdd_source_path", test_path.relative_to(ROOT)) for node in reachable})
            if path != test_path.relative_to(ROOT)
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def derive_case_binding(
    pytest_node: str,
    expected_cases: int,
    verdict_method: str,
    execution_profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return the deterministic binding snapshot for one registered pytest node.

    ``execution_profiles`` is the registration's authored
    ``required_execution_profiles``; ``None`` is the serial default.
    """
    with derivation_cache():
        return _derive_case_binding(pytest_node, expected_cases, verdict_method, execution_profiles)


def _derive_case_binding(
    pytest_node: str,
    expected_cases: int,
    verdict_method: str,
    execution_profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parts = pytest_node.split("::")
    test_path = ROOT / parts[0]
    index = _module_index(test_path)
    test, class_nodes = index.test(parts[1:])
    reachable = index.reachable(test, class_nodes)

    parameter_names: set[str] = set()
    decorators = [decorator for class_node in class_nodes for decorator in class_node.decorator_list]
    decorators.extend(test.decorator_list)
    no_committed_artifact_contracts = _marker_contracts([*class_nodes, test], "gdd_no_committed_artifact")
    no_committed_artifact_reasons = [row.get("reason", "reason-not-declared") for row in no_committed_artifact_contracts]
    # Directly parametrized arguments carry their selector value into the body;
    # ``indirect`` ones pass through a fixture and never decide a branch.
    direct_parameter_names: set[str] = set()
    for decorator in decorators:
        if not _is_parametrize(decorator) or len(decorator.args) < 2:
            continue
        names = _parametrize_names(decorator.args[0])
        parameter_names.update(names)
        if not any(keyword.arg == "indirect" for keyword in decorator.keywords):
            direct_parameter_names.update(names)

    arguments = [*test.args.posonlyargs, *test.args.args, *test.args.kwonlyargs]
    pytest_fixtures = sorted(
        argument.arg for argument in arguments if argument.arg != "self" and argument.arg not in parameter_names
    )
    local_fixtures = dict(index.functions)
    local_fixtures.update(
        {
            node.name: node
            for class_node in class_nodes
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
    )
    fixture_queue = list(pytest_fixtures)
    fixture_seen: set[str] = set()
    # Fixture-owned nodes, kept for the per-case branch-pruned graph.
    fixture_reachable: list[ast.AST] = []
    while fixture_queue:
        fixture_name = fixture_queue.pop()
        if fixture_name in fixture_seen:
            continue
        fixture_seen.add(fixture_name)
        fixture = local_fixtures.get(fixture_name)
        if fixture is None:
            continue
        for node in index.reachable(fixture, class_nodes if fixture_name not in index.functions else []):
            fixture_reachable.append(node)
            if node not in reachable:
                reachable.append(node)
        fixture_arguments = [*fixture.args.posonlyargs, *fixture.args.args, *fixture.args.kwonlyargs]
        fixture_queue.extend(
            argument.arg
            for argument in fixture_arguments
            if argument.arg not in {"self", "cls", "request"} and argument.arg in local_fixtures
        )
    parameterization, concrete_cases = index.parameter_cases(test, class_nodes, pytest_fixtures, expected_cases)
    strings = {value for node in reachable for value in _string_values(node)}
    # Preserve complete inert UPF path expressions: individual AST string
    # literals lose the distinction between standalone and QE-save copies.
    strings.update(
        path
        for owner in reachable
        for child in _walk(owner)
        if isinstance(child, (ast.BinOp, ast.Call))
        and (path := _explicit_fixture_path(_source_expression(child))) is not None
        and path.lower().endswith(".upf")
    )
    sources = _registered_sources(strings)
    resolved_case_sources: dict[int, list[dict[str, str]]] = {}
    # Call-argument literals depend only on ``reachable``, which is fixed for
    # the case loop; collect them once instead of once per concrete case.
    call_argument_strings: set[str] | None = None
    for case in concrete_cases:
        selected = _case_sources(case["selector"], index.constants, reachable)
        case_strings = _case_strings(reachable, case["selector"], index.constants)
        if call_argument_strings is None:
            call_argument_strings = set()
            for owner in reachable:
                roots = owner.body if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) else [owner]
                for root in roots:
                    for child in _walk(root):
                        if not isinstance(child, ast.Call):
                            continue
                        for argument in (*child.args, *(keyword.value for keyword in child.keywords)):
                            call_argument_strings.update(_string_values(argument))
        # Complete standalone UPF path expressions resolved on this case's path
        # (``_QE_ROOT / "Li.ccECP.upf"``) are explicit sources even when they
        # are not themselves a call-argument literal.
        case_upf_paths = {value for value in case_strings if value.startswith("tests/") and value.lower().endswith(".upf")}
        inferred = (
            _registered_sources(case_strings.intersection(call_argument_strings) | case_upf_paths)
            if selected
            else _case_sources(
                {**case["selector"], "reachable_strings": sorted(case_strings)},
                index.constants,
                reachable,
            )
        )
        if not selected and not inferred:
            inferred.extend(_imported_case_sources(index, reachable, case["selector"]))
        for row in inferred:
            if row not in selected:
                selected.append(row)
        selected.sort(key=lambda row: row["source_id"])
        resolved_case_sources[case["case"]] = selected
    case_source_rows = [row for selected in resolved_case_sources.values() for row in selected]
    for row in case_source_rows:
        if row not in sources:
            sources.append(row)
    sources.sort(key=lambda row: row["source_id"])
    if no_committed_artifact_reasons:
        sources = []
        resolved_case_sources = {case["case"]: [] for case in concrete_cases}
    artifacts = (
        []
        if no_committed_artifact_reasons
        else sorted(set(_repo_artifacts(strings, test_path)) | {row["path"] for row in sources})
    )
    registered_paths = {row["path"] for row in sources}
    sources.extend(
        {
            "source_id": f"UNREGISTERED::{path}",
            "path": path,
            "format": Path(path).suffix.lstrip(".") or "directory",
        }
        for path in artifacts
        if path not in registered_paths
    )
    sources.sort(key=lambda row: row["source_id"])
    source_by_path = {row["path"]: row for row in sources}
    case_artifacts: dict[int, list[dict[str, str]]] = {}
    for case in concrete_cases:
        # A path-valued pytest parameter is the strongest case-local authority.
        # Module-level parameter tables contain the paths for *all* rows, so walking
        # every reachable literal would otherwise attach the entire table to each
        # concrete case in the human ledger.
        selected = resolved_case_sources[case["case"]]
        if not selected:
            case_strings = _case_strings(reachable, case["selector"], index.constants)
            paths = _repo_artifacts(case_strings, test_path)
            selected = [source_by_path[path] for path in paths if path in source_by_path]
        case_artifacts[case["case"]] = selected
    assertion_dependencies = index.assertion_dependencies(reachable)
    assertion_contract = _assertion_contract(assertion_dependencies, test_path.relative_to(ROOT), test)

    if sources:
        sources = [{**row, "sha256": _sha256(ROOT / row["path"])} for row in sources]
        source_binding: dict[str, Any] = {
            "kind": "committed-artifact",
            "artifacts": sources,
            "cases": [
                {
                    "case": case["case"],
                    "artifacts": [{**row, "sha256": _sha256(ROOT / row["path"])} for row in case_artifacts[case["case"]]],
                }
                for case in concrete_cases
            ],
        }
        input_kind = "committed-artifact"
    else:
        reason = (
            no_committed_artifact_reasons[0] if no_committed_artifact_reasons else "no committed source artifact is reachable"
        )
        source_binding = {"kind": "not-applicable", "reason": reason}
        input_kind = "parameter-set"

    electron = _electron_declaration(
        _declared_marks([*class_nodes, test], index.tree, _ELECTRON_MARK), pytest_node, "pytest.mark"
    )
    for case in concrete_cases:
        where = f"{pytest_node}[{case.get('parameter_id', case['case'])}]"
        declared = _electron_declaration(_case_marks(case, _ELECTRON_MARK), where, "pytest.param marks=pytest.mark")
        if declared is not None:
            case["electron_configuration"] = declared

    # Per-case finiteness-only evidence (smoke / stability); per case only.
    if _marker_contracts([*class_nodes, test], _FINITENESS_EVIDENCE_MARK):
        raise ValueError(f"{pytest_node}: {_FINITENESS_EVIDENCE_MARK} is a per-case (pytest.param) declaration only")
    _case_finiteness_evidence(pytest_node, verdict_method, concrete_cases)

    claim_id = _claim_id(test_path, parts[1:])
    execution = _execution_contract(
        pytest_node=pytest_node,
        test=test,
        class_nodes=class_nodes,
        module_tree=index.tree,
        execution_profiles=execution_profiles,
    )
    for case in concrete_cases:
        where = f"{pytest_node}[{case.get('parameter_id', case['case'])}]"
        case_mixed = _case_marks(case, "skip_mixed_precision")
        case_full = _case_marks(case, "skip_full_precision")
        if not case_mixed and not case_full:
            continue
        try:
            case["precision_modes"] = marker_precision_modes(
                bool(case_mixed) or execution["precision_modes"] == ["full"],
                bool(case_full) or execution["precision_modes"] == ["mixed"],
            )
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if not case_mixed:
            continue
        mixed_marks = [
            mark for mark in case.get("markers", ()) if _is_mark(ast.parse(str(mark), mode="eval").body, "skip_mixed_precision")
        ]
        # Full-precision-only rule for the adversarial LRDMC chains: exactly the
        # policy=adversarial case of the three Rust LRDMC long-chain nodes, with
        # exactly the reviewed marker, is full-only. Nothing else qualifies.
        if adversarial_chain_full_only_case(pytest_node, case.get("parameter_id"), case.get("selector"), mixed_marks):
            case["precision_exclusion"] = {
                "mode": "mixed",
                "disposition": "not-applicable",
                "kind": ADVERSARIAL_CHAIN_FULL_ONLY_KIND,
                "reason": ADVERSARIAL_CHAIN_FULL_ONLY_REASON,
                "decision": ADVERSARIAL_CHAIN_FULL_ONLY_DECISION,
                "alternative_guarantee_refs": [],
            }
            continue
        case["precision_exclusion"] = _mixed_precision_exclusion(case_mixed, where)
    return {
        "test_summary": _test_summary(test),
        "claim_refs": [claim_id],
        "execution": execution,
        "fixture": {
            "pytest_fixtures": pytest_fixtures,
            "parameterization": parameterization,
            "concrete_cases": concrete_cases,
            "expected_cases": expected_cases,
            "source_location": f"{parts[0]}:{test.lineno}",
            "source_snapshot": _source_snapshot(test_path, assertion_dependencies),
        },
        "input": {
            "kind": input_kind,
            "committed_artifacts": artifacts,
        },
        "sources": source_binding,
        **({"electron_configuration": electron} if electron is not None else {}),
        "comparison": {
            "verdict_method": verdict_method,
            "typed_observations": assertion_contract,
        },
    }
