#!/usr/bin/env python3
"""Pre-commit guard: reject numerical tolerance literals at comparator tolerance places.

Project policy (see the top-of-file comment of ``jqmc/_setting.py``): every
tolerance value comes from a named constant or helper in ``jqmc/_setting.py``.
This checker enforces the part of that policy that is an exact match against
the tables in this file. It parses each file (``ast.parse``), so a literal in a
comment or docstring is never a finding.

Python (``tests/``, and the listed comparators in ``jqmc/`` and ``jqmc_workflow/``):

  1. **Tolerance keyword.** A numeric literal as the value of a keyword in
     ``TOLERANCE_KEYWORDS`` on any call, or of a keyword in the keyword set of
     a comparator listed in ``COMPARATORS``:
     ``assert_allclose(a, b, atol=1e-12)``, ``pytest.approx(x, rel=1e-6)``.
  2. **Tolerance slot.** A numeric literal in a positional tolerance slot of a
     comparator listed in ``COMPARATORS``: ``np.isclose(a, b, 1e-6)``,
     ``assert_almost_equal(a, b, 7)``.

  A comparator is matched by the last dotted segment of the call target. A
  numeric literal is an ``int`` or ``float`` constant, optionally signed. In
  production files only calls of the listed comparators are checked, so a
  numerical algorithm parameter that happens to be called ``atol`` is not a
  finding.

Rust (``jqmc/rs/src``): a numeric literal passed in a tolerance argument of a
comparator named in ``rust_tolerance_lint.RUST_COMPARATOR_TOLERANCE_SLOTS``.

NaN agreement: ``equal_nan=`` / ``nan_ok=`` with anything but ``False`` (or a
positional ``equal_nan``) is rejected unless the enclosing function is in
``tests/_nan_guard.py:NAN_AGREEMENT_ALLOWLIST``.

Nothing is inferred from identifier words, literal magnitudes, aliases or data
flow, and no comment waives a finding. Whether a comparison written in another
form uses an adequate bound is judged by the test itself and by review.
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

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

#: Keywords whose numeric-literal value is a finding on every call.
TOLERANCE_KEYWORDS = frozenset({"atol", "rtol", "abs", "maxulp", "decimal", "significant"})

_CLOSE_KEYWORDS = frozenset({"rel", "rel_tol", "abs_tol"})

#: Comparator (last dotted segment of the call target) -> (additional tolerance
#: keywords, zero-based positional tolerance slots).
COMPARATORS: dict[str, tuple[frozenset[str], tuple[int, ...]]] = {
    "approx": (_CLOSE_KEYWORDS, ()),
    "isclose": (_CLOSE_KEYWORDS, (2, 3)),
    "allclose": (_CLOSE_KEYWORDS, (2, 3)),
    "assert_allclose": (_CLOSE_KEYWORDS, (2, 3)),
    "assert_array_max_ulp": (frozenset(), (2,)),
    "assert_almost_equal": (frozenset(), (2,)),
    "assert_array_almost_equal": (frozenset(), (2,)),
    "assert_approx_equal": (frozenset(), (2,)),
}

USAGE_HINT = """
Project policy: a tolerance of a numerical comparison comes from a named
constant or helper in `jqmc/_setting.py`, never from a literal at the
comparison.

To fix:
  1. Pick a fitting constant from `jqmc/_setting.py` (or add a new one
     with a short docstring explaining the use case).
  2. Import it into the file:
        from jqmc._setting import ATOL_PYTHON_FP64_TIGHT  # etc.
  3. Replace the inline literal:
        atol=1e-15            ->   atol=ATOL_PYTHON_FP64_TIGHT

Preserve numerical values when centralizing a bound. No comment waives a
finding.

See the top-of-file comment of `jqmc/_setting.py` for the rule and
rationale.
"""


def numeric_literal(node: ast.expr) -> float | None:
    """Return the value of an optionally signed ``int``/``float`` constant, or None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = numeric_literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _call_target_name(call: ast.Call) -> str | None:
    target = call.func
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Name):
        return target.id
    return None


def tolerance_literal_findings(tree: ast.AST, *, comparators_only: bool = False) -> list[tuple[int, str]]:
    """Return ``(line, detail)`` for every tolerance literal of the two table rules.

    ``comparators_only`` restricts the scan to calls of the listed comparators.
    """
    findings: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_target_name(node)
        extra, slots = COMPARATORS.get(name or "", (frozenset(), ()))
        if comparators_only and name not in COMPARATORS:
            continue
        for keyword in node.keywords:
            if keyword.arg in TOLERANCE_KEYWORDS | extra:
                literal = numeric_literal(keyword.value)
                if literal is not None:
                    findings.append((keyword.value.lineno, f"tolerance-keyword:{keyword.arg}={literal!r}"))
        for index in slots:
            # A starred argument before the slot makes the position unknown.
            if index < len(node.args) and not any(isinstance(argument, ast.Starred) for argument in node.args[: index + 1]):
                literal = numeric_literal(node.args[index])
                if literal is not None:
                    findings.append((node.args[index].lineno, f"tolerance-slot:{name}[{index}]={literal!r}"))
    return sorted(findings)


def _is_under_tests(path: Path) -> bool:
    """``path`` is somewhere under a ``tests/`` directory at any depth."""
    return "tests" in path.parts


def _scan(path: Path, *, production: bool = False) -> list[tuple[int, str, str]]:
    """Return ``[(lineno, line_text, detail), ...]`` for every violation in one file."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines()
    return [
        (lineno, lines[lineno - 1] if 0 < lineno <= len(lines) else "", detail)
        for lineno, detail in tolerance_literal_findings(tree, comparators_only=production)
    ]


# ---------------------------------------------------------------------------
# NaN-agreement opt-ins
# ---------------------------------------------------------------------------
#
# ``tests/_nan_guard.py`` makes NaN == NaN a failure in every numpy.testing
# comparison at run time. This static half rejects any NEW spelling that asks for
# NaN agreement -- ``equal_nan=`` / ``nan_ok=`` with anything but the literal
# ``False``, or a positional ``equal_nan`` slot -- unless the enclosing function is
# a reviewed entry of ``NAN_AGREEMENT_ALLOWLIST`` in that module.

NAN_GUARD_MODULE = Path(__file__).resolve().parents[1] / "tests" / "_nan_guard.py"
_NAN_OPT_IN_KWARGS = frozenset({"equal_nan", "nan_ok"})
# Positional index of ``equal_nan`` in the comparators that accept it.
_NAN_POSITIONAL_SLOT = {"assert_allclose": 4, "allclose": 4, "isclose": 4, "array_equal": 2}
# Unlike numpy.testing assertions, these comparators have no runtime NaN guard.
# Their default is safe, but an unresolved argument pack can override it.
_NAN_UNWRAPPED_COMPARATORS = frozenset({"allclose", "isclose", "array_equal", "approx"})


def load_nan_allowlist(module: Path | None = None) -> dict[tuple[str, str], str]:
    """Read the literal ``NAN_AGREEMENT_ALLOWLIST`` without importing the module (fail closed)."""
    module = NAN_GUARD_MODULE if module is None else module
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == "NAN_AGREEMENT_ALLOWLIST" for t in targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict) or not all(
                isinstance(k, tuple)
                and len(k) == 2
                and all(isinstance(part, str) and part for part in k)
                and isinstance(v, str)
                and v.strip()
                for k, v in value.items()
            ):
                raise ValueError(f"{module}: NAN_AGREEMENT_ALLOWLIST must map (file, qualname) to a non-empty reason")
            return value
    raise ValueError(f"{module}: NAN_AGREEMENT_ALLOWLIST literal not found")


class _NanOptInVisitor(ast.NodeVisitor):
    """Collect ``(lineno, qualname, detail)`` for every NaN-agreement opt-in call."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.findings: list[tuple[int, str, str]] = []
        self.comparator_aliases: dict[str, str] = {}

    def _comparator_name(self, expression: ast.expr) -> str | None:
        if isinstance(expression, ast.Attribute):
            return expression.attr
        if isinstance(expression, ast.Name):
            return self.comparator_aliases.get(expression.id, expression.id)
        return None

    def prime_comparator_aliases(self, tree: ast.AST) -> None:
        """Discover static aliases before examining deferred function bodies.

        Module imports/assignments may occur after a test definition but before
        its execution. Use a monotone, conservative file-wide alias inventory;
        unresolved rebinding never erases a possible comparator identity.
        """
        nodes = tuple(ast.walk(tree))
        previous_size = -1
        while len(self.comparator_aliases) != previous_size:
            previous_size = len(self.comparator_aliases)
            for node in nodes:
                if isinstance(node, ast.ImportFrom):
                    self.visit_ImportFrom(node)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    name = self._comparator_name(node.value)
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if name in _NAN_UNWRAPPED_COMPARATORS:
                        for target in targets:
                            if isinstance(target, ast.Name):
                                self.comparator_aliases.setdefault(target.id, name)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name in _NAN_UNWRAPPED_COMPARATORS:
                self.comparator_aliases.setdefault(alias.asname or alias.name, alias.name)

    def visit_Assign(self, node):
        name = self._comparator_name(node.value)
        if name in _NAN_UNWRAPPED_COMPARATORS:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.comparator_aliases.setdefault(target.id, name)
        # Keep previously identified aliases conservatively on rebinding. This
        # scanner is not a general Python data-flow interpreter; it must not
        # silently exempt a comparator because of an unresolved assignment.
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        name = self._comparator_name(node.value)
        if isinstance(node.target, ast.Name) and name in _NAN_UNWRAPPED_COMPARATORS:
            self.comparator_aliases.setdefault(node.target.id, name)
        self.generic_visit(node)

    @staticmethod
    def _safe_keyword_pack(value: ast.expr) -> bool:
        """Only a literal mapping with known safe keys can bypass runtime inspection."""
        if not isinstance(value, ast.Dict):
            return False
        for key, item in zip(value.keys, value.values, strict=True):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                return False
            if key.value in _NAN_OPT_IN_KWARGS and not (isinstance(item, ast.Constant) and item.value is False):
                return False
        return True

    def _enter(self, node, name: str, is_function: bool) -> None:
        self.scope.append(name)
        if is_function:
            self.scope.append("<locals>")
        self.generic_visit(node)
        if is_function:
            self.scope.pop()
        self.scope.pop()

    def visit_FunctionDef(self, node):
        self._enter(node, node.name, True)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self._enter(node, node.name, False)

    def visit_Lambda(self, node):
        self._enter(node, "<lambda>", True)

    def _qualname_of_call(self) -> str:
        # co_qualname of the frame executing the call: drop the trailing "<locals>".
        parts = self.scope[:-1] if self.scope and self.scope[-1] == "<locals>" else self.scope
        return ".".join(parts) if parts else "<module>"

    def visit_Call(self, node):
        name = self._comparator_name(node.func)
        for keyword in node.keywords:
            if keyword.arg in _NAN_OPT_IN_KWARGS and not (
                isinstance(keyword.value, ast.Constant) and keyword.value.value is False
            ):
                self.findings.append((node.lineno, self._qualname_of_call(), f"{keyword.arg}={ast.unparse(keyword.value)}"))
            elif keyword.arg is None and name in _NAN_UNWRAPPED_COMPARATORS and not self._safe_keyword_pack(keyword.value):
                self.findings.append(
                    (node.lineno, self._qualname_of_call(), f"unresolved **kwargs on {name}: {ast.unparse(keyword.value)}")
                )
        if name in _NAN_UNWRAPPED_COMPARATORS and any(isinstance(arg, ast.Starred) for arg in node.args):
            self.findings.append((node.lineno, self._qualname_of_call(), f"unresolved *args on {name}"))
        slot = _NAN_POSITIONAL_SLOT.get(name or "")
        if slot is not None and len(node.args) > slot:
            value = node.args[slot]
            if not (isinstance(value, ast.Constant) and value.value is False):
                self.findings.append((node.lineno, self._qualname_of_call(), f"positional equal_nan={ast.unparse(value)}"))
        self.generic_visit(node)


def nan_opt_in_findings(path: Path, allowlist: dict[tuple[str, str], str], relative: str | None = None) -> list[str]:
    """Return one message per NaN-agreement opt-in in *path* not covered by *allowlist*."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []
    if relative is None:
        try:
            relative = path.resolve().relative_to(NAN_GUARD_MODULE.parents[1]).as_posix()
        except ValueError:
            relative = path.as_posix()
    visitor = _NanOptInVisitor()
    visitor.prime_comparator_aliases(tree)
    visitor.visit(tree)
    return [
        f"{relative}:{lineno}: NaN-agreement opt-in {detail} in {qualname} is not in "
        "tests/_nan_guard.py:NAN_AGREEMENT_ALLOWLIST"
        for lineno, qualname, detail in visitor.findings
        if (relative, qualname) not in allowlist
    ]


def main(argv: list[str]) -> int:
    # The commit hook must enforce the same repository-wide contract as CI's
    # ``pre-commit run --all-files``.  With pre-commit's default filename
    # passing, an existing violation in a file brought in by a merge could be
    # missed whenever that file was not part of the current staged diff.
    whole_repository = not argv
    if whole_repository:
        argv = [str(path) for root in ("tests", "jqmc", "jqmc_workflow") for path in sorted(Path(root).rglob("*.py"))]
        argv.extend(str(path) for path in sorted(Path("jqmc/rs/src").rglob("*.rs")))

    # Also support direct invocation from an arbitrary working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rust_tolerance_lint import scan_rust, undefined_comparators

    bad = False
    try:
        nan_allowlist = load_nan_allowlist()
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"ERROR: cannot read the NaN-agreement allow-list: {exc}", file=sys.stderr)
        return 1
    rust_sources: list[str] = []
    for arg in argv:
        path = Path(arg)
        if path.suffix == ".rs":
            try:
                source = path.read_text(encoding="utf-8")
                rust_hits = scan_rust(source)
            except (OSError, ValueError) as exc:
                print(f"ERROR: cannot inspect Rust comparator calls in {path}: {exc}", file=sys.stderr)
                bad = True
                continue
            rust_sources.append(source)
            for lineno, detail in rust_hits:
                print(f"ERROR: {path}:{lineno}: {detail}", file=sys.stderr)
                bad = True
            continue
        production = not _is_under_tests(path) and bool({"jqmc", "jqmc_workflow"} & set(path.parts))
        central = Path(__file__).resolve().parents[1] / "jqmc" / "_setting.py"
        if path.suffix != ".py" or (not _is_under_tests(path) and not production) or path.resolve() == central:
            continue
        nan_hits = [] if production else nan_opt_in_findings(path, nan_allowlist)
        if nan_hits:
            bad = True
            for message in nan_hits:
                print(f"ERROR: {message}", file=sys.stderr)
        try:
            hits = _scan(path, production=production)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            print(f"ERROR: cannot inspect tolerance literals in {path}: {exc}", file=sys.stderr)
            bad = True
            continue
        if not hits:
            continue
        bad = True
        print(f"ERROR: inline tolerance literal(s) found in {path}:", file=sys.stderr)
        for lineno, line, detail in hits:
            print(f"{lineno}:[{detail}] {line}", file=sys.stderr)
    if whole_repository:
        for name in undefined_comparators(rust_sources):
            print(
                f"ERROR: Rust comparator {name} of RUST_COMPARATOR_TOLERANCE_SLOTS is not defined in jqmc/rs/src",
                file=sys.stderr,
            )
            bad = True
    if bad:
        print(USAGE_HINT, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
