#!/usr/bin/env python3
"""The Python by-name structure checks (a) to (e) on the migrated modules.

Facts read, after import, on one pinned Python version (the checker refuses
any other): the namespace of each migrated module, the mark registry of
:mod:`jqmc._marks`, the bytecode of each module-level function (and of every
code object nested in it), and ``inspect.signature``.

A function references an object by name when a ``LOAD_GLOBAL`` in its bytecode,
or in a code object nested in it, resolves in the function's globals and then
its builtins to that object, or resolves to a module from which the
``LOAD_ATTR`` instructions that directly follow lead to that object, one module
attribute at a time. The functions read are the module-level functions of a
migrated module: each function object of its namespace defined in the module,
and the function inside each jqmc wrapper with its derivative rules.

(a) No function references by name a marked function of another module unless
    it is an api or a support.
(b) No function references ``os.environ``, ``os.getenv`` or ``os.putenv`` by
    name.
(c) No function except a Rust production references by name the ``jqmc_rs``
    module or an object of its namespace, or holds an import statement of it:
    an ``IMPORT_NAME`` of ``jqmc_rs`` or ``jqmc_rs.<x>`` in its bytecode or in a
    code object nested in it (``import jqmc_rs``, ``from jqmc_rs import f``).
    It does not see ``importlib.import_module``, ``__import__`` called through
    a variable, or ``getattr`` by string on a module object. The objects of the
    namespace are those of the loaded module (``sys.modules``): the checker
    itself imports no native code, and when no migrated module has loaded
    ``jqmc_rs`` no global name can resolve to one of its objects.
(d) Every module-level function carries one mark (a derivative rule carries its
    owner's); per quantity there is exactly one api and, per backend that the
    api's mark names, exactly one production, and no production for a backend
    it does not name, counted over all migrated modules; the api's bytecode is
    an empty body; its signature has a keyword-only parameter ``backend`` with
    no default, and without it equals the signature of each production of its
    quantity. The counts read the api, production and debug marks: a support
    carries its quantity (it may name any quantity it serves) but needs no api.
(e) No namespace object is a ``jax.jit``, ``jax.vmap``, ``custom_vjp``,
    ``custom_jvp`` or ``functools.partial`` object whose wrapped function is
    defined in a jqmc module. A ``jax.vmap`` object is a plain function; it is
    recognised by the code object and closure of the function ``jax.vmap``
    returns for a probe, which is a fact of the installed JAX.

The checks decide only what a function references by name. A code form they do
not read is not rejected; the GDD rules list every such form as not proven.

Usage: ``python scripts/structure/check_python.py [--migrated ledger/migrated.toml]``.
Exit 0: no finding; 1: findings (one line each); 2: wrong Python or a
malformed migrated list.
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

from __future__ import annotations

import argparse
import dis
import functools
import importlib
import importlib.util
import inspect
import os
import sys
import tomllib
import types
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIGRATED_LIST = ROOT / "ledger" / "migrated.toml"
MIGRATED_SCHEMA = "jqmc-migrated/1"

# The one pinned Python: the 3.12 bytecode (magic number 3531).
PINNED_PYTHON = (3, 12)
PINNED_MAGIC = 3531
# The bytecode of an empty body on the pinned Python (a docstring, ``...``,
# ``pass`` or ``return None``).
EMPTY_BODY = (("RESUME", 0), ("RETURN_CONST", None))
FORBIDDEN_ENVIRONMENT_NAMES = ("environ", "getenv", "putenv")


def python_refusal(version_info: tuple[int, ...], magic: bytes) -> str | None:
    """The reason to refuse this interpreter, or ``None`` on the pinned one."""
    found = tuple(version_info[:2])
    number = int.from_bytes(magic[:2], "little")
    if found != PINNED_PYTHON or number != PINNED_MAGIC:
        return (
            f"the structure checker runs on Python {PINNED_PYTHON[0]}.{PINNED_PYTHON[1]} "
            f"(bytecode magic {PINNED_MAGIC}) only; found {found[0]}.{found[1]} (magic {number})"
        )
    return None


@dataclass(frozen=True, order=True)
class Finding:
    """One violation: the check letter, where, and what."""

    module: str
    where: str
    check: str
    message: str

    def __str__(self) -> str:
        return f"{self.module}:{self.where} ({self.check}) {self.message}"


def read_migrated_layers(path: Path) -> dict[str, str]:
    """The migrated Python modules with the layer that migrated each; only the defined form is accepted.

    The form: ``schema`` and a table ``python`` with exactly one list of module names per layer
    (:data:`scripts.structure.ledger.LAYER_ORDER`).
    """
    from scripts.structure.ledger import LAYER_ORDER

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"schema", "python"} or data["schema"] != MIGRATED_SCHEMA:
        raise ValueError(f"{path}: expected exactly the keys schema = {MIGRATED_SCHEMA!r} and python")
    layers = data["python"]
    if type(layers) is not dict or set(layers) != set(LAYER_ORDER):
        raise ValueError(f"{path}: python is a table with one list of module names per layer {list(LAYER_ORDER)}")
    layer_of: dict[str, str] = {}
    for layer in LAYER_ORDER:
        names = layers[layer]
        if type(names) is not list or any(type(n) is not str or not n for n in names):
            raise ValueError(f"{path}: python.{layer} is a list of module names")
        for name in names:
            if name in layer_of:
                raise ValueError(f"{path}: module {name!r} is listed twice")
            layer_of[name] = layer
    return layer_of


def read_migrated(path: Path) -> list[str]:
    """The Python module names of the migrated list, in layer order (:func:`read_migrated_layers`)."""
    return list(read_migrated_layers(path))


def _code_objects(code: types.CodeType) -> Iterator[types.CodeType]:
    yield code
    for const in code.co_consts:
        if type(const) is types.CodeType:
            yield from _code_objects(const)


def imported_names(fn: types.FunctionType) -> Iterator[str]:
    """The module name of every ``IMPORT_NAME`` in ``fn`` and in the code objects nested in it."""
    for code in _code_objects(fn.__code__):
        for ins in dis.get_instructions(code):
            if ins.opname == "IMPORT_NAME":
                yield ins.argval


def references(fn: types.FunctionType) -> Iterator[object]:
    """Every object ``fn`` references by name (see the module docstring)."""
    for code in _code_objects(fn.__code__):
        instructions = [i for i in dis.get_instructions(code) if i.opname != "EXTENDED_ARG"]
        for k, ins in enumerate(instructions):
            if ins.opname != "LOAD_GLOBAL":
                continue
            name = ins.argval
            if name in fn.__globals__:
                obj = fn.__globals__[name]
            elif name in fn.__builtins__:
                obj = fn.__builtins__[name]
            else:
                continue  # unbound: a NameError when executed, a reference to nothing
            yield obj
            j = k + 1
            while type(obj) is types.ModuleType and j < len(instructions) and instructions[j].opname == "LOAD_ATTR":
                try:
                    obj = getattr(obj, instructions[j].argval)
                except AttributeError:
                    break
                yield obj
                j += 1


@dataclass(frozen=True)
class _Read:
    """A function the checks read, with its mark (``None`` when unmarked)."""

    module: str
    fn: types.FunctionType
    mark: object

    @property
    def where(self) -> str:
        return self.fn.__qualname__


RUST_EXTENSION = "jqmc_rs"


def _rust_objects(extension: str) -> set[int]:
    """The loaded extension module and the objects bound to its non-dunder names."""
    module = sys.modules.get(extension)
    if module is None:
        return set()
    ids = {id(module)}
    ids.update(id(v) for k, v in vars(module).items() if not (k.startswith("__") and k.endswith("__")))
    return ids


def _wrapper_types() -> tuple[type, ...]:
    import jax

    return (type(jax.jit(_wrapper_types)), jax.custom_vjp, jax.custom_jvp, functools.partial)


def _vmap_probe(x: object) -> object:
    return x


def _cell_code(cell: types.CellType, target: object) -> types.CodeType | None:
    try:
        value = cell.cell_contents
    except ValueError:
        return None
    return value.__code__ if type(value) is types.FunctionType and value is not target else None


def _vmap_form() -> tuple[types.CodeType, tuple[types.CodeType | None, ...]]:
    """The code object and the closure codes of the function ``jax.vmap`` returns."""
    import jax

    probe = jax.vmap(_vmap_probe)
    return probe.__code__, tuple(_cell_code(c, _vmap_probe) for c in probe.__closure__ or ())


def _is_vmap(obj: object, form: tuple[types.CodeType, tuple[types.CodeType | None, ...]]) -> bool:
    """Whether ``obj`` is a function returned by ``jax.vmap``: the probe's code and closure codes."""
    if type(obj) is not types.FunctionType or obj.__code__ is not form[0]:
        return False
    cells = obj.__closure__ or ()
    if len(cells) != len(form[1]):
        return False
    return all(code is None or _cell_code(cell, None) is code for cell, code in zip(cells, form[1]))


def _innermost(obj: object, jqmc_function: type, vmap_form: tuple) -> object:
    """Unwrap ``jax.jit`` / ``jax.vmap`` / custom-derivative / partial layers down to the wrapped function."""
    seen: set[int] = set()
    while id(obj) not in seen:
        seen.add(id(obj))
        if type(obj) is jqmc_function:
            return obj.python_function
        if type(obj) is types.FunctionType and not _is_vmap(obj, vmap_form):
            return obj
        for attribute in ("__wrapped__", "fun", "func"):
            inner = getattr(obj, attribute, None)
            if inner is not None and inner is not obj:
                obj = inner
                break
        else:
            return obj
    return obj


def _is_jqmc_module(name: object, migrated: Iterable[str]) -> bool:
    return type(name) is str and (name == "jqmc" or name.startswith("jqmc.") or name in migrated)


def check_modules(names: list[str], rust_extension: str = RUST_EXTENSION) -> list[Finding]:
    """Run the checks (a) to (e) on the modules ``names`` (imported here).

    ``rust_extension`` names the extension module of check (c); the toy tests
    give a pure-Python stand-in, so they need no native wheel.
    """
    from jqmc import _marks

    modules = {name: importlib.import_module(name) for name in names}
    by_globals = {id(vars(m)): name for name, m in modules.items()}
    rust_ids = _rust_objects(rust_extension)
    wrapper_types = _wrapper_types()
    vmap_form = _vmap_form()
    environment = {id(getattr(os, n)) for n in FORBIDDEN_ENVIRONMENT_NAMES}
    findings: list[Finding] = []

    # The functions read, and the namespace checks (d: unmarked; e: foreign wrappers).
    read: list[_Read] = []
    for name, module in modules.items():
        seen: set[int] = set()
        for binding, obj in vars(module).items():
            functions: list[types.FunctionType] = []
            if type(obj) is _marks.JqmcFunction:
                if obj.python_function.__globals__ is vars(module):
                    functions = [obj.python_function, *obj.rules]
            elif _is_vmap(obj, vmap_form) or isinstance(obj, wrapper_types):
                inner = _innermost(obj, _marks.JqmcFunction, vmap_form)
                if _is_jqmc_module(getattr(inner, "__module__", None), modules):
                    kind = "jax.vmap object" if _is_vmap(obj, vmap_form) else f"{type(obj).__module__}.{type(obj).__qualname__}"
                    findings.append(
                        Finding(
                            name,
                            binding,
                            "e",
                            f"namespace object is a {kind} over "
                            f"{inner.__module__}.{getattr(inner, '__qualname__', inner)}; wrap it with its jqmc mark",
                        )
                    )
            elif type(obj) is types.FunctionType:
                if obj.__globals__ is vars(module):
                    functions = [obj]
            for fn in functions:
                if id(fn) in seen:
                    continue
                seen.add(id(fn))
                entry = _marks.mark_of(fn)
                read.append(_Read(name, fn, None if entry is None else entry[0]))
                if entry is None:
                    findings.append(Finding(name, fn.__qualname__, "d", "module-level function carries no mark"))

    # (a), (b), (c): references by name.
    for item in read:
        role = getattr(item.mark, "role", None)
        rust_production = role == "production" and item.mark.backend == "rust"
        if not rust_production:
            for imported in imported_names(item.fn):
                if imported == rust_extension or imported.startswith(rust_extension + "."):
                    findings.append(Finding(item.module, item.where, "c", f"imports {imported}; only a Rust production may"))
        for obj in references(item.fn):
            target = _marks.mark_of(obj)
            if target is not None:
                target_mark, target_fn = target
                if target_fn.__globals__ is not item.fn.__globals__ and target_mark.role not in ("api", "support"):
                    findings.append(
                        Finding(
                            item.module,
                            item.where,
                            "a",
                            f"references {target_fn.__module__}.{target_fn.__qualname__} ({target_mark.role} of "
                            f"{target_mark.quantity!r}) of another module; only an api or a support may be used",
                        )
                    )
            if id(obj) in environment:
                findings.append(
                    Finding(
                        item.module, item.where, "b", "references the process environment (os.environ, os.getenv or os.putenv)"
                    )
                )
            if id(obj) in rust_ids and not rust_production:
                label = getattr(obj, "__name__", type(obj).__name__)
                findings.append(
                    Finding(item.module, item.where, "c", f"references {rust_extension} ({label}); only a Rust production may")
                )

    # (d): counts per quantity over all migrated modules, the api body and signatures.
    # Derivative rules and supports are not counted: a support needs no api.
    by_quantity: dict[str, list[tuple[object, types.FunctionType, str]]] = {}
    for mark, fn in _marks.entries():
        module = by_globals.get(id(fn.__globals__))
        if module is None or mark.owner is not None or mark.role == "support":
            continue
        by_quantity.setdefault(mark.quantity, []).append((mark, fn, module))
    for quantity, members in sorted(by_quantity.items()):
        apis = [(m, f, mod) for m, f, mod in members if m.role == "api"]
        productions = [(m, f, mod) for m, f, mod in members if m.role == "production"]
        first_module = min(mod for _m, _f, mod in members)
        if len(apis) != 1:
            where = ", ".join(sorted(f"{mod}.{f.__qualname__}" for _m, f, mod in apis)) or "none"
            findings.append(
                Finding(first_module, quantity, "d", f"quantity {quantity!r} has {len(apis)} apis, not one ({where})")
            )
            continue
        api_mark, api_fn, api_module = apis[0]
        for backend in api_mark.backends:
            found = [f"{mod}.{f.__qualname__}" for m, f, mod in productions if m.backend == backend]
            if len(found) != 1:
                findings.append(
                    Finding(
                        api_module,
                        api_fn.__qualname__,
                        "d",
                        f"quantity {quantity!r} has {len(found)} {backend} productions, not one {sorted(found)}",
                    )
                )
        for m, f, mod in productions:
            if m.backend not in api_mark.backends:
                findings.append(
                    Finding(
                        mod,
                        f.__qualname__,
                        "d",
                        f"production for backend {m.backend!r}, which the api of {quantity!r} does not name {api_mark.backends}",
                    )
                )
        body = tuple((i.opname, i.argval) for i in dis.get_instructions(api_fn))
        if body != EMPTY_BODY or any(type(c) is types.CodeType for c in api_fn.__code__.co_consts):
            findings.append(Finding(api_module, api_fn.__qualname__, "d", "the api's body is not empty"))
        api_signature = inspect.signature(api_fn)
        backend = api_signature.parameters.get("backend")
        if backend is None or backend.kind is not inspect.Parameter.KEYWORD_ONLY or backend.default is not backend.empty:
            findings.append(
                Finding(api_module, api_fn.__qualname__, "d", "the api has no keyword-only parameter backend without a default")
            )
        api_signature = api_signature.replace(parameters=[p for p in api_signature.parameters.values() if p.name != "backend"])
        for m, f, mod in productions:
            if inspect.signature(f) != api_signature:
                findings.append(
                    Finding(
                        mod,
                        f.__qualname__,
                        "d",
                        f"signature {inspect.signature(f)} differs from the api's without backend {api_signature}",
                    )
                )
    return sorted(set(findings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--migrated", type=Path, default=MIGRATED_LIST)
    args = parser.parse_args(argv)
    refusal = python_refusal(sys.version_info, importlib.util.MAGIC_NUMBER)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    try:
        names = read_migrated(args.migrated)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
        print(error, file=sys.stderr)
        return 2
    findings = check_modules(names)
    for finding in findings:
        print(finding)
    print(f"structure checks (a)-(e): {len(names)} migrated module(s), {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.exit(main())
