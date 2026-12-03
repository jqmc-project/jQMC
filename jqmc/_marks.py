"""The jqmc marks: the role, quantity, backend and precision zones of a function.

Every module-level function of a migrated module carries exactly one mark
(issue #1384, rules F1, F2, F6, F8):

* ``production(quantity=, backend=, zones=)``: the implementation that runs, one
  per quantity and backend that the quantity's api names;
* ``debug(quantity=, zones=)``: a reference implementation of the quantity,
  shared by every backend;
* ``support(quantity=, zones=())``: a helper with no debug partner and no ledger
  row of its own;
* ``api(quantity=, backends=)``: the entry of a quantity. It is written as an
  ordinary function with the signature and the public docstring and an empty
  body. Its signature is that of the productions plus a keyword-only
  parameter ``backend`` with no default. The mark supplies the behaviour, which
  is always the same: call the production of the backend the caller names. A
  backend that the mark does not name raises. There is no global backend
  setting.

Inside ``jax.jit`` or ``jax.grad`` a Rust production receives tracers and JAX
raises: that is the stop, not a route switch.

The marks are the only way a function of a migrated module is wrapped by
``jax.jit``, ``jax.vmap``, ``jax.custom_vjp`` or ``jax.custom_jvp``
(``functools.partial(jax.jit, ...)`` decorators become the ``jit=Jit(...)``
option). The composition has one order: the custom derivative innermost, then
``jax.vmap``, then ``jax.jit`` (``jit(vmap(custom_vjp(f)))``); no other order can
be written. With no option a mark returns the function itself; with an option it
returns a :class:`JqmcFunction`, the one jqmc wrapper type. A function given as a derivative rule (``Vjp.fwd``,
``Vjp.bwd``, ``Jvp.jvp``) carries a copy of its owner's mark with ``owner`` set and
is not another function of the quantity.

Marks apply to module-level ``def`` functions only: methods, classes, nested
functions and lambdas carry no mark. Every mark argument accepts only the forms
defined here (closed world); anything else raises at import.

The marks are not checks. They record facts that the structure checker reads
after import (``scripts/structure/check_python.py``).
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

import functools
import re
import types
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import final

import jax

from ._precision import ALL_ZONES

ROLES: tuple[str, ...] = ("production", "debug", "support", "api")
BACKENDS: tuple[str, ...] = ("xla", "rust")
# The backends an api may name: ("xla", "rust") where a Rust production exists,
# ("xla",) otherwise. A Rust-only api is refused.
API_BACKENDS: tuple[tuple[str, ...], ...] = (("xla",), ("xla", "rust"))
_QUANTITY = re.compile(r"[a-z][a-z0-9_]*\Z")
# The host-fp64 zone: host-side computations that are fp64 in both precision modes and belong to no
# precision zone. It has its own entries in the ledger's tolerance table.
HOST_FP64_ZONE = "host_fp64"
# The zones a mark may name: the precision zones and the host-fp64 zone.
MARK_ZONES: frozenset[str] = frozenset(ALL_ZONES) | {HOST_FP64_ZONE}


def _int_tuple(value: object, what: str) -> None:
    if value is not None and (type(value) is not tuple or any(type(v) is not int or v < 0 for v in value)):
        raise TypeError(f"{what} is None or a tuple of non-negative int, not {value!r}")


def _str_tuple(value: object, what: str) -> None:
    if value is not None and (type(value) is not tuple or any(type(v) is not str or not v for v in value)):
        raise TypeError(f"{what} is None or a tuple of non-empty str, not {value!r}")


def _rule_function(value: object, what: str) -> None:
    if type(value) is not types.FunctionType:
        raise TypeError(f"{what} is a plain function, not {type(value).__name__}")


@final
@dataclass(frozen=True, slots=True)
class Jit:
    """``jax.jit`` options of a mark. A field left ``None`` is not passed to ``jax.jit``."""

    static_argnums: tuple[int, ...] | None = None
    static_argnames: tuple[str, ...] | None = None
    donate_argnums: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _int_tuple(self.static_argnums, "Jit.static_argnums")
        _str_tuple(self.static_argnames, "Jit.static_argnames")
        _int_tuple(self.donate_argnums, "Jit.donate_argnums")

    def options(self) -> dict[str, tuple]:
        """The keyword arguments given to ``jax.jit``."""
        fields = (("static_argnums", self.static_argnums), ("static_argnames", self.static_argnames))
        fields += (("donate_argnums", self.donate_argnums),)
        return {name: value for name, value in fields if value is not None}


def _axes(value: object, what: str) -> None:
    if value is None or type(value) is int:
        return
    if type(value) is not tuple or any(v is not None and type(v) is not int for v in value):
        raise TypeError(f"{what} is an int, None or a tuple of int and None, not {value!r}")


@final
@dataclass(frozen=True, slots=True)
class Vmap:
    """``jax.vmap`` options of a mark, as ``jax.vmap`` takes them (defaults 0 and 0)."""

    in_axes: int | None | tuple[int | None, ...] = 0
    out_axes: int | None | tuple[int | None, ...] = 0

    def __post_init__(self) -> None:
        _axes(self.in_axes, "Vmap.in_axes")
        _axes(self.out_axes, "Vmap.out_axes")


@final
@dataclass(frozen=True, slots=True)
class Vjp:
    """``jax.custom_vjp`` rules of a mark: forward and backward module-level functions."""

    fwd: Callable
    bwd: Callable
    nondiff_argnums: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _rule_function(self.fwd, "Vjp.fwd")
        _rule_function(self.bwd, "Vjp.bwd")
        if self.fwd is self.bwd:
            raise ValueError("Vjp.fwd and Vjp.bwd are two functions")
        _int_tuple(self.nondiff_argnums, "Vjp.nondiff_argnums")


@final
@dataclass(frozen=True, slots=True)
class Jvp:
    """``jax.custom_jvp`` rule of a mark: one module-level function."""

    jvp: Callable
    nondiff_argnums: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _rule_function(self.jvp, "Jvp.jvp")
        _int_tuple(self.nondiff_argnums, "Jvp.nondiff_argnums")


@final
@dataclass(frozen=True, slots=True)
class Mark:
    """The declaration a mark records for one function."""

    role: str
    quantity: str
    backend: str | None  # production only
    backends: tuple[str, ...] | None  # api only
    zones: tuple[str, ...]
    owner: str | None  # the owner's qualified name, for a derivative rule


@final
class JqmcFunction(functools.partial):
    """The one jqmc wrapper type: a marked function wrapped by its mark.

    A call is forwarded to the wrapped object (the ``jax.jit`` / custom-derivative
    composition, or the api's dispatch) by ``functools.partial`` without a Python
    frame, so a marked jitted call costs what the jitted call costs.
    The wrapper is immutable and is built only by the marks.
    """

    __slots__ = ("_mark", "_python_function", "_rules")

    def __new__(cls, *args: object, **kwargs: object) -> JqmcFunction:
        raise TypeError("JqmcFunction is built only by the jqmc marks")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("JqmcFunction is the one jqmc wrapper type; it is not subclassed")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a JqmcFunction is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a JqmcFunction is immutable")

    def __setstate__(self, state: object) -> None:
        raise TypeError("a JqmcFunction is immutable")

    def __repr__(self) -> str:
        fn = self._python_function
        return f"<JqmcFunction {self._mark.role} {self._mark.quantity!r} {fn.__module__}.{fn.__qualname__}>"

    @property
    def mark(self) -> Mark:
        """The mark of the wrapped function."""
        return self._mark

    @property
    def python_function(self) -> types.FunctionType:
        """The function as written in the source, before wrapping."""
        return self._python_function

    @property
    def rules(self) -> tuple[types.FunctionType, ...]:
        """The derivative rules given to the mark (``fwd, bwd`` or ``jvp``)."""
        return self._rules


def _wrap(target: Callable, mark: Mark, fn: types.FunctionType, rules: tuple) -> JqmcFunction:
    wrapper = functools.partial.__new__(JqmcFunction, target)
    object.__setattr__(wrapper, "_mark", mark)
    object.__setattr__(wrapper, "_python_function", fn)
    object.__setattr__(wrapper, "_rules", rules)
    return wrapper


# The registry: every marked function (rules included), by identity, and the
# object each production is bound to (the plain function or its wrapper),
# by (module, quantity, backend). Facts read by the structure checker and by
# the api dispatch.
_ENTRIES: dict[int, tuple[Mark, types.FunctionType]] = {}
_PRODUCTIONS: dict[tuple[str, str, str], list[Callable]] = {}


def mark_of(obj: object) -> tuple[Mark, types.FunctionType] | None:
    """The mark and the source function of a marked object, or ``None``."""
    if type(obj) is JqmcFunction:
        return obj.mark, obj.python_function
    if type(obj) is types.FunctionType:
        entry = _ENTRIES.get(id(obj))
        if entry is not None and entry[1] is obj:
            return entry
    return None


def entries() -> tuple[tuple[Mark, types.FunctionType], ...]:
    """Every registered function with its mark, derivative rules included."""
    return tuple(_ENTRIES.values())


def _production_of(module: str, quantity: str, backend: str) -> Callable:
    found = _PRODUCTIONS.get((module, quantity, backend), [])
    if len(found) != 1:
        raise LookupError(f"{module}: quantity {quantity!r} has {len(found)} productions for backend {backend!r}, not one")
    return found[0]


def production_of(api_function: object, backend: str) -> Callable:
    """The production that the api ``api_function`` calls for ``backend``."""
    entry = mark_of(api_function)
    if entry is None or entry[0].role != "api":
        raise TypeError(f"{api_function!r} is not a marked api")
    mark, fn = entry
    if backend not in mark.backends:
        raise ValueError(f"the api of {mark.quantity!r} names the backends {mark.backends!r}, not {backend!r}")
    return _production_of(fn.__module__, mark.quantity, backend)


def _markable(fn: object, mark: str) -> types.FunctionType:
    if type(fn) is not types.FunctionType:
        raise TypeError(f"@{mark} applies to a module-level def function, not {type(fn).__name__}")
    if fn.__name__ == "<lambda>" or fn.__qualname__ != fn.__name__:
        raise TypeError(f"@{mark} applies to a module-level def function, not {fn.__qualname__}")
    if mark_of(fn) is not None:
        raise TypeError(f"{fn.__qualname__} already carries a mark")
    return fn


def _quantity(quantity: object) -> str:
    if type(quantity) is not str or _QUANTITY.match(quantity) is None:
        raise ValueError(f"quantity is a str matching [a-z][a-z0-9_]*, not {quantity!r}")
    return quantity


def _zones(zones: object, required: bool) -> tuple[str, ...]:
    if type(zones) is not tuple or any(type(z) is not str for z in zones):
        raise TypeError(f"zones is a tuple of zone names, not {zones!r}")
    unknown = [z for z in zones if z not in MARK_ZONES]
    if unknown:
        raise ValueError(f"unknown precision zones {unknown!r}")
    if len(set(zones)) != len(zones):
        raise ValueError(f"zones repeat: {zones!r}")
    if required and not zones:
        raise ValueError("a production or a debug names at least one precision zone")
    return zones


def _options(jit: object, vmap: object, vjp: object, jvp: object) -> None:
    if jit is not None and type(jit) is not Jit:
        raise TypeError(f"jit is None or a Jit, not {jit!r}")
    if vmap is not None and type(vmap) is not Vmap:
        raise TypeError(f"vmap is None or a Vmap, not {vmap!r}")
    if vjp is not None and type(vjp) is not Vjp:
        raise TypeError(f"vjp is None or a Vjp, not {vjp!r}")
    if jvp is not None and type(jvp) is not Jvp:
        raise TypeError(f"jvp is None or a Jvp, not {jvp!r}")
    if vjp is not None and jvp is not None:
        raise ValueError("a mark takes vjp or jvp, not both")


def _register(fn: types.FunctionType, mark: Mark) -> None:
    _ENTRIES[id(fn)] = (mark, fn)


def _apply(mark: Mark, jit: Jit | None, vmap: Vmap | None, vjp: Vjp | None, jvp: Jvp | None) -> Callable:
    def decorate(fn: object) -> Callable:
        fn = _markable(fn, mark.role)
        rules: tuple[types.FunctionType, ...] = ()
        target: Callable = fn
        if vjp is not None:
            rules = (vjp.fwd, vjp.bwd)
        elif jvp is not None:
            rules = (jvp.jvp,)
        for rule in rules:
            _markable(rule, mark.role)
            if rule.__globals__ is not fn.__globals__:
                raise ValueError(f"the derivative rule {rule.__qualname__} is not defined in the module of {fn.__qualname__}")
        if vjp is not None:
            target = jax.custom_vjp(fn, nondiff_argnums=vjp.nondiff_argnums)
            target.defvjp(vjp.fwd, vjp.bwd)
        elif jvp is not None:
            target = jax.custom_jvp(fn, nondiff_argnums=jvp.nondiff_argnums)
            target.defjvp(jvp.jvp)
        if vmap is not None:
            target = jax.vmap(target, in_axes=vmap.in_axes, out_axes=vmap.out_axes)
        if jit is not None:
            target = jax.jit(target, **jit.options())
        _register(fn, mark)
        for rule in rules:
            _register(rule, replace(mark, owner=fn.__qualname__))
        result = fn if target is fn else _wrap(target, mark, fn, rules)
        if mark.role == "production":
            _PRODUCTIONS.setdefault((fn.__module__, mark.quantity, mark.backend), []).append(result)
        return result

    return decorate


def production(
    *,
    quantity: str,
    backend: str,
    zones: tuple[str, ...],
    jit: Jit | None = None,
    vmap: Vmap | None = None,
    vjp: Vjp | None = None,
    jvp: Jvp | None = None,
) -> Callable:
    """Mark the production of ``quantity`` for ``backend`` (``"xla"`` or ``"rust"``)."""
    if type(backend) is not str or backend not in BACKENDS:
        raise ValueError(f"backend is one of {BACKENDS!r}, not {backend!r}")
    _options(jit, vmap, vjp, jvp)
    mark = Mark("production", _quantity(quantity), backend, None, _zones(zones, True), None)
    return _apply(mark, jit, vmap, vjp, jvp)


def debug(
    *,
    quantity: str,
    zones: tuple[str, ...],
    jit: Jit | None = None,
    vmap: Vmap | None = None,
    vjp: Vjp | None = None,
    jvp: Jvp | None = None,
) -> Callable:
    """Mark a reference implementation of ``quantity``, shared by every backend."""
    _options(jit, vmap, vjp, jvp)
    mark = Mark("debug", _quantity(quantity), None, None, _zones(zones, True), None)
    return _apply(mark, jit, vmap, vjp, jvp)


def support(
    *,
    quantity: str,
    zones: tuple[str, ...] = (),
    jit: Jit | None = None,
    vmap: Vmap | None = None,
    vjp: Vjp | None = None,
    jvp: Jvp | None = None,
) -> Callable:
    """Mark a helper of ``quantity``: no debug partner and no ledger row of its own."""
    _options(jit, vmap, vjp, jvp)
    mark = Mark("support", _quantity(quantity), None, None, _zones(zones, False), None)
    return _apply(mark, jit, vmap, vjp, jvp)


def api(*, quantity: str, backends: tuple[str, ...]) -> Callable:
    """Mark the empty-bodied entry of ``quantity``; it calls the production of the named backend.

    ``backends`` is ``("xla",)`` or ``("xla", "rust")``. The api function has the
    signature of its productions plus a keyword-only parameter ``backend`` with
    no default (check (d) verifies it); a call passes ``backend`` and the api
    calls that backend's production with the other arguments. A backend that
    ``backends`` does not name raises.
    """
    if type(backends) is not tuple or backends not in API_BACKENDS:
        raise ValueError(f"backends is one of {API_BACKENDS!r}, not {backends!r}")
    mark = Mark("api", _quantity(quantity), None, backends, (), None)

    def decorate(fn: object) -> JqmcFunction:
        fn = _markable(fn, "api")
        module = fn.__module__

        def call(*args: object, backend: str, **kwargs: object) -> object:
            if backend not in backends:
                raise ValueError(f"the api of {quantity!r} names the backends {backends!r}, not {backend!r}")
            return _production_of(module, quantity, backend)(*args, **kwargs)

        functools.update_wrapper(call, fn)
        _register(fn, mark)
        return _wrap(call, mark, fn, ())

    return decorate
