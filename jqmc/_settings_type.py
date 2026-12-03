"""The one jqmc settings type, for the precision mode.

A setting holds one value out of a fixed set of allowed strings. Its value is
written only by :meth:`Setting.resolve`, which passes a request through the
setting's resolver and refuses a result outside the allowed set. A setting that
has not been resolved has no value: reading it raises.

There is no backend setting: every api dispatches on its own ``backend``
argument (:mod:`jqmc._marks`). The precision mode moves onto this type with
``_setting.py`` (issue #1384, box W2.2); until then no jqmc code reads a
setting of this type.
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

from collections.abc import Callable
from typing import final


@final
class Setting:
    """One value out of a fixed finite set, written only by :meth:`resolve`."""

    __slots__ = ("_allowed", "_name", "_resolver", "_value")

    def __init__(self, name: str, allowed: tuple[str, ...], resolver: Callable[[str], str]) -> None:
        if type(name) is not str or not name:
            raise TypeError("a setting name is a non-empty str")
        if type(allowed) is not tuple or not allowed or any(type(v) is not str for v in allowed):
            raise TypeError("the allowed values of a setting are a non-empty tuple of str")
        if len(set(allowed)) != len(allowed):
            raise ValueError(f"setting {name!r}: allowed values repeat: {allowed!r}")
        if not callable(resolver):
            raise TypeError(f"setting {name!r}: the resolver must be callable")
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_allowed", allowed)
        object.__setattr__(self, "_resolver", resolver)
        object.__setattr__(self, "_value", None)

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("Setting is the one jqmc settings type; it is not subclassed")

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"setting {self._name!r} is written only by resolve()")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"setting {self._name!r} is written only by resolve()")

    def __repr__(self) -> str:
        return f"Setting({self._name!r}, value={self._value!r})"

    @property
    def name(self) -> str:
        """The name of the setting."""
        return self._name

    @property
    def allowed(self) -> tuple[str, ...]:
        """The values the setting can take."""
        return self._allowed

    @property
    def value(self) -> str:
        """The resolved value; raises if :meth:`resolve` has not run."""
        if self._value is None:
            raise RuntimeError(f"setting {self._name!r} has not been resolved")
        return self._value

    def resolve(self, request: str) -> str:
        """Resolve ``request`` through the resolver, store the result and return it.

        The result must be one of the allowed values; anything else raises and
        leaves the setting unchanged.
        """
        value = self._resolver(request)
        if type(value) is not str or value not in self._allowed:
            raise ValueError(f"setting {self._name!r}: {value!r} is not one of {self._allowed!r} (request {request!r})")
        object.__setattr__(self, "_value", value)
        return value
