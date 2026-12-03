"""Toy module with the violations of check (e): foreign wrappers over its own functions in the namespace."""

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

import jax

from jqmc._marks import api, debug, production


@api(quantity="toy_bad_e", backends=("xla",))
def toy_bad_e(x, *, backend):
    """Toy api."""


@production(quantity="toy_bad_e", backend="xla", zones=("ao_eval",))
def _toy_bad_e_xla(x):
    return x


@debug(quantity="toy_bad_e", zones=("ao_eval",))
def _toy_bad_e_debug(x):
    return x


_toy_bad_e_jitted = jax.jit(_toy_bad_e_debug)  # (e): jax.jit outside the marks
_toy_bad_e_partial = functools.partial(_toy_bad_e_xla)  # (e): functools.partial over a jqmc function
_toy_bad_e_vmapped = jax.vmap(_toy_bad_e_debug)  # (e): jax.vmap outside the marks
