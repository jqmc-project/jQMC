"""Toy module that follows every structure rule: the positive case of the marks and the checker."""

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

import jax.numpy as jnp

from jqmc._marks import Jit, Jvp, Vjp, Vmap, api, debug, production, support

from . import toy_rs  # the stand-in for jqmc_rs (check (c) is run with it)

# --- a quantity with both backends -----------------------------------------


@api(quantity="toy_pair", backends=("xla", "rust"))
def toy_pair(x, scale=2, *, backend):
    """Return the toy pair of ``x``: the backend that ran, and ``scale * x``."""


# A support names a quantity it serves; a quantity named only by supports needs no api.
@support(quantity="toy_shared_scaling")
def _toy_pair_scaled(x, scale):
    return scale * x


@production(quantity="toy_pair", backend="xla", zones=("ao_eval",))
def _toy_pair_xla(x, scale=2):
    return ("xla", _toy_pair_scaled(x, scale))


@production(quantity="toy_pair", backend="rust", zones=("ao_eval",))
def _toy_pair_rust(x, scale=2):
    # A Rust production is the one role that may name or import the extension (here its
    # stand-in toy_rs). Its NumPy call needs concrete values, so a traced call (jax.jit,
    # jax.grad) raises.
    import tests.test_gdd_simplification.structure_toys.toy_rs as rust

    assert rust is toy_rs
    return ("rust", rust.kernel(_toy_pair_scaled(x, scale)))


@debug(quantity="toy_pair", zones=("ao_eval",))
def _toy_pair_debug(x, scale=2):
    return [("debug", scale * v) for v in (x,)][0]


# --- an XLA-only quantity, jitted with a static argument --------------------


@api(quantity="toy_power", backends=("xla",))
def toy_power(x, n, *, backend):
    """Return ``sum(sin(x) ** n) + cos(x)``."""


@production(quantity="toy_power", backend="xla", zones=("ao_eval",), jit=Jit(static_argnums=(1,)))
def _toy_power_xla(x, n):
    return jnp.sum(jnp.sin(x) ** n) + jnp.cos(x)


@debug(quantity="toy_power", zones=("ao_eval",))
def _toy_power_debug(x, n):
    return jnp.sum(jnp.sin(x) ** n) + jnp.cos(x)


# --- a batched quantity: jax.vmap then jax.jit, through the mark ------------


@api(quantity="toy_batched", backends=("xla",))
def toy_batched(x, w, *, backend):
    """Return ``sum(sin(x[i]) * w)`` for each row ``i`` of ``x``."""


@production(quantity="toy_batched", backend="xla", zones=("ao_eval",), jit=Jit(), vmap=Vmap(in_axes=(0, None)))
def _toy_batched_xla(x, w):
    return jnp.sum(jnp.sin(x) * w)


@debug(quantity="toy_batched", zones=("ao_eval",))
def _toy_batched_debug(x, w):
    return jnp.stack([jnp.sum(jnp.sin(row) * w) for row in x])


# --- custom derivatives through the marks -----------------------------------


def _toy_square_fwd(x):
    return jnp.sum(x * x), x


def _toy_square_bwd(x, cotangent):
    return (2.0 * cotangent * x,)


@api(quantity="toy_square", backends=("xla",))
def toy_square(x, *, backend):
    """Return ``sum(x ** 2)`` with a hand-written VJP."""


@production(quantity="toy_square", backend="xla", zones=("ao_eval",), jit=Jit(), vjp=Vjp(_toy_square_fwd, _toy_square_bwd))
def _toy_square_xla(x):
    return jnp.sum(x * x)


@debug(quantity="toy_square", zones=("ao_eval",))
def _toy_square_debug(x):
    return jnp.sum(x * x)


def _toy_cube_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return _toy_cube(x), 3.0 * x * x * dx


@support(quantity="toy_square", zones=("ao_eval",), jvp=Jvp(_toy_cube_jvp))
def _toy_cube(x):
    return x * x * x
