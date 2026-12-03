"""Toy module with the violations of check (d): marks, counts, the api body, the backend parameter and the signatures."""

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

from jqmc._marks import api, debug, production


def _toy_unmarked(x):  # (d): no mark
    return x


@api(quantity="toy_bad_d", backends=("xla",))
def toy_bad_d(x, n=1, *, backend):
    """Toy api with a body."""
    return x  # (d): the api's body is not empty


@production(quantity="toy_bad_d", backend="xla", zones=("ao_eval",))
def _toy_bad_d_xla(x, n=1):
    return x * n


@production(quantity="toy_bad_d", backend="rust", zones=("ao_eval",))
def _toy_bad_d_rust(x, n=1):  # (d): a backend the api does not name
    return x * n


@debug(quantity="toy_bad_d", zones=("ao_eval",))
def _toy_bad_d_debug(x, n=1):
    return x * n


@api(quantity="toy_bad_d_pair", backends=("xla", "rust"))
def toy_bad_d_pair(x, *, backend):
    """Toy api naming both backends, with no Rust production."""


@production(quantity="toy_bad_d_pair", backend="xla", zones=("ao_eval",))
def _toy_bad_d_pair_xla(x, y=0):  # (d): a signature that differs from the api's
    return x + y


@debug(quantity="toy_bad_d_pair", zones=("ao_eval",))
def _toy_bad_d_pair_debug(x):  # the missing Rust production of toy_bad_d_pair is a (d) finding of the api
    return x


@debug(quantity="toy_bad_d_orphan", zones=("ao_eval",))
def _toy_bad_d_orphan_debug(x):  # (d): a quantity with no api
    return x


@api(quantity="toy_bad_d_nokw", backends=("xla",))
def toy_bad_d_nokw(x):  # (d): no backend parameter
    """Toy api."""


@production(quantity="toy_bad_d_nokw", backend="xla", zones=("ao_eval",))
def _toy_bad_d_nokw_xla(x):
    return x


@debug(quantity="toy_bad_d_nokw", zones=("ao_eval",))
def _toy_bad_d_nokw_debug(x):
    return x


@api(quantity="toy_bad_d_default", backends=("xla",))
def toy_bad_d_default(x, *, backend="xla"):  # (d): backend has a default
    """Toy api."""


@production(quantity="toy_bad_d_default", backend="xla", zones=("ao_eval",))
def _toy_bad_d_default_xla(x):
    return x


@debug(quantity="toy_bad_d_default", zones=("ao_eval",))
def _toy_bad_d_default_debug(x):
    return x


@api(quantity="toy_bad_d_positional", backends=("xla",))
def toy_bad_d_positional(x, backend):  # (d): backend is positional
    """Toy api."""


@production(quantity="toy_bad_d_positional", backend="xla", zones=("ao_eval",))
def _toy_bad_d_positional_xla(x):
    return x


@debug(quantity="toy_bad_d_positional", zones=("ao_eval",))
def _toy_bad_d_positional_debug(x):
    return x
