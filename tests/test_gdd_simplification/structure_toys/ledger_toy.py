"""Toy module of the ledger comparator and of the registry rules of the validator.

Every production has a debug and (XLA) a mixed-vs-full row in
:mod:`.ledger_rows`; the numbers are chosen so that each difference is known.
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

import cmath

import numpy as np

from jqmc._marks import Jvp, api, debug, production, support
from jqmc._precision import get_dtype_np

# --- ledger_value: an api with an XLA and a Rust production, two debugs and a support ---


@api(quantity="ledger_value", backends=("xla", "rust"))
def ledger_value(x, *, backend):
    """Return ``3 x``."""


@production(quantity="ledger_value", backend="xla", zones=("ao_eval",))
def _ledger_value_xla(x):
    return np.asarray(x, dtype=get_dtype_np("ao_eval")) * 3


@production(quantity="ledger_value", backend="rust", zones=("ao_eval",))
def _ledger_value_rust(x):
    return np.asarray(x, dtype=np.float64) * 3


@debug(quantity="ledger_value", zones=("ao_eval",))
def _ledger_value_debug(x):
    return np.asarray(x, dtype=np.float64) * 3


@debug(quantity="ledger_value", zones=("ao_eval",))
def _ledger_value_scaled_debug(x):
    # 3 x (1 + 2**-50): for x in {1, 2} every product is exact, so it differs from the first debug by 3 x 2**-50.
    return np.asarray(x, dtype=np.float64) * 3 * (1 + 2.0**-50)


@support(quantity="ledger_value")
def _ledger_value_helper(x):
    return x


# Another name of a debug, and a function with no mark (negative cases of the registry rules).
ledger_value_alias = _ledger_value_debug


def _ledger_unmarked(x):
    return x


# --- ledger_det: a production in an fp64 zone (exact in mixed) ---


@production(quantity="ledger_det", backend="xla", zones=("det_eval",))
def _ledger_det_xla(m):
    m = np.asarray(m, dtype=get_dtype_np("det_eval"))
    return m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]


@debug(quantity="ledger_det", zones=("det_eval",))
def _ledger_det_debug(m):
    m = np.asarray(m, dtype=np.float64)
    return m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]


# --- ledger_leaky: declares only an fp64 zone but rounds through the fp32 AO zone in mixed ---


@production(quantity="ledger_leaky", backend="xla", zones=("det_eval",))
def _ledger_leaky_xla(x):
    return np.asarray(np.asarray(x, dtype=get_dtype_np("ao_eval")), dtype=np.float64) * 2


@debug(quantity="ledger_leaky", zones=("det_eval",))
def _ledger_leaky_debug(x):
    return np.asarray(x, dtype=np.float64) * 2


# --- ledger_chain: a host fp64 run of steps, split into segments (history: restart) ---
# Each segment sums its steps and adds that sum to the carried total, so a split run equals the
# uninterrupted run exactly only when no rounding depends on the split.


@production(quantity="ledger_chain", backend="xla", zones=("host_fp64",))
def _ledger_chain_xla(values, segment):
    total = 0.0
    for start in range(0, len(values), segment):
        part = 0.0
        for value in values[start : start + segment]:
            part += value
        total += part
    return {"total": np.float64(total), "count": np.int64(len(values))}


@debug(quantity="ledger_chain", zones=("host_fp64",))
def _ledger_chain_debug(values, segment):
    total = 0.0
    for value in values:
        total += value
    return {"total": np.float64(total), "count": np.int64(len(values))}


# --- ledger_wave, ledger_log_wave: a plane wave and its logarithm (Bloch phase, conjugation) ---


@production(quantity="ledger_wave", backend="xla", zones=("ao_bloch_eval",))
def _ledger_wave_xla(r, k):
    return np.exp(1j * np.dot(np.asarray(k), np.asarray(r)))


@debug(quantity="ledger_wave", zones=("ao_bloch_eval",))
def _ledger_wave_debug(r, k):
    return np.complex128(cmath.exp(1j * sum(a * b for a, b in zip(k, r))))


@production(quantity="ledger_log_wave", backend="xla", zones=("ao_bloch_eval",))
def _ledger_log_wave_xla(r, k):
    return np.complex128(1j * np.dot(np.asarray(k), np.asarray(r)))


@debug(quantity="ledger_log_wave", zones=("ao_bloch_eval",))
def _ledger_log_wave_debug(r, k):
    return np.complex128(1j * sum(a * b for a, b in zip(k, r)))


# --- ledger_square: an elementwise square (output permutation) ---


@production(quantity="ledger_square", backend="xla", zones=("ao_eval",))
def _ledger_square_xla(x):
    return np.asarray(x, dtype=np.float64) ** 2


@debug(quantity="ledger_square", zones=("ao_eval",))
def _ledger_square_debug(x):
    return np.asarray([v * v for v in x], dtype=np.float64)


# --- ledger_pair: an output of two leaves (pole order per leaf) ---


@production(quantity="ledger_pair", backend="xla", zones=("det_eval",))
def _ledger_pair_xla(x):
    x = np.asarray(x, dtype=np.float64)
    return (x, 2 * x)


@debug(quantity="ledger_pair", zones=("det_eval",))
def _ledger_pair_debug(x):
    x = np.asarray(x, dtype=np.float64)
    return (x, x + x)


# --- ledger_cube: a production with a derivative rule ---


def _ledger_cube_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return _ledger_cube_xla(x), 3.0 * x * x * dx


@production(quantity="ledger_cube", backend="xla", zones=("det_eval",), jvp=Jvp(_ledger_cube_jvp))
def _ledger_cube_xla(x):
    return x * x * x


@debug(quantity="ledger_cube", zones=("det_eval",))
def _ledger_cube_debug(x):
    return x**3
