"""Small geminal determinants (n <= 3) agree with the exact determinant of the same fp64 matrix.

The determinant and the whole-determinant ratio of an n x n geminal with
n <= 3 are evaluated by an LU factorization with partial pivoting, as for
every larger n. They are compared with the exact rational determinant of the
same fp64 matrix (Gaussian elimination over ``fractions.Fraction``, for real
and complex entries). The derivative of the small-n determinant (its cofactor
rule) is compared with an exact rational central difference, at regular and
at exactly singular matrices.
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

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc.determinant import (
    _det_small_lu,
    compute_det_geminal_all_elements,
    compute_det_ratio_geminal_all_elements,
    compute_geminal_all_elements,
)
from jqmc.trexio_wrapper import read_trexio_file
from tests.test_jqmc_kernel.test_mo_orthonormal_routes import _TREXIO_DIR, _configurations

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

# Relative error allowed against the exact determinant of the same fp64
# matrix. A backward-stable determinant errs by about eps * cond(G); over the
# fixture configurations below cond(G) <= 5.3e5, so eps * cond(G) <= 1.2e-10.
_RTOL_EXACT = 1.0e-10

# Relative error allowed for the derivative against the exact central
# difference. It is checked on matrices with singular values (1, 0.8, 0.6),
# whose cofactors carry no cancellation, so their rounding stays at a few eps.
_RTOL_EXACT_DERIVATIVE = 1.0e-13


def _to_exact(z):
    return (Fraction(float(np.real(z))), Fraction(float(np.imag(z))))


def _mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _exact_det_rows(rows):
    """Exact determinant of rows of complex rationals ``(re, im)`` (Gaussian elimination)."""
    n = len(rows)
    rows = [list(row) for row in rows]
    det = (Fraction(1), Fraction(0))
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k] != (0, 0)), None)
        if pivot is None:
            return (Fraction(0), Fraction(0))
        if pivot != k:
            rows[k], rows[pivot] = rows[pivot], rows[k]
            det = (-det[0], -det[1])
        p = rows[k][k]
        det = _mul(det, p)
        norm = p[0] * p[0] + p[1] * p[1]
        inverse = (p[0] / norm, -p[1] / norm)
        for i in range(k + 1, n):
            factor = _mul(rows[i][k], inverse)
            for j in range(k, n):
                f = _mul(factor, rows[k][j])
                rows[i][j] = (rows[i][j][0] - f[0], rows[i][j][1] - f[1])
    return det


def _exact_det(matrix):
    """Exact determinant of the fp64 entries of ``matrix``."""
    return _exact_det_rows([[_to_exact(z) for z in row] for row in np.asarray(matrix)])


def _complex(exact):
    return complex(float(exact[0]), float(exact[1]))


def _exact_ratio(new, old):
    norm = old[0] * old[0] + old[1] * old[1]
    return _complex(_mul(new, (old[0] / norm, -old[1] / norm)))


def _relative_error(value, exact):
    return abs(complex(value) - exact) / abs(exact)


@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="Seeded configurations of the MO-route fixtures, among them the ill-conditioned 3x3 Li_pbc geminals.",
)
@pytest.mark.parametrize(
    "name",
    [
        "H4_pbc_ae_cart.h5",
        "H4_pbc_ae_k025_cart.h5",
        "Li_ae_ccpvdz_cart.h5",
        "Li_pbc_ae_ccpvdz_sphe.h5",
        "Li_pbc_ae_ccpvdz_cart.h5",
    ],
)
def test_small_geminal_determinant_and_ratio_match_the_exact_determinant(name):
    """det G and det G' / det G of 2x2 and 3x3 geminals equal the exact values of the same fp64 G."""
    structure, _, _, _, geminal, _ = read_trexio_file(str(_TREXIO_DIR / name), store_tuple=True)
    assert geminal.num_electron_up in (2, 3)
    configurations = _configurations(structure, geminal, 5)
    exact = [_exact_det(compute_geminal_all_elements(geminal, up, dn)) for up, dn in configurations]
    for (up, dn), reference in zip(configurations, exact, strict=True):
        assert _relative_error(compute_det_geminal_all_elements(geminal, up, dn), _complex(reference)) <= _RTOL_EXACT
    up_0, dn_0 = configurations[0]
    for (up, dn), reference in zip(configurations[1:], exact[1:], strict=True):
        ratio = compute_det_ratio_geminal_all_elements(geminal, up_0, dn_0, up, dn)
        assert _relative_error(ratio, _exact_ratio(reference, exact[0])) <= _RTOL_EXACT


def _haar(rng, n, dtype):
    z = rng.normal(size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        z = z + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _matrix_and_direction(n, dtype, kind):
    """A fixed n x n matrix and a direction D.

    ``ill_conditioned``: singular values 0.7 * (1, 1e-4, 1e-4)[:n], on which a closed-form 3x3
    cofactor rule loses accuracy. ``well_conditioned``: singular values (1, 0.8, 0.6)[:n].
    ``zero_column`` (a zero first pivot, an orbital node) and ``repeated_row`` (two equal
    rows, coincident electrons): the well-conditioned matrix made exactly singular.
    """
    rng = np.random.default_rng(17 + n)
    spectrum = 0.7 * np.array([1.0, 1.0e-4, 1.0e-4]) if kind == "ill_conditioned" else np.array([1.0, 0.8, 0.6])
    matrix = (_haar(rng, n, dtype) * spectrum[:n]) @ _haar(rng, n, dtype).conj().T
    if kind == "zero_column":
        matrix[:, 0] = 0.0
    elif kind == "repeated_row":
        matrix[n - 1] = matrix[0]
    direction = rng.normal(size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        direction = direction + 1j * rng.normal(size=(n, n))
    return np.asarray(matrix, dtype=dtype), np.asarray(direction, dtype=dtype)


def _exact_derivative(matrix, direction):
    """d det(A + t D) / dt at t = 0 by an exact central difference (a cubic in t: error h^2 |D|^3, h = 2^-80)."""
    h = Fraction(1, 2**80)
    a = [[_to_exact(z) for z in row] for row in matrix]
    d = [[_to_exact(z) for z in row] for row in direction]

    def det_at(t):
        return _exact_det_rows(
            [[(x[0] + t * y[0], x[1] + t * y[1]) for x, y in zip(ra, rd, strict=True)] for ra, rd in zip(a, d, strict=True)]
        )

    plus, minus = det_at(h), det_at(-h)
    return complex(float((plus[0] - minus[0]) / (2 * h)), float((plus[1] - minus[1]) / (2 * h)))


# Two equal rows are eliminated exactly in real arithmetic only: a complex
# quotient x / x need not round to 1.
@pytest.mark.parametrize(
    ("n", "kind", "dtype"),
    [
        (2, "ill_conditioned", "float64"),
        (3, "ill_conditioned", "float64"),
        (1, "well_conditioned", "float64"),
        (2, "well_conditioned", "float64"),
        (3, "well_conditioned", "float64"),
        (1, "zero_column", "float64"),
        (2, "zero_column", "float64"),
        (3, "zero_column", "float64"),
        (2, "ill_conditioned", "complex128"),
        (3, "ill_conditioned", "complex128"),
        (1, "well_conditioned", "complex128"),
        (2, "well_conditioned", "complex128"),
        (3, "well_conditioned", "complex128"),
        (1, "zero_column", "complex128"),
        (2, "zero_column", "complex128"),
        (3, "zero_column", "complex128"),
        (2, "repeated_row", "float64"),
        (3, "repeated_row", "float64"),
    ],
)
def test_small_lu_determinant_value_and_derivative_match_exact_arithmetic(n, kind, dtype):
    """The small-n LU determinant: the exact value, an exact zero at a singular matrix, the exact derivative."""
    dtype = np.dtype(dtype)
    matrix, direction = _matrix_and_direction(n, dtype, kind)
    value, tangent = jax.jvp(_det_small_lu, (jnp.asarray(matrix),), (jnp.asarray(direction),))
    if kind in ("zero_column", "repeated_row"):
        assert complex(value) == 0.0
    else:
        assert _relative_error(value, _complex(_exact_det(matrix))) <= _RTOL_EXACT
    if kind != "ill_conditioned":
        _, pullback = jax.vjp(_det_small_lu, jnp.asarray(matrix))
        (cotangent,) = pullback(jnp.ones((), dtype=dtype))
        derivative = _exact_derivative(matrix, direction)
        assert _relative_error(tangent, derivative) <= _RTOL_EXACT_DERIVATIVE
        assert _relative_error(np.sum(np.asarray(cotangent) * direction), derivative) <= _RTOL_EXACT_DERIVATIVE
