"""Plane-wave orbitals contracted over chunks of basis rows equal the dense contraction."""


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

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc import _setting
from jqmc._precision import get_tolerance, get_tolerance_min
from jqmc.atomic_orbital import (
    AOs_plane_wave_complex_data,
    AOs_plane_wave_data,
    build_AOs_sphe_pgto_complex_data,
    compute_AOs,
    compute_AOs_grad,
    compute_AOs_laplacian,
    compute_AOs_value_grad_lap,
)
from jqmc.molecular_orbital import (
    MOs_data,
    compute_MOs,
    compute_MOs_grad,
    compute_MOs_laplacian,
    compute_MOs_value_grad_lap,
)
from jqmc.orbital_tiling import (
    OrbitalKBlock_data,
    TiledOrbitalSet_data,
    compute_tiled_orbitals,
    compute_tiled_orbitals_grad,
    compute_tiled_orbitals_laplacian,
    compute_tiled_orbitals_value_grad_lap,
    tiling_k_points,
)
from jqmc.structure import Structure_data

pytestmark = [pytest.mark.without_chdir]

_K = (0.25, -0.1, 0.4)
# Every Miller triple in [-2, 2]^3: 125 rows, i.e. 8 chunks of the 16-row
# occupancy floor that a one-byte budget selects.
_MILLERS = np.asarray(list(itertools.product(range(-2, 3), repeat=3)), dtype=np.float64)
_ONE_CHUNK_BUDGET = 1 << 60
_FLOOR_BUDGET = 1

_MO_APIS = (
    ("value", compute_MOs, lambda aos, r: (compute_AOs(aos, r),), ("mo_eval",)),
    ("grad", compute_MOs_grad, compute_AOs_grad, ("mo_grad",) * 3),
    ("lap", compute_MOs_laplacian, lambda aos, r: (compute_AOs_laplacian(aos, r),), ("mo_lap",)),
    ("vgl", compute_MOs_value_grad_lap, compute_AOs_value_grad_lap, ("mo_eval",) + ("mo_grad",) * 3 + ("mo_lap",)),
)
_TILED_APIS = (
    ("value", compute_tiled_orbitals, ("tiling_eval",)),
    ("grad", compute_tiled_orbitals_grad, ("tiling_grad",) * 3),
    ("lap", compute_tiled_orbitals_laplacian, ("tiling_lap",)),
    ("vgl", compute_tiled_orbitals_value_grad_lap, ("tiling_eval",) + ("tiling_grad",) * 3 + ("tiling_lap",)),
)


def _structure() -> Structure_data:
    return Structure_data.build(
        positions=np.array([[0.3, 0.4, 0.5]]),
        pbc_flag=True,
        vec_a=(4.0, 0.0, 0.0),
        vec_b=(0.3, 4.5, 0.0),
        vec_c=(0.1, 0.2, 5.0),
        atomic_numbers=(1,),
        element_symbols=("H",),
        atomic_labels=("H1",),
    )


def _mos(kind: str) -> MOs_data:
    """Three MOs on a complex PW leaf, a real Gamma PW leaf, or a complex pGTO + PW composite."""
    structure = _structure()
    rng = np.random.default_rng(1210)
    if kind == "real":
        half = _MILLERS[[tuple(m) > (0, 0, 0) for m in _MILLERS]]
        g = np.concatenate([np.zeros((1, 3)), half, half]) @ structure.recip_cell
        is_sin = np.concatenate([np.zeros(1 + len(half)), np.ones(len(half))])
        aos = AOs_plane_wave_data.build(structure, g, is_sin)
        return MOs_data(num_mo=3, aos_data=aos, mo_coefficients=rng.standard_normal((3, aos.num_ao)))
    aos = AOs_plane_wave_complex_data.build(structure, _MILLERS @ structure.recip_cell, k_point=_K)
    if kind == "composite":
        pgto = build_AOs_sphe_pgto_complex_data(
            structure,
            k_point=_K,
            nucleus_index=(0,),
            num_ao=1,
            num_ao_prim=1,
            orbital_indices=(0,),
            exponents=np.array([0.8]),
            coefficients=np.array([1.0]),
            angular_momentums=(0,),
            magnetic_quantum_numbers=(0,),
        )
        aos = pgto + aos
    coefficients = rng.standard_normal((3, aos.num_ao)) + 1j * rng.standard_normal((3, aos.num_ao))
    return MOs_data(num_mo=3, aos_data=aos, mo_coefficients=coefficients)


def _tiled() -> TiledOrbitalSet_data:
    """Two complex-PW k blocks of a 2x1x1 tiling, each with 125 rows and one or two orbitals."""
    primitive = _structure()
    matrix = ((2, 0, 0), (0, 1, 0), (0, 0, 1))
    twist = (0.17, -0.23, 0.31)
    rng = np.random.default_rng(1211)
    blocks = []
    for i, k in enumerate(tiling_k_points(matrix, twist)):
        basis = AOs_plane_wave_complex_data.build(primitive, _MILLERS @ primitive.recip_cell, k_point=tuple(k))
        raw = rng.normal(size=(basis.num_ao, i + 1)) + 1j * rng.normal(size=(basis.num_ao, i + 1))
        q, _ = np.linalg.qr(raw)
        coefficients = q.T / np.sqrt(abs(np.linalg.det(primitive.cell)))
        blocks.append(
            OrbitalKBlock_data.build(backend=basis, coefficients=coefficients, source_band_indices=tuple(range(i + 1)))
        )
    return TiledOrbitalSet_data.build(blocks=blocks[::-1], tiling_matrix=matrix, supertwist=twist)


def _points() -> np.ndarray:
    # Outside the home cell too: the complex PW carries the unwrapped Bloch phase.
    return np.random.default_rng(7).uniform(-3.0, 9.0, size=(6, 3))


def _at_budget(monkeypatch: pytest.MonkeyPatch, budget: int, api, *args) -> tuple[list[np.ndarray], str]:
    """Outputs of ``api(*args)`` and its jaxpr text with the plane-wave row budget set to ``budget``."""
    jax.clear_caches()
    monkeypatch.setattr(_setting, "MO_PLANE_WAVE_ROW_BUDGET_BYTES", budget)
    out = api(*args)
    jaxpr = str(jax.make_jaxpr(api)(*args))
    jax.clear_caches()
    return [np.asarray(o) for o in (out if isinstance(out, tuple) else (out,))], jaxpr


def _assert_close(actual: list[np.ndarray], expected: list[np.ndarray], zones: tuple[str, ...]) -> None:
    assert len(actual) == len(expected) == len(zones)
    for got, ref, zone in zip(actual, expected, zones, strict=True):
        atol, rtol = get_tolerance(zone, "strict")
        assert np.all(np.isfinite(got)), f"non-finite {zone} output"
        assert np.max(np.abs(ref)) > 1.0, f"vacuous {zone} reference"
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("kind", ["complex", "real", "composite"])
@pytest.mark.parametrize("route", [api[0] for api in _MO_APIS])
def test_row_streamed_mos_match_dense_contraction(monkeypatch, kind, route):
    """MO values, gradients, Laplacians and the fused triple equal ``C @ AO`` when streamed over PW rows.

    Input: three seeded MOs on a 125-row complex PW leaf at k = (0.25, -0.1, 0.4),
    a 125-row real Gamma cos/sin leaf, and a complex pGTO + complex PW composite, on
    a triclinic cell, at six points inside and outside the home cell. With a
    one-byte row budget the PW rows are reduced in 8 chunks (the jaxpr holds a
    scan); with an unbounded budget they are one chunk. Both must equal the dense
    contraction of the whole AO output, in each output's MO zone at the strict
    level (the AO values are the same; only the order of the row sum changes).
    """
    _, api, ao_api, zones = next(a for a in _MO_APIS if a[0] == route)
    mos = _mos(kind)
    r = _points()
    coefficients = np.asarray(mos.mo_coefficients)
    dense = [coefficients @ np.asarray(ao) for ao in ao_api(mos.aos_data, r)]
    streamed, streamed_jaxpr = _at_budget(monkeypatch, _FLOOR_BUDGET, api, mos, r)
    one_chunk, one_chunk_jaxpr = _at_budget(monkeypatch, _ONE_CHUNK_BUDGET, api, mos, r)
    assert "scan" in streamed_jaxpr, "the floor budget did not stream the plane-wave rows"
    assert "scan" not in one_chunk_jaxpr, "the unbounded budget streamed the plane-wave rows"
    _assert_close(streamed, dense, zones)
    _assert_close(one_chunk, dense, zones)


@pytest.mark.light
@pytest.mark.parametrize("route", [api[0] for api in _TILED_APIS])
def test_row_streamed_tiled_pw_blocks_match_one_chunk(monkeypatch, route):
    """Tiled complex-PW k blocks give the same final orbitals streamed over rows as in one chunk.

    Input: a 2x1x1 tiling of the triclinic cell with two 125-row complex PW
    blocks (one and two orbitals, seeded orthonormal local C). The one-byte
    budget streams each block in 8 chunks; the unbounded budget is the
    single-chunk contraction of the whole block. All four APIs must agree in
    their tiling zones at the strict level.
    """
    _, api, zones = next(a for a in _TILED_APIS if a[0] == route)
    orbitals = _tiled()
    r = _points()
    streamed, streamed_jaxpr = _at_budget(monkeypatch, _FLOOR_BUDGET, api, orbitals, r)
    one_chunk, _ = _at_budget(monkeypatch, _ONE_CHUNK_BUDGET, api, orbitals, r)
    assert "scan" in streamed_jaxpr, "the floor budget did not stream the plane-wave rows"
    for got, ref, zone in zip(streamed, one_chunk, zones, strict=True):
        atol, rtol = get_tolerance(zone, "strict")
        assert np.max(np.abs(ref)) > 0.1, f"vacuous {zone} reference"
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_row_streamed_mo_reverse_mode_matches_one_chunk(monkeypatch, kind):
    """Reverse-mode derivatives through the row-streamed MO contraction equal the single-chunk ones.

    Input: the complex and real PW MO sets of the forward test. The scalar is
    sum |MO|^2 at the six points; its gradient with respect to the MO
    coefficients and to the coordinates is taken with the one-byte (8 chunks,
    rematerialised) and the unbounded (one chunk) row budget, and must agree at
    the strict level of the (ao_eval, mo_eval) zone pair: the coordinate
    cotangent sums over the PW rows inside the AO phase, which the real leaf
    forms in ao_eval (fp32 in mixed precision), so chunking reorders an ao_eval sum.
    """
    mos = _mos(kind)
    r = jnp.asarray(_points())

    def objective(coefficients: jax.Array, points: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(compute_MOs(mos.replace(mo_coefficients=coefficients), points)) ** 2)

    gradient = jax.grad(objective, argnums=(0, 1))
    coefficients = jnp.asarray(mos.mo_coefficients)
    streamed, streamed_jaxpr = _at_budget(monkeypatch, _FLOOR_BUDGET, gradient, coefficients, r)
    one_chunk, _ = _at_budget(monkeypatch, _ONE_CHUNK_BUDGET, gradient, coefficients, r)
    assert "scan" in streamed_jaxpr, "the floor budget did not stream the plane-wave rows"
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval"), "strict")
    for got, ref in zip(streamed, one_chunk, strict=True):
        assert np.max(np.abs(ref)) > 1.0, "vacuous reverse-mode reference"
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)
