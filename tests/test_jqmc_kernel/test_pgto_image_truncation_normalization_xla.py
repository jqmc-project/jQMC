"""XLA rows moved from ``tests/test_rs_kernel/test_pgto_image_truncation_normalization.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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

from jqmc._setting import AO_IMAGE_TRUNCATION_ATOL
from jqmc.atomic_orbital import AOs_cart_gto_data
from jqmc.atomic_orbital import AOs_cart_pgto_data
from jqmc.atomic_orbital import AOs_sphe_gto_data
from jqmc.atomic_orbital import AOs_sphe_pgto_data
from jqmc.atomic_orbital import _compute_AOs_debug
from tests.test_jqmc_kernel._noncubic_oracles import _gaussian_cutoff
from jqmc.atomic_orbital import compute_AOs
from jqmc._precision import get_tolerance
import itertools
import jax.numpy as jnp
from tests.test_jqmc_kernel._noncubic_oracles import lattice_images_within
import numpy as np
from tests.test_rs_kernel.test_pgto_image_truncation_normalization import (
    _CASES,
    _CONTRACTED_ATOM,
    _CONTRACTED_COEFFICIENTS,
    _CONTRACTED_EDGE,
    _CONTRACTED_ELECTRON_Z_GAP,
    _CONTRACTED_EXPONENTS,
    _CONTRACTED_IMAGE,
    _POINTS_PER_IMAGE,
    _POINT_SPREAD,
    _analytic_sphe_d0_contraction,
    _kept_images,
    _shell_fields,
    _structure,
    _unit_norm_contraction,
)

import pytest

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("case", list(_CASES))
def test_pgto_dropped_images_stay_below_truncation_tolerance_for_tight_normalised_shells(case):
    """Every dropped periodic image of a tight normalised d/f shell is below AO_IMAGE_TRUNCATION_ATOL."""
    kind, l, exponent, coefficient, edge, frac, element = _CASES[case]
    cell = edge * np.eye(3, dtype=np.float64)
    position = np.asarray(frac, dtype=np.float64) @ cell
    fields = _shell_fields(kind, l, exponent, coefficient)
    if kind == "sphe":
        leaf = AOs_sphe_pgto_data.build(structure_data=_structure(position, cell, element), **fields)
        molecular = AOs_sphe_gto_data._from_full_basis(structure_data=_structure(position, None, element), **fields)
    else:
        leaf = AOs_cart_pgto_data.build(structure_data=_structure(position, cell, element), **fields)
        molecular = AOs_cart_gto_data._from_full_basis(structure_data=_structure(position, None, element), **fields)
    kept = _kept_images(leaf)
    assert all(images == kept[0] for images in kept), "the angular components of one shell must share an image set"
    kept_set = kept[0]

    # Home-cell points closest to every image in a box beyond the shell's reach,
    # plus seeded points around them, all inside the home cell [0, edge)^3.
    radius = _gaussian_cutoff(exponent, l)
    half = int(np.ceil(radius / edge)) + 1
    upper = edge * (1.0 - np.finfo(np.float64).eps)
    rng = np.random.default_rng(20261015)
    dropped, dropped_points, points = [], [], []
    for n in itertools.product(range(-half, half + 1), repeat=3):
        closest = np.clip(position + np.asarray(n, dtype=np.float64) * edge, 0.0, upper)
        near = np.clip(closest + _POINT_SPREAD * rng.normal(size=(_POINTS_PER_IMAGE, 3)), 0.0, upper)
        block = np.vstack([closest[None, :], near])
        points.append(block)
        if tuple(n) not in kept_set:
            dropped.append(n)
            dropped_points.append(block)
    assert dropped, f"{case}: no image is dropped, so the truncation is not exercised"
    points = np.unique(np.vstack(points), axis=0)

    # (1) Each dropped image, evaluated on its own with the open-boundary kernel.
    worst = 0.0
    for n, block in zip(dropped, dropped_points, strict=True):
        shifted = block - np.asarray(n, dtype=np.float64) * edge
        values = np.asarray(compute_AOs(aos_data=molecular, r_carts=jnp.asarray(shifted)), dtype=np.float64)
        worst = max(worst, float(np.max(np.abs(values))))
    assert worst <= AO_IMAGE_TRUNCATION_ATOL, (
        f"{case}: a dropped periodic image contributes {worst:.3e} to an AO value in the home cell, "
        f"above AO_IMAGE_TRUNCATION_ATOL = {AO_IMAGE_TRUNCATION_ATOL:.1e}"
    )

    # (2) XLA periodic AO values against the brute-force lattice sum.
    images = lattice_images_within(cell, points - position[None, :], radius)
    shifts = images.astype(np.float64) @ cell
    image_points = (points[None, :, :] - shifts[:, None, :]).reshape(-1, 3)
    per_image = np.asarray(compute_AOs(aos_data=molecular, r_carts=jnp.asarray(image_points)))
    brute = per_image.reshape(per_image.shape[0], len(images), len(points)).sum(axis=1)
    ao_atol, ao_rtol = get_tolerance("ao_eval", "strict")
    atol = AO_IMAGE_TRUNCATION_ATOL + ao_atol
    xla = np.asarray(compute_AOs(aos_data=leaf, r_carts=jnp.asarray(points)))
    for label, got in (("XLA", xla),):
        assert got.shape == brute.shape
        np.testing.assert_allclose(
            got, brute, atol=atol, rtol=ao_rtol, err_msg=f"{case}: {label} periodic AO values vs the brute-force image sum"
        )


@pytest.mark.light
def test_pgto_contracted_shell_keeps_image_whose_primitive_sum_exceeds_truncation_tolerance():
    """A contracted shell keeps an image whose summed primitives exceed AO_IMAGE_TRUNCATION_ATOL.

    Each primitive of image (0, 0, 1) is below the tolerance at the electron but
    the contracted AO value is about 1.5 AO_IMAGE_TRUNCATION_ATOL, so the image may
    be dropped only if the per-primitive share ignores the number of primitives
    of the AO. The leaf must keep that image, and XLA ``compute_AOs`` of the leaf,
    and ``_compute_AOs_debug`` of the leaf (which enumerates its own images with
    ``_with_periodic_image_expansion_debug``), must equal the analytic
    lattice sum of the contracted AO (images within two cells) within the ao_eval
    strict relative tolerance.
    """
    l = 2
    components = list(range(-l, l + 1))
    n_ao = len(components)
    n_prim = len(_CONTRACTED_EXPONENTS)
    fields = dict(
        nucleus_index=(0,) * n_ao,
        num_ao=n_ao,
        num_ao_prim=n_ao * n_prim,
        orbital_indices=tuple(ao for ao in range(n_ao) for _ in range(n_prim)),
        exponents=np.tile(np.asarray(_CONTRACTED_EXPONENTS, dtype=np.float64), n_ao),
        coefficients=np.tile(np.asarray(_CONTRACTED_COEFFICIENTS, dtype=np.float64), n_ao),
        angular_momentums=(l,) * n_ao,
        magnetic_quantum_numbers=tuple(components),
    )
    cell = _CONTRACTED_EDGE * np.eye(3, dtype=np.float64)
    position = np.asarray(_CONTRACTED_ATOM, dtype=np.float64)
    structure = _structure(position, cell, (8, "O"))
    leaf = AOs_sphe_pgto_data.build(structure_data=structure, **fields)
    m0 = components.index(0)

    electron = np.array([[_CONTRACTED_ATOM[0], _CONTRACTED_ATOM[1], _CONTRACTED_EDGE - _CONTRACTED_ELECTRON_Z_GAP]])
    image_displacement = electron[0] - position - np.asarray(_CONTRACTED_IMAGE, dtype=np.float64) * _CONTRACTED_EDGE
    image_value = _analytic_sphe_d0_contraction(image_displacement)
    unit = _unit_norm_contraction(_CONTRACTED_EXPONENTS, _CONTRACTED_COEFFICIENTS)
    primitive_values = [
        _analytic_sphe_d0_contraction(image_displacement, (alpha,), (coefficient,), normalize=False)
        for alpha, coefficient in zip(_CONTRACTED_EXPONENTS, unit, strict=True)
    ]
    # Non-vacuity of the witness: every primitive alone is below the tolerance,
    # the contracted AO value of the image is above it.
    assert all(abs(value) < AO_IMAGE_TRUNCATION_ATOL for value in primitive_values), primitive_values
    assert abs(image_value) > AO_IMAGE_TRUNCATION_ATOL, image_value

    kept = _kept_images(leaf)
    assert _CONTRACTED_IMAGE in kept[m0], (
        f"image {_CONTRACTED_IMAGE} contributes {image_value:.6e} > AO_IMAGE_TRUNCATION_ATOL = "
        f"{AO_IMAGE_TRUNCATION_ATOL:.1e} to the contracted m=0 AO but the leaf drops it"
    )

    reference = sum(
        _analytic_sphe_d0_contraction(electron[0] - position - np.asarray(n, dtype=np.float64) * _CONTRACTED_EDGE)
        for n in itertools.product(range(-2, 3), repeat=3)
    )
    _, ao_rtol = get_tolerance("ao_eval", "strict")
    xla = np.asarray(compute_AOs(aos_data=leaf, r_carts=jnp.asarray(electron)), dtype=np.float64)
    # The debug selects its images with the helper-free _debug image-expansion
    # oracle and its own inlined contraction-aware bound; it is checked against the
    # same reference, on the production's input.
    debug = np.asarray(_compute_AOs_debug(aos_data=leaf, r_carts=electron), dtype=np.float64)
    for label, got in (("XLA", xla), ("_debug oracle", debug)):
        assert got.shape == (n_ao, 1)
        relative_error = abs(float(got[m0, 0]) - reference) / abs(reference)
        assert relative_error <= ao_rtol, (
            f"{label} contracted m=0 AO {float(got[m0, 0]):.6e} vs analytic lattice sum {reference:.6e}: "
            f"relative error {relative_error:.3e} > ao_eval strict rtol {ao_rtol:.1e}"
        )
