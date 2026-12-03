"""XLA rows moved from ``tests/test_rs_kernel/test_sphe_norm_fp32_range.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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

from __future__ import annotations


from jqmc._precision import get_tolerance
from jqmc.atomic_orbital import compute_AOs
from jqmc.derivatives.basis import _value_general_leaf
import jax.numpy as jnp
import numpy as np
import pytest
from tests.test_rs_kernel.test_sphe_norm_fp32_range import (
    _CASES,
    _FD_REL_STEP,
    _build,
    _points,
    _reference,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("leaf", ["molecular", "periodic", "complex"])
@pytest.mark.parametrize("case", list(_CASES))
def test_spherical_basis_parameter_sensitivity_keeps_fp32_range(case, leaf):
    """The spherical basis-parameter sensitivities d AO/d a and d AO/d c stay finite and match the closed form.

    The value-block basis sensitivity ``_value_general_leaf`` (the determinant and J3 O_k
    basis-exponent / coefficient leaf; in mixed it uses ``_sphe_value_adjoint_fields``) is
    evaluated with a unit AO cotangent for one m = 0 spherical primitive on a molecular,
    periodic or complex-Bloch leaf, at each point separately. ``d AO/d a`` must equal the
    central finite difference of the lgamma closed form in ``a``, within the strict ao_eval
    tolerance of the active mode. Every AO has unit norm, so the AO of this one-primitive
    shell does not depend on its coefficient: ``d AO/d c`` is zero, and finite only when the
    primitive cotangent it is formed from is finite.
    An N_n assembled from float32 pieces makes both ``inf`` in mixed, although the forward AO
    value is finite.
    """
    l_ang, a = _CASES[case]
    aos, centre = _build(leaf, l_ang, a)
    points = _points(l_ang, a, centre)
    h = _FD_REL_STEP * a
    expected_da = (_reference(leaf, l_ang, a + h, points, centre) - _reference(leaf, l_ang, a - h, points, centre)) / (2.0 * h)
    expected_dc = np.zeros(len(points))

    atol, rtol = get_tolerance("ao_eval", "strict")
    # d AO/d a is O(1e-4) .. O(1e-1) here, above atol.
    assert np.all(np.isfinite(expected_da)) and np.all(np.isfinite(expected_dc))
    assert np.min(np.abs(expected_da)) > atol
    actual_da, actual_dc = [], []
    for p in points:
        g_a, g_c = _value_general_leaf(aos, None, jnp.ones((1, 1)), jnp.asarray(p[None, :]))
        assert np.asarray(g_a).shape == (1,) and np.asarray(g_c).shape == (1,)
        actual_da.append(float(np.asarray(g_a)[0]))
        actual_dc.append(float(np.asarray(g_c)[0]))
    for what, actual, expected in (("d AO/d a", actual_da, expected_da), ("d AO/d c", actual_dc, expected_dc)):
        actual = np.asarray(actual, dtype=np.float64)
        assert np.all(np.isfinite(actual)), what
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=what)


@pytest.mark.light
@pytest.mark.parametrize("leaf", ["periodic", "complex"])
@pytest.mark.parametrize("case", list(_CASES))
def test_periodic_spherical_ao_value_normalization_keeps_fp32_range(case, leaf):
    """XLA periodic / complex-Bloch spherical pGTO values stay finite and equal the closed form.

    Each case builds one m = 0 spherical primitive on a periodic (``AOs_sphe_pgto_data``) or
    complex-Bloch (``AOs_sphe_pgto_complex_data``) leaf and evaluates the XLA ``compute_AOs``
    at the radial maximum (z axis and a tilted direction).
    The values must be finite and equal the lgamma closed-form lattice sum within the strict ao_eval
    tolerance of the active mode; the complex value must have a vanishing imaginary part (only
    the home image contributes). A radial normalization assembled from float32 pieces makes the
    mixed values ``inf``.
    """
    l_ang, a = _CASES[case]
    aos, centre = _build(leaf, l_ang, a)
    points = _points(l_ang, a, centre)
    expected = _reference(leaf, l_ang, a, points, centre)

    atol, rtol = get_tolerance("ao_eval", "strict")
    # The reference is O(1e2) .. O(1e8) here, far above atol: inf, 0 or a rescaled value cannot hide.
    assert np.all(np.isfinite(expected))
    assert np.min(np.abs(expected)) > atol
    for what, actual in (("XLA compute_AOs", compute_AOs(aos, points)),):
        actual = np.asarray(actual)
        assert actual.shape == (1, points.shape[0]), what
        assert np.all(np.isfinite(actual)), what
        if leaf == "complex":
            np.testing.assert_allclose(actual.imag, 0.0, atol=atol, rtol=rtol, err_msg=what)
            actual = actual.real
        np.testing.assert_allclose(np.asarray(actual, dtype=np.float64)[0], expected, atol=atol, rtol=rtol, err_msg=what)
