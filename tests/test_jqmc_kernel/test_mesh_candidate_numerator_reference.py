"""Recomputed ECP mesh candidates near a node: XLA drift numerators against an exact reference.

On the rank-one ECP mesh route the per-configuration fields of the dltmove stress take the
ratio-weighted inverse ``N' = R G'^{-1} = adj(G') / det G`` built off the mesh state's base
inverse (``one_move_mesh.ratio_weighted_inverse_aux`` / ``ratio_weighted_inverse_one``), so
each field is ``R`` times its value at the moved configuration and stays exact on a node of
``G'`` (``R = 0``), where a fresh inverse of ``G'`` loses ``eps kappa(G') / |R|``. This
test judges the determinant drift numerators ``R d ln det G' / dr`` of every electron, formed
by that chain with ``ecp_force._lndet_drift``, against the exact rational
``(d det G' / dr) / det G`` of the XLA geminal tables (derivative rows of ``G'`` by JAX
forward differentiation); the ratio itself is the rank-one mesh state's. Candidates: an up
or a dn electron moved onto another same-spin electron (``R = 0``) and next to a node at
``|R|`` 1e-12, 1e-8 and 1e-4. Fixtures: water ccECP (molecular SD), H4 (periodic SD), H4 at
a twist (complex) and N all-electron AGPn.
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._precision import get_tolerance_min
from tests import _det_weighted_reference as ref

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

# The geminal tables come from the AO values (``ao_eval``); the numerators from the
# determinant zones.
_ZONES = ("ao_eval", "det_eval", "det_grad_lap", "det_ratio")

_FIXTURES = {
    "water_ccecp": ("water_ccecp_ccpvqz.h5", "SD"),
    "h4_pbc": ("H4_pbc_ae_cart.h5", "SD"),
    "h4_twist": ("H4_pbc_ae_k025_cart.h5", "SD"),
    "n_agpn": ("N_ae_ccpvdz_cart.h5", "AGPn"),
}


def _base_configuration(ham):
    """PCG64(1332) electrons at nuclei + 0.6 N(0, 1), electron i at nucleus i mod n_atom."""
    gd = ham.wavefunction_data.geminal_data
    nuclei = np.asarray(ham.structure_data.positions)
    rng = np.random.default_rng(1332)
    n_up, n_dn = int(gd.num_electron_up), int(gd.num_electron_dn)
    r_up = nuclei[np.arange(n_up) % len(nuclei)] + 0.6 * rng.normal(size=(n_up, 3))
    r_dn = nuclei[(np.arange(n_dn) + 1) % len(nuclei)] + 0.6 * rng.normal(size=(n_dn, 3))
    return r_up, r_dn


@pytest.mark.parametrize("target", ["coincident", 1.0e-12, 1.0e-8, 1.0e-4], ids=["coincident", "1e-12", "1e-08", "1e-04"])
@pytest.mark.parametrize("spin", ["up", "dn"])
@pytest.mark.parametrize("fixture", ["h4_pbc", "h4_twist", "n_agpn", "water_ccecp"])
def test_recomputed_candidate_drift_numerators_match_exact_reference(fixture, spin, target):
    """XLA ``R d ln det G' / dr`` of a recomputed candidate equals the exact values on and near a node."""
    from jqmc.derivatives import one_move_mesh
    from jqmc.derivatives.ecp_force import _lndet_drift
    from jqmc.determinant import compute_geminal_all_elements
    from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell

    stem, gem = _FIXTURES[fixture]
    ham = _build_ham_for_cell(stem, False, None, gem)
    assert one_move_mesh.fast_supported(ham), "fixture must take the rank-one route"
    gd = ham.wavefunction_data.geminal_data
    r_up, r_dn = _base_configuration(ham)
    spin_up = spin == "up"
    n_up = r_up.shape[0]

    def geminal(up, dn):
        return np.asarray(compute_geminal_all_elements(gd, jnp.asarray(up), jnp.asarray(dn)))

    same = r_up if spin_up else r_dn
    if target == "coincident" and len(same) < 2:
        pytest.skip("one electron of this spin: no coincident same-spin candidate")
    cell = None
    if bool(ham.structure_data.pbc_flag):
        sd = ham.structure_data
        cell = np.array([sd.vec_a, sd.vec_b, sd.vec_c], dtype=np.float64)
    index = 0
    mu, md = ref.node_candidate(geminal, r_up, r_dn, spin_up, index, target, cell=cell)

    # One mesh point per electron: electron ``index`` of the moved spin at its candidate
    # position, every other electron at its own position (ratio 1).
    pts_up = np.array(mu if spin_up else r_up)
    pts_dn = np.array(r_dn if spin_up else md)
    base = one_move_mesh.det_base(gd, jnp.asarray(r_up), jnp.asarray(r_dn))
    dm = one_move_mesh.det_mesh(gd, base, jnp.asarray(pts_up), jnp.asarray(pts_dn))
    ginv, cfg = one_move_mesh.ratio_weighted_inverse_aux(base, dm)
    k = index if spin_up else n_up + index
    num = one_move_mesh.ratio_weighted_inverse_one(ginv, *(a[k] for a in cfg))
    got = np.asarray(_lndet_drift(gd, jnp.asarray(mu), jnp.asarray(md), geminal_inv=num))

    def g_of(r_all):
        return compute_geminal_all_elements(gd, r_all[:n_up], r_all[n_up:])

    d_moved = np.asarray(jax.jacfwd(g_of)(jnp.asarray(np.concatenate([mu, md], 0))))  # (N, N, n_e, 3)
    exact_ratio, expected = ref.exact_drift_numerators(geminal(r_up, r_dn), geminal(mu, md), d_moved, n_up)

    atol, rtol = get_tolerance_min(_ZONES, "strict")
    assert np.all(np.isfinite(got)), f"non-finite drift numerators at R = {exact_ratio}"
    scale = np.linalg.norm(expected)
    err = np.linalg.norm(got - expected)
    assert err <= atol + rtol * scale, f"|R O - exact| = {err:.3e} (|exact| = {scale:.3e}, R = {exact_ratio})"
