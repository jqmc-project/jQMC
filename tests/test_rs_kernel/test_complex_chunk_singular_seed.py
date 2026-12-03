"""Complex-twist native MCMC energy chunk started at an exactly singular geminal.

The complex FAST chunk (``run_energy_chunk(complex=True)``) builds its geminal
and the inverse it carries through the Sherman-Morrison sweeps itself, at the
chunk start (determinant base carry) or at every step (the test-only per-step
rebuild route), and seeds the kinetic derivative tables with their own inverse.
Each of these seeds must be the guarded seed inverse (the equilibrated LU
inverse, replaced by the equilibrated SVD pseudo-inverse when the LU fails its
guard). A Gauss-Jordan inverse of an exactly singular geminal is non-finite, and
the chunk's carried-inverse refresh, which fires only when the probe residual
exceeds the threshold, never replaces a NaN inverse: the NaN reached every local
energy of the chunk.

Input: the open-shell O ccECP twist at k = (1/4, 1/4, 1/4) (4 up, 2 down
electrons, SD and AGP, no Jastrow) at the deterministic well-conditioned start,
with the second down electron moved onto the first, so columns 0 and 1 of the
complex geminal are identical (asserted). Gauss-Jordan row operations keep two
identical columns identical, so the elimination meets an exactly zero pivot.
The chunk runs with the production refresh threshold; every local energy, AS
weight and the returned carried inverse must be finite.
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

import numpy as np
import pytest

import jqmc_rs
from jqmc import _setting
from jqmc.determinant import compute_geminal_all_elements
from jqmc.jqmc_mcmc import _NV_BASE_MESH, Nv_default
from tests._det_gradlap_chain_fixtures import build_case, start_configuration

pytestmark = [pytest.mark.with_chdir, pytest.mark.light]

_MESH = _NV_BASE_MESH[Nv_default]
_W = np.asarray(_MESH.weights, float)
_GP = np.asarray(_MESH.grid_points, float)


@pytest.mark.parametrize("route", ["base_carry", "per_step_base"])
@pytest.mark.parametrize("case", ["sd_complex_twist_open", "agp_complex_twist_open"])
def test_complex_chunk_at_singular_seed_geminal_is_finite(case, route, monkeypatch, tmp_path):
    """Complex FAST chunk from an exactly singular seed G: finite e_L, w_L and carried inverse."""
    if route == "per_step_base":
        monkeypatch.setenv("JQMC_RS_DET_COMPLEX_FRESH_BASE", "1")
    ham = build_case(case, str(tmp_path))
    geminal = ham.wavefunction_data.geminal_data
    r_up, r_dn = (np.array(r, dtype=np.float64) for r in start_configuration(ham))
    r_dn[1] = r_dn[0]
    G = np.asarray(compute_geminal_all_elements(geminal, r_up, r_dn))
    assert np.iscomplexobj(G), f"{case}: the twist geminal must be complex"
    assert np.array_equal(G[:, 0], G[:, 1]), f"{case}: columns 0 and 1 of G must be identical"

    cp = ham.coulomb_potential_data
    positions = np.asarray(ham.structure_data.positions, float)
    charges = np.asarray(ham.structure_data.atomic_numbers, float) - np.asarray(cp.z_cores, float)
    ctx = jqmc_rs.build_obs_ctx(
        geminal,
        ham.wavefunction_data.jastrow_data,
        cp,
        True,
        True,
        False,
    )
    dummy = np.zeros((1, 1))
    out = ctx.run_energy_chunk(
        positions,
        charges,
        r_up,
        r_dn,
        dummy,
        dummy,
        2.0,
        1.0e-6,
        34356,
        778899,
        np.zeros((0, 0)),
        np.zeros((0, 0, 0)),
        _W,
        4,
        np.asarray(ham.structure_data.cell, float),
        int(ham.structure_data._n_max),
        native_rng=True,
        random_mesh=True,
        base_grid_points=_GP,
        n_steps_fast=4,
        complex=True,
        inverse_refresh_threshold=float(_setting.SM_INVERSE_REFRESH_RESIDUAL_THRESHOLD),
    )
    label = f"{case} {route}"
    assert np.asarray(out["e_L"]).shape == (4,), label
    assert np.all(np.isfinite(np.asarray(out["e_L"]))), f"{label}: non-finite local energy"
    assert np.all(np.isfinite(np.asarray(out["w_L"]))), f"{label}: non-finite AS weight"
    assert np.all(np.isfinite(np.asarray(out["geminal_inv"]))), f"{label}: non-finite carried inverse"
