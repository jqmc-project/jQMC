"""Shared native ECP-mesh chunk harness on water ccECP (live O non-local channels).

``_run_native_chunk`` drives the production real MCMC chunk
(``run_energy_chunk_batch`` with ``native_rng``) with injected proposal normals
and rotated quadrature meshes (test-only seam ``test_injected_inputs``) and
returns the stored local energies and post-step walker configurations. The
route predicate counters prove that every native local energy took the
determinant and J3 w-dot folds.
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

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import jqmc_rs  # noqa: E402

from jqmc._setting import Nv_default  # noqa: E402
from jqmc.jastrow_factor import Jastrow_three_body_data  # noqa: E402
from jqmc.jqmc_mcmc import _NV_BASE_MESH, _geminal_inv_batched  # noqa: E402
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell  # noqa: E402

_MESH = _NV_BASE_MESH[Nv_default]
_W = np.asarray(_MESH.weights, float)
_GP = np.asarray(_MESH.grid_points, float)
_NW = 2
_STEPS = 3
_SPREAD = 0.5
# The determinant w-dot fold has a distinct unpaired-column contraction.
_DET_WDOT_ENGAGED, _DET_WDOT_DECLINED = 0, 1
# ``route_predicate_counters()`` index of the (engaged, declined) ``ecp_j3_wdot_ok`` counts.
_J3_WDOT_ENGAGED, _J3_WDOT_DECLINED = 2, 3


def _water_ao_j3_ham():
    """Water ccECP SD + J1/J2 + an active J3 on the spherical GTO basis, with a random symmetric J matrix."""
    ham = _build_ham_for_cell("water_ccecp_ccpvqz.h5", True, {"j3": "sphe_gto"}, "SD")
    jd = ham.wavefunction_data.jastrow_data
    aos = jd.jastrow_three_body_data.orb_data
    n_ao = int(aos.num_ao)
    rng = np.random.default_rng(368)
    j_matrix = 0.05 * rng.normal(size=(n_ao, n_ao + 1))
    j_matrix[:, :n_ao] = 0.5 * (j_matrix[:, :n_ao] + j_matrix[:, :n_ao].T)
    j3 = Jastrow_three_body_data(orb_data=aos, j_matrix=j_matrix)
    ham = ham.replace(wavefunction_data=ham.wavefunction_data.replace(jastrow_data=jd.replace(jastrow_three_body_data=j3)))
    ham.sanity_check()
    # Non-vacuity of the input class: molecular, live non-local ECP channel and an active J3.
    assert not ham.structure_data.pbc_flag
    cp = ham.coulomb_potential_data
    assert cp.ecp_flag
    l_local = np.asarray(cp.max_ang_mom_plus_1)[np.asarray(cp.nucleus_index)]
    live_non_local = (np.asarray(cp.ang_moms) != l_local) & (np.asarray(cp.coefficients) != 0.0)
    assert np.any(live_non_local), "the fixture needs a live non-local ECP channel (H2 ccECP has none)"
    assert np.any(j_matrix != 0)
    return ham


def _rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _initial_walkers(ham):
    gd = ham.wavefunction_data.geminal_data
    positions = np.asarray(ham.structure_data.positions, float)
    centre = positions[int(np.argmax(np.asarray(ham.structure_data.atomic_numbers)))]  # the O nucleus
    nu, nd = int(gd.num_electron_up), int(gd.num_electron_dn)
    rng = np.random.default_rng(7)
    r_up = centre + rng.normal(scale=_SPREAD, size=(_NW, nu, 3))
    r_dn = centre + rng.normal(scale=_SPREAD, size=(_NW, nd, 3))
    return r_up, r_dn


def _run_native_chunk(ham, rotations, normals):
    """One production real energy chunk with injected normals/rotated meshes; returns (e_L, r_up_steps, r_dn_steps)."""
    gd = ham.wavefunction_data.geminal_data
    cp = ham.coulomb_potential_data
    ctx = jqmc_rs.build_obs_ctx(
        gd,
        ham.wavefunction_data.jastrow_data,
        cp,
        False,
        False,
        False,
    )
    positions = np.asarray(ham.structure_data.positions, float)
    charges = np.asarray(ham.structure_data.atomic_numbers, float) - np.asarray(cp.z_cores, float)
    r_up, r_dn = _initial_walkers(ham)
    g, gi, _, _ = _geminal_inv_batched(gd, jnp.asarray(r_up), jnp.asarray(r_dn))
    keys = np.asarray([[34356 + w, 778899 + 3 * w] for w in range(_NW)], dtype=np.uint32)
    grids = np.ascontiguousarray(np.stack([np.stack([_GP @ rot for rot in rotations])] * _NW))
    jqmc_rs.gfmc_route_counters_reset()
    out = ctx.run_energy_chunk_batch(
        positions,
        charges,
        r_up,
        r_dn,
        np.asarray(g, float),
        np.asarray(gi, float),
        2.0,
        1.0e-6,
        keys,
        np.ascontiguousarray(normals),
        grids,
        _W,
        int(gd.num_electron_up + gd.num_electron_dn),
        None,
        0,
        native_rng=True,
        random_mesh=True,
        base_grid_points=_GP,
        n_steps_fast=_STEPS,
        want_steps=True,
        test_injected_inputs=True,
    )
    counters = list(jqmc_rs.route_predicate_counters())
    assert (counters[_DET_WDOT_ENGAGED], counters[_DET_WDOT_DECLINED]) == (2 * _NW * _STEPS, 0), (
        f"the native determinant w-dot fold did not run on every local energy: {counters}"
    )
    # One ``ecp_j3_wdot_ok`` decision per spin per native local energy, all engaged.
    assert (counters[_J3_WDOT_ENGAGED], counters[_J3_WDOT_DECLINED]) == (2 * _NW * _STEPS, 0), (
        f"the native J3 w-dot fold did not run on every local energy: {counters}"
    )
    e_l = np.asarray(out["e_L"], float)
    r_up_steps = np.asarray(out["r_up_steps"], float)
    r_dn_steps = np.asarray(out["r_dn_steps"], float)
    assert e_l.shape == (_NW, _STEPS) and np.all(np.isfinite(e_l))
    assert r_up_steps.shape[:2] == (_NW, _STEPS) and r_dn_steps.shape[:2] == (_NW, _STEPS)
    assert int(np.sum(np.asarray(out["accepted"]))) > 0, "no proposal was accepted; the chunk did not move"
    return e_l, r_up_steps, r_dn_steps
