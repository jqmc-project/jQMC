"""The native molecular ECP chunk with two or more unpaired up-spin columns."""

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

import jax.numpy as jnp
import numpy as np
import pytest

import jqmc_rs
from jqmc._precision import get_tolerance_min
from jqmc._setting import Nv_default
from jqmc.coulomb_potential import (
    _compute_ecp_non_local_parts_nearest_neighbors_debug,
    compute_ecp_non_local_parts_nearest_neighbors_fast_update,
)
from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.determinant import AGP_data, SD_data
from tests._pairing_matrix_norm import normalized_pairing, orbital_gram
from jqmc.hamiltonians import compute_local_energy
from jqmc.jqmc_mcmc import _NV_BASE_MESH, _geminal_inv_batched
from jqmc.molecular_orbital import MOs_data
from tests._orthonormal_fixture_mos import ao_overlap, loewdin_rows
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell, _expanded_mo_rows
from tests.test_rs_kernel.test_chain_modes import _assert_value_parity
from tests.test_rs_kernel._ecp_wdot_chunk import _rotation

pytestmark = [pytest.mark.with_chdir]

_MESH = _NV_BASE_MESH[Nv_default]
_W = np.asarray(_MESH.weights, float)
_GP = np.asarray(_MESH.grid_points, float)
_NW = 2
_STEPS = 3


def _open_shell_water_ham(kind, n_up, n_dn):
    """Water ccECP with J1/J2 and an open-shell real MO geminal with ``n_up - n_dn`` unpaired columns."""
    ham = _build_ham_for_cell("water_ccecp_ccpvqz.h5", True, None, "SD")
    gd = ham.wavefunction_data.geminal_data
    rng = np.random.default_rng(5)
    if kind == "sd":
        mos_up = _expanded_mo_rows(gd.orb_data_up_spin, n_up, seed=11)
        c_up = np.asarray(mos_up.mo_coefficients)
        # Independent down-spin orbitals: a down/up orbital mix-up changes the energy.
        c_dn = c_up[:n_dn] + 0.15 * np.max(np.abs(c_up)) * rng.standard_normal(c_up[:n_dn].shape)
        # Orthonormal fixture rows: NumPy Loewdin of the perturbed down rows in their own AO overlap.
        c_dn = loewdin_rows(c_dn, ao_overlap(gd.orb_data_dn_spin.aos_data))
        mos_dn = MOs_data(num_mo=n_dn, aos_data=gd.orb_data_dn_spin.aos_data, mo_coefficients=c_dn) if n_dn else mos_up
        geminal = SD_data.build(num_electron_up=n_up, num_electron_dn=n_dn, mos_up=mos_up, mos_dn=mos_dn, time_reversal=False)
    else:
        rank = max(n_up, 6)
        paired = 0.3 * rng.standard_normal((rank, rank))
        paired = 0.5 * (paired + paired.T) + np.diag(np.linspace(1.2, 0.6, rank))
        # Dense unpaired columns: every column differs, so any column-index mix-up is visible.
        unpaired = rng.standard_normal((rank, n_up - n_dn))
        mos_up = _expanded_mo_rows(gd.orb_data_up_spin, rank, seed=7103)
        mos_dn = _expanded_mo_rows(gd.orb_data_dn_spin, rank, seed=7109)
        # Constructed in the open-shell canonical form (NumPy): unpaired columns
        # Loewdin-orthonormal in the MO Gram S, paired block projected off them.
        c_up = np.asarray(mos_up.mo_coefficients)
        overlap = c_up.conj() @ np.asarray(compute_overlap_matrix(mos_up.aos_data)) @ c_up.T
        overlap = 0.5 * (overlap + overlap.conj().T)
        w, v = np.linalg.eigh(unpaired.T @ overlap @ unpaired)
        unpaired = unpaired @ (v / np.sqrt(w)) @ v.T
        paired = paired - unpaired @ (unpaired.T @ overlap @ paired)
        geminal = AGP_data.build(
            num_electron_up=n_up,
            num_electron_dn=n_dn,
            orb_data_up_spin=mos_up,
            orb_data_dn_spin=mos_dn,
            # Constructed normalized: <G|G> = N_dn in the fixture's own MO Gram.
            lambda_matrix=normalized_pairing(
                np.hstack([paired, unpaired]), rank, n_dn, orbital_gram(mos_up), orbital_gram(mos_dn)
            ),
            time_reversal=False,
        )
        assert np.linalg.matrix_rank(unpaired) == n_up - n_dn
    ham = ham.replace(wavefunction_data=ham.wavefunction_data.replace(geminal_data=geminal))
    ham.sanity_check()
    # Non-vacuity of the input class: molecular, a live non-local ECP channel,
    # and at least two unpaired up-spin columns (the index ``orb_num_dn + j``
    # with ``j >= 1``; a single unpaired column only ever reads ``j == 0``).
    assert not ham.structure_data.pbc_flag
    cp = ham.coulomb_potential_data
    assert cp.ecp_flag
    l_local = np.asarray(cp.max_ang_mom_plus_1)[np.asarray(cp.nucleus_index)]
    assert np.any((np.asarray(cp.ang_moms) != l_local) & (np.asarray(cp.coefficients) != 0.0))
    assert geminal.num_electron_up == n_up and geminal.num_electron_dn == n_dn and not geminal.time_reversal
    assert n_up - n_dn >= 2
    return ham


def _run_energy_chunk(ham, rotations, normals):
    """One production real MCMC energy chunk with injected normals and rotated meshes."""
    gd = ham.wavefunction_data.geminal_data
    cp = ham.coulomb_potential_data
    nu, nd = int(gd.num_electron_up), int(gd.num_electron_dn)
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
    centre = positions[int(np.argmax(np.asarray(ham.structure_data.atomic_numbers)))]  # the O nucleus
    rng = np.random.default_rng(7)
    r_up = centre + rng.normal(scale=0.5, size=(_NW, nu, 3))
    r_dn = centre + rng.normal(scale=0.5, size=(_NW, nd, 3))
    g, gi, _, _ = _geminal_inv_batched(gd, jnp.asarray(r_up), jnp.asarray(r_dn))
    keys = np.asarray([[34356 + w, 778899 + 3 * w] for w in range(_NW)], dtype=np.uint32)
    grids = np.ascontiguousarray(np.stack([np.stack([_GP @ rot for rot in rotations])] * _NW))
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
        nu + nd,
        None,
        0,
        native_rng=True,
        random_mesh=True,
        base_grid_points=_GP,
        n_steps_fast=_STEPS,
        want_steps=True,
        test_injected_inputs=True,
    )
    e_l = np.asarray(out["e_L"], float)
    r_up_steps = np.asarray(out["r_up_steps"], float)
    r_dn_steps = np.asarray(out["r_dn_steps"], float)
    assert e_l.shape == (_NW, _STEPS) and np.all(np.isfinite(e_l))
    assert r_up_steps.shape[:2] == (_NW, _STEPS) and r_dn_steps.shape[:2] == (_NW, _STEPS)
    return e_l, r_up_steps, r_dn_steps


@pytest.mark.parametrize(
    "kind,n_up,n_dn",
    [
        pytest.param("sd", 6, 4, id="sd-6up-4dn", marks=pytest.mark.light),
        pytest.param("sd", 7, 4, id="sd-7up-4dn", marks=pytest.mark.light),
        pytest.param("sd", 4, 0, id="sd-4up-0dn", marks=pytest.mark.light),
        pytest.param("agp_mo", 6, 3, id="agp-mo-6up-3dn", marks=pytest.mark.light),
    ],
)
def test_ecp_wdot_multi_unpaired_chunk_energy_matches_xla(kind, n_up, n_dn, monkeypatch):
    """The fast chunk agrees with XLA at each returned walker for two or more unpaired columns."""
    ham = _open_shell_water_ham(kind, n_up, n_dn)
    wavefunction = ham.wavefunction_data
    gd = wavefunction.geminal_data

    rng = np.random.default_rng(20261123)
    rotations = [_rotation(rng) for _ in range(_STEPS)]
    normals = rng.standard_normal((_NW, _STEPS, n_up + n_dn))
    monkeypatch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
    e_native, r_up, r_down = _run_energy_chunk(ham, rotations, normals)

    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    e_xla = np.array(
        [
            [
                compute_local_energy(ham, jnp.asarray(r_up[w, k]), jnp.asarray(r_down[w, k]), jnp.asarray(rotations[k]))
                for k in range(_STEPS)
            ]
            for w in range(_NW)
        ]
    )
    assert np.all(np.isfinite(e_xla))

    # Anchor the XLA fast-update ECP reference to full determinant evaluation
    # at the same quadrature points for one of the returned configurations.
    ru, rd, rotation = r_up[0, 0], r_down[0, 0], rotations[0]
    _, inverse, _, _ = _geminal_inv_batched(gd, jnp.asarray(ru[None]), jnp.asarray(rd.reshape(1, n_dn, 3)))
    potential = ham.coulomb_potential_data
    v_fast = compute_ecp_non_local_parts_nearest_neighbors_fast_update(
        potential, wavefunction, jnp.asarray(ru), jnp.asarray(rd), jnp.asarray(rotation), inverse[0], NN=1, Nv=Nv_default
    )[3]
    v_full_det = _compute_ecp_non_local_parts_nearest_neighbors_debug(
        potential, wavefunction, ru, rd, rotation, NN=1, Nv=Nv_default
    )[3]
    atol, rtol = get_tolerance_min(["coulomb", "jastrow_eval", "jastrow_ratio", "det_eval", "det_ratio"], "strict")
    assert np.isfinite(v_full_det) and abs(v_full_det) > atol
    np.testing.assert_allclose(v_fast, v_full_det, atol=atol, rtol=rtol)
    _assert_value_parity(e_native, e_xla, f"ECP w-dot with {n_up - n_dn} unpaired columns ({kind}, {n_up} up, {n_dn} down)")
