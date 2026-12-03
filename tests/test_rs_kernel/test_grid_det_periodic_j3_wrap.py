"""A periodic pGTO J3 beside a B-spline determinant is evaluated in its own home cell.

The QE Li Gamma ccECP B-spline SD carries exp J1/J2 and an independent
UPF-seeded periodic pGTO J3 (``build_supercell_jastrow_three_body``, ``ao-small``).
A B-spline determinant needs no home-cell wrap, but the pGTO J3 does: its static
image tiling is enumerated around the home cell, exactly as XLA's ``compute_AOs``
wraps every periodic AO evaluation. Walkers are placed whole lattice vectors
outside the home cell, where an unwrapped J3 orbital differs from XLA. The native
local energy and the native J3 e_L parameter gradients must equal XLA there.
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

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jqmc_rs

from jqmc import derivatives
from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc._setting import ATOL_PERIODIC_EL_KINETIC_FLOOR, Nv_default
from jqmc.derivatives.bridge import _reduce_c_param_grads
from jqmc.determinant import compute_geminal_all_elements
from jqmc.hamiltonians import compute_local_energy
from jqmc.jqmc_mcmc import _NV_BASE_MESH, _geminal_inv_batched, _rs_native_c_param_grads
from tests._contracted_gto import contracted
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell, _make_j3
from tests.test_rs_kernel._rs_fixtures import qe_example_files_root
from tests.test_rs_kernel.test_chain_modes import _assert_value_parity

pytestmark = [pytest.mark.with_chdir]

_MESH = _NV_BASE_MESH[Nv_default]
_W = np.asarray(_MESH.weights, float)
_GP = np.asarray(_MESH.grid_points, float)
_STEPS = 2
_WALKER_SEEDS = (1282, 7)
_NW = len(_WALKER_SEEDS)
# ``route_predicate_counters()`` index of the (engaged, declined) ``ecp_j3_wdot_ok`` counts.
_J3_WDOT_ENGAGED, _J3_WDOT_DECLINED = 2, 3
# Whole lattice-vector displacements (rows: a1, a2, a3 multiples) of each electron.
_SHIFT_UP = np.array([-3, 0, 2])
_SHIFT_DN = np.array([2, 3, -1])
_ZONES_E_L_GRAD = ("ao_eval", "mo_eval", "mo_grad", "mo_lap", "det_grad_lap", "wf_kinetic", "jastrow_grad_lap")
_J3_FLAGS = {"opt_J3_param": True, "opt_J3_basis_exp": True, "opt_J3_basis_coeff": True}
_J3_BLOCKS = ("j3_basis_coeff", "j3_basis_exp", "j3_matrix")


def _ham():
    """QE Li Gamma ccECP B-spline SD + exp J1/J2 + active independent periodic pGTO J3."""
    from jqmc.atomic_orbital import AOs_bspline_data
    from jqmc.jqmc_tool import build_supercell_jastrow_three_body
    from jqmc.qe_wrapper import load_qe_reference
    from jqmc.upf_wrapper import UPFExponentInit

    ham = _build_ham_for_cell("QEPROJ:bspline:Li_gamma:ECP", True, None, "SD")
    save = os.path.join(qe_example_files_root(), "Li_gamma", "out", "li.save")
    ref = load_qe_reference(save, ik=1)
    strategy = UPFExponentInit(
        {ref.atom_labels[0].lower(): os.path.join(save, "Li.ccECP.upf")}, g_target=float(np.sqrt(2.0 * ref.ecutwfc))
    )
    shells = [strategy.shells_for_element(label.lower()) for label in ref.atom_labels]
    # The ao-small J3 shells have one primitive each; every AO has unit norm, so
    # their contraction coefficients would carry no derivative. A contracted copy
    # (three primitives per primitive, same AOs and lattice) keeps the J3
    # basis-coefficient block live.
    j3 = _make_j3(contracted(build_supercell_jastrow_three_body(ham.structure_data, shells, "ao-small").orb_data))
    wf = ham.wavefunction_data
    ham = ham.replace(wavefunction_data=wf.replace(jastrow_data=wf.jastrow_data.replace(jastrow_three_body_data=j3)))
    ham.sanity_check()
    # Input class: periodic, live non-local ECP, B-spline determinant, periodic GTO J3.
    assert ham.structure_data.pbc_flag
    cp = ham.coulomb_potential_data
    l_local = np.asarray(cp.max_ang_mom_plus_1)[np.asarray(cp.nucleus_index)]
    assert np.any((np.asarray(cp.ang_moms) != l_local) & (np.asarray(cp.coefficients) != 0.0))
    assert isinstance(ham.wavefunction_data.geminal_data.orb_data_up_spin.aos_data, AOs_bspline_data)
    j3_aos = ham.wavefunction_data.jastrow_data.jastrow_three_body_data.orb_data
    assert j3_aos.structure_data.pbc_flag and int(j3_aos.num_ao) > 0
    assert np.any(np.asarray(ham.wavefunction_data.jastrow_data.jastrow_three_body_data.j_matrix) != 0.0)
    return ham


def _outside_walkers(ham):
    """Walkers whose every electron sits near a nucleus, whole lattice vectors outside the home cell.

    Electrons near a nucleus carry a live non-local ECP projection, whose J3
    ratio is the quantity that depends on the J3 home-cell wrap. Returns
    ``(r_up, r_dn)`` of shape ``(_NW, n, 3)``.
    """
    gd = ham.wavefunction_data.geminal_data
    cell = np.asarray(ham.structure_data.cell, float)
    positions = np.asarray(ham.structure_data.positions, float)
    nu, nd = int(gd.num_electron_up), int(gd.num_electron_dn)
    r_up, r_dn = [], []
    for seed in _WALKER_SEEDS:
        rng = np.random.default_rng(seed)
        r_up.append(positions[np.arange(nu) % len(positions)] + rng.normal(scale=0.5, size=(nu, 3)) + _SHIFT_UP @ cell)
        r_dn.append(positions[np.arange(nd) % len(positions)] + rng.normal(scale=0.5, size=(nd, 3)) + _SHIFT_DN @ cell)
    r_up, r_dn = np.asarray(r_up), np.asarray(r_dn)
    inv = np.linalg.inv(cell)
    for r in (r_up, r_dn):
        frac = r @ inv
        assert np.all(np.any((frac < 0) | (frac >= 1), axis=-1)), "every electron must lie outside the home cell"
    return r_up, r_dn


@pytest.mark.light
def test_bspline_periodic_j3_local_energy_matches_xla_outside_home_cell(monkeypatch):
    """Native e_L equals XLA on the production chunk (J3 w-dot fold) and the per-step route.

    The production real energy chunk runs two steps with injected normals and the
    identity mesh; each stored e_L equals XLA ``compute_local_energy`` at the
    stored walkers. The per-step native local energy (exact mesh, supplied
    inverse) equals XLA at the starting walkers. Both use the driver parity
    policy, which is the strict pair in full precision; in mixed precision this
    Hamiltonian's per-step e_L differs from XLA by about 5e-6 already inside the
    home cell (fp32 AO values), above the strict mixed pair.
    """
    ham = _ham()
    gd = ham.wavefunction_data.geminal_data
    cp = ham.coulomb_potential_data
    r_up, r_dn = _outside_walkers(ham)
    monkeypatch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
    ctx = jqmc_rs.build_obs_ctx(gd, ham.wavefunction_data.jastrow_data, cp, False, True, False)
    g, gi, _, _ = _geminal_inv_batched(gd, jnp.asarray(r_up), jnp.asarray(r_dn))
    n_e = int(gd.num_electron_up + gd.num_electron_dn)
    normals = np.random.default_rng(34356).standard_normal((_NW, _STEPS, n_e))
    jqmc_rs.gfmc_route_counters_reset()
    out = ctx.run_energy_chunk_batch(
        np.asarray(ham.structure_data.positions, float),
        np.asarray(ham.structure_data.atomic_numbers, float) - np.asarray(cp.z_cores, float),
        r_up,
        r_dn,
        np.asarray(g, float),
        np.asarray(gi, float),
        2.0,
        1.0e-6,
        np.asarray([[34356 + w, 778899 + 3 * w] for w in range(_NW)], dtype=np.uint32),
        np.ascontiguousarray(normals),
        np.ascontiguousarray(np.broadcast_to(_GP, (_NW, _STEPS) + _GP.shape)),
        _W,
        n_e,
        np.asarray(ham.structure_data.cell, float),
        int(ham.structure_data._n_max),
        native_rng=True,
        random_mesh=False,
        base_grid_points=_GP,
        n_steps_fast=_STEPS,
        want_steps=True,
        test_injected_inputs=True,
    )
    counters = list(jqmc_rs.route_predicate_counters())
    assert (counters[_J3_WDOT_ENGAGED], counters[_J3_WDOT_DECLINED]) == (2 * _NW * _STEPS, 0), counters
    e_native = np.asarray(out["e_L"], float)
    r_up_steps = np.asarray(out["r_up_steps"], float)
    r_dn_steps = np.asarray(out["r_dn_steps"], float)
    assert e_native.shape == (_NW, _STEPS) and np.all(np.isfinite(e_native))

    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    e_xla = np.asarray(
        [
            [float(compute_local_energy(ham, r_up_steps[w, k], r_dn_steps[w, k], jnp.eye(3))) for k in range(_STEPS)]
            for w in range(_NW)
        ]
    )
    _assert_value_parity(e_native, e_xla, "B-spline SD + periodic pGTO J3 native chunk e_L outside the home cell")

    actual, expected = [], []
    for ru, rd in zip(r_up, r_dn, strict=True):
        g_inv = np.linalg.inv(np.asarray(compute_geminal_all_elements(gd, ru, rd), float))
        actual.append(float(jqmc_rs.compute_local_energy_fast(ham, ru, rd, _W, _GP, g_inv)))
        expected.append(float(compute_local_energy(ham, ru, rd, jnp.eye(3))))
    _assert_value_parity(
        np.asarray(actual), np.asarray(expected), "B-spline SD + periodic pGTO J3 per-step native e_L outside the home cell"
    )


@pytest.mark.light
def test_bspline_periodic_j3_e_L_parameter_gradients_match_xla_outside_home_cell():
    """Native dE_L/d(J3 matrix, J3 basis exponents and coefficients) equals the XLA analytical gradient.

    The production native c-axis assembler (kinetic plus non-local ECP mesh
    terms) and the XLA analytical ``compute_grad_e_L`` reduced to the same flat
    blocks are compared per element and per walker at the out-of-cell walkers,
    under the periodic e_L c-axis parity policy.
    """
    ham = _ham()
    wf = ham.wavefunction_data
    r_up, r_dn = _outside_walkers(ham)
    per_walker = [
        derivatives.compute_grad_e_L(ham, ru, rd, jnp.eye(3), _J3_FLAGS, analytic=True)["c"]
        for ru, rd in zip(r_up, r_dn, strict=True)
    ]
    xla = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *per_walker)
    expected = _reduce_c_param_grads(wf, xla, _NW, _J3_FLAGS)
    expected = {name: value for name, value in expected.items() if name.startswith("j3_")}
    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        True,
        False,
        False,
        False,
        True,
    )
    native = _rs_native_c_param_grads(
        ctx,
        ham,
        list(r_up),
        list(r_dn),
        _J3_FLAGS,
        _NW,
        quantity="e_L",
        ecp_flag=True,
        ecp_w=_W,
        ecp_gp=_GP,
        rts_b=[np.eye(3)] * _NW,
    )
    native = {name: value for name, value in native.items() if name.startswith("j3_")}
    assert set(native) == set(expected) == set(_J3_BLOCKS), (sorted(native), sorted(expected))
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES_E_L_GRAD, level="medium")
    atol = max(atol, ATOL_PERIODIC_EL_KINETIC_FLOOR)
    for block in sorted(native):
        got = np.asarray(native[block])
        ref = np.asarray(expected[block])
        assert got.shape == ref.shape and np.any(ref != 0.0), block
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol, err_msg=block)
