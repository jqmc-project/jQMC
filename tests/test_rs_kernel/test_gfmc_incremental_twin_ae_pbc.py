"""Per-sub-step native GFMC_n interval versus the XLA reference machine (periodic all-electron).

Rust leg. The native interval carries the diagonal potential
(``IntervalPotState``: Ewald ee structure factor plus per-electron bare and
discretized ei rows) across hops. The oracle is the XLA reference machine of
``test_gfmc_projection.py`` (``_xla_interval_n``): it recomputes every diagonal
piece at every sub-step with the XLA kernels and is itself pinned against the
production driver by ``test_projection_reference_machine_matches_production_driver``.
The comparison uses the GFMC Rust-vs-XLA projection policy of that module
(``get_tolerance_xla_rust_consistency(zones, "medium")``, walkers at
``ATOL_PYTHON_FP64_LOOSE``, keys exact). The existing twin cells are all ECP, where the discretized-row channel
is absent. Here the fixture is ``H4_pbc_ae_cart.h5`` (periodic, all-electron),
and ``run_gfmc_projection_n`` is driven with ``nsub = 1 .. K`` from one key:
each run follows the same walk one sub-step further, so the ``w_L`` /
``V_diag`` / ``e_L`` of run ``k`` are built from the carried state through
``k`` hops. The liveness counter equals ``nsub``.

The discretized rows enter the propagation ``V_diag`` only for an electron whose
kinetic elements flip sign and whose ``ei_disc`` row exceeds its ZV value. The
start configuration puts each same-spin pair on the two sides of a proton, 0.1
bohr away (inside the ``alat`` floor, across the exchange node), and the test
counts, with the XLA kernels at every returned configuration, the sub-steps on
which an electron that has MOVED (so its row is a carried incremental update, not
the build row) has its ``ei_disc`` row selected into ``V_diag`` (non-vacuity of
the channel on the Rust side). On this walk the moved electrons with a selected
row are outside the floor, where the discretized and bare rows coincide; the
floor-active row update is pinned on the XLA state by
``tests/test_jqmc_kernel/test_gfmc_incremental_pot_state_ae_pbc.py`` and, on the
Rust side, by ``test_rust_ae_pbc_gfmc_n_floor_active_carried_row_matches_full_recompute``
(start pairs at +-0.25 bohr, where a moved electron's selected row is inside
the floor).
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

import jax
import jqmc_rs
from jqmc._precision import get_tolerance_xla_rust_consistency
import numpy as np
import pytest

from jqmc._setting import (
    ATOL_GFMC_INCREMENTAL_TWIN,
    ATOL_PYTHON_FP64_LOOSE,
    RTOL_GFMC_INCREMENTAL_TWIN,
    RTOL_PYTHON_FP64_ZERO,
)
from jqmc.coulomb_potential import (
    _ewald_cartesian_tables,
    compute_coulomb_potential_ei_discretized_dispatch,
    compute_coulomb_potential_ei_dispatch,
)
from jqmc.wavefunction import compute_kinetic_energy_all_elements
from tests.test_jqmc_kernel.test_gfmc_incremental_pot_state_ae_pbc import _ALAT, _build_ham
from tests.test_rs_kernel.test_gfmc_projection import (
    _EL_ZONES_PBC,
    _MESH_GP,
    _MESH_W,
    _xla_interval_n,
    _xla_step,
)

pytestmark = [pytest.mark.with_chdir]

_N_SUB_MAX = 12


def _start_config(ham):
    """Same-spin pairs at +-0.1 bohr along z around protons 0 (up) and 2 (dn): inside the floor, across the node."""
    nuclei = np.asarray(ham.structure_data.positions, dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0])
    r_up = np.stack([nuclei[0] + 0.1 * ez, nuclei[0] - 0.1 * ez])
    r_dn = np.stack([nuclei[2] + 0.1 * ez, nuclei[2] - 0.1 * ez])
    return r_up, r_dn


def _disc_row_selected(ham, r_up, r_dn):
    """Per electron: the kinetic elements flip sign and the ``ei_disc`` row exceeds ZV (the row enters ``V_diag``)."""
    cp = ham.coulomb_potential_data
    step = _xla_step(ham, r_up, r_dn, _ALAT, np.eye(3), "tmove")
    bare_up, bare_dn = compute_coulomb_potential_ei_dispatch(coulomb_potential_data=cp, r_up_carts=r_up, r_dn_carts=r_dn)
    disc_up, disc_dn = compute_coulomb_potential_ei_discretized_dispatch(
        coulomb_potential_data=cp, r_up_carts=r_up, r_dn_carts=r_dn, alat=_ALAT
    )
    bare = np.concatenate([np.asarray(bare_up), np.asarray(bare_dn)])
    disc = np.concatenate([np.asarray(disc_up), np.asarray(disc_dn)])
    kc = compute_kinetic_energy_all_elements(ham.wavefunction_data, r_up, r_dn)
    kc = np.concatenate([np.asarray(kc[0]).ravel(), np.asarray(kc[1]).ravel()]).real
    zv = bare + kc - step["nondiag"]
    return step["sign_flip"] & (disc > zv)


def _assert_interval_matches_reference(prod, ref, nsub, label):
    """Native interval vs the XLA reference machine: walker, key, liveness, then w_L / V_diag / e_L."""
    np.testing.assert_allclose(np.asarray(prod["r_up"]), ref["r_up"], atol=ATOL_PYTHON_FP64_LOOSE, rtol=RTOL_PYTHON_FP64_ZERO)
    np.testing.assert_allclose(np.asarray(prod["r_dn"]), ref["r_dn"], atol=ATOL_PYTHON_FP64_LOOSE, rtol=RTOL_PYTHON_FP64_ZERO)
    assert list(np.asarray(prod["final_key"], dtype=np.uint32)) == list(np.asarray(ref["key"], dtype=np.uint32))
    assert int(prod["n_pot_updates"]) == nsub
    atol, rtol = get_tolerance_xla_rust_consistency(_EL_ZONES_PBC, "medium")
    for k in ("w_L", "V_diag", "e_L"):
        np.testing.assert_allclose(
            float(np.real(prod[k])),
            float(np.real(ref[k])),
            atol=atol,
            rtol=rtol,
            err_msg=f"Rust interval vs XLA reference machine{label}: {k} at sub-step {nsub}",
        )


def _native_fresh_potential(ham, r_up, r_dn):
    """Fresh native recompute at one configuration: (ee + ii + bare el-ion rows, alat-floored el-ion rows)."""
    cp, sd = ham.coulomb_potential_data, ham.structure_data
    cell = np.asarray(sd.cell, float)
    eta, n_max = float(cp.ewald_data.eta), int(sd._n_max)
    images, g_vectors, g_factors = _ewald_cartesian_tables(cp.ewald_data)
    charges, positions = np.asarray(cp._effective_charges, float), np.asarray(sd.positions, float)
    ewald = (eta, images, g_vectors, g_factors, cell, n_max)
    ee = jqmc_rs.compute_ewald_potential_ee(r_up, r_dn, *ewald)
    ii = jqmc_rs.compute_ewald_potential_ii(charges, positions, eta, images, g_vectors, g_factors, cell)
    bare = np.asarray(jqmc_rs._ewald_ei_per_electron(r_up, r_dn, *ewald, charges, positions, None))
    floored = np.asarray(jqmc_rs._ewald_ei_per_electron(r_up, r_dn, *ewald, charges, positions, _ALAT))
    return float(ee) + float(ii) + float(np.sum(bare)), floored


def _assert_carried_potential_matches_recompute(ham, prod, nsub, label):
    """Same walk, same configuration, same backend: the carried diagonal potential equals a fresh recompute.

    ``v_pot_diag`` (ee + ii + bare el-ion rows) and ``ei_disc_rows`` (the
    alat-floored el-ion rows) are read from the native interval's carried state
    at its returned configuration and recomputed there by the native Ewald kernels.
    """
    potential, floored = _native_fresh_potential(ham, np.asarray(prod["r_up"]), np.asarray(prod["r_dn"]))
    np.testing.assert_allclose(
        float(prod["v_pot_diag"]),
        potential,
        atol=ATOL_GFMC_INCREMENTAL_TWIN,
        rtol=RTOL_GFMC_INCREMENTAL_TWIN,
        err_msg=f"carried vs recomputed diagonal potential{label} at sub-step {nsub}",
    )
    np.testing.assert_allclose(
        np.asarray(prod["ei_disc_rows"]),
        floored,
        atol=ATOL_GFMC_INCREMENTAL_TWIN,
        rtol=RTOL_GFMC_INCREMENTAL_TWIN,
        err_msg=f"carried vs recomputed floored el-ion rows{label} at sub-step {nsub}",
    )


@pytest.mark.light
def test_rust_ae_pbc_gfmc_n_interval_matches_full_recompute_per_substep():
    """Rust GFMC_n interval on the AE periodic fixture: carried w_L / V_diag / e_L == XLA reference machine at every sub-step."""
    ham = _build_ham()
    wf = ham.wavefunction_data
    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        True,
        False,
        want_force=False,
        want_gfmc=True,
    )
    r_up, r_dn = _start_config(ham)
    start = np.concatenate([r_up, r_dn])
    key = jax.random.PRNGKey(11)
    selected_moved = 0
    for nsub in range(1, _N_SUB_MAX + 1):
        args = (r_up, r_dn, _ALAT, -1.0, nsub, int(key[0]), int(key[1]), np.zeros((0, 3, 3)), _MESH_W, _MESH_GP)
        kw = dict(random_mesh=False, dltmove=False, nn=1)
        prod = ctx.run_gfmc_projection_n(*args, **kw)
        ref = _xla_interval_n(ham, r_up, r_dn, _ALAT, -1.0, nsub, key, "tmove")
        _assert_interval_matches_reference(prod, ref, nsub, "")
        _assert_carried_potential_matches_recompute(ham, prod, nsub, "")
        ru, rd = np.asarray(prod["r_up"]), np.asarray(prod["r_dn"])
        moved = np.any(np.concatenate([ru, rd]) != start, axis=1)
        selected_moved += int(np.count_nonzero(moved & _disc_row_selected(ham, ru, rd)))
    assert selected_moved > 0, "no sub-step selected the carried ei_disc row of a moved electron into V_diag"


#: Start offset and key of the floor-active walk: same-spin pairs at +-0.25 bohr
#: along z around protons 0 (up) and 2 (dn); with ``PRNGKey(0)`` a moved
#: electron lands inside the ``alat`` floor with a sign flip at sub-step 3, so
#: its carried ``ei_disc`` row differs from the bare row AND enters ``V_diag``.
_FLOOR_OFFSET = 0.25
_FLOOR_KEY = 0
_FLOOR_N_SUB = 4


def _floor_active_selected_moved(ham, start, r_up, r_dn):
    """Moved electrons whose selected ``ei_disc`` row differs from the bare row (the floor is active)."""
    cp = ham.coulomb_potential_data
    bare_up, bare_dn = compute_coulomb_potential_ei_dispatch(coulomb_potential_data=cp, r_up_carts=r_up, r_dn_carts=r_dn)
    disc_up, disc_dn = compute_coulomb_potential_ei_discretized_dispatch(
        coulomb_potential_data=cp, r_up_carts=r_up, r_dn_carts=r_dn, alat=_ALAT
    )
    bare = np.concatenate([np.asarray(bare_up), np.asarray(bare_dn)])
    disc = np.concatenate([np.asarray(disc_up), np.asarray(disc_dn)])
    moved = np.any(np.concatenate([r_up, r_dn]) != start, axis=1)
    floor_active = np.abs(disc - bare) > ATOL_GFMC_INCREMENTAL_TWIN
    return int(np.count_nonzero(moved & floor_active & _disc_row_selected(ham, r_up, r_dn)))


@pytest.mark.light
def test_rust_ae_pbc_gfmc_n_floor_active_carried_row_matches_full_recompute():
    """Rust GFMC_n interval where a moved electron's floor-active carried ``ei_disc`` row enters ``V_diag``.

    Same comparison as the test above (nsub = 1 .. ``_FLOOR_N_SUB`` from one
    key against the XLA reference machine, update counter == nsub), from the
    ``_FLOOR_OFFSET`` start. In
    addition some sub-step must select, into ``V_diag``, the carried
    ``ei_disc`` row of a moved electron that sits inside the ``alat`` floor
    (discretized row != bare row), so a carried row written with the bare
    value or a scaled value changes ``V_diag`` there.
    """
    ham = _build_ham()
    wf = ham.wavefunction_data
    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        True,
        False,
        want_force=False,
        want_gfmc=True,
    )
    nuclei = np.asarray(ham.structure_data.positions, dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0])
    r_up = np.stack([nuclei[0] + _FLOOR_OFFSET * ez, nuclei[0] - _FLOOR_OFFSET * ez])
    r_dn = np.stack([nuclei[2] + _FLOOR_OFFSET * ez, nuclei[2] - _FLOOR_OFFSET * ez])
    start = np.concatenate([r_up, r_dn])
    key = jax.random.PRNGKey(_FLOOR_KEY)
    floor_selected = 0
    for nsub in range(1, _FLOOR_N_SUB + 1):
        args = (r_up, r_dn, _ALAT, -1.0, nsub, int(key[0]), int(key[1]), np.zeros((0, 3, 3)), _MESH_W, _MESH_GP)
        kw = dict(random_mesh=False, dltmove=False, nn=1)
        prod = ctx.run_gfmc_projection_n(*args, **kw)
        ref = _xla_interval_n(ham, r_up, r_dn, _ALAT, -1.0, nsub, key, "tmove")
        _assert_interval_matches_reference(prod, ref, nsub, " (floor start)")
        _assert_carried_potential_matches_recompute(ham, prod, nsub, " (floor start)")
        ru, rd = np.asarray(prod["r_up"]), np.asarray(prod["r_dn"])
        floor_selected += _floor_active_selected_moved(ham, start, ru, rd)
    assert floor_selected > 0, "no sub-step selected a floor-active carried ei_disc row of a moved electron"
