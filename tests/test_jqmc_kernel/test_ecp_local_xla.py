"""XLA rows moved from ``tests/test_rs_kernel/test_ecp_local.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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


from jqmc.coulomb_potential import compute_ecp_local_parts_all_pairs
from tests._ecp_min_image_reference import ecp_local_reference_per_electron
from tests._ecp_min_image_reference import far_electrons
from tests._ecp_min_image_reference import min_image_distances
from tests._ecp_min_image_reference import single_nucleus_ecp_on
from tests._ecp_min_image_reference import synthetic_h2_ecp
from tests._mixed_ecp_ae_reference import MIXED_AE_R_UP
from tests._mixed_ecp_ae_reference import mixed_ecp_ae_reference
from tests._mixed_ecp_ae_reference import mixed_ecp_ae_system
import numpy as np
import pytest
from tests.test_rs_kernel.test_ecp_local import (
    _NN_SHIFTS,
    _PBC_CELLS,
    _ZONES_ECP_NONLOCAL,
    _assert_raw_distance_misses,
    _h4_wavefunction,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize(
    "ecp_atom,nn",
    [(0, 1), (0, 2), (1, 1)],
    ids=("trailing_ae_nn1", "trailing_ae_nn2", "leading_ae_nn1"),
)
@pytest.mark.parametrize("backend", ["xla"])
def test_ecp_nonlocal_mixed_ecp_all_electron_matches_independent_projection(backend, ecp_atom, nn):
    """Non-local ECP of a mixed ECP/all-electron molecule equals an independent projection.

    The NN nearest-neighbour projector ranks ECP nuclei only (an all-electron
    nucleus never hosts a projector and never displaces an ECP centre), and the
    per-atom ECP tables cover every atom, so an all-electron atom listed after
    the last ECP atom projects nothing instead of inheriting another atom's ECP.
    trailing_ae: ECP on nucleus 0, all-electron nucleus 1 listed last; leading_ae:
    all-electron nucleus 0, ECP on nucleus 1. In each layout one electron is
    nearer the all-electron nucleus. NN=2 exceeds the number of ECP nuclei, so the
    second slot reaches the all-electron nucleus, whose ECP table row must be empty.
    XLA runs the plain and the inverse-update (production LRDMC/e_L) evaluators;
    Rust runs its non-local kernel with the same NN. The reference is the ideal
    float64 physical value; XLA runs at its configured precision (in the mixed
    mode the ao_eval zone is float32, the Coulomb/determinant accumulation float64),
    the Rust route computes in fp64 only, and each is judged at the strict tolerance
    of the zones on its own path in its mode.
    """
    from jqmc._precision import get_tolerance_min
    from jqmc.coulomb_potential import (
        compute_ecp_non_local_parts_nearest_neighbors,
        compute_ecp_non_local_parts_nearest_neighbors_fast_update,
    )
    from jqmc.determinant import compute_geminal_all_elements

    cp, wf = mixed_ecp_ae_system(ecp_atom)
    gem = wf.geminal_data
    r_up = MIXED_AE_R_UP.copy()
    r_dn = np.empty((0, 3))
    RT = np.eye(3)
    *_, sum_plain = compute_ecp_non_local_parts_nearest_neighbors(cp, wf, r_up, r_dn, RT, NN=nn, Nv=6)
    a_inv = np.linalg.inv(np.asarray(compute_geminal_all_elements(gem, r_up, r_dn), dtype=np.float64))
    *_, sum_fast = compute_ecp_non_local_parts_nearest_neighbors_fast_update(cp, wf, r_up, r_dn, RT, a_inv, NN=nn, Nv=6)
    values = [float(np.real(sum_plain)), float(np.real(sum_fast))]
    reference = mixed_ecp_ae_reference(ecp_atom)
    atol, rtol = get_tolerance_min(("coulomb", "ao_eval", "det_eval", "det_ratio"), "strict")
    for value in values:
        assert np.isfinite(value)
        np.testing.assert_allclose(value, reference, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("cellname", _PBC_CELLS)
@pytest.mark.parametrize("backend", ["xla"])
def test_ecp_local_parts_all_pairs_pbc_brute_force_images(backend, cellname):
    """Periodic local ECP energy equals the brute-force minimum-image sum.

    Rust row: the exported ``jqmc_rs.compute_ecp_local_parts_all_pairs`` must read
    the cell from ``structure_data`` and take the minimum image, like every
    production Rust caller. XLA row: the public ``compute_ecp_local_parts_all_pairs``.
    """
    import jax.numpy as jnp

    from jqmc._precision import get_tolerance

    cp = synthetic_h2_ecp(cellname)
    r_all = far_electrons(cellname, 5)
    r_up, r_dn = r_all[:3], r_all[3:]
    expected = float(np.sum(ecp_local_reference_per_electron(cp, r_all)))
    atol, rtol = get_tolerance("coulomb", "strict")
    _assert_raw_distance_misses(cp, r_all, expected, atol, rtol)
    actual = float(compute_ecp_local_parts_all_pairs(cp, jnp.asarray(r_up), jnp.asarray(r_dn)))
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=f"{backend} {cellname}")


@pytest.mark.light
@pytest.mark.parametrize("cellname", ["cubic", "skew"])
@pytest.mark.parametrize("backend", ["xla"])
def test_ecp_nonlocal_nearest_nucleus_pbc_brute_force_images(backend, cellname):
    """The NN=1 non-local ECP filter picks the minimum-image nearest nucleus.

    Only nucleus 0 carries non-zero ECP terms, and every electron sits within
    0.25 bohr of an image of nucleus 0 but several cells away from the home
    cell. The brute-force image search confirms nucleus 0 is each electron's
    nearest nucleus, so the NN=1 energy must equal the all-pairs energy. A
    filter that ranks nuclei by the raw distance picks another (zero-term)
    nucleus for some electron and drops its contribution. All-pairs is
    ``nn=0`` on Rust and ``NN=natom`` on XLA.
    """
    import jax.numpy as jnp

    from jqmc._precision import get_tolerance_min

    sd, wf = _h4_wavefunction(cellname)
    cp = single_nucleus_ecp_on(sd, active=0)
    cell = np.asarray(sd.cell, dtype=np.float64)
    pos = np.asarray(sd.positions, dtype=np.float64)
    rng = np.random.default_rng(11)
    r_all = pos[0] + rng.normal(scale=0.25, size=(4, 3)) + _NN_SHIFTS @ cell
    r_up, r_dn = r_all[:2], r_all[2:]
    # Brute-force reference: nucleus 0 is the nearest image for every electron ...
    assert np.all(np.argmin(min_image_distances(pos, cell, r_all), axis=1) == 0)
    # ... while the raw distance ranks another nucleus first for some electron.
    raw = np.linalg.norm(pos[None, :, :] - r_all[:, None, :], axis=-1)
    assert np.any(np.argmin(raw, axis=1) != 0), "vacuous geometry: raw and minimum-image nearest agree"
    atol, rtol = get_tolerance_min(_ZONES_ECP_NONLOCAL, level="strict")
    RT = np.eye(3)
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    def nn_energy(nn):
        return float(
            compute_ecp_non_local_parts_nearest_neighbors(
                cp, wf, jnp.asarray(r_up), jnp.asarray(r_dn), jnp.asarray(RT), NN=nn, Nv=6
            )[-1]
        )

    # The XLA all-pairs entry rejects PBC; NN = natom keeps every nucleus.
    nn1, all_pairs = nn_energy(1), nn_energy(len(pos))
    assert abs(all_pairs) > atol, f"vacuous: all-pairs non-local energy {all_pairs} is ~0"
    np.testing.assert_allclose(nn1, all_pairs, atol=atol, rtol=rtol, err_msg=f"{backend} {cellname}")
