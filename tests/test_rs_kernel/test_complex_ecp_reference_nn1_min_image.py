"""Production complex ECP of the native VMC e_L picks the minimum-image nearest nucleus (issue #171).

``jqmc_rs.compute_local_energy_fast_complex`` evaluates the ECP non-local term
with the rank-1 production kernel at ``nn = 1``. Its nearest-nucleus filter
ranks the ECP nuclei by minimum-image distance. The Rust result is compared
with the straightforward Python ECP oracle on the same configurations.

Witness: the committed lithium_k025 ccECP twist cell (Li bcc, two ECP nuclei,
k != Gamma), one up and one down electron. The home-cell copy ``Xw`` puts each
electron within about 1 bohr of a home-cell nucleus; ``X = Xw + lattice
vectors`` moves each electron next to an IMAGE of that nucleus, where the raw
Cartesian distance ranks the other nucleus first.

Independent references (each precision mode on its own, precision policy
of #163: mixed-vs-full is required only for analytical-vs-AD comparisons):
(1) lattice-translation invariance of E_L for a Bloch twist wavefunction
(``Psi(r + L) = exp(i k.L) Psi(r)``): the production e_L at ``X`` equals the
production e_L at ``Xw``, where the raw and the minimum-image rankings agree;
(2) the brute-force image search of ``tests/_ecp_min_image_reference.py``
establishes the input validity (the minimum-image nearest nucleus at ``X`` is
the one at ``Xw`` and differs from the raw nearest one); (3) the production e_L
equals the Python debug at both ``X`` and ``Xw``. In mixed precision the same
comparisons run mixed-vs-mixed at the existing zone tolerances of the active policy.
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

import numpy as np
import pytest
import jqmc_rs

from jqmc._precision import get_tolerance_min
from jqmc.coulomb_potential import (
    _compute_ecp_non_local_parts_nearest_neighbors_debug,
    compute_ecp_non_local_parts_nearest_neighbors_holomorphic,
    icosahedron_sym_mesh_Nv12,
)
from jqmc.determinant import compute_geminal_all_elements
from jqmc.hamiltonians import compute_local_energy
from tests._ecp_min_image_reference import min_image_distances
from tests.test_rs_kernel._rs_fixtures import rs_ham

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

# Zones of the native complex local energy; local so the static tolerance
# resolver sees the exact budget.
_ZONES = (
    "ao_eval",
    "ao_grad_lap",
    "mo_eval",
    "jastrow_eval",
    "jastrow_grad_lap",
    "det_eval",
    "wf_kinetic",
    "coulomb",
    "ewald",
    "local_energy",
)
# (lattice shift of the up electron, lattice shift of the down electron), in cell-vector units.
_SHIFTS = {
    "shift0": ((1, 1, 0), (-1, 0, 0)),
    "shift1": ((1, 1, 1), (-1, -1, 0)),
    "shift2": ((-1, 1, 1), (0, -2, 1)),
    "shift3": ((2, -1, 3), (-3, 1, 0)),
}
# Production fixture patterns.
_ROUTES = {
    "jnone": "twist_sphepgto_jnone",
    "j123": "twist_sphepgto_j123",
}


def _mesh():
    return (
        np.asarray(icosahedron_sym_mesh_Nv12.weights, dtype=np.float64),
        np.asarray(icosahedron_sym_mesh_Nv12.grid_points, dtype=np.float64),
    )


def _configurations(ham, shift):
    """Home-cell copy ``Xw`` (each electron near its own nucleus) and ``X = Xw + lattice vectors``."""
    cell = np.asarray(ham.structure_data.cell, dtype=np.float64)
    pos = np.asarray(ham.structure_data.positions, dtype=np.float64)
    noise = np.random.default_rng(5).normal(scale=0.3, size=(2, 3))
    up_w = (pos[0] + noise[0])[None]
    dn_w = (pos[1] + noise[1])[None]
    shift_up, shift_dn = (np.asarray(s, dtype=np.float64) for s in _SHIFTS[shift])
    return (up_w + shift_up @ cell, dn_w + shift_dn @ cell), (up_w, dn_w)


def _assert_input_valid(ham, x, xw):
    """Brute-force image search: X sits next to an image of the Xw nucleus, which the raw distance ranks wrong."""
    cell = np.asarray(ham.structure_data.cell, dtype=np.float64)
    pos = np.asarray(ham.structure_data.positions, dtype=np.float64)
    r_x, r_w = np.vstack(x), np.vstack(xw)
    nearest_x = np.argmin(min_image_distances(pos, cell, r_x), axis=1)
    nearest_w = np.argmin(min_image_distances(pos, cell, r_w), axis=1)
    raw_x = np.argmin(np.linalg.norm(pos[None] - r_x[:, None], axis=-1), axis=1)
    raw_w = np.argmin(np.linalg.norm(pos[None] - r_w[:, None], axis=-1), axis=1)
    assert nearest_x.tolist() == nearest_w.tolist() == raw_w.tolist()
    assert np.all(raw_x != nearest_x), "the raw Cartesian distance must rank the wrong nucleus at X"


def _e_L(ham, up, dn):
    w, gp = _mesh()
    G = np.asarray(compute_geminal_all_elements(ham.wavefunction_data.geminal_data, up, dn), dtype=np.complex128)
    inv = np.ascontiguousarray(np.linalg.inv(G))
    return complex(*jqmc_rs.compute_local_energy_fast_complex(ham, up, dn, w, gp, inv))


def _debug_e_L(ham, up, dn):
    """XLA local energy with its ECP term replaced by the straightforward Python oracle."""
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    production_ecp = complex(
        compute_ecp_non_local_parts_nearest_neighbors_holomorphic(cp, wf, up, dn, np.eye(3), NN=1, Nv=12)[3]
    )
    debug_ecp = complex(_compute_ecp_non_local_parts_nearest_neighbors_debug(cp, wf, up, dn, np.eye(3), NN=1, Nv=12)[3])
    return complex(compute_local_energy(ham, up, dn, np.eye(3))) - production_ecp + debug_ecp


def _energies(ham, x, xw):
    return {
        "production_X": _e_L(ham, *x),
        "production_Xw": _e_L(ham, *xw),
        "debug_X": _debug_e_L(ham, *x),
        "debug_Xw": _debug_e_L(ham, *xw),
    }


@pytest.mark.parametrize("shift", sorted(_SHIFTS))
@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_native_complex_vmc_e_L_production_ecp_selects_min_image_nearest_nucleus(route, shift):
    """The nn = 1 production ECP e_L is translation invariant and equals the Python debug."""
    pattern = _ROUTES[route]
    base = rs_ham(pattern)
    assert base.structure_data.pbc_flag and base.coulomb_potential_data.ecp_flag
    x, xw = _configurations(base, shift)
    _assert_input_valid(base, x, xw)

    got = _energies(base, x, xw)
    for key, value in got.items():
        assert np.isfinite(value), f"{key} = {value} is not finite"
    atol, rtol = get_tolerance_min(_ZONES, "strict")
    # Complex comparisons: |a - b| <= atol + rtol |b| on the complex modulus (Re and Im together).
    np.testing.assert_allclose(got["production_X"], got["production_Xw"], atol=atol, rtol=rtol, err_msg="lattice translation")
    np.testing.assert_allclose(got["production_X"], got["debug_X"], atol=atol, rtol=rtol, err_msg="production vs debug at X")
    np.testing.assert_allclose(got["production_Xw"], got["debug_Xw"], atol=atol, rtol=rtol, err_msg="production vs debug at Xw")
