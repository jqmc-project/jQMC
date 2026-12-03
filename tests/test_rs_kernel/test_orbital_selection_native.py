"""Native Rust parity of an occupation-selected metallic tiled conversion."""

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
from jqmc._setting import get_tolerance_xla_rust_consistency
from jqmc.coulomb_potential import icosahedron_sym_mesh_Nv12
from jqmc.determinant import compute_geminal_all_elements
from tests.test_jqmc_kernel.test_orbital_selection import _metallic_tiled_conversion
from tests.test_jqmc_kernel.test_orbital_tiling_source_routes import _energy_components

pytestmark = [pytest.mark.heavy, pytest.mark.without_chdir]
_XLA_ENTRIES = (
    "jqmc.orbital_tiling.compute_tiled_orbitals",
    "jqmc.orbital_tiling.compute_tiled_orbitals_value_grad_lap",
    "jqmc.determinant.compute_tiled_orbitals",
    "jqmc.determinant.compute_tiled_orbitals_value_grad_lap",
)


def test_native_metallic_tiled_conversion_energy_matches_xla(tmp_path, monkeypatch):
    """Native kinetic and local energy of the empty-k-block smeared tiled conversion equal XLA.

    The XLA reference against the explicit supercell lives in
    ``tests/test_jqmc_kernel/test_orbital_selection.py``.
    """
    # XLA references, as in tests/test_jqmc_kernel; the jqmc_rs calls are direct.
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    ham, up, dn = _metallic_tiled_conversion(tmp_path)
    actual = _energy_components(ham, up, dn)

    def forbidden(*unused_args, **unused_kwargs):
        pytest.fail("the native energy called the XLA tiled orbitals")

    for entry in _XLA_ENTRIES:
        monkeypatch.setattr(entry, forbidden)
    wf = ham.wavefunction_data
    inverse = np.asarray(np.linalg.inv(np.asarray(compute_geminal_all_elements(wf.geminal_data, up, dn))), complex)
    mesh = icosahedron_sym_mesh_Nv12
    weights, points = np.asarray(mesh.weights, float), np.asarray(mesh.grid_points, float)
    kinetic = complex(*jqmc_rs.compute_kinetic_withj_complex(wf.geminal_data, wf.jastrow_data, up, dn))
    energy = complex(*jqmc_rs.compute_local_energy_fast_complex(ham, up, dn, weights, points, inverse))
    natol, nrtol = get_tolerance_xla_rust_consistency(
        ("tiling_grad", "tiling_lap", "ao_eval", "ao_grad_lap", "jastrow_grad_lap", "wf_kinetic", "coulomb"), level="medium"
    )
    np.testing.assert_allclose([kinetic, energy - kinetic, energy], actual, atol=natol, rtol=nrtol)
