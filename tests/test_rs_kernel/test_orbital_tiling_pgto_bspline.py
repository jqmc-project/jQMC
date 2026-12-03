"""Native Rust parity of real-source tiled pGTO+B-spline composite blocks."""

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
from jqmc.atomic_orbital import AOs_bspline_complex_data, AOs_composite_data
from jqmc.determinant import compute_det_geminal_all_elements, compute_geminal_all_elements
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.orbital_tiling import compute_tiled_orbitals_value_grad_lap
from tests.test_jqmc_kernel.test_orbital_tiling_pgto_bspline import _SAVES, _TWISTS, _convert, _probes
from tests.test_jqmc_kernel.test_orbital_tiling_source_routes import (
    test_six_source_routes_energy_force_stress as _source_route_checks,
)

pytestmark = [pytest.mark.heavy, pytest.mark.without_chdir]
_XLA_ENTRIES = (
    "jqmc.orbital_tiling.compute_tiled_orbitals",
    "jqmc.orbital_tiling.compute_tiled_orbitals_value_grad_lap",
    "jqmc.determinant.compute_tiled_orbitals",
    "jqmc.determinant.compute_tiled_orbitals_value_grad_lap",
)


@pytest.fixture(scope="module")
def _conversions(tmp_path_factory):
    """Cache one public-CLI conversion per sector."""
    return {}


@pytest.mark.parametrize("spin", list(_SAVES))
@pytest.mark.parametrize("mode", list(_TWISTS))
def test_native_tiled_pgto_bspline_vgl_and_geminal_match_xla(_conversions, tmp_path_factory, spin, mode, monkeypatch):
    """Native VGL, geminal matrix and determinant of the real-source composite equal XLA."""
    # XLA references; every jqmc_rs call below is a direct native call.
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    ham = Hamiltonian_data.load_from_hdf5(_convert(_conversions, tmp_path_factory, spin, mode))
    sd = ham.wavefunction_data.geminal_data
    up, dn, outside = _probes(ham, seed=37)
    for orbitals, positions in ((sd.orb_data_up_spin, up), (sd.orb_data_dn_spin, dn)):
        assert all(
            type(block.backend) is AOs_composite_data and type(block.backend.children[1]) is AOs_bspline_complex_data
            for block in orbitals.blocks
        )
        probes = outside(positions)
        xla = compute_tiled_orbitals_value_grad_lap(orbitals, probes)
        native = jqmc_rs.compute_tiled_orbitals_vgl(orbitals, probes)
        for index, (x, n) in enumerate(zip(xla, native, strict=True)):
            zones = ("ao_eval", "tiling_eval") if index == 0 else ("ao_grad_lap", "tiling_grad", "tiling_lap")
            natol, nrtol = get_tolerance_xla_rust_consistency(zones)
            np.testing.assert_allclose(n, x, atol=natol, rtol=nrtol)
    xla_geminal = np.asarray(compute_geminal_all_elements(sd, up, dn))
    xla_det = complex(compute_det_geminal_all_elements(sd, up, dn))
    with monkeypatch.context() as context:
        for entry in _XLA_ENTRIES:
            context.setattr(entry, lambda *args, **kwargs: pytest.fail("native tiled evaluation called XLA"))
        native_geminal = np.asarray(jqmc_rs.compute_geminal_complex(sd, up, dn))
    natol, nrtol = get_tolerance_xla_rust_consistency(("tiling_eval", "ao_eval", "det_eval"))
    np.testing.assert_allclose(native_geminal, xla_geminal, atol=natol, rtol=nrtol)
    np.testing.assert_allclose(np.linalg.det(native_geminal), xla_det, atol=natol, rtol=nrtol)


@pytest.mark.parametrize("mode", ["gamma", "general", "average"])
@pytest.mark.parametrize("family", ["j123", "dtn"])
@pytest.mark.parametrize("independent", [False, True])
def test_native_pgto_bspline_source_route_energy_force_stress(tmp_path, mode, family, independent, monkeypatch):
    """The QE pgto+bspline source route under the native precision policy.

    Runs the shared source-route checks (explicit supercell, autodiff and the
    direct jqmc_rs energy, force and stress calls) in this suite, so the
    selected precision mode configures both the Python and the native policy.
    """
    # XLA references, as in tests/test_jqmc_kernel; the jqmc_rs calls are direct.
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    _source_route_checks(tmp_path, "qe", "pgto+bspline", mode, family, independent, monkeypatch)
