"""Real-source tiled pGTO+B-spline composite blocks versus ordinary explicit supercells."""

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

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from jqmc._setting import get_tol_hdf5_roundtrip
from jqmc._precision import get_tolerance_min
from jqmc.atomic_orbital import (
    AOs_bspline_complex_data,
    AOs_cart_pgto_complex_data,
    AOs_composite_data,
    AOs_sphe_pgto_complex_data,
)
from jqmc.determinant import SD_data, compute_det_geminal_all_elements
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jqmc_tool import _cli
from jqmc.molecular_orbital import compute_MOs, compute_MOs_value_grad_lap
from jqmc.orbital_tiling import compute_tiled_orbitals_value_grad_lap
from tests._test_data_cache import qe_example_files_root
from tests.test_jqmc_kernel._orbital_tiling_reference import (
    explicit_supercell_composite,
    explicit_supercell_composite_parts,
)
from tests.test_rs_kernel._rs_fixtures import draw_well_conditioned_cfg

pytestmark = [pytest.mark.heavy, pytest.mark.without_chdir]

_SAVES = {"restricted": "Li_tiling_sectors/out/li_tiling.save", "independent": "O_tiling_sectors/out/o_tiling.save"}
_TWISTS = {"gamma": "0 0 0", "general": "0.22 0.13 0.09"}


@pytest.fixture(scope="module")
def _conversions(tmp_path_factory):
    """Cache one public-CLI conversion per sector for the comparison and round-trip tests."""
    return {}


def _convert(conversions, tmp_path_factory, spin, mode):
    """Convert one actual QE sector through the public CLI into a tiled pgto+bspline HDF5 file."""
    if (spin, mode) not in conversions:
        output = tmp_path_factory.mktemp(f"pgto_bspline_{spin}_{mode}") / "tiled.h5"
        arguments = ["qe", str(qe_example_files_root() / _SAVES[spin]), "-k", "pgto+bspline", "--tiling", "2 1 1"]
        arguments += ["--supertwist", _TWISTS[mode], "-j1", "0.5", "-j2", "0.7", "-j3", "ao-small", "-o", str(output)]
        result = CliRunner().invoke(_cli, arguments)
        assert result.exit_code == 0, (result.output, result.exception)
        conversions[spin, mode] = output
    return conversions[spin, mode]


def _probes(ham, seed):
    up, dn = draw_well_conditioned_cfg(ham, seed=seed, scale=0.6)
    cell = np.asarray(ham.structure_data.cell)
    # Interior electrons and the same electrons outside the physical cell.
    return np.asarray(up), np.asarray(dn), lambda r: np.concatenate([r, r + cell[0], r - cell[1]])


def _reference_sd(sd):
    return SD_data.build(
        num_electron_up=sd.num_electron_up,
        num_electron_dn=sd.num_electron_dn,
        mos_up=explicit_supercell_composite(sd.orb_data_up_spin),
        mos_dn=explicit_supercell_composite(sd.orb_data_dn_spin),
        time_reversal=False,
    )


@pytest.mark.parametrize("spin", list(_SAVES))
@pytest.mark.parametrize("mode", list(_TWISTS))
def test_tiled_pgto_bspline_matches_explicit_supercell(_conversions, tmp_path_factory, spin, mode):
    """Both children contribute; XLA VGL and determinants equal the ordinary supercell.

    Native Rust parity of the same conversions lives in
    ``tests/test_rs_kernel/test_orbital_tiling_pgto_bspline.py``.
    """
    ham = Hamiltonian_data.load_from_hdf5(_convert(_conversions, tmp_path_factory, spin, mode))
    sd = ham.wavefunction_data.geminal_data
    up, dn, outside = _probes(ham, seed=37)
    atol, rtol = get_tolerance_min(("ao_eval", "ao_grad_lap", "mo_eval", "tiling_eval", "det_grad_lap"), "medium")
    reference = _reference_sd(sd)
    for orbitals, mos, positions in (
        (sd.orb_data_up_spin, reference.orb_data_up_spin, up),
        (sd.orb_data_dn_spin, reference.orb_data_dn_spin, dn),
    ):
        probes = outside(positions)
        for block in orbitals.blocks:
            assert type(block.backend) is AOs_composite_data
            pgto, spline = block.backend.children
            assert type(pgto) in (AOs_cart_pgto_complex_data, AOs_sphe_pgto_complex_data)
            assert type(spline) is AOs_bspline_complex_data
            # k-local children: one primitive k and the primitive cell, no SC grid.
            np.testing.assert_array_equal(spline.k_point, pgto.k_point)
            assert spline.structure_data.natom == pgto.structure_data.natom == orbitals.primitive_structure.natom
        # Neither a zero residual nor a zero GTO part may masquerade as composite coverage.
        for part in explicit_supercell_composite_parts(orbitals):
            assert np.linalg.norm(np.asarray(compute_MOs(part, probes))) > atol
        expected = compute_MOs_value_grad_lap(mos, probes)
        xla = compute_tiled_orbitals_value_grad_lap(orbitals, probes)
        for x, e in zip(xla, expected, strict=True):
            assert np.isfinite(x).all() and np.isfinite(e).all()
            np.testing.assert_allclose(x, e, atol=atol, rtol=rtol)
    xla_det = complex(compute_det_geminal_all_elements(sd, up, dn))
    reference_det = complex(compute_det_geminal_all_elements(reference, up, dn))
    np.testing.assert_allclose(xla_det, reference_det, atol=atol, rtol=rtol)


@pytest.mark.parametrize("spin", list(_SAVES))
@pytest.mark.parametrize("mode", list(_TWISTS))
def test_tiled_pgto_bspline_hdf5_roundtrip_keeps_primitive_blocks(_conversions, tmp_path_factory, spin, mode, tmp_path):
    """Reload and resave retain k-local composite blocks and reproduce VGL and determinants."""
    original = Hamiltonian_data.load_from_hdf5(_convert(_conversions, tmp_path_factory, spin, mode))
    path = tmp_path / "resaved.h5"
    original.save_to_hdf5(path)
    with h5py.File(path, "r") as file:
        for spin in ("up", "dn"):
            provider = file[f"wavefunction_data/geminal_data/orb_data_{spin}_spin"]
            assert provider.attrs["_class_name"] == "TiledOrbitalSet_data"
    restored = Hamiltonian_data.load_from_hdf5(path)
    restored.sanity_check()
    sd, saved = original.wavefunction_data.geminal_data, restored.wavefunction_data.geminal_data
    up, dn, outside = _probes(original, seed=41)
    atol, rtol = get_tol_hdf5_roundtrip("strict")
    for before, after in ((sd.orb_data_up_spin, saved.orb_data_up_spin), (sd.orb_data_dn_spin, saved.orb_data_dn_spin)):
        assert (after.tiling_matrix, after.supertwist) == (before.tiling_matrix, before.supertwist)
        for old, new in zip(before.blocks, after.blocks, strict=True):
            assert new.source_band_indices == old.source_band_indices and new.conjugate == old.conjugate
            assert [type(c) for c in new.backend.children] == [type(c) for c in old.backend.children]
            assert new.backend.children[1].spline_shape == old.backend.children[1].spline_shape
            assert all(c.structure_data.natom == before.primitive_structure.natom for c in new.backend.children)
        for actual, expected in zip(
            compute_tiled_orbitals_value_grad_lap(after, outside(up)),
            compute_tiled_orbitals_value_grad_lap(before, outside(up)),
            strict=True,
        ):
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
    np.testing.assert_allclose(
        compute_det_geminal_all_elements(saved, up, dn), compute_det_geminal_all_elements(sd, up, dn), atol=atol, rtol=rtol
    )
