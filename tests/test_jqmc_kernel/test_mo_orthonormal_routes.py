"""Every route that produces a geminal MO set stores it orthonormal in its AO overlap and keeps the state.

Each producer route (the TREXIO reader for single-twist, twist-average and tiled
inputs; the tiled QE converter for every kind; the tiled B-spline builder; the
geminal conversions; the Cartesian to spherical conversion of MO-basis
geminals; the optimizer MO step) is run on committed fixtures. Its
output passes the production refusal check
(:py:func:`jqmc.hamiltonians._require_mo_orthonormality`), which evaluates every
channel (one ``MO_ORTHONORMALITY`` record per channel, no skip), and an
independent dense or quadrature Gram matrix where the basis is small. The
state is compared with the same route with its orthonormalization step
replaced by the identity: an SD changes by one constant factor at seeded
configurations, an AGP / AGPn geminal matrix is unchanged.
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

import logging
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from jqmc import orbital_tiling, qe_orbital_tiling, qe_to_jqmc
from jqmc._precision import get_tolerance, get_tolerance_min
from jqmc.atomic_orbital import AOs_sphe_gto_data, compute_overlap_matrix
from jqmc.coulomb_potential import Coulomb_potential_data
from jqmc.determinant import (
    AGP_data,
    AGPn_data,
    SD_data,
    compute_det_geminal_all_elements,
    compute_geminal_all_elements,
    mo_orthonormality_atol,
    to_AGP,
    to_AGPn,
)
from jqmc.hamiltonians import Hamiltonian_data, _require_mo_orthonormality
from jqmc.jastrow_factor import Jastrow_data
from jqmc.molecular_orbital import MOs_data
from jqmc.orbital_tiling import TiledOrbitalSet_data
from jqmc.structure import Structure_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data, with_orbital_tangent_metrics
from tests._orthonormal_fixture_mos import loewdin_rows
from tests._pairing_matrix_norm import normalized_pairing, orbital_gram
from tests.test_jqmc_kernel.test_qe_orbital_tiling import _explicit_supercell_pw_sd, _synthetic_source

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
_NUM_CONFIGURATIONS = 8


@contextmanager
def _without(module, name, identity):
    """Replace one orthonormalization step by ``identity`` (the route's pre-orthonormalization state)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, name, identity)
        yield


def _assert_checked_and_orthonormal(geminal, caplog):
    """The production check accepts ``geminal`` and records one evaluation per channel (no skip)."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="jqmc"):
        _require_mo_orthonormality(Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data()))
    records = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MO orthonormality (")]
    expected = 1 if geminal.orb_data_dn_spin is geminal.orb_data_up_spin else 2
    assert len(records) == expected, records


def _dense_residual(orb_data):
    """``max|conj(C) S C^T - I|`` with the dense production overlap (dense or identity MOs)."""
    overlap = np.asarray(compute_overlap_matrix(orb_data.aos_data))
    coefficients = np.eye(overlap.shape[0]) if orb_data.identity else np.asarray(orb_data.mo_coefficients)
    gram = coefficients.conj() @ overlap @ coefficients.T
    return float(np.max(np.abs(gram - np.eye(gram.shape[0]))))


def _configurations(structure, geminal, seed):
    rng = np.random.default_rng(seed)
    positions = np.asarray(structure.positions)
    out = []
    for _ in range(_NUM_CONFIGURATIONS):
        if structure.pbc_flag:
            cell = np.asarray(structure.cell)
            up = rng.random((geminal.num_electron_up, 3)) @ cell
            dn = rng.random((geminal.num_electron_dn, 3)) @ cell
        else:
            up = positions[np.arange(geminal.num_electron_up) % len(positions)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_up, 3)
            )
            dn = positions[np.arange(geminal.num_electron_dn) % len(positions)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_dn, 3)
            )
        out.append((up, dn))
    return out


def _assert_constant_det_ratio(new, old, structure, seed):
    """``det(new) / det(old)`` is one constant (modulus and phase) at seeded configurations."""
    ratios = np.array(
        [
            complex(compute_det_geminal_all_elements(new, up, dn)) / complex(compute_det_geminal_all_elements(old, up, dn))
            for up, dn in _configurations(structure, new, seed)
        ]
    )
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    assert np.all(np.isfinite(ratios))
    np.testing.assert_allclose(ratios / ratios[0], np.ones(ratios.size), atol=atol, rtol=rtol)


def _assert_same_geminal(new, old, structure, seed):
    """The geminal matrix is unchanged at seeded configurations (relative to its largest entry)."""
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    for up, dn in _configurations(structure, new, seed):
        expected = np.asarray(compute_geminal_all_elements(old, up, dn))
        actual = np.asarray(compute_geminal_all_elements(new, up, dn))
        np.testing.assert_allclose(actual, expected, atol=atol * float(np.max(np.abs(expected))), rtol=rtol)


def _identity_orthonormalized(self):
    return self


# ---------------------------------------------------------------------------
# TREXIO reader: single twist, twist average and tiled sectors
# ---------------------------------------------------------------------------
def _perturbed_copy(tmp_path, name):
    """Copy of a TREXIO fixture whose MOs are no longer orthonormal (the occupations are unchanged).

    Every MO row ``i`` is scaled by ``1 + 0.05 (1 + i mod 7)`` and, for every spin
    and k point, the first occupied row gains 0.3 times the second occupied
    row, so the occupied rows of the source span the same space but have a
    Gram matrix far from the identity.
    """
    import shutil

    import h5py

    path = tmp_path / name
    shutil.copyfile(_TREXIO_DIR / name, path)
    with h5py.File(path, "r+") as f:
        group = f["mo"]
        occupied = np.asarray(group["mo_occupation"]) > 0.0
        spin = np.asarray(group["mo_spin"])
        k_point = np.asarray(group["mo_k_point"]) if "mo_k_point" in group else np.zeros(spin.size, dtype=int)
        for dataset in [d for d in ("mo_coefficient", "mo_coefficient_im") if d in group]:
            values = np.asarray(group[dataset])
            values = values * (1.0 + 0.05 * (1 + np.arange(values.shape[0]) % 7))[:, None]
            for s_value in np.unique(spin):
                for k_value in np.unique(k_point):
                    rows = np.flatnonzero(occupied & (spin == s_value) & (k_point == k_value))
                    if rows.size >= 2:
                        values[rows[0]] = values[rows[0]] + 0.3 * values[rows[1]]
            group[dataset][...] = values
    return str(path)


_TREXIO_SINGLE = [
    "H2_ae_ccpvdz_sphe.h5",
    "N_ae_ccpvdz_cart.h5",
    "water_ccecp_ccpvqz.h5",
    "H4_pbc_ae_cart.h5",
    "Li_pbc_ae_ccpvdz_sphe.h5",
    "H4_pbc_ae_k025_cart.h5",
]


@pytest.mark.parametrize("trexio_file", _TREXIO_SINGLE)
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_trexio_reader_stores_orthonormal_occupied_rows_and_keeps_the_determinant(tmp_path, caplog, trexio_file):
    """The reader orthonormalizes the selected occupied rows; the determinant changes by a constant only.

    Molecular closed shell (H2 spherical), molecular independent-spin open
    shell (N Cartesian), molecular ECP (water), periodic Gamma (H4 Cartesian,
    Li spherical) and a periodic twist (H4 k = 1/4, complex), each with its MOs
    made non-orthonormal (``_perturbed_copy``): both channels are
    within ``mo_orthonormality_atol()`` of orthonormal with the dense overlap,
    the production check evaluates every channel, and the determinant ratio
    against the reader output with the orthonormalization step replaced by the
    identity is one constant at 8 PCG64(5) configurations.
    """
    path = _perturbed_copy(tmp_path, trexio_file)
    structure, _, _, _, geminal, _ = read_trexio_file(path, store_tuple=True)
    with _without(SD_data, "orthonormalized", _identity_orthonormalized):
        raw = read_trexio_file(path, store_tuple=True)[4]
    for orb_data in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(geminal, caplog)
    _assert_constant_det_ratio(geminal, raw, structure, seed=5)


@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_trexio_twist_average_stores_orthonormal_rows_for_every_twist(tmp_path, caplog):
    """The TREXIO twist-average writer stores orthonormal occupied rows for every twist, read back by ``load_twist``.

    The committed 2x2x2 Li twist file (8 twists), with its MOs made
    non-orthonormal (``_perturbed_copy``), is written with
    ``convert_trexio_to_twist_average_input``; every twist reloaded with
    ``load_twist`` passes the production check and is within
    ``mo_orthonormality_atol()`` of orthonormal with the dense overlap, and its
    determinant is a constant multiple of the raw twist read with the
    orthonormalization replaced by the identity (8 PCG64(6) configurations).
    """
    from jqmc._twist_average import load_twist, load_twist_average_input
    from jqmc.trexio_wrapper import convert_trexio_to_twist_average_input

    source = _perturbed_copy(tmp_path, "lithium_twist_222.h5")
    path = tmp_path / "twists.h5"
    convert_trexio_to_twist_average_input(source, str(path))
    for index in range(load_twist_average_input(str(path)).n_twist):
        hamiltonian = load_twist(str(path), index)
        geminal = hamiltonian.wavefunction_data.geminal_data
        for orb_data in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
            assert _dense_residual(orb_data) <= mo_orthonormality_atol()
        _assert_checked_and_orthonormal(geminal, caplog)
        with _without(SD_data, "orthonormalized", _identity_orthonormalized):
            raw = read_trexio_file(source, store_tuple=True, twist_ik=index)[4]
        _assert_constant_det_ratio(geminal, raw, hamiltonian.structure_data, seed=6)


def _tiled_block_residual(orbitals):
    """``max|M_k - I|`` over the k blocks with the dense primitive overlap of each backend."""
    residual = 0.0
    for block in orbitals.blocks:
        overlap = np.asarray(compute_overlap_matrix(block.backend))
        c = np.eye(overlap.shape[0]) if block.coefficients is None else np.asarray(block.coefficients)
        gram = c.conj() @ overlap @ c.T
        residual = max(residual, float(np.max(np.abs(gram - np.eye(gram.shape[0])))))
    return residual


@pytest.mark.parametrize("fixture", ["lithium_tiling_sectors.h5", "oxygen_tiling_sectors_cart.h5"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_tiled_trexio_sector_stores_orthonormal_k_blocks(tmp_path, caplog, fixture):
    """A tiled TREXIO sector holds orthonormal k blocks; the tiled determinant changes by a constant only.

    The first 2x1x1 sector of the restricted Li and the unrestricted O tiling
    fixtures, with their MOs made non-orthonormal (``_perturbed_copy``), is read with ``read_tiled_trexio_sector``. Every k block is within
    ``mo_orthonormality_atol()`` of orthonormal in the dense primitive overlap
    of its backend, the production check evaluates the tiled set (no skip), and
    the tiled determinant is a constant multiple of the sector read with the
    reader's orthonormalization replaced by the identity (8 PCG64(7)
    configurations).
    """
    from jqmc.orbital_tiling_sources import read_tiled_trexio_sector, trexio_tiling_sectors

    path = _perturbed_copy(tmp_path, fixture)
    sector = trexio_tiling_sectors(path, (2, 1, 1))[0]
    physical, _, up, down, sd, _ = read_tiled_trexio_sector(path, (2, 1, 1), sector, expand_j3_basis=False)
    with _without(SD_data, "orthonormalized", _identity_orthonormalized):
        raw = read_tiled_trexio_sector(path, (2, 1, 1), sector, expand_j3_basis=False)[4]
    for orbitals in (sd.orb_data_up_spin, sd.orb_data_dn_spin):
        assert isinstance(orbitals, TiledOrbitalSet_data)
        assert _tiled_block_residual(orbitals) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(sd, caplog)
    _assert_constant_det_ratio(sd, raw, physical, seed=7)


# ---------------------------------------------------------------------------
# Tiled QE converter, every kind; tiled B-spline builder
# ---------------------------------------------------------------------------
_TILED_KINDS = ["pw", "bspline", "pgto", "pgto+pw", "pgto+bspline"]


@pytest.mark.parametrize("kind", _TILED_KINDS)
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_tiled_qe_converter_orthonormalizes_every_k_block(caplog, kind):
    """The tiled QE converter orthonormalizes every k block of every kind; the determinant changes by a constant only.

    The synthetic two-k He source (non-Aufbau occupied band 2, 2x1x1 tiling,
    supertwist (0.26, 0.17, -0.09)) is converted with independent LSDA down
    sources scaled by 0.8. Every k block of both spins is within
    ``mo_orthonormality_atol()`` of orthonormal in its dense primitive overlap
    (a B-spline block through its folded tables), the production check
    evaluates both tiled sets, and the tiled determinant is a constant multiple
    of the conversion with ``orthonormalized_block`` replaced by the identity
    (8 PCG64(8) configurations).
    """
    from dataclasses import replace

    references, projections = _synthetic_source(kind)
    down = [
        replace(
            p,
            coefficients=0.8 * p.coefficients,
            pw_coefficients=0.8 * p.pw_coefficients,
            spline_coefficients=0.8 * p.spline_coefficients,
        )
        for p in projections
    ]
    options = dict(
        kind=kind, tiling_matrix=(2, 1, 1), supertwist=(0.26, 0.17, -0.09), references_down=references, projections_down=down
    )
    structure, _, sd = qe_orbital_tiling.build_tiled_wavefunction(references, projections, **options)
    with _without(qe_orbital_tiling, "orthonormalized_block", lambda block: block):
        _, _, raw = qe_orbital_tiling.build_tiled_wavefunction(references, projections, **options)
    for orbitals in (sd.orb_data_up_spin, sd.orb_data_dn_spin):
        assert _tiled_block_residual(orbitals) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(sd, caplog)
    _assert_constant_det_ratio(sd, raw, structure, seed=8)


def test_tiled_gram_blocks_equal_the_dense_supercell_gram():
    """The block Gram of a tiled set equals the Gram matrix of its explicit supercell expansion.

    The tiled plane-wave SD of the synthetic two-k source is expanded into an
    ordinary supercell plane-wave SD (one dense supercell coefficient matrix,
    confined to this small test). Its dense supercell Gram matrix is block
    diagonal in primitive k, with each diagonal block equal to the
    corresponding block of ``_mo_gram_blocks`` (1/sqrt(N_k) normalization over
    N_k cells), and every entry between different k is zero, within the strict
    det_eval tolerance. Before orthonormalization (blocks scaled by 3) the
    same identity holds with block Gram 9 times larger.
    """
    from jqmc.hamiltonians import _mo_gram_blocks

    references, projections = _synthetic_source("pw")
    for scale in (1.0, 3.0):
        _, orbitals, sd = qe_orbital_tiling.build_tiled_wavefunction(
            references, projections, kind="pw", tiling_matrix=(2, 1, 1), supertwist=(0.26, 0.17, -0.09)
        )
        scaled = orbitals.replace(
            blocks=tuple(b.replace(coefficients=scale * np.asarray(b.coefficients)) for b in orbitals.blocks)
        )
        sd = SD_data.build_tiled(up_source=scaled, down_source=None)
        explicit = _explicit_supercell_pw_sd(sd).orb_data_up_spin
        overlap = np.asarray(compute_overlap_matrix(explicit.aos_data))
        c = np.asarray(explicit.mo_coefficients)
        supercell_gram = c.conj() @ overlap @ c.T
        blocks = _mo_gram_blocks(sd.orb_data_up_spin, lambda leaf: np.asarray(compute_overlap_matrix(leaf)))
        expected = np.zeros_like(supercell_gram)
        offsets = sd.orb_data_up_spin.orbital_offsets
        for block, start, stop in zip(blocks, offsets[:-1], offsets[1:], strict=True):
            expected[start:stop, start:stop] = block
        atol, rtol = get_tolerance_min(("det_eval",), "strict")
        np.testing.assert_allclose(supercell_gram, expected, atol=atol * scale**2, rtol=rtol)
        np.testing.assert_allclose(
            np.diag(expected).real, scale**2 * np.ones(expected.shape[0]), atol=atol * scale**2, rtol=rtol
        )


def _tiled_bspline_source():
    """Two primitive k points (Gamma and (1/2, 0, 0)) of a He B-spline source, one occupied band each."""
    from jqmc.pw_pgto_projection import ProjectionResult
    from jqmc.qe_wrapper import QEBands, QECell, QEReference, QEWavefunction

    cell = QECell(a=2.0 * np.eye(3, dtype=np.float64))
    shape = (6, 6, 6)
    rng = np.random.default_rng(194)

    def reference(k_frac):
        return QEReference(
            cell=cell,
            atom_labels=("He",),
            atom_positions=np.array([[0.2, 0.3, 0.4]], dtype=np.float64),
            ecutwfc=10.0,
            fft_grid=shape,
            bands=QEBands(eigenvalues=np.array([-0.5]), occupations=np.array([1.0]), n_electrons=2.0, fermi_energy=0.0),
            wfc=QEWavefunction(
                millers=np.array([[0, 0, 0]], dtype=np.int64),
                coeffs=np.ones((1, 1), dtype=np.complex128),
                gamma_only=False,
                k_point=np.asarray(k_frac, dtype=np.float64) @ cell.b,
            ),
            atom_elements=("He",),
        )

    def projection(scale):
        coefficients = scale * (rng.normal(size=(1, np.prod(shape))) + 1j * rng.normal(size=(1, np.prod(shape))))
        return ProjectionResult(
            residuals=np.zeros(1),
            band_indices=np.array([0], dtype=np.int64),
            occupations=np.ones(1),
            coefficients=np.empty((1, 0), dtype=np.complex128),
            primitives=(),
            n_gto=0,
            n_pw=0,
            n_dropped=0,
            s_cond=1.0,
            s_cond_full=1.0,
            s_eig_min=1.0,
            spline_coefficients=coefficients,
            spline_shape=shape,
            spline_order=5,
            mesh_factor=1.0,
        )

    return [reference((0.0, 0.0, 0.0)), reference((0.5, 0.0, 0.0))], [projection(1.0), projection(0.7 - 0.2j)]


@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_tiled_bspline_builder_stores_orthonormal_identity_bands(caplog):
    """The tiled B-spline builder folds the orthonormalization into its tables; the identity MOs are orthonormal.

    Two primitive k points of a He B-spline source with one occupied band each
    (the second scaled by 0.7 - 0.2i) are unfolded by
    ``build_tiled_bspline_wavefunction`` (2x1x1). The implicit identity MOs are
    orthonormal in the dense supercell overlap of the tiled leaf, the
    production check evaluates them through its per-k blocks, and the
    determinant is a constant multiple of the build with the Loewdin transform
    replaced by the identity (8 PCG64(9) configurations).
    """
    refs, projections = _tiled_bspline_source()
    structure, _, sd = qe_to_jqmc.build_tiled_bspline_wavefunction(refs, projections, tiling_matrix=(2, 1, 1))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qe_to_jqmc, "_lowdin_rows", lambda rows, metric, *, context: rows)
        patch.setattr(qe_to_jqmc, "_require_rows_orthonormal", lambda rows, metric, *, context: None)
        _, _, raw = qe_to_jqmc.build_tiled_bspline_wavefunction(refs, projections, tiling_matrix=(2, 1, 1))
    for orb_data in (sd.orb_data_up_spin, sd.orb_data_dn_spin):
        assert orb_data.identity
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(sd, caplog)
    _assert_constant_det_ratio(sd, raw, structure, seed=9)


# ---------------------------------------------------------------------------
# Geminal conversions
# ---------------------------------------------------------------------------
#: Cubic edge (Bohr) whose cell volume V = 559.476... rounds to float32 with a
#: relative error of 5e-8, five times the orthonormality bound: a real Gamma
#: plane-wave overlap stored at float32 width would show it.
_REAL_PW_EDGE = 8.24


def _source_sd(fixture):
    """``(structure, SD)``: a committed TREXIO fixture, or ``real-pw``, a real Gamma plane-wave SD.

    ``real-pw``: one H atom in the cubic cell of edge ``_REAL_PW_EDGE``, a
    half-space cos/sin basis on the 27 reciprocal vectors with Miller indices in
    {-1, 0, 1}, and two PCG64(13) random rows made orthonormal by a NumPy Loewdin
    step in the analytic overlap ``diag(V, V/2, ..., V/2)`` (time reversal, two
    electrons per spin).
    """
    if fixture != "real-pw":
        structure, _, _, _, sd, _ = read_trexio_file(str(_TREXIO_DIR / fixture), store_tuple=True)
        return structure, sd
    from jqmc.atomic_orbital import AOs_plane_wave_data
    from tests.conftest import make_pbc_structure

    structure = make_pbc_structure(_REAL_PW_EDGE * np.eye(3))
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(structure.cell, dtype=np.float64)).T
    axis = np.arange(-1, 2)
    millers = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    positive = [m for m in millers if tuple(m) > (0, 0, 0)]
    g_vectors = np.concatenate([np.zeros((1, 3)), np.repeat(np.asarray(positive) @ reciprocal, 2, axis=0)])
    leaf = AOs_plane_wave_data.build(structure, g_vectors, np.array([0] + [0, 1] * len(positive)))
    rows = np.random.default_rng(13).normal(size=(2, int(leaf.num_ao)))
    # The constant has norm^2 V over the cell, each cos/sin wave V/2.
    overlap = _REAL_PW_EDGE**3 * np.diag([1.0] + [0.5] * (int(leaf.num_ao) - 1))
    mos = MOs_data(num_mo=2, aos_data=leaf, mo_coefficients=loewdin_rows(rows, overlap))
    return structure, SD_data.build(num_electron_up=2, num_electron_dn=2, mos_up=mos)


_CONVERSION_CASES = {
    "sd-to-agpn-closed": ("H2_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(sd)),
    "sd-to-agpn-twist": ("H4_pbc_ae_k025_cart.h5", lambda sd: to_AGPn(sd)),
    "ao-agp-to-agpn-closed": ("H2_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(to_AGP(sd))),
    "ao-agp-to-agpn-open": ("N_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(to_AGP(sd))),
    "ao-agp-to-agpn-twist": ("H4_pbc_ae_k025_cart.h5", lambda sd: to_AGPn(to_AGP(sd))),
    "agpn-to-mo-agp-open": ("N_ae_ccpvdz_cart.h5", lambda sd: to_AGP(to_AGPn(to_AGP(sd)))),
    "ao-agp-to-mo-agp-twist": ("H4_pbc_ae_k025_cart.h5", lambda sd: AGP_data.convert_from_AOs_to_MOs(to_AGP(sd))),
    "ao-agp-to-agpn-real-pw": ("real-pw", lambda sd: to_AGPn(to_AGP(sd))),
}


@pytest.mark.parametrize("case", list(_CONVERSION_CASES))
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_geminal_conversions_keep_orthonormal_mos_and_the_geminal(caplog, case):
    """Every geminal conversion that produces MOs keeps them orthonormal and the geminal matrix unchanged.

    SD -> AGPn (closed shell, complex twist), AO-basis AGP -> AGPn (the
    natural-orbital factorization; closed shell, open shell with an unpaired
    block, complex twist), AGPn -> MO-basis AGP (open shell) and the AO -> MO
    factorization of an AGP (complex twist), from the committed TREXIO fixtures, and
    AO-basis AGP -> AGPn on a real Gamma plane-wave basis (``_source_sd``, a cell
    volume whose float32 rounding exceeds the bound):
    the MO-carrying output passes the production check (every channel
    evaluated) and is within ``mo_orthonormality_atol()`` of orthonormal with
    the dense overlap, and its geminal matrix equals that of the source SD at
    8 PCG64(10) configurations, relative to its largest entry.
    """
    fixture, convert = _CONVERSION_CASES[case]
    structure, sd = _source_sd(fixture)
    converted = convert(sd)
    assert isinstance(converted.orb_data_up_spin, MOs_data)
    for orb_data in (converted.orb_data_up_spin, converted.orb_data_dn_spin):
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(converted, caplog)
    _assert_same_geminal(converted, sd, structure, seed=10)


def _rank_rich_agpn(sd, n):
    """AGPn of the ``n`` leading natural orbitals of the AO-basis AGP of ``sd`` with a PCG64(9) Hermitian admixture."""
    agp = to_AGP(sd)
    lam = np.asarray(agp.lambda_matrix)
    noise = np.random.default_rng(9).normal(size=lam.shape)
    gram_up, gram_dn = orbital_gram(agp.orb_data_up_spin), orbital_gram(agp.orb_data_dn_spin)
    # Constructed normalized: <G|G> = N_dn in the AO overlap.
    lam = normalized_pairing(
        lam + 0.3 * float(np.max(np.abs(lam))) * 0.5 * (noise + noise.T), agp.orb_num_dn, agp.num_electron_dn, gram_up, gram_dn
    )
    return to_AGPn(agp.replace(lambda_matrix=lam), n=n)


def _ao_geminal(C_up, C_dn, lambda_matrix, num_paired):
    """``[C_up^T lambda_p C_dn | C_up^T lambda_u]``: the AO pairing matrix and unpaired columns, in NumPy."""
    lam = np.asarray(lambda_matrix)
    return np.hstack([C_up.T @ lam[:, :num_paired] @ C_dn, C_up.T @ lam[:, num_paired:]])


def _assert_basis_conversion_keeps_type_mos_and_geminal(source, method, structure, coulomb, tmp_path, caplog):
    """``getattr(source, method)()`` keeps the type, stores orthonormal MOs and keeps the AO geminal up to a scalar.

    The result is of the type of ``source``, its MOs are within
    ``mo_orthonormality_atol()`` of orthonormal with the dense overlap, it
    passes ``Hamiltonian_data.sanity_check`` and an HDF5 save and reload with
    its type, and its AO pairing matrix and unpaired columns equal, up to one
    scalar, the NumPy product of the source pairing matrix with the AO
    coefficients of ``getattr(MOs_data, method)`` of each source channel.
    """
    C_up = np.asarray(getattr(source.orb_data_up_spin, method)().mo_coefficients)
    C_dn = np.asarray(getattr(source.orb_data_dn_spin, method)().mo_coefficients)
    converted = getattr(source, method)()
    assert type(converted) is type(source)
    for orb_data in (converted.orb_data_up_spin, converted.orb_data_dn_spin):
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(converted, caplog)
    hamiltonian = Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=converted, jastrow_data=Jastrow_data()),
    )
    hamiltonian.sanity_check()
    hamiltonian.save_to_hdf5(str(tmp_path / "hamiltonian.h5"))
    reloaded = Hamiltonian_data.load_from_hdf5(str(tmp_path / "hamiltonian.h5"))
    assert type(reloaded.wavefunction_data.geminal_data) is type(source)

    expected = _ao_geminal(C_up, C_dn, source.lambda_matrix, source.orb_num_dn)
    actual = _ao_geminal(
        np.asarray(converted.orb_data_up_spin.mo_coefficients),
        np.asarray(converted.orb_data_dn_spin.mo_coefficients),
        converted.lambda_matrix,
        converted.orb_num_dn,
    )
    scale = np.vdot(expected, actual) / np.vdot(expected, expected)
    atol, rtol = get_tolerance("det_eval", "strict")
    np.testing.assert_allclose(actual, scale * expected, atol=atol * float(np.max(np.abs(actual))), rtol=rtol)


#: MO-basis geminals of a Cartesian source whose spherical projection is lossy
#: (the projected MO rows are not orthonormal): real closed shell and a complex twist.
_SPHERICAL_CASES = {
    "agpn-closed": ("Ar_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(sd)),
    "mo-agp-closed": ("Ar_ae_ccpvdz_cart.h5", lambda sd: to_AGP(to_AGPn(sd))),
    "agpn-twist": ("lithium_k025_cart.h5", lambda sd: _rank_rich_agpn(sd, 3)),
    "mo-agp-twist": ("lithium_k025_cart.h5", lambda sd: to_AGP(_rank_rich_agpn(sd, 3))),
}


@pytest.mark.parametrize("case", list(_SPHERICAL_CASES))
def test_to_spherical_of_mo_geminals_keeps_the_type_orthonormal_mos_and_the_geminal(tmp_path, caplog, case):
    """``to_spherical()`` of an AGPn or MO-basis AGP with a lossy projection stores orthonormal MOs.

    Sources: SD -> AGPn and AGPn -> MO-basis AGP of the Ar cc-pVDZ Cartesian
    fixture (closed shell, real), and the three leading natural orbitals of the
    complex-twist lithium AO-basis AGP with a seeded Hermitian admixture. The
    projected MO rows of the source are first shown not to be orthonormal; the
    conversion then satisfies
    :func:`_assert_basis_conversion_keeps_type_mos_and_geminal` (an AGPn stays
    an AGPn).
    """
    fixture, convert = _SPHERICAL_CASES[case]
    structure, _, _, _, sd, coulomb = read_trexio_file(str(_TREXIO_DIR / fixture), store_tuple=True)
    source = convert(sd)
    projected = source.orb_data_up_spin.to_spherical()
    C_up = np.asarray(projected.mo_coefficients)
    gram = C_up.conj() @ np.asarray(compute_overlap_matrix(projected.aos_data)) @ C_up.T
    assert np.max(np.abs(gram - np.eye(gram.shape[0]))) > mo_orthonormality_atol()  # the projection is lossy
    _assert_basis_conversion_keeps_type_mos_and_geminal(source, "to_spherical", structure, coulomb, tmp_path, caplog)


def _open_shell_source(kind):
    """``(structure, coulomb, geminal)``: a rank-rich open-shell N geminal (5 up / 2 dn) in the Cartesian cc-pVDZ basis.

    Seven PCG64(1315) Gaussian rows per channel, Loewdin-orthonormal in the
    Cartesian overlap (independent spins), paired occupations proportional to
    ``[1, .8, .55, .35, 0, 0, 0]`` with ``<G|G> = 2`` and the three unpaired
    columns on the last three orbitals (the open-shell canonical form). ``kind``
    ``agpn-open`` is the AGPn, ``mo-agp-open`` its MO-basis AGP.
    """
    structure, aos, _, _, _, coulomb = read_trexio_file(str(_TREXIO_DIR / "N_ae_ccpvdz_cart.h5"), store_tuple=True)
    overlap = np.asarray(compute_overlap_matrix(aos))
    rng = np.random.default_rng(1315)
    up, dn = (
        MOs_data(num_mo=7, aos_data=aos, mo_coefficients=loewdin_rows(rng.normal(size=(7, aos.num_ao)), overlap))
        for _ in range(2)
    )
    occupations = np.array([1.0, 0.8, 0.55, 0.35, 0.0, 0.0, 0.0])
    agpn = AGPn_data(
        num_electron_up=5,
        num_electron_dn=2,
        orb_data_up_spin=up,
        orb_data_dn_spin=dn,
        lambda_diag=occupations * np.sqrt(2.0 / np.sum(occupations**2)),
        lambda_unpaired=np.eye(7)[:, 4:],
        time_reversal=False,
    )
    return structure, coulomb, agpn if kind == "agpn-open" else to_AGP(agpn)


@pytest.mark.parametrize("case", ["agpn-open", "mo-agp-open"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_to_spherical_of_an_open_shell_mo_geminal_keeps_the_state(tmp_path, caplog, case):
    """``to_spherical()`` of an open-shell AGPn or MO-basis AGP with unpaired columns keeps the projected state.

    Source: :func:`_open_shell_source` (lossy projection, three unpaired
    columns). The result keeps its type, its MOs are within
    ``mo_orthonormality_atol()`` of orthonormal with the dense overlap, it
    passes ``Hamiltonian_data.sanity_check`` and an HDF5 save and reload with
    its type, and its determinant is one constant factor times that of the
    source with both channels projected by ``MOs_data.to_spherical`` (no
    orthonormalization) at 8 PCG64(11) configurations. The open-shell canonical
    form changes the AO blocks, so the state is the invariant here.
    """
    structure, coulomb, source = _open_shell_source(case)
    projected = source.replace(
        orb_data_up_spin=source.orb_data_up_spin.to_spherical(),
        orb_data_dn_spin=source.orb_data_dn_spin.to_spherical(),
    )
    assert _dense_residual(projected.orb_data_up_spin) > mo_orthonormality_atol()  # the projection is lossy
    converted = source.to_spherical()
    assert type(converted) is type(source)
    for orb_data in (converted.orb_data_up_spin, converted.orb_data_dn_spin):
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(converted, caplog)
    hamiltonian = Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=converted, jastrow_data=Jastrow_data()),
    )
    hamiltonian.sanity_check()
    hamiltonian.save_to_hdf5(str(tmp_path / "hamiltonian.h5"))
    reloaded = Hamiltonian_data.load_from_hdf5(str(tmp_path / "hamiltonian.h5"))
    assert type(reloaded.wavefunction_data.geminal_data) is type(source)
    _assert_constant_det_ratio(converted, projected, structure, seed=11)


def _spherical_source(kind):
    """``(structure, coulomb, geminal)`` already in a spherical basis.

    ``identity-mo-agp``: He with one unit-norm s function, implicit-identity MOs
    for both spins and the pairing matrix ``[[1]]``. ``dense-agpn``: SD -> AGPn
    of the Ar cc-pVDZ spherical fixture.
    """
    if kind == "dense-agpn":
        structure, _, _, _, sd, coulomb = read_trexio_file(str(_TREXIO_DIR / "Ar_ae_ccpvdz_sphe.h5"), store_tuple=True)
        return structure, coulomb, to_AGPn(sd)
    structure, coulomb, mos = _he_identity_mos()
    geminal = AGP_data(
        num_electron_up=1, num_electron_dn=1, orb_data_up_spin=mos, orb_data_dn_spin=mos, lambda_matrix=np.ones((1, 1))
    )
    return structure, coulomb, geminal


def _he_identity_mos():
    """``(structure, coulomb, mos)``: He with one unit-norm s function and its implicit-identity MO."""
    structure = Structure_data.build(
        positions=np.zeros((1, 3)), atomic_numbers=(2,), element_symbols=("He",), atomic_labels=("He",), pbc_flag=False
    )
    aos = AOs_sphe_gto_data.build(
        structure_data=structure,
        nucleus_index=(0,),
        num_ao=1,
        num_ao_prim=1,
        orbital_indices=(0,),
        exponents=np.asarray([1.0]),
        coefficients=np.ones(1),
        angular_momentums=(0,),
        magnetic_quantum_numbers=(0,),
    )
    return structure, Coulomb_potential_data(structure_data=structure, ecp_flag=False), MOs_data.build_identity(aos_data=aos)


@pytest.mark.parametrize("case", ["identity-mo-agp", "dense-agpn"])
def test_to_spherical_of_a_spherical_mo_geminal_keeps_it(case):
    """``to_spherical()`` of an MO-basis geminal already over spherical AOs keeps it as it is.

    Sources: :func:`_spherical_source`. The result keeps its type, its MO
    representation (implicit identity or dense coefficients) and its pairing
    matrix, and passes ``Hamiltonian_data.sanity_check``.
    """
    structure, coulomb, source = _spherical_source(case)
    converted = source.to_spherical()
    assert type(converted) is type(source)
    atol, rtol = get_tolerance("det_eval", "strict")
    for new, old in (
        (converted.orb_data_up_spin, source.orb_data_up_spin),
        (converted.orb_data_dn_spin, source.orb_data_dn_spin),
    ):
        assert new.identity == old.identity
        np.testing.assert_allclose(np.asarray(new.mo_coefficients), np.asarray(old.mo_coefficients), atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(converted.lambda_matrix), np.asarray(source.lambda_matrix), atol=atol, rtol=rtol)
    Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=converted, jastrow_data=Jastrow_data()),
    ).sanity_check()


#: MO-basis geminals of a spherical source (the Cartesian embedding is exact):
#: real closed shell and a complex twist.
_CARTESIAN_CASES = {
    "agpn-closed": ("Ar_ae_ccpvdz_sphe.h5", lambda sd: to_AGPn(sd)),
    "mo-agp-closed": ("Ar_ae_ccpvdz_sphe.h5", lambda sd: to_AGP(to_AGPn(sd))),
    "agpn-twist": ("lithium_k025.h5", lambda sd: _rank_rich_agpn(sd, 3)),
    "mo-agp-twist": ("lithium_k025.h5", lambda sd: to_AGP(_rank_rich_agpn(sd, 3))),
}


@pytest.mark.parametrize("case", list(_CARTESIAN_CASES))
def test_to_cartesian_of_mo_geminals_keeps_the_type_orthonormal_mos_and_the_geminal(tmp_path, caplog, case):
    """``to_cartesian()`` of an AGPn or MO-basis AGP keeps the type, orthonormal MOs and the geminal.

    Sources: SD -> AGPn and AGPn -> MO-basis AGP of the Ar cc-pVDZ spherical
    fixture (closed shell, real), and the three leading natural orbitals of the
    complex-twist spherical lithium AO-basis AGP with a seeded Hermitian
    admixture. The conversion satisfies
    :func:`_assert_basis_conversion_keeps_type_mos_and_geminal` (an AGPn stays
    an AGPn) with no orthonormalization step, since the embedding is exact.
    """
    fixture, convert = _CARTESIAN_CASES[case]
    structure, _, _, _, sd, coulomb = read_trexio_file(str(_TREXIO_DIR / fixture), store_tuple=True)
    _assert_basis_conversion_keeps_type_mos_and_geminal(convert(sd), "to_cartesian", structure, coulomb, tmp_path, caplog)


@pytest.mark.parametrize("case", ["agpn", "mo-agp"])
def test_to_spherical_refuses_a_linearly_dependent_projected_mo_set(case):
    """``to_spherical()`` refuses MO rows that are linearly dependent in the spherical basis.

    The full natural-orbital set of the Ar cc-pVDZ Cartesian AO-basis AGP has
    19 rows; the spherical basis has 18 functions, so the projected rows cannot
    be stored orthonormal. AGPn and MO-basis AGP raise ``ValueError`` naming
    both counts.
    """
    _, _, _, _, sd, _ = read_trexio_file(str(_TREXIO_DIR / "Ar_ae_ccpvdz_cart.h5"), store_tuple=True)
    agpn = to_AGPn(to_AGP(sd))
    source = agpn if case == "agpn" else to_AGP(agpn)
    with pytest.raises(ValueError, match=r"linearly dependent in the spherical basis \(19 rows against 18 spherical functions"):
        source.to_spherical()


# ---------------------------------------------------------------------------
# Optimizer MO step
# ---------------------------------------------------------------------------
def _rohf(geminal):
    """Time-reversal open-shell SD (5 up / 2 dn) of the N fixture with mixed occupied rows."""
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))
    mos = geminal.orb_data_up_spin.replace(
        mo_coefficients=np.ascontiguousarray(q @ np.asarray(geminal.orb_data_up_spin.mo_coefficients))
    )
    return SD_data.build(num_electron_up=5, num_electron_dn=2, mos_up=mos, time_reversal=True)


_OPTIMIZER_CASES = {
    "sd-closed-time-reversal": ("H2_ae_ccpvdz_cart.h5", lambda sd: sd),
    "sd-open-time-reversal": ("N_ae_ccpvdz_cart.h5", _rohf),
    "sd-open-independent": ("N_ae_ccpvdz_cart.h5", lambda sd: sd),
    "sd-complex-twist": ("H4_pbc_ae_k025_cart.h5", lambda sd: sd),
    "agpn-closed-time-reversal": ("H2_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(sd)),
    "agpn-open-independent": ("N_ae_ccpvdz_cart.h5", lambda sd: to_AGPn(to_AGP(sd))),
    "agpn-complex-twist": ("H4_pbc_ae_k025_cart.h5", lambda sd: to_AGPn(sd)),
    "sd-real-pw": ("real-pw", lambda sd: sd),
}

_MO_STEP = 2.0e-2


def _mo_step(wavefunction, seed):
    """One random step of every MO block, through the production update and through the raw block update.

    The blocks carry the MO row tangent the optimizer gives them (``with_orbital_tangent_metrics``).
    """
    blocks = with_orbital_tangent_metrics(
        wavefunction,
        wavefunction.get_variational_blocks(
            state_token=("mo-step", 0), opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, opt_geminal=True
        ),
    )
    rng = np.random.default_rng(seed)
    deltas = []
    for block in blocks:
        values = np.asarray(block.values)
        if block.name.startswith("mo_coefficients"):
            delta = _MO_STEP * rng.normal(size=values.size)
            if np.iscomplexobj(values):
                delta = delta + 1j * _MO_STEP * rng.normal(size=values.size)
        else:
            delta = np.zeros(values.size)
        deltas.append(delta.astype(values.dtype))
    stepped = wavefunction.apply_block_updates(blocks, np.concatenate(deltas), learning_rate=1.0).geminal_data
    raw = wavefunction.geminal_data
    for block, delta in zip(blocks, deltas, strict=True):
        if np.any(delta != 0):
            raw = raw.apply_block_update(block.apply_update(delta, learning_rate=1.0))
    return stepped, raw


@pytest.mark.parametrize("case", list(_OPTIMIZER_CASES))
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_optimizer_mo_step_ends_orthonormal_and_keeps_the_stepped_state(caplog, case):
    """An optimizer MO step ends with orthonormal MOs and the state of the stepped parameters.

    A random step of every MO block (SD closed and open shell with time
    reversal, independent-spin open shell, complex twist; AGPn closed shell
    with time reversal, independent-spin open shell with unpaired block,
    complex twist; SD on a real Gamma plane-wave basis) through
    ``Wavefunction_data.apply_block_updates`` ends within
    ``mo_orthonormality_atol()`` of orthonormal with the dense overlap and
    passes the production check. Against the same step applied by the raw
    block update without the canonical form, the SD and open-shell AGPn
    determinants change by a constant only (the open-shell canonical form of
    the unpaired orbitals, then the pair normalization) and the closed-shell
    AGPn geminal matrix is that of the raw step with its paired block
    normalized to <G|G> = N_pairs (8 PCG64(12) configurations). The AGPn basis step is refused by the optimizer
    (``test_mo_geminal_basis_step.py``).
    """
    fixture, prepare = _OPTIMIZER_CASES[case]
    structure, sd = _source_sd(fixture)
    geminal = prepare(sd)
    wavefunction = Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data())
    stepped, raw = _mo_step(wavefunction, seed=11)
    for orb_data in (stepped.orb_data_up_spin, stepped.orb_data_dn_spin):
        assert _dense_residual(orb_data) <= mo_orthonormality_atol()
    _assert_checked_and_orthonormal(stepped, caplog)
    if isinstance(stepped, SD_data) or stepped.num_electron_up != stepped.num_electron_dn:
        _assert_constant_det_ratio(stepped, raw, structure, seed=12)
    else:
        # The canonical form also normalizes the pairing matrix: the expected geminal is the
        # raw step with its occupations scaled to <G|G> = N_dn in the raw MO Gram (independent).
        occupations = np.diag(
            normalized_pairing(
                np.diag(np.asarray(raw.lambda_diag)),
                raw.num_mo,
                int(raw.num_electron_dn),
                orbital_gram(raw.orb_data_up_spin),
                orbital_gram(raw.orb_data_dn_spin),
            )
        ).real
        _assert_same_geminal(stepped, raw.replace(lambda_diag=occupations), structure, seed=12)


def test_orthonormalized_block_refuses_linearly_dependent_rows():
    """A k block whose local rows are linearly dependent in the backend overlap raises, never passes unchanged."""
    references, projections = _synthetic_source("pgto")
    _, orbitals, _ = qe_orbital_tiling.build_tiled_wavefunction(
        references, projections, kind="pgto", tiling_matrix=(2, 1, 1), supertwist=(0.26, 0.17, -0.09)
    )
    block = orbitals.blocks[0]
    rows = np.asarray(block.coefficients)
    dependent = block.replace(coefficients=np.vstack([rows, 2.0 * rows]), source_band_indices=(1, 2))
    with pytest.raises(FloatingPointError, match="linearly dependent"):
        orbital_tiling.orthonormalized_block(dependent)


def test_molecular_composite_overlap_is_built_from_the_child_overlaps():
    """The analytic overlap of a molecular GTO composite has the children's overlaps as its blocks.

    For the composite of the spherical and the Cartesian cc-pVDZ basis of the
    same H2 molecule, the diagonal blocks equal each child's own
    ``compute_overlap_matrix`` and the cross block equals ``T S_cart`` with
    ``T`` the spherical-to-Cartesian transform of the spherical child (the
    spherical AOs are ``T`` times the Cartesian AOs of the same shells), within
    the strict det_eval tolerance.
    """
    from jqmc.atomic_orbital import AOs_composite_data, _aos_sphe_to_cart

    spherical = read_trexio_file(str(_TREXIO_DIR / "H2_ae_ccpvdz_sphe.h5"), store_tuple=True)[1]
    cartesian = read_trexio_file(str(_TREXIO_DIR / "H2_ae_ccpvdz_cart.h5"), store_tuple=True)[1]
    overlap = np.asarray(compute_overlap_matrix(AOs_composite_data.build((spherical, cartesian))))
    n = int(spherical.num_ao)
    s_sphe = np.asarray(compute_overlap_matrix(spherical))
    s_cart = np.asarray(compute_overlap_matrix(cartesian))
    _, transform = _aos_sphe_to_cart(spherical)
    atol, rtol = get_tolerance_min(("det_eval",), "strict")
    np.testing.assert_allclose(overlap[:n, :n], s_sphe, atol=atol, rtol=rtol)
    np.testing.assert_allclose(overlap[n:, n:], s_cart, atol=atol, rtol=rtol)
    np.testing.assert_allclose(overlap[:n, n:], np.asarray(transform) @ s_cart, atol=atol, rtol=rtol)
    np.testing.assert_allclose(overlap[n:, :n], overlap[:n, n:].T, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "case",
    [
        "agp-identity-up-cartesian-dn",
        "agp-cartesian-up-identity-dn",
        "agpn-identity-up-cartesian-dn",
        "agpn-cartesian-up-identity-dn",
    ],
)
def test_to_spherical_converts_each_spin_channel_on_its_own(tmp_path, case):
    """``to_spherical()`` of a geminal with one spherical implicit-identity and one Cartesian channel.

    Source: the He AGP or AGPn of :func:`_he_identity_mos` (``time_reversal=False``)
    with one channel taken to Cartesian AOs by ``MOs_data.to_cartesian``; it
    passes ``Hamiltonian_data.sanity_check`` and is read back from HDF5. The
    result keeps its type, both channels are over spherical AOs, the spherical
    implicit-identity channel is written out as its exact dense identity, the
    Cartesian channel equals its ``MOs_data.to_spherical`` projection, the
    pairing is kept and the result passes ``Hamiltonian_data.sanity_check``.
    """
    structure, coulomb, identity = _he_identity_mos()
    cartesian = identity.to_cartesian()
    up, dn = (identity, cartesian) if "identity-up" in case else (cartesian, identity)
    if case.startswith("agpn"):
        source = AGPn_data(
            num_electron_up=1,
            num_electron_dn=1,
            orb_data_up_spin=up,
            orb_data_dn_spin=dn,
            lambda_diag=np.ones(1),
            lambda_unpaired=np.zeros((1, 0)),
            time_reversal=False,
        )
    else:
        source = AGP_data(
            num_electron_up=1,
            num_electron_dn=1,
            orb_data_up_spin=up,
            orb_data_dn_spin=dn,
            lambda_matrix=np.ones((1, 1)),
            time_reversal=False,
        )
    hamiltonian = Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=source, jastrow_data=Jastrow_data()),
    )
    hamiltonian.sanity_check()
    hamiltonian.save_to_hdf5(str(tmp_path / "hamiltonian.h5"))
    source = Hamiltonian_data.load_from_hdf5(str(tmp_path / "hamiltonian.h5")).wavefunction_data.geminal_data

    converted = source.to_spherical()
    assert type(converted) is type(source)
    atol, rtol = get_tolerance("det_eval", "strict")
    for new, old in (
        (converted.orb_data_up_spin, source.orb_data_up_spin),
        (converted.orb_data_dn_spin, source.orb_data_dn_spin),
    ):
        assert isinstance(new.aos_data, AOs_sphe_gto_data) and not new.identity
        expected = np.eye(1) if old.identity else np.asarray(old.to_spherical().mo_coefficients)
        np.testing.assert_allclose(np.asarray(new.mo_coefficients), expected, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(converted.lambda_matrix), np.asarray(source.lambda_matrix), atol=atol, rtol=rtol)
    Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=converted, jastrow_data=Jastrow_data()),
    ).sanity_check()
