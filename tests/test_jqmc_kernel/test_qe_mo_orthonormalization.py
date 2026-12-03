"""Unit-cell MO normalization and the orthonormalization of converted QE MOs.

Every QE conversion kind emits MOs normalized over the unit cell (the
``Omega^{-1/2}`` of ``psi_n = Omega^{-1/2} sum_G c_{n,G} e^{i(G+k).r}`` is carried
by the coefficients). After the occupation selection, the occupied rows of every
kind are Loewdin-orthonormalized in the full AO metric of their leaf
(:meth:`jqmc.determinant.SD_data.orthonormalized`; the composite metric includes
the plane-wave / spline blocks and the cross blocks), which keeps the occupied
span and changes each determinant by a constant factor only. For ``bspline`` the
transform is folded into the per-band spline tables. The conversion is an fp64
preprocessing step in both precision modes; each mode is judged on its own (no
mixed-vs-full verdict).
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

import dataclasses
import logging
from contextlib import contextmanager
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gamma

from jqmc import qe_to_jqmc
from jqmc._precision import get_dtype_np, get_tolerance_min, is_mixed_precision_enabled
from jqmc._setting import ATOL_PW_PROJECTION_FP64, RTOL_PW_PROJECTION_FP64
from jqmc.atomic_orbital import AOs_composite_data, AOs_plane_wave_data, compute_overlap_matrix
from jqmc.determinant import compute_det_geminal_all_elements, mo_orthonormality_atol
from jqmc.hamiltonians import _require_mo_orthonormality
from jqmc.jastrow_factor import Jastrow_data
from jqmc.pw_pgto_projection import (
    CartPrimitive,
    ProjectionResult,
    build_gto_pw_matrix,
    project_pw_to_mixed,
    project_pw_to_pgto,
    project_pw_to_pgto_spline,
    project_pw_to_pw,
    project_pw_to_spline,
)
from jqmc.qe_wrapper import QEBands, QECell, QEReference, QEWavefunction, load_qe_reference
from jqmc.upf_wrapper import UPFExponentInit
from jqmc.wavefunction import Wavefunction_data
from tests._test_data_cache import qe_example_files_root

pytestmark = [pytest.mark.without_chdir]

_QE = qe_example_files_root()
_SAVES = {
    "li-gamma": (_QE / "Li_gamma" / "out" / "li.save", "Li.ccECP.upf", False),
    "li-k025": (_QE / "Li_k025" / "out" / "li_k025.save", "Li.ccECP.upf", False),
    "o-lsda-gamma": (_QE / "O-lsda_gamma" / "out" / "o.save", "O.ccECP.upf", True),
    "o-lsda-k025": (_QE / "O-lsda_k025" / "out" / "o_k025.save", "O.ccECP.upf", True),
}


# ---------------------------------------------------------------------------
# Shared fixtures (process-local caches; the projections are pure functions)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _reference(fixture, spin=None):
    save, _upf, _lsda = _SAVES[fixture]
    return load_qe_reference(str(save)) if spin is None else load_qe_reference(str(save), spin=spin)


@lru_cache(maxsize=None)
def _shells(fixture):
    save, upf, _lsda = _SAVES[fixture]
    ref = _reference(fixture, "up" if _SAVES[fixture][2] else None)
    element = ref.atom_elements[0].lower()
    strategy = UPFExponentInit({element: str(save / upf)}, g_target=float(np.sqrt(2.0 * ref.ecutwfc)))
    return tuple(tuple(strategy.shells_for_element(label)) for label in ref.atom_labels)


@lru_cache(maxsize=None)
def _projection(fixture, kind, spin=None, occ_only=False):
    ref = _reference(fixture, spin)
    shells = [list(s) for s in _shells(fixture)] if kind != "pw" and kind != "bspline" else None
    if kind == "pgto":
        return project_pw_to_pgto(ref, shells, occ_only=occ_only)
    if kind == "pw":
        return project_pw_to_pw(ref, g_cut=None, occ_only=occ_only)
    if kind == "bspline":
        return project_pw_to_spline(ref, mesh_factor=0.5, order=5, occ_only=occ_only)
    if kind == "pgto+pw":
        g_max = float(np.sqrt(2.0 * ref.ecutwfc))
        return project_pw_to_mixed(ref, shells, g_cut=0.5 * g_max, drop_diffuse=True, occ_only=occ_only)
    if kind == "pgto+bspline":
        return project_pw_to_pgto_spline(ref, shells, mesh_factor=0.5, order=5, occ_only=occ_only)
    raise ValueError(kind)


@lru_cache(maxsize=None)
def _projection_for(fixture, kind, spin=None, occ_only=False):
    """Projection for a converter case; ``pw-gcut`` is the plane-wave kind truncated at half the cutoff."""
    if kind != "pw-gcut":
        return _projection(fixture, kind, spin, occ_only)
    ref = _reference(fixture, spin)
    return project_pw_to_pw(ref, g_cut=0.5 * float(np.sqrt(2.0 * ref.ecutwfc)), occ_only=occ_only)


@contextmanager
def _captured_mo_blocks():
    """Spy on the converter to capture the full MO blocks and the occupied SD before orthonormalization.

    ``build_wavefunction_from_projection`` hands the complete band-ordered MO
    block (before the occupied rows are selected for the determinant) to
    ``_make_geminal_from_mos`` and the selected occupied SD to
    ``_orthonormal_occupied_geminal``; the spies record them and call the
    production functions unchanged.
    """
    captured = {}
    make_geminal = qe_to_jqmc._make_geminal_from_mos
    orthonormalize = qe_to_jqmc._orthonormal_occupied_geminal

    def spy(mos_data, occupations, n_electrons_total, **kwargs):
        captured["up"] = mos_data
        captured["dn"] = kwargs.get("mos_data_dn")
        return make_geminal(mos_data, occupations, n_electrons_total, **kwargs)

    def spy_orthonormal(geminal_data, *, kind):
        captured["pre"] = geminal_data
        return orthonormalize(geminal_data, kind=kind)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qe_to_jqmc, "_make_geminal_from_mos", spy)
        patch.setattr(qe_to_jqmc, "_orthonormal_occupied_geminal", spy_orthonormal)
        yield captured


def _convert(fixture, kind, *, occ_only=False, projection=None, reference=None):
    """``(geminal, full up MOs_data, full dn MOs_data | None, occupied SD before orthonormalization)``."""
    lsda = _SAVES[fixture][2]
    ref = _reference(fixture, "up" if lsda else None) if reference is None else reference
    proj = _projection_for(fixture, kind, "up" if lsda else None, occ_only) if projection is None else projection
    kwargs = {}
    if lsda:
        kwargs = dict(
            qe_reference_dn=_reference(fixture, "dw"), projection_result_dn=_projection_for(fixture, kind, "dw", occ_only)
        )
    with _captured_mo_blocks() as captured:
        _, _, geminal = qe_to_jqmc.build_wavefunction_from_projection(
            ref, proj, kind="pw" if kind == "pw-gcut" else kind, **kwargs
        )
    return geminal, captured["up"], captured["dn"], captured["pre"]


def _gram(mos, overlap=None):
    c = np.asarray(mos.mo_coefficients)
    s = np.asarray(compute_overlap_matrix(mos.aos_data)) if overlap is None else np.asarray(overlap)
    return c.conj() @ s @ c.T


def _fp64_gram(mos):
    """``conj(C) S C^T`` in fp64 in both modes.

    The leaf's structured Gram (closed form for plane waves, exact cross
    blocks for composites, the dense overlap otherwise) equals the Gram of the
    dense production overlap (MATH-HAM-MO-GRAM-STRUCTURED-OVERLAP-001) and is
    the metric the producers and the refusal check use.
    """
    c = np.asarray(mos.mo_coefficients)
    return np.asarray(mos.aos_data._overlap_gram(c, c, lambda leaf: np.asarray(compute_overlap_matrix(leaf))))


def _residual(mos):
    """``max|conj(C) S C^T - I|`` of the MOs in the overlap of their own leaf (fp64)."""
    gram = _fp64_gram(mos)
    return float(np.max(np.abs(gram - np.eye(gram.shape[0]))))


def _loewdin_from_gram(gram):
    """Independent ``conj(M^{-1/2})`` of a Hermitian row Gram ``M`` (NumPy only)."""
    w, u = np.linalg.eigh(0.5 * (gram + gram.conj().T))
    return (u @ np.diag(w**-0.5) @ u.conj().T).conj()


def _loewdin_transform(old_coefficients, overlap):
    """Independent ``conj(M^{-1/2})`` of a row block with Gram ``M = conj(C) S C^T`` (NumPy only)."""
    return _loewdin_from_gram(old_coefficients.conj() @ overlap @ old_coefficients.T)


def _configurations(geminal, positions, seed, count):
    """Deterministic ion-centred electron configurations (PCG64 ``seed``)."""
    rng = np.random.default_rng(seed)
    nu, nd = int(geminal.num_electron_up), int(geminal.num_electron_dn)
    for _ in range(count):
        r_up = positions[np.arange(nu) % len(positions)] + rng.normal(scale=1.0, size=(nu, 3))
        r_dn = positions[np.arange(nd) % len(positions)] + rng.normal(scale=1.0, size=(nd, 3))
        yield r_up, r_dn


def _det_ratios(new, old, positions, seed, count=8):
    return np.array(
        [
            complex(compute_det_geminal_all_elements(new, r_up, r_dn))
            / complex(compute_det_geminal_all_elements(old, r_up, r_dn))
            for r_up, r_dn in _configurations(new, positions, seed, count)
        ]
    )


# ---------------------------------------------------------------------------
# 1. The orthonormalization metric: S_AO of the built leaf vs the Fourier Gram
# ---------------------------------------------------------------------------
_TRICLINIC = np.array([[5.2, 0.0, 0.0], [0.9, 5.6, 0.0], [-0.5, 0.7, 6.1]])
_CENTERS = (np.array([0.4, 0.3, 0.9]), np.array([2.9, 3.4, 4.6]))
_PRIMITIVE_SPECS = ((0.45, (0, 0, 0)), (1.3, (0, 0, 0)), (0.8, (1, 0, 0)), (0.8, (0, 1, 0)), (0.8, (0, 0, 1)))
_PRIMITIVE_SPECS_D = ((0.9, (2, 0, 0)), (0.9, (1, 1, 0)), (0.9, (0, 1, 1)))


def _synthetic_leaf(k_frac):
    """Two-centre triclinic pGTO leaf built by the converter's own pGTO builder."""
    cell = QECell(_TRICLINIC)
    prims = []
    for center in _CENTERS:
        for exponent, ang in _PRIMITIVE_SPECS + _PRIMITIVE_SPECS_D:
            prims.append(CartPrimitive(center=tuple(center), ang=ang, exponent=exponent))
    k_cart = np.asarray(k_frac) @ cell.b
    ref = QEReference(
        cell=cell,
        atom_labels=("Be", "Be"),
        atom_positions=np.stack(_CENTERS),
        ecutwfc=5.0,
        fft_grid=(8, 8, 8),
        bands=QEBands(np.array([-0.4]), np.ones(1), 2.0, None),
        wfc=QEWavefunction(np.zeros((1, 3), dtype=np.int64), np.ones((1, 1), complex), not np.any(k_frac), k_cart),
        atom_elements=("Be", "Be"),
    )
    projection = ProjectionResult(
        np.zeros(1), np.array([0]), np.ones(1), np.ones((1, len(prims)), complex), tuple(prims), len(prims), 0, 0, 1.0, 1.0, 1.0
    )
    structure, k_point_frac = qe_to_jqmc._build_structure_data(ref)
    leaf, _ = qe_to_jqmc._build_pgto_leaf_and_mo(projection, structure, ref.atom_positions, k_point_frac)
    return ref, prims, k_cart, leaf


def _independent_normalization(prim):
    """``N`` with ``integral (N x^nx y^ny z^nz e^{-a r^2})^2 = 1`` from Gamma functions."""
    alpha = prim.exponent
    norm2 = np.prod([gamma(n + 0.5) / (2.0 * alpha) ** (n + 0.5) for n in prim.ang])
    return 1.0 / np.sqrt(norm2)


@pytest.mark.light
@pytest.mark.parametrize("twist", ["gamma", "general-k"])
def test_periodic_pgto_overlap_equals_converged_fourier_gram(twist):
    """``compute_overlap_matrix`` of the converted pGTO leaf equals ``N G^H G N`` (phase and normalization check).

    Two Be centres in a triclinic cell carry s (0.45, 1.3), p (0.8) and d
    (0.9; xx, xy, yz) unnormalized Cartesian primitives. ``G`` is the
    projection's own analytic design matrix (``build_gto_pw_matrix``, the
    Fourier coefficients on cell-normalized plane waves) on every reciprocal
    vector with ``|G + k| <= sqrt(160 alpha_max)`` (the Gaussian pair tail
    beyond is below exp(-80)); ``N`` is an independent Gamma-function
    normalization. At Gamma and at k_frac = (0.27, -0.1, 0.13) the overlap of
    the leaf the converter builds (normalization, AO order and Bloch phase as
    jQMC evaluates them) matches within the fp64 projection pair tolerance; at
    the twist the conjugated overlap is rejected by the same comparison, so the
    metric the orthonormalization uses has the projection's phase convention.
    """
    k_frac = np.zeros(3) if twist == "gamma" else np.array([0.27, -0.1, 0.13])
    ref, prims, k_cart, leaf = _synthetic_leaf(k_frac)
    q_max = np.sqrt(160.0 * max(p.exponent for p in prims))
    reach = [int(np.ceil(q_max * np.linalg.norm(a) / (2.0 * np.pi))) + 1 for a in ref.cell.a]
    millers = np.array(list(product(*(range(-n, n + 1) for n in reach))), dtype=np.int64)
    millers = millers[np.linalg.norm(millers @ ref.cell.b + k_cart, axis=1) <= q_max]
    design = build_gto_pw_matrix(ref, prims, k_cart=k_cart, millers=millers)
    normalization = np.array([_independent_normalization(p) for p in prims])
    expected = normalization[:, None] * (design.conj().T @ design) * normalization[None, :]
    actual = np.asarray(compute_overlap_matrix(leaf))
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64, equal_nan=False)
    if twist == "general-k":
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(
                actual.conj(), expected, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64, equal_nan=False
            )


# ---------------------------------------------------------------------------
# 2. Every kind: orthonormal occupied rows, the Loewdin transform of the
#    selected rows, and the state up to a constant
# ---------------------------------------------------------------------------
_KIND_CASES = [
    ("li-gamma", "pw"),
    ("li-gamma", "pw-gcut"),
    ("li-gamma", "bspline"),
    ("li-gamma", "pgto"),
    ("li-gamma", "pgto+pw"),
    ("li-gamma", "pgto+bspline"),
    ("li-k025", "pw"),
    ("li-k025", "pw-gcut"),
    ("li-k025", "bspline"),
    ("li-k025", "pgto"),
    ("li-k025", "pgto+pw"),
    ("li-k025", "pgto+bspline"),
    ("o-lsda-gamma", "pw-gcut"),
    ("o-lsda-k025", "bspline"),
    ("o-lsda-k025", "pgto"),
    ("o-lsda-k025", "pgto+pw"),
    ("o-lsda-k025", "pgto+bspline"),
]


def _effective_table(leaf):
    """Per-band control points of a B-spline leaf as its AOs use them (conjugated when the leaf says so)."""
    return np.asarray(leaf._spline_coefficients_np if hasattr(leaf, "_spline_coefficients_np") else leaf.spline_coefficients)


@pytest.mark.light
@pytest.mark.parametrize("fixture,kind", _KIND_CASES, ids=[f"{f}-{k}" for f, k in _KIND_CASES])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_every_kind_stores_orthonormal_occupied_rows_and_keeps_the_state(caplog, fixture, kind):
    """Every conversion kind stores orthonormal occupied rows that are the Loewdin transform of the selected rows.

    All bands of the committed QE saves (Li Gamma and k = 1/4, O LSDA Gamma and
    k = 1/4) are projected and converted by ``build_wavefunction_from_projection``.
    For both spin channels of the stored SD, with ``S = compute_overlap_matrix``
    of the channel's own leaf (the composite overlap includes the plane-wave /
    spline blocks and the cross blocks), ``max|conj(C) S C^T - I|`` is within
    ``mo_orthonormality_atol()``. The stored rows equal the independent NumPy
    Loewdin transform ``conj(M^{-1/2}) C`` of the occupied rows the converter
    selected (captured before orthonormalization), within the fp64 projection
    pair tolerance; for ``bspline`` the MO matrix is the identity and the
    transform is in the per-band spline tables. At 8 PCG64(20261127) ion-centred
    configurations the determinant ratio between the stored and the selected SD
    is one constant (modulus and phase) within the active-mode strict
    ao/mo/det tolerance. Gamma MOs stay real. The production refusal check
    evaluates both channels (one ``MO orthonormality`` record each, no skip).
    """
    geminal, _, _, pre = _convert(fixture, kind)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="jqmc"):
        _require_mo_orthonormality(Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data()))
    assert len([r for r in caplog.records if r.getMessage().startswith("MO orthonormality (")]) == 2
    for new, old in ((geminal.orb_data_up_spin, pre.orb_data_up_spin), (geminal.orb_data_dn_spin, pre.orb_data_dn_spin)):
        assert _residual(new) <= mo_orthonormality_atol()
        c_old = np.asarray(old.mo_coefficients)
        transform = _loewdin_from_gram(_fp64_gram(old))
        if kind == "bspline":
            np.testing.assert_array_equal(np.asarray(new.mo_coefficients), np.eye(new.num_mo))
            actual, expected = _effective_table(new.aos_data), transform @ c_old @ _effective_table(old.aos_data)
        else:
            actual, expected = np.asarray(new.mo_coefficients), transform @ c_old
        np.testing.assert_allclose(actual, expected, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64)
        if fixture.endswith("gamma"):
            assert not np.iscomplexobj(np.asarray(new.mo_coefficients))
    ratios = _det_ratios(
        geminal, pre, np.asarray(_reference(fixture, "up" if _SAVES[fixture][2] else None).atom_positions), 20261127
    )
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    np.testing.assert_allclose(ratios / ratios[0], np.ones(ratios.size), atol=atol, rtol=rtol)


def _packaged_rows(proj, kind):
    """The plain packaging of a projection: pGTO coefficients over an independent normalization, then PW coefficients."""
    blocks = []
    if kind.startswith("pgto"):
        normalization = np.array([_independent_normalization(p) for p in proj.primitives])
        blocks.append(np.asarray(proj.coefficients) / normalization[None, :])
    if kind.endswith("pw"):
        blocks.append(np.asarray(proj.pw_coefficients))
    if kind.endswith("bspline"):
        blocks.append(np.eye(proj.band_indices.size))
    return np.concatenate(blocks, axis=1)


def _mixed_band_rows(proj):
    """Projection arrays with band 0 += 0.5 band 1 and then band 2 += 0.4 band 0 (every coefficient block alike)."""
    out = {}
    for name in ("coefficients", "pw_coefficients", "spline_coefficients"):
        values = np.array(getattr(proj, name), dtype=np.complex128)
        if values.size:
            values[0] = values[0] + 0.5 * values[1]
            values[2] = values[2] + 0.4 * values[0]
        out[name] = values
    return out


@pytest.mark.light
@pytest.mark.parametrize("kind", ["pw", "bspline", "pgto", "pgto+pw"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_occupied_rows_that_are_not_the_lowest_bands_keep_their_span(kind):
    """A source whose occupied bands are not the lowest ones keeps its occupied span.

    The Li k = 1/4 all-band projection is given the occupations of an
    excited configuration: bands 1 and 2 occupied, band 0 empty, with four
    valence electrons (two rows per spin); its rows are mixed (band 0 gains
    0.5 band 1, band 2 gains 0.4 band 0) so that the empty band overlaps the
    occupied ones. The stored rows are orthonormal, the projector onto the
    stored rows equals the projector onto source bands 1 and 2 (relative to
    its largest entry, fp64 projection pair tolerance), and the determinant
    ratio against the SD of the selected source rows is one constant at 8
    PCG64(20261128) configurations. Orthonormalizing all projected bands in
    band order before the selection would mix band 0 into the occupied span.
    """
    proj = _projection_for("li-k025", kind)
    occupations = np.zeros_like(np.asarray(proj.occupations, dtype=np.float64))
    occupations[[1, 2]] = 1.0
    excited = dataclasses.replace(proj, occupations=occupations, **_mixed_band_rows(proj))
    ref = _reference("li-k025")
    four_electrons = dataclasses.replace(ref, bands=dataclasses.replace(ref.bands, n_electrons=4.0))
    geminal, up_full, _, pre = _convert("li-k025", kind, projection=excited, reference=four_electrons)
    assert int(geminal.orb_data_up_spin.num_mo) == 2
    new = geminal.orb_data_up_spin
    assert _residual(new) <= mo_orthonormality_atol()
    s = np.asarray(compute_overlap_matrix(up_full.aos_data))

    def projector(x, overlap):
        return x.T @ np.linalg.solve(x.conj() @ overlap @ x.T, x.conj())

    # The source rows come from the projection itself (plain packaging, an
    # independent pGTO normalization), not from the converter's band block.
    if kind == "bspline":
        source = np.eye(np.asarray(proj.band_indices).size)[[1, 2]]
        # The stored leaf holds the combined bands; express them in the source bands.
        source_table = _effective_table(up_full.aos_data)
        actual = projector(_effective_table(new.aos_data) @ np.linalg.pinv(source_table), s)
    else:
        source = _packaged_rows(excited, kind)[[1, 2]]
        actual = projector(np.asarray(new.mo_coefficients), s)
    expected = projector(source, s)
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, atol=ATOL_PW_PROJECTION_FP64 * scale, rtol=RTOL_PW_PROJECTION_FP64)
    ratios = _det_ratios(geminal, pre, np.asarray(_reference("li-k025").atom_positions), 20261128)
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    np.testing.assert_allclose(ratios / ratios[0], np.ones(ratios.size), atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["li-gamma", "li-k025"])
def test_loewdin_without_conjugate_breaks_orthonormality_only_at_general_k(fixture):
    """Negative control: ``M^{-1/2} C`` instead of ``conj(M^{-1/2}) C`` fails at a general k.

    With the production Loewdin factor replaced by the unconjugated one, the
    converted Li pGTO SD at k = 1/4 fails the orthonormalization postcondition;
    at Gamma (real ``M``) the two are identical and the conversion still
    passes, which is why a Gamma-only test cannot detect this mistake. The
    Li block has two occupied rows per spin here (all bands projected, two
    lowest bands occupied, four valence electrons), and the first projected band
    is mixed with the second (weight 0.5 at Gamma, 0.5i at the twist) so that
    the row Gram matrix is far from the identity.
    """
    from jqmc import determinant

    original = determinant._positive_definite_powers

    def unconjugated(gram, *, context):
        sqrt, inv_sqrt = original(gram, context=context)
        return sqrt, inv_sqrt.conj()

    proj = _projection_for(fixture, "pgto")
    occupations = np.zeros_like(np.asarray(proj.occupations, dtype=np.float64))
    occupations[[0, 1]] = 1.0
    weight = 0.5 if fixture == "li-gamma" else 0.5j
    coefficients = np.array(proj.coefficients, dtype=np.complex128)
    coefficients[0] = coefficients[0] + weight * coefficients[1]
    two_rows = dataclasses.replace(proj, occupations=occupations, coefficients=coefficients)
    ref = _reference(fixture)
    two_electron_ref = dataclasses.replace(ref, bands=dataclasses.replace(ref.bands, n_electrons=4.0))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(determinant, "_positive_definite_powers", unconjugated)
        if fixture == "li-gamma":
            qe_to_jqmc.build_wavefunction_from_projection(two_electron_ref, two_rows, kind="pgto")
        else:
            with pytest.raises(FloatingPointError, match="not orthonormal"):
                qe_to_jqmc.build_wavefunction_from_projection(two_electron_ref, two_rows, kind="pgto")


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["o-lsda-gamma", "o-lsda-k025"])
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_orthonormalization_changes_the_determinant_by_a_constant(fixture):
    """``Psi_orth / Psi_selected`` equals ``det(conj(M_up^{-1/2})) det(conj(M_dn^{-1/2}))`` at every configuration.

    The O LSDA triplet (4 up + 2 dn) is converted from the occupied-band
    projections (the single-k CLI policy) and compared with the SD of the
    selected rows captured before orthonormalization. At 24 PCG64(20261002)
    ion-centred configurations ``log|ratio|`` equals ``log|prediction|`` and
    the complex ``ratio / prediction`` equals one (modulus and phase) within
    the active-mode strict ao/mo/det tolerance, with the prediction from an
    independent NumPy Loewdin factor of each selected block's Gram matrix. The
    prediction is not 1 (the check is not vacuous).
    """
    geminal_new, _, _, geminal_old = _convert(fixture, "pgto", occ_only=True)
    predicted = 1.0 + 0.0j
    for old in (geminal_old.orb_data_up_spin, geminal_old.orb_data_dn_spin):
        s = np.asarray(compute_overlap_matrix(old.aos_data))
        predicted *= np.linalg.det(_loewdin_transform(np.asarray(old.mo_coefficients), s))
    assert abs(np.log(abs(predicted))) > mo_orthonormality_atol()
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    positions = np.asarray(_reference(fixture, "up").atom_positions)
    ratios = _det_ratios(geminal_new, geminal_old, positions, 20261002, 24)
    np.testing.assert_allclose(np.log(np.abs(ratios)), np.log(abs(predicted)), atol=atol, rtol=rtol, equal_nan=False)
    # Modulus and phase together: the complex ratio over the prediction is one.
    np.testing.assert_allclose(ratios / predicted, np.ones(ratios.size, dtype=complex), atol=atol, rtol=rtol, equal_nan=False)


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["o-lsda-gamma", "o-lsda-k025"])
def test_lsda_spins_share_one_overlap_and_are_orthonormalized_independently(fixture):
    """LSDA: one ``S_AO(k)`` per k for both spins in the converter; each spin block is its own Loewdin transform.

    During the conversion the converter evaluates ``compute_overlap_matrix``
    exactly once (the singular-block check, shared by the up and dn blocks at
    the same k); that shared overlap equals the overlap of the separately built
    dn leaf, and each stored block equals the independent NumPy
    ``conj(M^{-1/2}) C`` of its own selected block (so the dn block is not the
    up transform applied to dn).
    """
    calls = []
    original = qe_to_jqmc.compute_overlap_matrix

    def counting(aos_data):
        calls.append(aos_data)
        return original(aos_data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qe_to_jqmc, "compute_overlap_matrix", counting)
        geminal, up_full, dn_full, pre = _convert(fixture, "pgto")
    assert len(calls) == 1
    s_up = np.asarray(compute_overlap_matrix(up_full.aos_data))
    s_dn = np.asarray(compute_overlap_matrix(dn_full.aos_data))
    np.testing.assert_array_equal(s_dn, s_up)
    # The stored dn channel lives on the -k leaf as conj(C); compare in the +k representation.
    pairs = (
        (np.asarray(geminal.orb_data_up_spin.mo_coefficients), np.asarray(pre.orb_data_up_spin.mo_coefficients)),
        (np.conj(geminal.orb_data_dn_spin.mo_coefficients), np.conj(pre.orb_data_dn_spin.mo_coefficients)),
    )
    for c_new, c_old in pairs:
        np.testing.assert_allclose(
            c_new, _loewdin_transform(c_old, s_up) @ c_old, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64
        )
    # The up transform applied to the dn block is not the dn result (each spin has its own transform).
    (c_new_dn, c_old_dn), (_, c_old_up) = pairs[1], pairs[0]
    cross = _loewdin_transform(c_old_up, s_up)[: c_old_dn.shape[0], : c_old_dn.shape[0]]
    assert not np.allclose(cross @ c_old_dn, c_new_dn, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64)


@pytest.mark.light
@pytest.mark.parametrize("kind", ["pw", "bspline", "pgto+pw", "pgto+bspline"])
def test_selected_rows_are_the_plain_projection_packaging(kind):
    """Before orthonormalization the converter packages the projection without rescaling any part of a mixed basis.

    The Li k = 1/4 all-band projections are converted and the full band block
    handed to the occupation selection equals the plain packaging of the
    projection (no Gamma phase step at this twist): the PW block is the
    projection's ``pw_coefficients``, the spline block the identity, and the
    pGTO block the projection coefficients divided by an independent
    Gamma-function normalization, within the fp64 projection pair tolerance.
    The selected occupied rows are those rows of the block.
    """
    _, up_full, _, pre = _convert("li-k025", kind)
    proj = _projection("li-k025", kind)
    blocks = []
    if kind.startswith("pgto"):
        normalization = np.array([_independent_normalization(p) for p in proj.primitives])
        blocks.append(np.asarray(proj.coefficients) / normalization[None, :])
    if kind.endswith("pw"):
        blocks.append(np.asarray(proj.pw_coefficients))
    if kind.endswith("bspline"):
        blocks.append(np.eye(proj.band_indices.size))
    packaged = np.concatenate(blocks, axis=1)
    np.testing.assert_allclose(
        np.asarray(up_full.mo_coefficients), packaged, atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64
    )
    occupied = np.flatnonzero(qe_to_jqmc.occupied_band_mask(proj.occupations))[: pre.num_electron_up]
    np.testing.assert_array_equal(
        np.asarray(pre.orb_data_up_spin.mo_coefficients), np.asarray(up_full.mo_coefficients)[occupied]
    )


@pytest.mark.light
@pytest.mark.parametrize("kind", ["pgto", "pw", "pgto+pw", "bspline"])
def test_twist_average_writer_orthonormalizes_each_twist(tmp_path, kind):
    """The combined twist writer stores orthonormal occupied rows for every twist, also after ``load_twist``.

    The committed O LSDA k = 1/4 save is written by
    ``convert_qe_to_twist_average_input`` and twist 0 is reloaded with
    ``load_twist`` (the HDF5 round trip of the per-twist MO blocks): both
    stored spin channels (4 up and 2 dn occupied MOs) are orthonormal in the
    overlap of their own loaded leaf within ``mo_orthonormality_atol()``.
    """
    from jqmc._twist_average import load_twist

    save, upf, _ = _SAVES["o-lsda-k025"]
    path = tmp_path / "twists.h5"
    qe_to_jqmc.convert_qe_to_twist_average_input(str(save), str(path), upf_paths={"O": str(save / upf)}, kind=kind)
    geminal = load_twist(str(path), 0).wavefunction_data.geminal_data
    for channel in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
        assert _residual(channel) <= mo_orthonormality_atol()


@pytest.mark.light
def test_orthonormalize_option_and_key_are_refused(monkeypatch, tmp_path):
    """The removed ``--no-orthonormalize`` option and ``orthonormalize`` key are refused, not ignored."""
    from click.testing import CliRunner

    from jqmc.jqmc_qe import run_qe2jqmc
    from jqmc.jqmc_tool import typer_click_qe

    called = []
    monkeypatch.setattr("jqmc.jqmc_qe.run_qe2jqmc", lambda **kwargs: called.append(kwargs))
    for flag in ("--orthonormalize", "--no-orthonormalize"):
        result = CliRunner().invoke(typer_click_qe, [str(_SAVES["li-gamma"][0]), "-k", "pgto", "-o", "unused.h5", flag])
        assert result.exit_code != 0
        assert "No such option" in result.output
    assert called == []
    with pytest.raises(ValueError, match=r"unknown qe_params keys \['orthonormalize'\]"):
        run_qe2jqmc(
            {"qe_save_dir": str(_SAVES["li-gamma"][0]), "kind": "pgto", "orthonormalize": False}, {}, str(tmp_path / "x.h5")
        )


# ---------------------------------------------------------------------------
# Unit-cell normalization of every kind
# ---------------------------------------------------------------------------
def _expected_cell_norm(fixture, proj, mos):
    """Reference ``integral_Omega |psi_n|^2`` of the converted bands, in the production overlap dtype.

    The projection's own norm is ``1 - r_n`` (fp64 QE data). The converted
    band's plane-wave block contributes ``V sum_G |d_{n,G}|^2`` of it
    (``d = pw_coefficients``); its cell metric is the analytic plane-wave
    overlap ``V delta`` (``V/2`` for the cos/sin pairs), which production
    stores in the ``det_eval`` dtype (fp64 in both modes, real and complex
    leaf alike). The reference evaluates that metric in the same dtype: the
    plane-wave block norm is scaled by ``fl(V) / V`` with ``fl`` the cast to
    the ``det_eval`` dtype, which is exactly one, so the reference is exactly
    ``1 - r_n``.
    """
    leaves = mos.aos_data.children if isinstance(mos.aos_data, AOs_composite_data) else (mos.aos_data,)
    expected = 1.0 - np.asarray(proj.residuals)
    if not any(isinstance(leaf, AOs_plane_wave_data) for leaf in leaves):
        return expected
    volume = float(_reference(fixture, "up" if _SAVES[fixture][2] else None).cell.volume)
    metric_ratio = float(np.asarray(volume, dtype=get_dtype_np("det_eval"))) / volume
    pw = np.asarray(proj.pw_coefficients)
    pw_block_norm = volume * np.real(np.einsum("ng,ng->n", pw.conj(), pw))
    return expected + (metric_ratio - 1.0) * pw_block_norm


@pytest.mark.parametrize(
    "fixture,kind",
    [
        pytest.param("li-gamma", "pw", marks=pytest.mark.light),
        pytest.param("li-k025", "pw", marks=pytest.mark.light),
        pytest.param("li-gamma", "bspline", marks=pytest.mark.light),
        pytest.param("li-gamma", "pgto+pw", marks=pytest.mark.light),
        pytest.param("li-k025", "pgto+pw", marks=pytest.mark.light),
        pytest.param("li-gamma", "pgto+bspline", marks=pytest.mark.heavy),
        pytest.param("li-k025", "pgto+bspline", marks=pytest.mark.light),
    ],
)
def test_converted_mos_are_unit_cell_normalized(fixture, kind):
    """Before orthonormalization, ``integral_Omega |psi_n|^2 = 1 - r_n`` for the PW, B-spline and mixed conversions.

    The rows are the converted band block and the selected SD rows, captured
    before the orthonormalization step. The diagonal of ``conj(C) S C^T`` (``S = compute_overlap_matrix`` of the
    converted leaf: analytic for plane waves, the cell quadrature for B-spline
    and composite leaves) is compared with ``1 - r_n`` (``r_n`` the
    projection's own residual) for every converted band of both spin channels
    of the occupied-band conversion. Without unit-cell normalization the same
    diagonal would be ``Omega (1 - r_n)`` (Omega = 292 bohr^3 here). The plane-wave overlap is
    analytic: full precision uses the fp64 projection pair tolerance, mixed the
    strict ao_eval tolerance. The reference evaluates the plane-wave block's
    cell metric in the production overlap dtype (``_expected_cell_norm``), so
    mixed is judged within its own precision. The quadrature-based leaves use the active-mode
    medium ao/mo zone tolerance.
    """
    lsda = _SAVES[fixture][2]
    proj = _projection(fixture, kind, "up" if lsda else None, True)
    _, up, _, geminal = _convert(fixture, kind, occ_only=True)
    if kind == "pw" and not is_mixed_precision_enabled():
        atol, rtol = ATOL_PW_PROJECTION_FP64, RTOL_PW_PROJECTION_FP64
    elif kind == "pw":
        atol, rtol = get_tolerance_min(("ao_eval",), "strict")
    else:
        atol, rtol = get_tolerance_min(("ao_eval", "mo_eval"), "medium")
    expected = _expected_cell_norm(fixture, proj, up)
    np.testing.assert_allclose(np.real(np.diag(_gram(up))), expected, atol=atol, rtol=rtol, equal_nan=False)
    for channel in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
        diagonal = np.real(np.diag(_gram(channel)))
        np.testing.assert_allclose(diagonal, expected[: diagonal.size], atol=atol, rtol=rtol, equal_nan=False)


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["li-gamma", "li-k025"])
def test_unorthonormalized_pgto_projection_has_cell_normalized_scale(fixture):
    """The projected pGTO MOs, before orthonormalization, keep the projection norm, not ``Omega`` times it.

    The diagonal of ``conj(C) S_E C^T`` -- ``S_E = G^H G`` on the QE wavefunction
    G-set, the metric of the least-squares projection -- equals ``1 - r_n`` for
    every band within the fp64 projection pair tolerance (a ``sqrt(Omega) c``
    right-hand side gives ``Omega (1 - r_n)``).
    """
    ref = _reference(fixture)
    proj = _projection(fixture, "pgto")
    design = build_gto_pw_matrix(ref, list(proj.primitives))
    c = np.asarray(proj.coefficients)
    diagonal = np.real(np.einsum("ni,ij,nj->n", c.conj(), design.conj().T @ design, c))
    np.testing.assert_allclose(
        diagonal, 1.0 - np.asarray(proj.residuals), atol=ATOL_PW_PROJECTION_FP64, rtol=RTOL_PW_PROJECTION_FP64, equal_nan=False
    )
