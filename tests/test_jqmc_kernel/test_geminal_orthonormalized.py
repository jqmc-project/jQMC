"""MO orthonormalization of MO-backed geminals: ``orthonormalized()`` on SD, AGPn and AGP (issue #1214).

Independent references. Orthonormality is the row Gram ``conj(C) S C^T`` with
``S`` from ``compute_overlap_matrix`` of the AO leaf. An SD must keep each
determinant up to a constant: the ratio of the determinants of the
production geminal matrices before and after is the same at every electron
configuration. An AGPn must keep its AO geminal matrix
``C_up^T diag(lambda) C_dn`` (and ``C_up^T U``), formed here with NumPy.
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
from pathlib import Path

import jax
import numpy as np
import pytest

from jqmc import atomic_orbital as ao
from jqmc._precision import get_tolerance
from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.determinant import AGP_data, AGPn_data, SD_data, compute_geminal_all_elements, to_AGPn
from jqmc.molecular_orbital import MOs_data
from jqmc.trexio_wrapper import read_trexio_file

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
NUM_CONFIGURATIONS = 8
NOISE = 5.0e-2


def _load(name):
    structure, _, _, _, geminal, _ = read_trexio_file(trexio_file=os.path.join(TREXIO_DIR, name), store_tuple=True)
    return structure, geminal


def _rotated_rohf(geminal):
    """Time-reversal open-shell SD (5 up / 2 dn) whose occupied rows are mixed, so paired and unpaired rows share symmetry."""
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))
    rows = q @ np.asarray(geminal.orb_data_up_spin.mo_coefficients)
    mos = geminal.orb_data_up_spin.replace(mo_coefficients=np.ascontiguousarray(rows))
    return SD_data.build(num_electron_up=5, num_electron_dn=2, mos_up=mos, time_reversal=True)


def _independent_spin_copy(geminal):
    return SD_data.build(
        num_electron_up=geminal.num_electron_up,
        num_electron_dn=geminal.num_electron_dn,
        mos_up=geminal.orb_data_up_spin,
        mos_dn=geminal.orb_data_dn_spin,
        time_reversal=False,
    )


def _composite_sd():
    """Time-reversal SD over a complex pGTO + plane-wave composite (H2, k = 0.25)."""
    structure, pgto, *_ = read_trexio_file(str(TREXIO_DIR / "H2_pbc_ae_k025_cart.h5"), store_tuple=True)
    pw = ao.AOs_plane_wave_complex_data(
        structure_data=structure, k_point=pgto.k_point, num_ao=3, _g_indices=(0, 0, 0, 1, 0, 0, 0, 1, 0)
    )
    composite = ao.AOs_composite_data(children=(pgto, pw))
    rng = np.random.default_rng(7)
    rows = rng.normal(size=(1, composite.num_ao)) + 1j * rng.normal(size=(1, composite.num_ao))
    mos = MOs_data.build(aos_data=composite, mo_coefficients=rows)
    return structure, SD_data.build(num_electron_up=1, num_electron_dn=1, mos_up=mos, time_reversal=True)


def _agpn_with_distinct_occupations(sd, n, seed):
    """Rank-n AGPn from the SD's AO geminal plus a small time-reversal-consistent perturbation."""
    rng = np.random.default_rng(seed)
    agp = sd.to_AGP()
    lam = np.array(agp.lambda_matrix)
    n_paired = agp.orb_num_dn
    noise = rng.normal(size=(lam.shape[0], n_paired))
    if np.iscomplexobj(lam):
        noise = noise + 1j * rng.normal(size=noise.shape)
    if agp.time_reversal:
        noise = 0.5 * (noise + noise.conj().T)
    lam[:, :n_paired] += 0.05 * noise
    agp = AGP_data.build(
        num_electron_up=agp.num_electron_up,
        num_electron_dn=agp.num_electron_dn,
        orb_data_up_spin=agp.orb_data_up_spin,
        orb_data_dn_spin=agp.orb_data_dn_spin,
        lambda_matrix=lam,
        time_reversal=agp.time_reversal,
    )
    return to_AGPn(agp, n=n)


def _sd_case(case):
    if case == "h2-closed-shell":
        return _load("H2_ae_ccpvdz_cart.h5")
    if case == "n-independent-spin":
        return _load("N_ae_ccpvdz_cart.h5")
    if case == "n-time-reversal-open-shell":
        structure, geminal = _load("N_ae_ccpvdz_cart.h5")
        return structure, _rotated_rohf(geminal)
    if case == "h4-twist-complex":
        return _load("H4_pbc_ae_k025_cart.h5")
    if case == "h2-twist-complex-pgto-pw-composite":
        return _composite_sd()
    raise ValueError(case)


def _agpn_case(case):
    if case == "h2-closed-shell":
        structure, sd = _load("H2_ae_ccpvdz_cart.h5")
        return structure, _agpn_with_distinct_occupations(sd, 4, 1)
    if case == "n-independent-spin-open-shell":
        structure, sd = _load("N_ae_ccpvdz_cart.h5")
        return structure, _agpn_with_distinct_occupations(sd, 8, 2)
    if case == "n-time-reversal-open-shell":
        structure, sd = _load("N_ae_ccpvdz_cart.h5")
        return structure, _agpn_with_distinct_occupations(_rotated_rohf(sd), 8, 3)
    if case == "h4-twist-complex":
        structure, sd = _load("H4_pbc_ae_k025_cart.h5")
        return structure, _agpn_with_distinct_occupations(sd, 6, 1)
    if case == "h4-twist-complex-independent-spin":
        structure, sd = _load("H4_pbc_ae_k025_cart.h5")
        return structure, _agpn_with_distinct_occupations(_independent_spin_copy(sd), 6, 4)
    raise ValueError(case)


SD_CASES = [
    "h2-closed-shell",
    "n-independent-spin",
    "n-time-reversal-open-shell",
    "h4-twist-complex",
    "h2-twist-complex-pgto-pw-composite",
]
AGPN_CASES = [
    "h2-closed-shell",
    "n-independent-spin-open-shell",
    "n-time-reversal-open-shell",
    "h4-twist-complex",
    "h4-twist-complex-independent-spin",
]


def _noisy_rows(rows, rng):
    rows = np.asarray(rows)
    noise = rng.normal(size=rows.shape)
    if np.iscomplexobj(rows):
        noise = noise + 1j * rng.normal(size=rows.shape)
    return np.ascontiguousarray(rows + NOISE * np.linalg.norm(rows, axis=1, keepdims=True) / np.sqrt(rows.shape[1]) * noise)


def _non_orthonormal(geminal, seed=0):
    """The geminal with perturbed MO rows (non-orthonormal), keeping its time-reversal relation exactly."""
    rng = np.random.default_rng(seed)
    up = _noisy_rows(geminal.orb_data_up_spin.mo_coefficients, rng)
    if geminal.time_reversal:
        dn = np.conj(up[: np.asarray(geminal.orb_data_dn_spin.mo_coefficients).shape[0]])
    else:
        dn = _noisy_rows(geminal.orb_data_dn_spin.mo_coefficients, rng)
    return geminal.replace(
        orb_data_up_spin=geminal.orb_data_up_spin.replace(mo_coefficients=up),
        orb_data_dn_spin=geminal.orb_data_dn_spin.replace(mo_coefficients=np.ascontiguousarray(dn)),
    )


def _row_gram_deviation(orb):
    rows = np.asarray(orb.mo_coefficients)
    overlap = np.asarray(compute_overlap_matrix(orb.aos_data))
    return rows.conj() @ overlap @ rows.T - np.eye(rows.shape[0])


def _assert_orthonormal(geminal):
    atol, rtol = get_tolerance("det_eval", "strict")
    for orb in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
        if int(orb.num_mo):
            deviation = _row_gram_deviation(orb)
            np.testing.assert_allclose(deviation, np.zeros_like(deviation), atol=atol, rtol=rtol)


def _configurations(structure, geminal):
    rng = np.random.default_rng(11)
    positions = np.asarray(structure.positions)
    out = []
    for _ in range(NUM_CONFIGURATIONS):
        if structure.pbc_flag:
            cell = np.vstack([structure.vec_a, structure.vec_b, structure.vec_c])
            up = rng.random((geminal.num_electron_up, 3)) @ cell
            dn = rng.random((geminal.num_electron_dn, 3)) @ cell
        else:
            up = positions[rng.integers(len(positions), size=geminal.num_electron_up)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_up, 3)
            )
            dn = positions[rng.integers(len(positions), size=geminal.num_electron_dn)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_dn, 3)
            )
        out.append((up, dn))
    return out


@pytest.mark.parametrize("case", SD_CASES, ids=SD_CASES)
def test_sd_orthonormalized_is_orthonormal_and_keeps_the_determinant_up_to_a_constant(case):
    """Non-orthonormal SD rows become S-orthonormal; each determinant only changes by a constant factor."""
    structure, reference = _sd_case(case)
    geminal = _non_orthonormal(reference)
    assert float(np.max(np.abs(_row_gram_deviation(geminal.orb_data_up_spin)))) > 1.0e-3
    result = geminal.orthonormalized()
    assert isinstance(result, SD_data) and result.time_reversal == geminal.time_reversal
    _assert_orthonormal(result)
    if result.time_reversal:
        up = np.asarray(result.orb_data_up_spin.mo_coefficients)
        np.testing.assert_array_equal(
            np.asarray(result.orb_data_dn_spin.mo_coefficients), np.conj(up[: result.num_electron_dn])
        )
    # Constant ratio of the full determinants, then each spin's row space (hence each spin's determinant).
    ratios = []
    for up, dn in _configurations(structure, geminal):
        new = np.asarray(compute_geminal_all_elements(result, up, dn))
        old = np.asarray(compute_geminal_all_elements(geminal, up, dn))
        ratios.append(np.linalg.det(new) / np.linalg.det(old))
    ratios = np.asarray(ratios)
    atol, rtol = get_tolerance("det_eval", "strict")
    np.testing.assert_allclose(ratios, np.full_like(ratios, ratios[0]), atol=atol, rtol=rtol)
    for spin in ("orb_data_up_spin", "orb_data_dn_spin"):
        old = np.asarray(getattr(geminal, spin).mo_coefficients)
        new = np.asarray(getattr(result, spin).mo_coefficients)
        if old.shape[0]:
            np.testing.assert_allclose(new @ np.linalg.pinv(old) @ old, new, atol=atol, rtol=rtol, err_msg=spin)


def _open_shell_canonical_ao(geminal_matrix, overlap, num_paired, time_reversal):
    """``[L - P L Q^H | U (U^H S U)^{-1/2}]`` with ``P = U U^H S`` (orthonormal U), ``Q = P`` with time reversal, else 1."""
    paired, unpaired = geminal_matrix[:, :num_paired], geminal_matrix[:, num_paired:]
    if not unpaired.shape[1]:
        return geminal_matrix
    w, v = np.linalg.eigh(unpaired.conj().T @ overlap @ unpaired)
    unpaired = unpaired @ (v / np.sqrt(w)) @ v.conj().T
    projector = unpaired @ unpaired.conj().T @ overlap
    right = projector if time_reversal else np.eye(paired.shape[1])
    return np.hstack([paired - projector @ paired @ right.conj().T, unpaired])


@pytest.mark.parametrize("case", AGPN_CASES, ids=AGPN_CASES)
def test_agpn_orthonormalized_is_orthonormal_and_keeps_the_geminal_matrix(case):
    """Non-orthonormal AGPn natural orbitals are re-expressed orthonormally with the AO geminal matrix kept.

    A closed shell keeps it unchanged; an open shell keeps it up to the open-shell canonical form (unpaired
    orbitals Loewdin-orthonormalized, paired block projected off them), applied here in AO coordinates.
    """
    _, reference = _agpn_case(case)
    geminal = _non_orthonormal(reference)
    result = geminal.orthonormalized()
    assert isinstance(result, AGPn_data) and result.time_reversal == geminal.time_reversal
    _assert_orthonormal(result)
    assert not np.iscomplexobj(np.asarray(result.lambda_diag))
    if result.time_reversal:
        np.testing.assert_array_equal(
            np.asarray(result.orb_data_dn_spin.mo_coefficients), np.conj(np.asarray(result.orb_data_up_spin.mo_coefficients))
        )

    def ao_geminal(g):
        c_up = np.asarray(g.orb_data_up_spin.mo_coefficients)
        c_dn = np.asarray(g.orb_data_dn_spin.mo_coefficients)
        paired = c_up.T @ np.diag(np.asarray(g.lambda_diag)) @ c_dn
        return np.hstack([paired, c_up.T @ np.asarray(g.lambda_unpaired).reshape(c_up.shape[0], -1)])

    atol, rtol = get_tolerance("det_eval", "strict")
    overlap = np.asarray(compute_overlap_matrix(geminal.orb_data_up_spin.aos_data))
    expected = _open_shell_canonical_ao(
        ao_geminal(geminal),
        0.5 * (overlap + overlap.conj().T),
        geminal.orb_data_dn_spin.aos_data.num_ao,
        geminal.time_reversal,
    )
    np.testing.assert_allclose(ao_geminal(result), expected, atol=atol, rtol=rtol)


def test_agp_orthonormalized_is_the_identity():
    """A closed-shell AGP pairing matrix assumes no orbital orthonormality: orthonormalized() returns the same object."""
    _, sd = _load("H2_ae_ccpvdz_cart.h5")
    agp = sd.to_AGP()
    assert agp.orthonormalized() is agp
