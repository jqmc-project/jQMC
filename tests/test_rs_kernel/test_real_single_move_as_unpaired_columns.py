"""Rust real MCMC single move: the AS factor of an up-move proposal with two or more unpaired columns.

With the Attaccalite-Sorella guide on (``epsilon_as > 0``) the native real single move
(``mcmc::single_move``) rebuilds the moved row of the proposed geminal with
``determinant::compute_up_row_from_orb_into`` (the same row builder the native sweep's ``as_proposed``
uses when the incremental row or a cross column norm cancels) and multiplies the Metropolis ratio by the
guide ratio ``g = (max(R_AS_p, eps) / R_AS_p) / (max(R_AS_o, eps) / R_AS_o)``. In an open-shell geminal
the trailing ``N_up - N_dn`` entries of that row are the unpaired orbitals,
``sum_a ao_new[a] * lambda[a, orb_num_dn + j]``; each column ``j`` must read its own lambda column.

The reference shares no code with the native row builder, ratio update or AS evaluation: the proposed
and current geminals from their defining formula (``compute_geminal_all_elements``), ``ln |det|`` from
``numpy.linalg.slogdet`` and ``ln R_AS`` from the row-rescaled log-domain evaluation of
``tests/_as_factor_cases.py`` (numpy inverse of the rescaled matrix). Without a Jastrow factor and with
``epsilon_as = 1e30`` (guide fully active, ``g = R_AS_o / R_AS_p``) the native
``sqrt(r_ratio) = |det G_p / det G_o| * R_AS_o / R_AS_p``.

Cases: water ccECP cc-pVQZ (committed TREXIO file) with real open-shell geminals that carry two or three
unpaired up columns: SD 6/4, SD 5/2 (independent down orbitals) and AGP 6/3 (dense paired block plus
random unpaired columns). Three seeded start configurations; up electron 0 is moved by +-1 to +-4 bohr
along x. Non-vacuity: per geminal at least three proposals have the smallest row / column norm of the
proposed geminal at the moved row or an unpaired column, so ``R_AS_p`` reads the unpaired entries of the
rebuilt row, and at least one guide factor lies beyond 1.5 (or below 1 / 1.5).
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

from __future__ import annotations

import numpy as np
import pytest

import jqmc_rs
from jqmc._precision import get_tolerance_min
from jqmc.determinant import AGP_data, SD_data
from jqmc.molecular_orbital import MOs_data
from tests import _as_factor_cases as cases

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

#: The guide is fully active: max(R_AS, eps) = eps in both states, so g = R_AS_o / R_AS_p.
_EPSILON_AS = 1.0e30
#: Open-shell geminals (kind, N_up, N_dn) over the water ccECP cc-pVQZ AO basis.
_CASES = {"sd_6_4": ("sd", 6, 4), "sd_5_2": ("sd", 5, 2), "agp_6_3": ("agp", 6, 3)}
#: PCG64 seeds of the start configurations (Gaussian clouds of width 0.5 bohr around random nuclei).
_START_SEEDS = (2025, 2026, 2027)
#: Displacements (bohr) of up electron 0 along x.
_SHIFTS = (-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0)
#: Non-vacuity floors per geminal: moves whose proposed R_AS reads the rebuilt row, and the guide factor reached.
_MIN_MOVES_READING_ROW = 3
_MIN_GUIDE_FACTOR = 1.5
_KEY0 = 777
_KEY_SEARCH_LIMIT = 400000
#: Zones crossed by the geminal entries, its determinant ratio and its AS factor.
_ZONES = ("ao_eval", "det_eval", "det_ratio")


def _expanded_orbitals(mos, rank, seed):
    """``rank`` orthonormal MO rows: the committed rows plus seeded random rows (Euclidean QR)."""
    coefficients = np.asarray(mos.mo_coefficients, dtype=np.float64)
    extra = np.random.default_rng(seed).normal(size=(rank - coefficients.shape[0], coefficients.shape[1]))
    rows = np.linalg.qr(np.vstack([coefficients, extra]).T, mode="reduced")[0].T
    return MOs_data(num_mo=rank, aos_data=mos.aos_data, mo_coefficients=np.ascontiguousarray(rows))


def _open_shell_water(kind, num_up, num_dn):
    """Water ccECP cc-pVQZ without Jastrow, with a real SD or AGP geminal of ``num_up - num_dn`` unpaired columns.

    SD: six (or five) orthonormal up MOs and independent down MOs (the first up rows plus seeded noise). AGP: six
    orthonormal MOs per spin, a symmetric diagonally dominant paired block and seeded random unpaired columns.
    """
    ham, nuclei, charges, _ = cases.water_model()
    template = ham.wavefunction_data.geminal_data
    rng = np.random.default_rng(5)
    if kind == "sd":
        mos_up = _expanded_orbitals(template.orb_data_up_spin, num_up, 11)
        up_rows = np.asarray(mos_up.mo_coefficients)[:num_dn]
        dn_rows = up_rows + 0.15 * np.max(np.abs(up_rows)) * rng.standard_normal(up_rows.shape)
        mos_dn = MOs_data(num_mo=num_dn, aos_data=template.orb_data_dn_spin.aos_data, mo_coefficients=dn_rows)
        geminal = SD_data.build(
            num_electron_up=num_up, num_electron_dn=num_dn, mos_up=mos_up, mos_dn=mos_dn, time_reversal=False
        )
    else:
        rank = 6
        paired = 0.3 * rng.standard_normal((rank, rank))
        paired = 0.5 * (paired + paired.T) + np.diag(np.linspace(1.2, 0.6, rank))
        geminal = AGP_data.build(
            num_electron_up=num_up,
            num_electron_dn=num_dn,
            orb_data_up_spin=_expanded_orbitals(template.orb_data_up_spin, rank, 7103),
            orb_data_dn_spin=_expanded_orbitals(template.orb_data_dn_spin, rank, 7109),
            lambda_matrix=np.hstack([paired, rng.standard_normal((rank, num_up - num_dn))]),
            time_reversal=False,
        )
    ham = ham.replace(wavefunction_data=ham.wavefunction_data.replace(geminal_data=geminal))
    return ham, nuclei, charges


def _key_moving_up_electron_zero_along_x(num_up, num_dn):
    """First threefry key (777, c) whose move selects up electron 0 and the x axis.

    A ``while`` loop on purpose: the GDD case-binding extractor statically unrolls a ``for`` loop over a
    literal ``range``.
    """
    counter = 0
    while counter < _KEY_SEARCH_LIMIT:
        draws = jqmc_rs._move_draws(_KEY0, counter, num_up, num_dn)
        if draws[0] and draws[1] == 0 and draws[2] == 0:
            return _KEY0, counter
        counter += 1
    raise AssertionError("no threefry key selects up electron 0 along x")


def _minimum_norm_reads_moved_row(matrix, moved_row, num_paired_columns):
    """True when the smallest row / column norm of ``matrix`` is the moved row or an unpaired column."""
    squared = matrix**2
    rows, columns = squared.sum(axis=1), squared.sum(axis=0)
    if np.min(rows) <= np.min(columns):
        return int(np.argmin(rows)) == moved_row
    return int(np.argmin(columns)) >= num_paired_columns


@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_real_single_move_as_ratio_with_unpaired_columns_matches_rebuilt_geminal(case):
    """The native real single-move AS-guided ratio of an open-shell up move equals the rebuilt-geminal reference."""
    kind, num_up, num_dn = _CASES[case]
    ham, nuclei, charges = _open_shell_water(kind, num_up, num_dn)
    geminal = ham.wavefunction_data.geminal_data
    jastrow = ham.wavefunction_data.jastrow_data
    assert num_dn > 0 and num_up - num_dn >= 2, case
    k0, k1 = _key_moving_up_electron_zero_along_x(num_up, num_dn)
    atol, rtol = get_tolerance_min(_ZONES, "strict")

    native, reference, contexts, guides, reads_row = [], [], [], [], 0
    for seed in _START_SEEDS:
        rng = np.random.default_rng(seed)
        up = nuclei[rng.integers(0, len(nuclei), num_up)] + rng.normal(size=(num_up, 3)) * 0.5
        dn = nuclei[rng.integers(0, len(nuclei), num_dn)] + rng.normal(size=(num_dn, 3)) * 0.5
        before = (up, dn)
        matrix = cases.reference_geminal(ham, before, "water")
        assert matrix.shape == (num_up, num_up)
        inverse = np.linalg.inv(matrix)
        ln_psi_old = cases.ln_abs_psi(ham, before, "water")
        ln_as_old = cases.reference_ln_as_factor(matrix)
        for shift in _SHIFTS:
            normal = cases.normal_for_shift(before, shift, "up", nuclei, charges)
            after = cases.proposed(before, normal, "up", nuclei, charges)
            result = jqmc_rs._single_move(
                geminal, jastrow, nuclei, charges, up, dn, matrix, inverse, cases.DT, _EPSILON_AS, k0, k1, normal
            )
            assert bool(result["is_up"]) and int(result["selected_index"]) == 0
            proposed_matrix = cases.reference_geminal(ham, after, "water")
            ln_as_new = cases.reference_ln_as_factor(proposed_matrix)
            # No Jastrow and g = R_AS_o / R_AS_p: sqrt(r_ratio) = |det ratio| * R_AS_o / R_AS_p.
            native.append(np.sqrt(float(result["r_ratio"])))
            reference.append(float(np.exp(cases.ln_abs_psi(ham, after, "water") - ln_psi_old + ln_as_old - ln_as_new)))
            guides.append(float(np.exp(ln_as_old - ln_as_new)))
            contexts.append((seed, shift))
            reads_row += _minimum_norm_reads_moved_row(proposed_matrix, 0, num_dn)

    np.testing.assert_allclose(
        np.asarray(native),
        np.asarray(reference),
        atol=atol,
        rtol=rtol,
        err_msg=f"native AS-guided |ratio| != rebuilt-geminal reference ({case}): {contexts}",
    )
    # Non-vacuity: R_AS_p reads the unpaired entries of the rebuilt moved row, and the guide moves the ratio.
    assert reads_row >= _MIN_MOVES_READING_ROW, (case, reads_row)
    assert np.max(np.abs(np.log(guides))) >= np.log(_MIN_GUIDE_FACTOR), (case, guides)
