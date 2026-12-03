"""AO-overlap consumers evaluate the current AO and MO data after an in-place edit."""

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

from pathlib import Path

import numpy as np
import pytest

from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.hamiltonians import _require_mo_orthonormality
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data, with_orbital_tangent_metrics

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
_CONSUMERS = ["periodic-overlap", "s-stiefel-metric", "mo-orthonormality"]


def _evaluate(consumer, geminal):
    """The quantity ``consumer`` derives from the AO overlap of ``geminal``'s up-spin orbitals.

    For the MO orthonormality refusal: ``None`` when the wave function is
    accepted, else the refusal message.
    """
    orbitals = geminal.orb_data_up_spin
    if consumer == "periodic-overlap":
        return np.asarray(compute_overlap_matrix(orbitals.aos_data))
    wavefunction = Wavefunction_data(jastrow_data=None, geminal_data=geminal)
    if consumer == "s-stiefel-metric":
        blocks = with_orbital_tangent_metrics(
            wavefunction,
            wavefunction.get_variational_blocks(
                state_token=("in-place-edit", 0), opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, opt_geminal=True
            ),
        )
        spec = next(block for block in blocks if block.name == "mo_coefficients_up").tangent_spec
        return np.stack([spec.metric_sqrt, spec.metric_inv_sqrt])
    try:
        _require_mo_orthonormality(wavefunction)
    except ValueError as refusal:
        return str(refusal)
    return None


def _edit_in_place(consumer, geminal):
    """Scale the AO exponents (overlap, metric) or the up-spin MO coefficients through their NumPy storage."""
    orbitals = geminal.orb_data_up_spin
    if consumer == "mo-orthonormality":
        np.asarray(orbitals.mo_coefficients)[...] *= 1.5
    else:
        np.asarray(orbitals.aos_data.radial.exponents)[...] *= 1.3


@pytest.mark.parametrize("consumer", _CONSUMERS)
def test_overlap_consumers_follow_in_place_edits(consumer):
    """After an in-place edit, each AO-overlap consumer equals its value on a fresh load with the same edit.

    The periodic pGTO overlap (H2 periodic Cartesian), the S-Stiefel metric of the
    up-spin MO block and the MO orthonormality refusal (H2 molecular) are
    evaluated once, the AO exponents or MO coefficients are scaled in place, and the
    consumer is evaluated again on the same objects. The second value must differ from
    the first and equal the value on an independently loaded object with the same
    edit, so nothing derived from the earlier state is reused. The refusal accepts
    the untouched orthonormal MOs and refuses the scaled ones, with the message of the
    fresh load.
    """
    fixture = "H2_pbc_ae_cart.h5" if consumer == "periodic-overlap" else "H2_ae_ccpvdz_cart.h5"
    geminal = read_trexio_file(str(_TREXIO_DIR / fixture), store_tuple=True)[4]
    before = _evaluate(consumer, geminal)
    _edit_in_place(consumer, geminal)
    after = _evaluate(consumer, geminal)
    fresh = read_trexio_file(str(_TREXIO_DIR / fixture), store_tuple=True)[4]
    _edit_in_place(consumer, fresh)
    expected = _evaluate(consumer, fresh)
    if consumer == "mo-orthonormality":
        assert before is None
        assert after is not None and after.startswith("MOs are not orthonormal in the AO overlap")
        assert after == expected
    else:
        assert not np.array_equal(after, before)
        np.testing.assert_array_equal(after, expected)
