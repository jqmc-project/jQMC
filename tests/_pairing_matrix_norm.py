"""Independent NumPy construction of normalized pairing matrices for test fixtures.

jQMC stores the paired geminal with
``<G|G> = Tr(lambda_p^H M_up lambda_p M_dn^T) = N_pairs``, where ``M`` is the
Gram matrix ``<phi_a|phi_b>`` of the orbitals the geminal is written in. Test
fixtures build their pairing matrices already normalized with these helpers,
which use only the fixture's own overlap matrix and NumPy, never the
production normalization.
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

from jqmc.atomic_orbital import (
    AOs_bspline_complex_data,
    AOs_bspline_data,
    AOs_bspline_tiled_complex_data,
    AOs_composite_data,
    AOs_GTO_base_data,
    AOs_plane_wave_complex_data,
    AOs_plane_wave_data,
    compute_overlap_matrix,
)
from jqmc.molecular_orbital import MOs_data

#: Leaves whose overlap the wave function takes in structured form (closed-form
#: plane-wave overlap, per-child composite blocks, per-k tiled B-spline blocks).
_STRUCTURED_OVERLAP = (AOs_plane_wave_data, AOs_plane_wave_complex_data, AOs_composite_data, AOs_bspline_tiled_complex_data)
#: Leaves whose overlap is the dense ``compute_overlap_matrix``.
_DENSE_OVERLAP = (AOs_GTO_base_data, AOs_bspline_data, AOs_bspline_complex_data)


def orbital_gram(orb) -> np.ndarray:
    """Gram matrix ``<phi_a|phi_b>`` of an AO leaf (its overlap) or of dense MOs (``conj(C) S C^T``).

    Plane-wave, composite and tiled B-spline leaves use their structured
    overlap (as the wave function does); Gaussian and B-spline leaves use
    :py:func:`compute_overlap_matrix`. Any other leaf type raises.
    """
    aos = orb.aos_data if isinstance(orb, MOs_data) else orb
    coefficients = np.asarray(orb.mo_coefficients) if isinstance(orb, MOs_data) else np.eye(int(aos.num_ao))
    if isinstance(aos, _STRUCTURED_OVERLAP):
        # The structured overlap needs the dense overlap of the Gaussian children of a composite.
        return np.asarray(aos._overlap_gram(coefficients, coefficients, lambda leaf: np.asarray(compute_overlap_matrix(leaf))))
    if isinstance(aos, _DENSE_OVERLAP):
        overlap = np.asarray(compute_overlap_matrix(aos))
        return coefficients.conj() @ overlap @ coefficients.T
    raise TypeError(f"orbital_gram: unsupported AO leaf type {type(aos).__name__}.")


def pair_norm(paired, gram_up, gram_dn) -> float:
    """``<G|G> = sum conj(l_ab) M_up,ac l_cd M_dn,bd`` of a paired block."""
    return float(np.real(np.einsum("ab,ac,cd,bd->", np.conj(paired), gram_up, paired, gram_dn)))


def normalized_pairing(lambda_matrix, n_paired_columns, n_pairs, gram_up, gram_dn) -> np.ndarray:
    """``lambda_matrix`` with its first ``n_paired_columns`` columns scaled to ``<G|G> = n_pairs``."""
    lam = np.array(lambda_matrix, copy=True)
    paired = lam[:, :n_paired_columns]
    lam[:, :n_paired_columns] = paired * np.sqrt(n_pairs / pair_norm(paired, gram_up, gram_dn))
    return lam
