"""Orthonormal fixture MOs constructed by the fixtures themselves, independent of jQMC's orthonormalization.

Every MO set used by a geminal must be orthonormal in its AO overlap. Test
fixtures that start from synthetic rows make them orthonormal here, with a
NumPy Loewdin step of the rows' own Gram matrix ``M = conj(C) S C^T`` in an
overlap ``S`` the fixture supplies (an analytic overlap, or the AO overlap
matrix of the fixture's basis), never with the production orthonormalization
that the tests check.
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


def loewdin_rows(rows, overlap):
    """``conj(M^{-1/2}) C`` with ``M = conj(C) S C^T``: the rows of ``C`` made orthonormal in ``S`` (span kept).

    Real rows in a real overlap stay real.
    """
    c = np.asarray(rows)
    s = np.asarray(overlap)
    gram = c.conj() @ s @ c.T
    w, u = np.linalg.eigh(0.5 * (gram + gram.conj().T))
    inverse_sqrt = (u * w**-0.5) @ u.conj().T
    out = inverse_sqrt.conj() @ c
    if not (np.iscomplexobj(c) or np.iscomplexobj(s)):
        out = np.real(out)
    return np.ascontiguousarray(out)


def ao_overlap(aos_data):
    """The fixture basis' AO overlap matrix (``compute_overlap_matrix``), as a NumPy array."""
    from jqmc.atomic_orbital import compute_overlap_matrix

    return np.asarray(compute_overlap_matrix(aos_data))


def orthonormal_tiled_blocks(orbitals):
    """``orbitals`` (a ``TiledOrbitalSet_data``) with every k block constructed orthonormal in its primitive-cell overlap.

    Each block's rows are made orthonormal in ``S_k``, the overlap of its
    backend (``orbital_gram`` of ``tests/_pairing_matrix_norm.py``), with
    :func:`loewdin_rows`. A block without coefficients takes its bands from a
    complex B-spline backend; its spline table is transformed the same way.
    Orbitals of different k are orthogonal over the supercell, so this makes
    the whole set orthonormal.
    """
    from jqmc.atomic_orbital import AOs_bspline_complex_data
    from tests._pairing_matrix_norm import orbital_gram

    blocks = []
    for block in orbitals.blocks:
        backend = block.backend
        overlap = orbital_gram(backend)
        if block.coefficients is not None:
            blocks.append(block.replace(coefficients=loewdin_rows(np.asarray(block.coefficients), overlap)))
            continue
        if not isinstance(backend, AOs_bspline_complex_data):
            raise TypeError(f"orthonormal_tiled_blocks: unsupported band-supplying backend {type(backend).__name__}.")
        transform = loewdin_rows(np.eye(int(backend.num_ao), dtype=overlap.dtype), overlap)
        table = transform @ np.asarray(backend.spline_coefficients)
        blocks.append(block.replace(backend=backend.replace(spline_coefficients=table)))
    return orbitals.replace(blocks=tuple(blocks))
