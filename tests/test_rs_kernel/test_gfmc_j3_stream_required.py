"""A periodic pGTO J3 without the Ewald cell is refused by the native GFMC mesh.

The native GFMC projection mesh streams the three-body Jastrow through its rank-1
ratio state; there is no full-value J3 fallback. A periodic pGTO J3 streams on the
home-cell wrap of the Hamiltonian's Ewald cell, so a periodic J3 combined with a
non-periodic Coulomb potential is a contradictory input: the native entry point
raises ValueError instead of evaluating it.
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

import numpy as np
import pytest

import jqmc_rs  # noqa: E402
from jqmc.jastrow_factor import Jastrow_data  # noqa: E402
from jqmc.jqmc_tool import build_jastrow_three_body_for_basis  # noqa: E402
from jqmc.trexio_wrapper import read_trexio_file  # noqa: E402

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_TREXIO = os.path.join(os.path.dirname(__file__), "..", "trexio_example_files")


def test_gfmc_mesh_refuses_periodic_j3_without_ewald_cell():
    """A periodic pGTO J3 with a molecular Coulomb potential is refused, not silently re-evaluated."""
    _, pbc_aos, _, _, _, _ = read_trexio_file(trexio_file=os.path.join(_TREXIO, "H2_pbc_ae_cart.h5"), store_tuple=True)
    _, _, _, _, geminal, coulomb = read_trexio_file(trexio_file=os.path.join(_TREXIO, "H2_ae_ccpvdz_cart.h5"), store_tuple=True)
    j3 = build_jastrow_three_body_for_basis(pbc_aos, "ao-small")
    j_matrix = np.full(j3.j_matrix.shape, 0.01)
    j_matrix[:, :-1] = 0.5 * (j_matrix[:, :-1] + j_matrix[:, :-1].T)
    jastrow = Jastrow_data(jastrow_three_body_data=j3.replace(j_matrix=j_matrix))
    r_up = np.array([[0.1, 0.2, -0.3]])
    r_dn = np.array([[-0.2, 0.1, 0.4]])
    with pytest.raises(ValueError, match="periodic pGTO J3 requires the periodic"):
        jqmc_rs._gfmc_lrdmc_ae(geminal, jastrow, coulomb, r_up, r_dn, 0.3, np.eye(3), True)
