"""Whole-determinant ratios do not depend on the overall geminal scale.

Scaling lambda by ``s`` multiplies ``det G`` at every configuration by
``s^N_up`` (closed shell: all columns paired), so every ratio
``det G' / det G`` is unchanged. Each separate fp64 determinant underflows for
``s = 1e-80`` and overflows for ``s = 1e80`` on N2 (N_up = 5), so a ratio formed
by dividing two whole determinants gives NaN there. The ratio routes checked are
the production nearest-neighbour ECP non-local kernel, the discretized kinetic
mesh and the ECP force whole-determinant ratio. The reference is the same route
at ``s = 1``.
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

import os

import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._precision import get_tolerance
from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors
from jqmc.derivatives.ecp_force import _ecp_nl_common, _whole_det_ratio
from jqmc.determinant import Geminal_data
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data, compute_discretized_kinetic_energy

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_TREXIO = os.path.join(os.path.dirname(os.path.dirname(__file__)), "trexio_example_files")


def _ratio_routes(structure, coulomb, geminal, r_up, r_dn):
    jastrow = Jastrow_data(jastrow_one_body_data=None, jastrow_two_body_data=None, jastrow_three_body_data=None)
    wf = Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal)
    ham = Hamiltonian_data(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wf)
    RT = jnp.eye(3)
    _, _, V_nonlocal, _ = compute_ecp_non_local_parts_nearest_neighbors(coulomb, wf, r_up, r_dn, RT)
    _, _, kinetic = compute_discretized_kinetic_energy(0.3, wf, r_up, r_dn, RT)
    force_ratio = _whole_det_ratio(_ecp_nl_common(ham, r_up, r_dn, RT, None), r_up, r_dn)
    return {"ecp_non_local": V_nonlocal, "discretized_kinetic": kinetic, "ecp_force_det_ratio": force_ratio}


@pytest.mark.parametrize("scale", [1.0e-80, 1.0e80])
def test_det_ratios_are_invariant_under_lambda_scale(scale):
    """``lambda -> s lambda`` leaves every whole-determinant ratio unchanged.

    N2 ccECP cc-pVTZ as AGP, PCG64(0) electrons near the nuclei. The separate
    determinants under- (``s = 1e-80``) or overflow (``s = 1e80``) in fp64; the
    ratios must equal the ``s = 1`` values at the det_ratio strict pair.
    """
    structure, _, _, _, geminal, coulomb = read_trexio_file(
        trexio_file=os.path.join(_TREXIO, "N2_ecp_ccpvtz_cart.h5"), store_tuple=True
    )
    geminal = Geminal_data.convert_from_MOs_to_AOs(geminal)
    rng = np.random.default_rng(0)
    nuclei = np.asarray(structure.positions)
    r_up = jnp.asarray(
        nuclei[rng.integers(0, len(nuclei), geminal.num_electron_up)] + rng.normal(scale=0.7, size=(geminal.num_electron_up, 3))
    )
    r_dn = jnp.asarray(
        nuclei[rng.integers(0, len(nuclei), geminal.num_electron_dn)] + rng.normal(scale=0.7, size=(geminal.num_electron_dn, 3))
    )

    reference = _ratio_routes(structure, coulomb, geminal, r_up, r_dn)
    scaled_geminal = geminal.replace(lambda_matrix=np.asarray(geminal.lambda_matrix) * scale)
    scaled = _ratio_routes(structure, coulomb, scaled_geminal, r_up, r_dn)

    atol, rtol = get_tolerance("det_ratio", "strict")
    for route, value in reference.items():
        np.testing.assert_allclose(np.asarray(scaled[route]), np.asarray(value), atol=atol, rtol=rtol, err_msg=route)
