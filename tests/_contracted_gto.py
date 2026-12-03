"""A contracted copy of a Gaussian AO basis, for routes whose committed fixtures are uncontracted.

Every AO has unit norm, so a shell of one primitive carries no contraction
coefficient derivative. :func:`contracted` replaces each primitive by three
(exponents ``a, 2.3 a, 0.43 a`` with coefficients ``c, 0.55 c, 0.35 c``),
keeping every AO's identity, angular layout and the MO coefficients that
refer to it, and re-expands periodic and Bloch leaves on their own lattice
and twist.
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
    AOs_cart_gto_data,
    AOs_composite_data,
    AOs_GTO_base_data,
    AOs_pGTO_base_data,
    _apply_image_expansion,
    _apply_image_expansion_complex,
    _detile_ragged_to_molecular,
    is_complex_aos,
)

_EXPONENT_FACTORS = (1.0, 2.3, 0.43)
_COEFFICIENT_FACTORS = (1.0, 0.55, 0.35)


def contracted(aos):
    """``aos`` with every GTO primitive replaced by a three-primitive contraction (same AOs)."""
    if isinstance(aos, AOs_composite_data):
        return aos.replace(children=tuple(contracted(child) for child in aos.children))
    if not isinstance(aos, AOs_GTO_base_data):
        return aos
    periodic = isinstance(aos, AOs_pGTO_base_data)
    home = _detile_ragged_to_molecular(aos) if periodic else aos
    k = len(_EXPONENT_FACTORS)
    orbital = np.repeat(np.asarray(home.orbital_indices, dtype=np.int64), k)
    exponents = (np.asarray(home.exponents, dtype=np.float64)[:, None] * np.asarray(_EXPONENT_FACTORS)).ravel()
    coefficients = (np.asarray(home._stored_coefficients, dtype=np.float64)[:, None] * np.asarray(_COEFFICIENT_FACTORS)).ravel()
    angular = (
        {name: tuple(getattr(home, name)) for name in ("polynominal_order_x", "polynominal_order_y", "polynominal_order_z")}
        if isinstance(home, AOs_cart_gto_data)
        else {"magnetic_quantum_numbers": tuple(home.magnetic_quantum_numbers)}
    )
    base = type(home)._from_full_basis(
        structure_data=home.structure_data,
        nucleus_index=tuple(home.nucleus_index),
        num_ao=home.num_ao,
        num_ao_prim=int(exponents.size),
        orbital_indices=tuple(int(x) for x in orbital),
        exponents=exponents,
        coefficients=coefficients,
        angular_momentums=tuple(home.angular_momentums),
        **angular,
    )
    if not periodic:
        return base
    if is_complex_aos(aos):
        return _apply_image_expansion_complex(base, aos.structure_data, aos.k_point, tol=aos._image_truncation_tol)
    return _apply_image_expansion(base, aos.structure_data, tol=aos._image_truncation_tol)


def with_contracted_geminal_basis(ham):
    """``ham`` with the geminal's AO bases (each spin channel) replaced by :func:`contracted` copies."""
    gem = ham.wavefunction_data.geminal_data
    orbs = {}
    for side in ("orb_data_up_spin", "orb_data_dn_spin"):
        orb = getattr(gem, side)
        orbs[side] = orb.replace(aos_data=contracted(orb.aos_data)) if hasattr(orb, "aos_data") else contracted(orb)
    return ham.replace(wavefunction_data=ham.wavefunction_data.replace(geminal_data=gem.replace(**orbs)))
