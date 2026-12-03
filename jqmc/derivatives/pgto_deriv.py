"""Periodic (pgto) orbital-leaf helpers of the AO Cartesian derivative table.

A periodic AO is an image-tiled molecular cart AO: phi(r) = Sum_n phi_kernel(r; R_I + T_n)
(times the Bloch phase for a twisted leaf). The image index n is independent of the nuclear
position R, so any spatial derivative folds trivially. The table itself, molecular and
periodic, is :func:`jqmc.derivatives.ao_deriv.ao_deriv_set`; this module holds the per-leaf
pieces its periodic branch and the periodic force / stress / kinetic callers share: the
kernel-image metadata (:func:`_pgto_kernel_image`), the spherical -> Cartesian leaf
conversion (:func:`sphe_leaf_to_cart`) and the per-leaf split of a geminal orbital
(:func:`orbital_leaves`).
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

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from jqmc.atomic_orbital import (
    AOs_base_data,
    AOs_cart_pgto_complex_data,
    AOs_cart_pgto_data,
    AOs_sphe_pgto_complex_data,
    AOs_sphe_pgto_data,
)
from jqmc.molecular_orbital import MOs_data


def _is_complex_pgto(aos: AOs_base_data) -> bool:
    """True for a complex (twisted, Bloch-phase) periodic GTO leaf, decided by its class."""
    return isinstance(aos, (AOs_cart_pgto_complex_data, AOs_sphe_pgto_complex_data))


def _pgto_kernel_image(aos: AOs_base_data) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-kernel-AO (T (M,3), phase (M,), home (M,)) for the PBC stress image-T correction.
    T_k = image_index_k . cell; phase_k = e^{ik.T_k} (complex leaf) or 1; home_k = the folded
    (molecular) AO that kernel-AO k folds into."""
    # cell from the jnp twin (_cell_jnp), NOT _cell_np: under the production bridge the hamiltonian
    # is a TRACED jit arg, so the lattice (vec_a..) are tracers and _cell_np would raise. The image
    # indices / phase / home map are genuinely static (pytree_node=False) -> jnp.asarray = constants.
    cell = jnp.asarray(aos.structure_data._cell_jnp, jnp.float64)
    n = jnp.asarray(np.asarray(aos._image_indices, np.float64).reshape(-1, 3))  # (M, 3) static
    T = n @ cell
    phase = jnp.asarray(aos._image_phase_factors) if _is_complex_pgto(aos) else jnp.ones(n.shape[0])
    home = (
        jnp.asarray(np.asarray(aos._ragged_kernel_to_home))
        if getattr(aos, "_ragged_kernel_to_home", ())
        else jnp.asarray(np.tile(np.arange(int(aos.num_ao)), int(aos._n_image)))
    )
    return T, phase, home


def sphe_leaf_to_cart(
    aos: AOs_cart_pgto_data | AOs_cart_pgto_complex_data | AOs_sphe_pgto_data | AOs_sphe_pgto_complex_data,
) -> tuple[AOs_cart_pgto_data | AOs_cart_pgto_complex_data, npt.NDArray]:
    """(cart_aos, T_mol) for a sphe-pgto AO leaf: sphe_AO = T_mol @ cart_AO (molecular rank).

    For a ragged periodic basis, ``_aos_sphe_to_cart`` de-tiles, converts the molecular
    spherical basis to Cartesian form, and then re-expands it; a
    twisted leaf is promoted to its complex sibling (per-kernel Bloch phase). cart -> (aos, I)."""
    from jqmc.atomic_orbital import _aos_sphe_to_cart, _promote_pgto_to_complex

    if "sphe" not in type(aos).__name__:
        return aos, np.eye(int(aos.num_ao))
    aos_cart, T = _aos_sphe_to_cart(aos)
    n_sph, n_cart = int(aos.num_ao), int(aos_cart.num_ao)
    T_mol = np.asarray(T)[:n_sph, :n_cart]
    if _is_complex_pgto(aos):
        aos_cart = _promote_pgto_to_complex(aos_cart, aos.k_point)
    return aos_cart, T_mol


def _orb_aos_and_coeff(orb_data: AOs_base_data | MOs_data) -> tuple[AOs_base_data, jax.Array]:
    """(aos_container, C) for a geminal orbital leaf: ``orbital = C @ AO`` at the container's AO rank.

    ``MOs_data`` -> its ``aos_data`` + the MO coefficient matrix (``(num_mo, num_ao)``, possibly
    traced/complex). A BARE dense AO-lambda AGP leaf (any raw AO leaf / composite) -> the leaf itself
    + an identity coefficient matrix at its total AO rank (the orbital IS the AO; the dense
    ``lambda_matrix`` carries the coupling, exactly as ``basis._orb_pieces`` treats a bare leaf).
    Keeping ``C`` a jnp array lets the leaf split below trace cleanly inside the jit bridge."""
    if type(orb_data).__name__ == "MOs_data":
        return orb_data.aos_data, orb_data._mo_coefficients_jnp  # keep jnp (traced under the jit bridge)
    return orb_data, jnp.eye(int(orb_data.num_ao), dtype=jnp.float64)


def orbital_leaves(
    orb_data: AOs_base_data | MOs_data,
) -> list[tuple[AOs_base_data, jax.Array, Literal["gto", "pgto", "pw", "bspline"]]]:
    """Per-AO-leaf decomposition of a geminal orbital for the analytic derivative dispatch.

    Returns a list of ``(leaf_aos, C_leaf, kind)`` -- one entry per AO leaf (a composite's children,
    else the single leaf), in their NATIVE representation (no sphe->cart). ``kind`` in {"gto",
    "pgto", "pw", "bspline"} (molecular GTO / periodic pGTO / plane-wave / B-spline). ``C_leaf`` maps
    that leaf's native AO rank to the orbitals (``(num_orb, leaf.num_ao)``). The composite concatenates
    children along the AO axis (axis 0), so the coefficient columns split by child ``num_ao`` in
    order. Callers that need the analytic pgto kernels cart-convert a "pgto"/"gto" leaf themselves
    (sphe_leaf_to_cart); callers on the forward (compute_AOs) use the native leaf directly.

    Handles an MO-backed orbital (``C_leaf`` = the MO coefficient columns) AND a BARE dense AO-lambda
    AGP leaf (``C_leaf`` = the identity columns selecting that child's AO block -- the orbital IS the
    AO), via the shared ``_orb_aos_and_coeff`` decomposition."""
    aos, C_mo = _orb_aos_and_coeff(orb_data)  # (num_orb, num_ao_total); identity for a bare AGP leaf
    # The leaf split is STRUCTURAL (child types + num_ao = static), so the jnp column slices below
    # trace cleanly inside the jit bridge; eager callers np.asarray the concrete slice themselves.
    children = aos.children if type(aos).__name__ == "AOs_composite_data" else (aos,)
    out = []
    off = 0
    for ch in children:
        n = int(ch.num_ao)
        C_ch = C_mo[:, off : off + n]
        off += n
        tn = type(ch).__name__
        if "pgto" in tn:
            kind = "pgto"
        elif "plane_wave" in tn:
            kind = "pw"
        elif "bspline" in tn:
            kind = "bspline"
        elif "gto" in tn:  # molecular cart / sphe GTO (open boundary)
            kind = "gto"
        else:
            # Defensive guard (currently unreachable): the gto/pgto/pw/bspline substring tests above
            # cover all 10 concrete AO leaf types (incl. the complex-twist variants). Kept for any
            # future AO leaf type.
            raise NotImplementedError(f"orbital_leaves: unsupported AO leaf {tn}")
        out.append((ch, C_ch, kind))
    return out
