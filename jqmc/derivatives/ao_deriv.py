"""AO Cartesian derivative table: autograd-free arbitrary-order AO derivatives.

The quantity
------------
:func:`ao_deriv_set` is the one production of this quantity. For a Cartesian GTO leaf
(molecular ``AOs_cart_gto_data`` or periodic ``AOs_cart_pgto_data`` /
``AOs_cart_pgto_complex_data``) and electron coordinates ``r_carts`` (N, 3) it returns the
table of AO derivatives ``d^ax_x d^ay_y d^az_z AO`` for every order ``(ax, ay, az)`` in
``orders`` (total order <= 3), shape ``(len(orders), num_ao, N)``:

* molecular leaf: the AOs of the leaf;
* periodic leaf: the image-folded AOs at molecular rank, as :func:`jqmc.atomic_orbital.compute_AOs`
  returns them (home-cell wrap, image sum with the Bloch phase, wrap-restore phase);
* ``kernel_rank=True`` (periodic leaf): the image-resolved table of the kernel AOs
  (``n_image * num_ao`` rows before the fold) at ``r_carts`` as given; the callers pass
  home-cell coordinates. The stress image-T correction and the tiled-orbital fields
  need each image separately.

The value, gradient, Laplacian, Hessian and gradient-of-Laplacian are slices or sums of the
table (:func:`ao_deriv`, :func:`ao_grad`, :func:`ao_laplacian`, :func:`ao_hessian`,
:func:`ao_gradlap`, :func:`ao_grad_gradlap_hessian`); :func:`j3_basis_derivs` adds the
spherical-to-Cartesian transform of a spherical leaf. Its debug is
:func:`_ao_deriv_set_debug`, forward-mode autodiff of the AO value production.

Precision: the table is fp64 in both precision modes (a complex leaf folds in the
``ao_grad_lap`` complex dtype, which is fp64 in mixed too).

Users: the J3 and determinant sides of the analytic derivatives -- the force
(``derivatives/force.py``), the periodic stress (``pbc_stress.py``), the kinetic-energy
gradients (``kinetic.py``), the tiled-orbital fields (``orbital_tiling.py``) and, through
:func:`j3_basis_derivs`, ``basis.py`` and ``one_move_mesh.py``.

Why it is separate from ``compute_AOs_value_grad_lap``
------------------------------------------------------
These callers need the Hessian and the gradient of the Laplacian as well as the value,
gradient and Laplacian; this table forms all of them from one primitive sweep. Taking the
value, gradient and Laplacian from ``compute_AOs_value_grad_lap`` instead and only the
Hessian and gradient-of-Laplacian from this table (measured for issue #1384: CPU, jit of
``j3_basis_derivs`` over 16 walkers, full precision) costs a second primitive sweep: XLA
bytes accessed rise 1.4-3.1x and the wall time rises by 15-27% (water ccECP, spherical),
40% (Ar, spherical), 85% (lithium, spherical pGTO), 70% (lithium, Cartesian pGTO) and 10%
(lithium k = 0.25). The two routes agree to 1e-16 - 2.5e-15 (normwise, full). So the J3 and
determinant-side derivatives keep this table.

Method
------
Each contracted Cartesian GTO primitive factorizes as
``N c * [x^nx e^{-Z x^2}][y^ny e^{-Z y^2}][z^nz e^{-Z z^2}]`` (x = coord - center),
so any mixed derivative ``d^ax_x d^ay_y d^az_z`` is a product of 1D Hermite-Gaussian
derivatives ``P_k(t;n,Z) e^{-Z t^2}`` with the recurrence ``P_{k+1} = P_k' - 2Z t P_k``
(closed forms k<=3 below). No autodiff, no finite differences -- exact, Rust-portable.
Normalization comes from the same primitive data as ``compute_AOs*`` so the
value, gradient, and Laplacian conventions are identical.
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

import jax
import jax.numpy as jnp
import numpy as np

from jqmc._precision import get_complex_dtype_jnp
from jqmc.atomic_orbital import (
    AOs_base_data,
    AOs_cart_gto_data,
    AOs_cart_pgto_complex_data,
    AOs_cart_pgto_data,
    AOs_pGTO_base_data,
    _cart_max_polynomial_order,
    _int_pow_unrolled_cart,
    _reduce_primitives_to_aos,
    compute_AOs,
)
from jqmc.molecular_orbital import MOs_data
from jqmc.structure import _wrap_into_cell_if_pbc

from .pgto_deriv import _is_complex_pgto, _pgto_kernel_image, sphe_leaf_to_cart


def orb_to_cart_pieces(
    orb_data: AOs_base_data | MOs_data,
) -> tuple[AOs_cart_gto_data, jax.Array]:
    """Return (cart_aos_data, C) for a geminal orbital leaf, ``orb = C @ AO``."""
    tn = type(orb_data).__name__
    if tn == "MOs_data":
        aos = orb_data.aos_data
        if type(aos).__name__ == "AOs_cart_gto_data":
            return aos, jnp.asarray(orb_data._mo_coefficients_jnp)
        from jqmc.atomic_orbital import _aos_sphe_to_cart, _radial_is_traced

        if not _radial_is_traced(aos):
            oc = orb_data.to_cartesian()  # eager host path -- bit-identical (keeps its fp64 c2s dtype handling)
            return oc.aos_data, jnp.asarray(oc._mo_coefficients_jnp)
        # Traced-ham bridge: ``MOs_data.to_cartesian()`` folds the c2s transform into the MO
        # coefficients as a HOST numpy matmul (``np.asarray(mo_coefficients) @ T``), which raises
        # TracerArrayConversionError here (the MO matrix is a tracer). Do it in ``jnp`` instead:
        # ``_aos_sphe_to_cart`` self-dispatches to its jit-safe twin for the traced exponents and
        # ``T`` is a concrete c2s constant, so ``C_mo @ T`` is the identical coefficient transform.
        C_mo = jnp.asarray(orb_data._mo_coefficients_jnp)
        cart, T = _aos_sphe_to_cart(aos)
        return cart, C_mo @ jnp.asarray(np.asarray(T), dtype=C_mo.dtype)
    if tn == "AOs_cart_gto_data":
        return orb_data, jnp.eye(orb_data.num_ao)
    if tn == "AOs_sphe_gto_data":
        from jqmc.atomic_orbital import _aos_sphe_to_cart

        cart, T = _aos_sphe_to_cart(orb_data)
        return cart, jnp.asarray(np.asarray(T))
    # Defensive guard (currently unreachable): this molecular det cart-conversion is reached only
    # for a MOLECULAR geminal, whose leaves are MOs_data / cart_gto / sphe_gto (handled above).
    # pgto / plane-wave / composite leaves are periodic and route through the PBC orbital side, so a
    # "bare pgto AGP" never lands here. Kept as a guard for any future molecular AO leaf type.
    raise NotImplementedError(f"{tn}: molecular geminal orbital -> cart not implemented for this AO leaf type")


def _safe_pow(t: jax.Array, m: jax.Array) -> jax.Array:
    me = jnp.maximum(m, 0)
    val = t ** me[:, None]
    return jnp.where((m >= 0)[:, None], val, 0.0)


def _P(t: jax.Array, n: jax.Array, Z: jax.Array, k: int) -> jax.Array:
    """1D Hermite-Gaussian derivative polynomial P_k(t; n, Z) (no e^{-Zt^2})."""
    n = n.astype(jnp.float64)
    ni = n.astype(jnp.int32)
    if k == 0:
        return _safe_pow(t, ni)
    if k == 1:
        return n[:, None] * _safe_pow(t, ni - 1) - 2.0 * Z[:, None] * _safe_pow(t, ni + 1)
    if k == 2:
        return (
            n[:, None] * (n - 1)[:, None] * _safe_pow(t, ni - 2)
            - 2.0 * Z[:, None] * (2.0 * n + 1.0)[:, None] * _safe_pow(t, ni)
            + 4.0 * (Z**2)[:, None] * _safe_pow(t, ni + 2)
        )
    if k == 3:
        return (
            n[:, None] * (n - 1)[:, None] * (n - 2)[:, None] * _safe_pow(t, ni - 3)
            - 6.0 * Z[:, None] * (n**2)[:, None] * _safe_pow(t, ni - 1)
            + 12.0 * (Z**2)[:, None] * (n + 1)[:, None] * _safe_pow(t, ni + 1)
            - 8.0 * (Z**3)[:, None] * _safe_pow(t, ni + 3)
        )
    raise ValueError(k)


def _prim_norm(aos: AOs_cart_gto_data) -> jax.Array:
    Z = jnp.asarray(aos._exponents_jnp, jnp.float64)
    l = jnp.asarray(aos._angular_momentums_prim_jnp, jnp.float64)
    fac = jnp.asarray(aos._normalization_factorial_ratio_prim_jnp, jnp.float64)
    N_Z = (2.0 * Z / jnp.pi) ** 1.5 * (8.0 * Z) ** l
    return jnp.sqrt(N_Z * fac)


AxisOrder = tuple[int, int, int]

# Cartesian derivative orders (ax, ay, az) of the standard AO fields.
GRAD_ORDERS: tuple[AxisOrder, ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
LAP_ORDERS: tuple[AxisOrder, ...] = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
# grad(laplacian): row c holds the three terms of d_c (d_xx + d_yy + d_zz)
GRADLAP_ORDERS: tuple[tuple[AxisOrder, ...], ...] = (
    ((3, 0, 0), (1, 2, 0), (1, 0, 2)),
    ((2, 1, 0), (0, 3, 0), (0, 1, 2)),
    ((2, 0, 1), (0, 2, 1), (0, 0, 3)),
)
# Hessian [i][j] (symmetric)
HESS_ORDERS: tuple[tuple[AxisOrder, ...], ...] = (
    ((2, 0, 0), (1, 1, 0), (1, 0, 1)),
    ((1, 1, 0), (0, 2, 0), (0, 1, 1)),
    ((1, 0, 1), (0, 1, 1), (0, 0, 2)),
)
GRAD_GRADLAP_HESS_ORDERS: tuple[AxisOrder, ...] = tuple(
    dict.fromkeys(GRAD_ORDERS + sum(GRADLAP_ORDERS, ()) + sum(HESS_ORDERS, ())).keys()
)


def _hermite_z_coeffs(t: jax.Array, n: jax.Array, k: int, pw: dict[int, jax.Array]) -> list[jax.Array]:
    """``P_k(t; n, Z) = sum_j Z**j A[j]``: the Z-polynomial coefficients of :func:`_P` (no
    ``e^{-Z t^2}``) for AO-rank ``t`` (num_ao, N) and ``n`` (num_ao,). ``pw[m] = t**m`` (0 for m < 0)."""
    n = n.astype(jnp.float64)[:, None]
    if k == 0:
        return [pw[0]]
    if k == 1:
        return [n * pw[-1], -2.0 * pw[1]]
    if k == 2:
        return [n * (n - 1.0) * pw[-2], -2.0 * (2.0 * n + 1.0) * pw[0], 4.0 * pw[2]]
    if k == 3:
        return [n * (n - 1.0) * (n - 2.0) * pw[-3], -6.0 * n**2 * pw[-1], 12.0 * (n + 1.0) * pw[1], -8.0 * pw[3]]
    raise ValueError(k)


def _kernel_deriv_set(
    aos: AOs_cart_gto_data,
    r_carts: jax.Array,
    orders: tuple[AxisOrder, ...],
) -> jax.Array:
    """Cartesian-GTO derivatives of the leaf's kernel AOs for every order in ``orders``, in ONE
    primitive sweep, at ``r_carts`` as given (no wrap, no image fold).

    Returns shape ``(len(orders), num_ao_kernel, N)`` (``num_ao_kernel == num_ao`` for a
    molecular leaf; the image-tiled kernel rank for a pGTO leaf).

    The primitives of a contracted AO share its center and angular powers, so every derivative
    ``prod_i P_{a_i}(t_i; n_i, Z) e^{-Z r^2}`` is a polynomial of degree ``a_x + a_y + a_z`` in Z
    with AO-level coefficients.  As in the e_L value/grad/lap kernel, only the radial moments
    ``S_j = sum_p N_p c_p Z_p^j e^{-Z_p r^2}`` (j <= 3) are formed at primitive rank and reduced to
    AOs; all orders are then assembled at AO rank from ``S_j`` and the AO-level polynomials.
    """
    orders = tuple(tuple(int(v) for v in o) for o in orders)
    j_max = max(sum(o) for o in orders)
    Z = jnp.asarray(aos._exponents_jnp, jnp.float64)
    c = jnp.asarray(aos._coefficients_jnp, jnp.float64)
    Nrm = _prim_norm(aos)
    R_prim = jnp.asarray(aos._atomic_center_carts_prim_jnp, jnp.float64)
    r = jnp.asarray(r_carts, jnp.float64)
    d_prim = r[None, :, :] - R_prim[:, None, :]
    rad = (Nrm * c)[:, None] * jnp.exp(-Z[:, None] * jnp.sum(d_prim**2, axis=-1))  # (n_prim, N)
    S = [_reduce_primitives_to_aos(rad * Z[:, None] ** j if j else rad, aos) for j in range(j_max + 1)]  # (n_ao, N)

    # AO-rank displacement and angular powers
    d = r[None, :, :] - jnp.asarray(aos._atomic_center_carts_jnp, jnp.float64)[:, None, :]  # (n_ao, N, 3)
    n_axis = [jnp.asarray(np.asarray(p)) for p in (aos.polynominal_order_x, aos.polynominal_order_y, aos.polynominal_order_z)]
    # t**(n+m) by a static unroll (a traced integer exponent array would lower ``**`` to an XLA
    # repeated-squaring while-loop); negative powers only occur with a zero coefficient.
    l_max = _cart_max_polynomial_order(aos)
    coeffs = []
    for i in range(3):
        t, ni = d[..., i], n_axis[i].astype(jnp.int32)
        ks = sorted({o[i] for o in orders})
        pw = {
            m: jnp.where((ni + m >= 0)[:, None], _int_pow_unrolled_cart(t, jnp.maximum(ni + m, 0), l_max + max(ks)), 0.0)
            for m in range(-max(ks), max(ks) + 1)
        }
        coeffs.append({k: _hermite_z_coeffs(t, n_axis[i], k, pw) for k in ks})
    out = []
    for ax, ay, az in orders:
        terms = jnp.zeros_like(S[0])
        for jx, a in enumerate(coeffs[0][ax]):
            for jy, b in enumerate(coeffs[1][ay]):
                for jz, e in enumerate(coeffs[2][az]):
                    terms = terms + S[jx + jy + jz] * (a * b * e)
        out.append(terms)
    return jnp.stack(out, 0)


def ao_deriv_set(
    aos: AOs_cart_gto_data | AOs_cart_pgto_data | AOs_cart_pgto_complex_data,
    r_carts: jax.Array,
    orders: tuple[AxisOrder, ...],
    *,
    kernel_rank: bool = False,
) -> jax.Array:
    """The AO Cartesian derivative table (the production of this module's quantity).

    Returns shape ``(len(orders), num_ao, N)``: the derivative of every order in ``orders`` of
    the AOs that :func:`jqmc.atomic_orbital.compute_AOs` returns. A molecular leaf is one
    primitive sweep (:func:`_kernel_deriv_set`). A periodic pGTO leaf wraps the electrons into
    the home cell (as ``_compute_AOs`` does) once, sweeps the image-tiled kernel AOs, folds the
    image axis of all orders with one product against the kernel-AO -> AO map (Bloch phase
    e^{ik.T} for a complex leaf) and applies the wrap-restore phase once. The restore phase is
    locally constant in r, so it multiplies every order alike.

    ``kernel_rank=True`` returns the periodic leaf's table before the fold, shape
    ``(len(orders), num_ao_kernel, N)``, at ``r_carts`` as given (the callers pass home-cell
    coordinates). For a molecular leaf it changes nothing.

    Pure ``jnp``, so it composes inside the ``jit(vmap(...))`` walker batch -- no host sync."""
    if kernel_rank or not isinstance(aos, AOs_pGTO_base_data):
        return _kernel_deriv_set(aos, r_carts, orders)
    r_j = jnp.asarray(r_carts, jnp.float64)
    r_w = _wrap_into_cell_if_pbc(aos.structure_data, r_j)
    raw = _kernel_deriv_set(aos, r_w, orders)  # (n_ord, n_image*num_ao, N) kernel rank
    # Image fold of all orders as ONE matrix product with the static kernel-AO -> AO map
    # (one-hot, Bloch phase e^{ik.T} for a complex leaf): the same sum as the leaf's
    # ``_fold_image_axis``, for a stacked table.
    _, phase, home = _pgto_kernel_image(aos)
    fold = (home[:, None] == jnp.arange(int(aos.num_ao))[None, :]) * phase[:, None]  # (n_kernel, num_ao)
    if _is_complex_pgto(aos):
        fold = fold.astype(get_complex_dtype_jnp("ao_grad_lap"))
        raw = raw.astype(fold.dtype)
    folded = jnp.stack([fold.T @ raw[i] for i in range(raw.shape[0])], 0)  # (n_ord, num_ao, N)
    if _is_complex_pgto(aos):
        folded = folded * aos._restore_phase(r_j, "ao_grad_lap")[None, None, :]
    return folded


def _ao_deriv_set_debug(
    aos: AOs_cart_gto_data | AOs_cart_pgto_data | AOs_cart_pgto_complex_data,
    r_carts: jax.Array,
    orders: tuple[AxisOrder, ...],
    *,
    kernel_rank: bool = False,
) -> jax.Array:
    """Debug of :func:`ao_deriv_set`: forward-mode autodiff of the AO value production.

    Differentiates :func:`jqmc.atomic_orbital.compute_AOs` (``kernel_rank=False``) or, for
    ``kernel_rank=True``, the Cartesian value kernel that ``compute_AOs`` folds
    (``AOs_cart_gto_data._compute_AOs``; it wraps r into the home cell itself, which equals the
    production for home-cell coordinates). Nested ``jax.jacfwd`` per electron, one tensor per
    total order; same signature and output shape as the production. Compare in full precision:
    in mixed the AO value is the fp32 ``ao_eval`` zone, while the production is fp64."""
    orders = tuple(tuple(int(v) for v in o) for o in orders)
    value_of = AOs_cart_gto_data._compute_AOs if kernel_rank else compute_AOs

    def value(x: jax.Array) -> jax.Array:
        return value_of(aos, x[None, :])[:, 0]

    tensors = [value]
    for _ in range(max(sum(o) for o in orders)):
        tensors.append(jax.jacfwd(tensors[-1]))

    def at(x: jax.Array) -> jax.Array:
        t = [f(x) for f in tensors]  # t[k]: (num_ao, 3, ..., 3) with k derivative axes
        return jnp.stack([t[sum(o)][(slice(None),) + (0,) * o[0] + (1,) * o[1] + (2,) * o[2]] for o in orders], 0)

    return jax.vmap(at, out_axes=2)(jnp.asarray(r_carts, jnp.float64))


def fields_from_deriv_set(deriv_set: jax.Array, orders: tuple[AxisOrder, ...]) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(grad (3, nao, N), gradlap (3, nao, N), hessian (3, 3, nao, N)) from a ``*_deriv_set``
    output computed for ``orders`` (which must contain :data:`GRAD_GRADLAP_HESS_ORDERS`)."""
    at = {o: deriv_set[i] for i, o in enumerate(orders)}
    grad = jnp.stack([at[o] for o in GRAD_ORDERS], 0)
    gradlap = jnp.stack([at[a] + at[b] + at[c] for a, b, c in GRADLAP_ORDERS], 0)
    hess = jnp.stack([jnp.stack([at[o] for o in row], 0) for row in HESS_ORDERS], 0)
    return grad, gradlap, hess


def ao_deriv(
    aos: AOs_cart_gto_data | AOs_cart_pgto_data | AOs_cart_pgto_complex_data,
    r_carts: jax.Array,
    order: AxisOrder,
) -> jax.Array:
    """AO derivative of order (ax,ay,az); shape (num_ao, N). Order (0, 0, 0) is the AO value."""
    return ao_deriv_set(aos, r_carts, (order,))[0]


def ao_grad(aos: AOs_cart_gto_data, r: jax.Array, *, kernel_rank: bool = False) -> jax.Array:
    """(3, num_ao, N) AO gradient."""
    return ao_deriv_set(aos, r, GRAD_ORDERS, kernel_rank=kernel_rank)


def ao_laplacian(aos: AOs_cart_gto_data, r: jax.Array) -> jax.Array:
    """(num_ao, N) AO Laplacian."""
    return jnp.sum(ao_deriv_set(aos, r, LAP_ORDERS), axis=0)


def ao_gradlap(aos: AOs_cart_gto_data, r: jax.Array, *, kernel_rank: bool = False) -> jax.Array:
    """grad(laplacian AO): (3, num_ao, N) -- the 3rd-order term the kinetic force needs."""
    terms = ao_deriv_set(aos, r, sum(GRADLAP_ORDERS, ()), kernel_rank=kernel_rank)  # (9, nao, N), row-major (c, term)
    return jnp.sum(terms.reshape((3, 3) + terms.shape[1:]), axis=1)


def ao_hessian(aos: AOs_cart_gto_data, r: jax.Array, *, kernel_rank: bool = False) -> jax.Array:
    """(3, 3, num_ao, N) symmetric AO Hessian."""
    orders = HESS_ORDERS[0] + (HESS_ORDERS[1][1], HESS_ORDERS[1][2], HESS_ORDERS[2][2])
    at = dict(zip(orders, ao_deriv_set(aos, r, orders, kernel_rank=kernel_rank)))
    return jnp.stack([jnp.stack([at[o] for o in row], 0) for row in HESS_ORDERS], 0)


def ao_grad_gradlap_hessian(
    aos: AOs_cart_gto_data, r: jax.Array, *, kernel_rank: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(grad (3, nao, N), gradlap (3, nao, N), hessian (3, 3, nao, N)) in one primitive sweep
    (the 18 distinct orders of :data:`GRAD_GRADLAP_HESS_ORDERS`)."""
    orders = GRAD_GRADLAP_HESS_ORDERS
    return fields_from_deriv_set(ao_deriv_set(aos, r, orders, kernel_rank=kernel_rank), orders)


_J3Fields = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]


def j3_basis_derivs(aos: AOs_base_data, r: jax.Array) -> _J3Fields:
    """(value, grad, laplacian, hessian, gradlap) of the J3 AO FIELD, sphe->cart aware.

    The three-body Jastrow consumes the real field ``Re(AO)`` of its GTO/pGTO basis
    (``Jastrow_three_body_data`` Re-projects ``compute_orb_api``), and ``Re`` commutes with d/dr,
    so every returned field is ``Re`` of the matching derivative of the AO
    (:func:`j3_gto_basis_derivs_raw`). Shapes: value/laplacian (num_ao, N), grad/gradlap
    (3, num_ao, N), hessian (3, 3, num_ao, N)."""
    return tuple(jnp.real(f) for f in j3_gto_basis_derivs_raw(aos, r))


def j3_gto_basis_derivs_raw(aos: AOs_base_data, r: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """RAW (pre-``Re``) field tower for one atom-centred GTO/pGTO J3 leaf.

    Complex for a complex-storage pGTO leaf, real otherwise. A spherical leaf is converted to
    its Cartesian leaf (:func:`jqmc.derivatives.pgto_deriv.sphe_leaf_to_cart`; a sphe-pGTO leaf is
    de-tiled -> molecular c2s -> re-expanded) and the fields are transformed back.
    """
    tn = type(aos).__name__
    if tn not in ("AOs_cart_gto_data", "AOs_sphe_gto_data") and "pgto" not in tn:
        raise NotImplementedError(f"j3_gto_basis_derivs_raw: unsupported AO leaf {tn}")
    cart, transform = sphe_leaf_to_cart(aos)
    if "sphe" not in tn:
        return (
            ao_deriv(cart, r, (0, 0, 0)),
            ao_grad(cart, r),
            ao_laplacian(cart, r),
            ao_hessian(cart, r),
            ao_gradlap(cart, r),
        )
    transform = jnp.asarray(np.asarray(transform))
    return (
        transform @ ao_deriv(cart, r, (0, 0, 0)),
        jnp.einsum("sc,dcn->dsn", transform, ao_grad(cart, r)),
        transform @ ao_laplacian(cart, r),
        jnp.einsum("sc,decn->desn", transform, ao_hessian(cart, r)),
        jnp.einsum("sc,dcn->dsn", transform, ao_gradlap(cart, r)),
    )
