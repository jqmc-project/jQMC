"""Independent references for MPC geometry, singular kernel and cubic interpolation.

No production MPC helper supplies a reference value. The smooth box-face
quadrature is for an orthorhombic physical lattice, even when its basis is
represented by an integer unimodular shear. The spline reference instead uses
SciPy's periodic cubic linear-system construction, not FFT deconvolution.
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
from scipy.interpolate import CubicSpline


def periodic_cubic_reference(values, fractions):
    """Evaluate the tensor product of three independently solved periodic cubics."""
    values = np.asarray(values, dtype=np.float64)
    answers = []
    for point in np.asarray(fractions, dtype=np.float64) % 1.0:
        work = values
        for coordinate in point:
            count = work.shape[0]
            closed = np.concatenate((work, work[:1]), axis=0)
            work = CubicSpline(np.arange(count + 1) / count, closed, axis=0, bc_type="periodic")(coordinate)
        answers.append(float(work))
    return np.asarray(answers)


def manufactured_field(fractions):
    """A fixed real Fourier polynomial with mixed axes and nonzero phases."""
    fractions = np.asarray(fractions, dtype=np.float64)
    waves = np.array([[1, 0, 0], [0, 1, 1], [1, -1, 1]])
    phases = 2.0 * np.pi * (fractions @ waves.T)
    return 0.4 + np.cos(phases) @ np.array([0.3, -0.2, 0.15]) + np.sin(phases) @ np.array([0.1, 0.25, -0.12])


def box_kernel_coefficients(lengths, cartesian_vectors, order):
    r"""Compute volume-normalized integral of cos(G.r)/|r| over the centered box.

    Split the box into six face pyramids, r=t*p. The Jacobian divided by
    |r| is t*d/|p|, hence smooth even at t=0. Opposite faces combine into
    cos(G.r). Integrating t analytically gives sin(a)/a+(cos(a)-1)/a**2,
    evaluated by a convergent power series to avoid cancellation. Only the
    smooth two-dimensional face integrals use Gauss--Legendre quadrature.
    """
    lengths = np.asarray(lengths, dtype=np.float64)
    vectors = np.asarray(cartesian_vectors, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(order)
    coefficients = np.zeros(len(vectors))
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        points = np.zeros((order, order, 3))
        points[..., axis] = lengths[axis] / 2.0
        points[..., other[0]] = lengths[other[0]] * x[:, None] / 2.0
        points[..., other[1]] = lengths[other[1]] * x[None, :] / 2.0
        weights = np.outer(w, w) * lengths[other[0]] * lengths[other[1]] / 4.0
        alpha = points @ vectors.T
        # Integral series: sum_n (-1)^n a^(2n)/((2n)! (2n+2)).
        # The finite fixture frequencies have |a| <= 2*pi; 32 terms exceed
        # the binary64 precision requirement without a numerical cutoff.
        term = np.ones_like(alpha)
        radial = term / 2.0
        for n in range(1, 32):
            term *= -(alpha * alpha) / ((2 * n - 1) * (2 * n))
            radial += term / (2 * n + 2)
        coefficients += np.einsum("ij,ijk->k", weights * lengths[axis] / np.linalg.norm(points, axis=-1), radial)
    return coefficients / np.prod(lengths)


#: Fixed table-calibration fixture: physical box, Cartesian
#: plane-wave modes, MO coefficients, twist fractions, cutoff (Ha) and grid.
TABLE_FIXTURE_LENGTHS = np.array([5.0, 6.0, 7.0])
TABLE_FIXTURE_PW_MODES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
TABLE_FIXTURE_MO_COEFFICIENTS = np.array([1.0, 0.5 + 0.25j, -0.25 + 0.5j])
TABLE_FIXTURE_TWIST = np.array([0.25, -0.125, 0.375])
TABLE_FIXTURE_CUTOFF_HA = 1.3
TABLE_FIXTURE_GRID = 16
#: Integer unimodular basis transforms; both describe the same physical box.
TABLE_FIXTURE_TRANSFORMS = {
    "orthorhombic": np.eye(3, dtype=int),
    "sheared-basis": np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]]),
}


def plane_wave_mpc_reference(
    transform, ao_real_dtype, ao_complex_dtype, fractions, order=48, *, node_density=None, n_electron=2
):
    """Independent V_LR on the table nodes and at ``fractions`` for the fixed fixture.

    The kernel K_G = 4 pi/(volume G^2) - f_G (K_0 = -f_0) uses
    :func:`box_kernel_coefficients` for f_G over the physical box. The density
    is the doubly occupied plane-wave MO evaluated directly by NumPy on the
    table nodes, with the plane-wave phase in the caller's AO precision (the
    production AO precision of the active mode), normalised to two electrons;
    its Fourier coefficients and every later sum are fp64. Returns
    ``(node_values, off_grid_values)``; node values are ordered like a
    C-order flattening of the (N, N, N) table.

    ``node_density`` optionally replaces that fixture density by a caller-supplied,
    directly evaluated (unnormalised) density on the same C-order table nodes of
    the basis ``transform @ diag(lengths)``; it is normalised to ``n_electron``
    electrons. Box, kernel, cutoff and grid stay those of the fixed fixture.
    """
    lengths = TABLE_FIXTURE_LENGTHS
    size = TABLE_FIXTURE_GRID
    cell = np.asarray(transform) @ np.diag(lengths)
    volume = float(np.prod(lengths))
    modes = np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T
    vectors = 2.0 * np.pi * modes / lengths
    keep = np.sum(vectors**2, axis=1) / 2.0 <= TABLE_FIXTURE_CUTOFF_HA
    modes, vectors = modes[keep], vectors[keep]
    g2 = np.sum(vectors**2, axis=1)
    kernel = -box_kernel_coefficients(lengths, vectors, order)
    kernel[g2 > 0] += 4.0 * np.pi / (volume * g2[g2 > 0])
    basis_modes = modes @ np.asarray(transform).T
    pw = 2.0 * np.pi * TABLE_FIXTURE_PW_MODES / lengths
    k_cart = TABLE_FIXTURE_TWIST @ (2.0 * np.pi * np.linalg.inv(cell).T)
    nodes = np.array(np.meshgrid(*[np.arange(size) / size] * 3, indexing="ij")).reshape(3, -1).T
    if node_density is None:
        phases = (nodes @ cell).astype(ao_real_dtype) @ (pw + k_cart).astype(ao_real_dtype).T
        orbitals = np.exp(ao_complex_dtype(1j) * phases)
        rho = 2.0 * np.abs(orbitals @ TABLE_FIXTURE_MO_COEFFICIENTS) ** 2
    else:
        rho = np.asarray(node_density, dtype=np.float64).reshape(-1)
    rho = rho * (n_electron / (np.mean(rho) * volume))
    exponentials = np.exp(2j * np.pi * (nodes @ basis_modes.T))
    rho_modes = exponentials.conj().T @ rho / len(rho)
    node_values = volume * (exponentials @ (kernel * rho_modes)).real
    off_grid = volume * (np.exp(2j * np.pi * (np.asarray(fractions) @ basis_modes.T)) @ (kernel * rho_modes)).real
    return node_values, off_grid


def plane_wave_mpc_energy_reference(transform, ao_real_dtype, ao_complex_dtype, r_up, r_dn, order=48, *, node_density=None):
    """Independent canonical-MPC e-e energy of the fixed fixture for one configuration.

    ``V = sum_{i<j} 1/|r_ij^MI| + sum_i V_LR(r_i) + V_const`` with every term built
    without production helpers: the minimum image is the exact orthorhombic wrap of
    the physical box (``d - L round(d / L)``, independent of the cell basis),
    ``V_LR`` comes from :func:`plane_wave_mpc_reference` at the electron fractions of
    the basis ``transform @ diag(lengths)``, and ``V_const = -(volume^2 / 2)
    sum_G K_G |rho_G|^2`` uses the same box-kernel ``K_G`` and node density as that
    reference. Returns a Python float (Ha).

    ``node_density`` is passed to :func:`plane_wave_mpc_reference` (and used for
    ``V_const``) normalised to ``len(r_up) + len(r_dn)`` electrons; when omitted the
    fixed doubly occupied fixture density (two electrons) is used.
    """
    lengths = TABLE_FIXTURE_LENGTHS
    size = TABLE_FIXTURE_GRID
    cell = np.asarray(transform) @ np.diag(lengths)
    volume = float(np.prod(lengths))
    r_all = np.concatenate([np.asarray(r_up, dtype=np.float64), np.asarray(r_dn, dtype=np.float64)], axis=0)

    pair = 0.0
    for i in range(len(r_all)):
        for j in range(i + 1, len(r_all)):
            d = r_all[i] - r_all[j]
            d = d - lengths * np.round(d / lengths)
            pair += 1.0 / float(np.linalg.norm(d))

    fractions = r_all @ np.linalg.inv(cell)
    n_electron = len(r_all) if node_density is not None else 2
    _, v_lr = plane_wave_mpc_reference(
        transform, ao_real_dtype, ao_complex_dtype, fractions, order=order, node_density=node_density, n_electron=n_electron
    )

    modes = np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T
    vectors = 2.0 * np.pi * modes / lengths
    keep = np.sum(vectors**2, axis=1) / 2.0 <= TABLE_FIXTURE_CUTOFF_HA
    modes, vectors = modes[keep], vectors[keep]
    g2 = np.sum(vectors**2, axis=1)
    kernel = -box_kernel_coefficients(lengths, vectors, order)
    kernel[g2 > 0] += 4.0 * np.pi / (volume * g2[g2 > 0])
    basis_modes = modes @ np.asarray(transform).T
    pw = 2.0 * np.pi * TABLE_FIXTURE_PW_MODES / lengths
    k_cart = TABLE_FIXTURE_TWIST @ (2.0 * np.pi * np.linalg.inv(cell).T)
    nodes = np.array(np.meshgrid(*[np.arange(size) / size] * 3, indexing="ij")).reshape(3, -1).T
    if node_density is None:
        phases = (nodes @ cell).astype(ao_real_dtype) @ (pw + k_cart).astype(ao_real_dtype).T
        orbitals = np.exp(ao_complex_dtype(1j) * phases)
        rho = 2.0 * np.abs(orbitals @ TABLE_FIXTURE_MO_COEFFICIENTS) ** 2
    else:
        rho = np.asarray(node_density, dtype=np.float64).reshape(-1)
    rho = rho * (n_electron / (np.mean(rho) * volume))
    rho_modes = np.exp(2j * np.pi * (nodes @ basis_modes.T)).conj().T @ rho / len(rho)
    v_const = -0.5 * volume**2 * float(np.sum(kernel * np.abs(rho_modes) ** 2))
    return float(pair + np.sum(v_lr) + v_const)


def _radial_cos_moment(alpha):
    """``int_0^1 t cos(alpha t) dt``: power series for ``|alpha| < 0.5``, closed form otherwise."""
    alpha = np.asarray(alpha, dtype=np.float64)
    out = np.empty_like(alpha)
    small = np.abs(alpha) < 0.5
    a = alpha[small]
    term = np.ones_like(a)
    acc = term / 2.0
    for n in range(1, 16):
        term = term * (-(a * a)) / ((2 * n - 1) * (2 * n))
        acc = acc + term / (2 * n + 2)
    out[small] = acc
    b = alpha[~small]
    out[~small] = np.sin(b) / b + (np.cos(b) - 1.0) / b**2
    return out


def box_kernel_coefficients_any_frequency(lengths, cartesian_vectors, order):
    """:func:`box_kernel_coefficients` for any ``|G.r|``: the radial integral in closed form away from zero.

    The power series of :func:`box_kernel_coefficients` is accurate only for the
    ``|G.r| <= 2 pi`` of its fixture; this version switches to
    ``sin(a)/a + (cos(a) - 1)/a**2`` for ``|a| >= 0.5``, where that form has no
    cancellation, so the kernel of a cutoff sphere reaching far beyond the
    first shells is exact up to the face quadrature.
    """
    lengths = np.asarray(lengths, dtype=np.float64)
    vectors = np.asarray(cartesian_vectors, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(order)
    coefficients = np.zeros(len(vectors))
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        points = np.zeros((order, order, 3))
        points[..., axis] = lengths[axis] / 2.0
        points[..., other[0]] = lengths[other[0]] * x[:, None] / 2.0
        points[..., other[1]] = lengths[other[1]] * x[None, :] / 2.0
        weights = np.outer(w, w) * lengths[other[0]] * lengths[other[1]] / 4.0
        radial = _radial_cos_moment(points @ vectors.T)
        coefficients += np.einsum("ij,ijk->k", weights * lengths[axis] / np.linalg.norm(points, axis=-1), radial)
    return coefficients / np.prod(lengths)


#: Band-limited density fixture for grid-shape checks: the physical box, one MO
#: over every plane wave with integer components in [-2, 2] (so the density has
#: Fourier content up to 4 per axis, i.e. up to about the cutoff), and a cutoff
#: whose sphere reaches beyond the second shell on every axis.
WIDE_FIXTURE_LENGTHS = np.array([5.0, 6.0, 7.0])
WIDE_FIXTURE_CUTOFF_HA = 12.0
WIDE_FIXTURE_PW_MODES = np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T


def wide_fixture_mo_coefficients():
    """Fixed complex MO coefficients: Gaussian damping in ``|m|^2`` and a phase linear-plus-quadratic in ``m``."""
    m = WIDE_FIXTURE_PW_MODES.astype(np.float64)
    phase = m @ np.array([0.7, -1.3, 0.4]) + 0.35 * m[:, 0] * m[:, 2] - 0.2 * m[:, 1] ** 2
    return np.exp(-np.sum(m * m, axis=1) / 6.0) * np.exp(1j * phase)


def wide_fixture_mpc_reference(points, order=48):
    """Independent ``V_LR`` at Cartesian ``points`` and ``V_const`` of the wide fixture (one MO doubly occupied), in Ha.

    ``V_LR(r) = volume sum_G K_G rho_G e^{iGr}`` and
    ``V_const = -(volume^2 / 2) sum_G K_G |rho_G|^2`` over every ``G`` of the
    cutoff sphere, ``K_G = 4 pi / (volume G^2) - f_G`` (``K_0 = -f_0``) with ``f_G``
    from :func:`box_kernel_coefficients_any_frequency`, and ``rho_G`` the exact
    Fourier coefficients of ``2 |psi|^2`` (autocorrelation of the MO
    coefficients), normalised to two electrons. No grid enters, so the
    reference is the same for every tabulation grid. Returns
    ``(v_lr_values, v_const)``.
    """
    lengths = WIDE_FIXTURE_LENGTHS
    volume = float(np.prod(lengths))
    coefficients = wide_fixture_mo_coefficients()
    autocorrelation = {}
    for mi, ci in zip(WIDE_FIXTURE_PW_MODES, coefficients, strict=True):
        for mj, cj in zip(WIDE_FIXTURE_PW_MODES, coefficients, strict=True):
            key = tuple(int(v) for v in mi - mj)
            autocorrelation[key] = autocorrelation.get(key, 0.0) + ci * np.conj(cj)
    norm = autocorrelation[(0, 0, 0)].real
    half = [int(np.ceil(np.sqrt(2.0 * WIDE_FIXTURE_CUTOFF_HA) * length / (2.0 * np.pi))) + 1 for length in lengths]
    modes = np.array(np.meshgrid(*[np.arange(-h, h + 1) for h in half], indexing="ij")).reshape(3, -1).T
    vectors = 2.0 * np.pi * modes / lengths
    keep = np.sum(vectors**2, axis=1) / 2.0 <= WIDE_FIXTURE_CUTOFF_HA
    modes, vectors = modes[keep], vectors[keep]
    assert np.all(np.max(np.abs(modes), axis=0) < np.asarray(half)), "the mode box does not enclose the sphere"
    g2 = np.sum(vectors**2, axis=1)
    kernel = -box_kernel_coefficients_any_frequency(lengths, vectors, order)
    kernel[g2 > 0] += 4.0 * np.pi / (volume * g2[g2 > 0])
    rho = np.array([autocorrelation.get(tuple(int(v) for v in m), 0.0) for m in modes]) * (2.0 / (norm * volume))
    v_lr = volume * (np.exp(1j * (np.asarray(points, dtype=np.float64) @ vectors.T)) @ (kernel * rho)).real
    v_const = -0.5 * volume**2 * float(np.sum(kernel * np.abs(rho) ** 2))
    return v_lr, v_const


def wide_fixture_mpc_energy_reference(r_up, r_dn, order=48):
    """Independent canonical-MPC e-e energy of the wide fixture for one configuration, in Ha.

    ``V = sum_{i<j} 1/|r_ij^MI| + sum_i V_LR(r_i) + V_const`` with ``V_LR`` and
    ``V_const`` from :func:`wide_fixture_mpc_reference` and the exact
    orthorhombic minimum image of the physical box.
    """
    lengths = WIDE_FIXTURE_LENGTHS
    r_all = np.concatenate([np.asarray(r_up, dtype=np.float64), np.asarray(r_dn, dtype=np.float64)], axis=0)
    pair = 0.0
    for i in range(len(r_all)):
        for j in range(i + 1, len(r_all)):
            d = r_all[i] - r_all[j]
            d = d - lengths * np.round(d / lengths)
            pair += 1.0 / float(np.linalg.norm(d))
    v_lr, v_const = wide_fixture_mpc_reference(r_all, order=order)
    return float(pair + np.sum(v_lr) + v_const)
