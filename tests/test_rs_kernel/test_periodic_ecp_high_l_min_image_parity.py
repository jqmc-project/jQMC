"""Rust == XLA periodic non-local ECP with live l >= 1 channels at unwrapped electrons.

Every committed periodic and twist Li ccECP fixture has a single s non-local
channel, where ``P_0 = 1`` and the quadrature angle never enters. These rows add p
and d non-local channels to the committed Li ccECP (real Gamma and complex
k=(1/4,1/4,1/4), J1+J2), reusing each nucleus' own s radial, and evaluate it with
electrons near their nucleus and with the same electrons moved by whole lattice
vectors. A moved electron's raw vector to its nearest ECP nucleus is not the minimum
image, while the minimum-image geometry, the periodic wavefunction and the energy
are unchanged. The Legendre argument must come from the minimum-image vector.

The rows compare, in each precision mode separately:

* at fixed configurations, the native real-Gamma ``e_L`` and non-local ECP energy,
  and the native complex-twist ``e_L`` and non-local ECP energy, with XLA and with
  the brute-force numpy non-local quadrature that re-evaluates the wavefunction at
  every mesh point;
* the production native MCMC energy chunk (real and complex twist), started from
  lattice-shifted walkers, with the XLA local energy recomputed from scratch at the
  walkers it returns (for the twist, the stored e_L must be complex and the full complex
  value is compared, so a real-only stored energy fails);
* the production GFMC_t interval (real and complex twist) started from
  lattice-shifted walkers, deterministically against the XLA GFMC_t run.

Non-vacuity is asserted in every row: the fixture has a non-zero non-local l >= 1
coefficient on every nucleus, and the non-local energy with the l >= 1 coefficients set
to zero differs from the full one by more than the comparison envelope. The
brute-force nearest-image search gives every electron a zero lattice offset in the
near fixed-configuration controls, a non-zero offset for every electron in the shifted
fixed configurations and in the GFMC_t start, and a non-zero offset for at least one
electron in each walker set returned by an MCMC call.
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

import jax.numpy as jnp
import numpy as np
import pytest

import jqmc_rs

from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc._setting import GFMC_MIN_COLLECT_STEPS
from jqmc.coulomb_potential import (
    _compute_ecp_non_local_parts_nearest_neighbors_debug,
    compute_ecp_non_local_parts_nearest_neighbors,
    compute_ecp_non_local_parts_nearest_neighbors_holomorphic,
    icosahedron_sym_mesh_Nv12,
)
from jqmc.determinant import compute_geminal_all_elements
from jqmc.hamiltonians import compute_local_energy, compute_local_energy_fast
from jqmc.jqmc_gfmc import GFMC_t
from jqmc.jqmc_mcmc import MCMC
from jqmc.wavefunction import compute_kinetic_energy
from tests._ecp_high_l import ablate_high_l, assert_fixture_has_live_high_l_channel, with_added_high_l_channels
from tests._ecp_min_image_reference import nearest_nucleus_image_offsets
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_chain_modes import _assert_value_parity as _assert_mcmc_value_parity
from tests.test_rs_kernel.test_gfmc_chain_modes import _STEPS_STAT, _assert_deterministic_driver_parity

pytestmark = [pytest.mark.with_chdir]

#: Committed Li ccECP periodic fixtures (J1+J2): real Gamma and complex k=(1/4,1/4,1/4).
_PATTERNS = {"real": "pbc_gamma_sphepgto_j12", "twist": "twist_sphepgto_j12"}
_MESH = icosahedron_sym_mesh_Nv12
#: e_L zones of the fixed-configuration native/XLA rows.
_ZONES_EL = ("wf_kinetic", "ao_eval", "det_eval", "coulomb", "jastrow_grad_lap")
#: Non-local ECP zones of the fixed-configuration rows.
_ZONES_NONLOCAL = ("coulomb", "det_ratio", "jastrow_ratio", "ao_eval", "jastrow_eval")
_SEED = 34356


def _ham(kind):
    ham = with_added_high_l_channels(rs_ham(_PATTERNS[kind]))
    assert ham.structure_data.pbc_flag and ham.coulomb_potential_data.ecp_flag
    assert_fixture_has_live_high_l_channel(ham)
    return ham


def _lattice_shifts(rng, n, cell):
    """``n`` whole-lattice translations, every component in {-2, -1, 1, 2}."""
    return rng.choice(np.array([-2, -1, 1, 2]), size=(n, 3)) @ np.asarray(cell, dtype=np.float64)


def _configuration(ham, seed, placement):
    """Each electron near its own nucleus (``near``) or that position moved by lattice vectors (``shifted``)."""
    gd = ham.wavefunction_data.geminal_data
    positions = np.asarray(ham.structure_data.positions, dtype=np.float64)
    cell = np.asarray(ham.structure_data.cell, dtype=np.float64)
    rng = np.random.default_rng(seed)
    out = []
    for n in (int(gd.num_electron_up), int(gd.num_electron_dn)):
        r = positions[np.arange(n) % len(positions)] + rng.normal(scale=0.7, size=(n, 3))
        shift = _lattice_shifts(rng, n, cell)
        out.append(r + shift if placement == "shifted" else r)
    return out


def _image_offsets(ham, *electron_sets):
    sd = ham.structure_data
    r = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1, 3) for x in electron_sets])
    _, offsets = nearest_nucleus_image_offsets(sd.positions, sd.cell, r)
    return offsets


def _assert_unwrapped(ham, label, *electron_sets):
    """Some evaluated electron's raw vector to its nearest ECP nucleus is not the minimum image."""
    offsets = _image_offsets(ham, *electron_sets)
    assert np.any(np.any(offsets != 0, axis=1)), f"{label}: every raw electron-nucleus vector is its minimum image"


def _xla_nonlocal(ham, r_up, r_dn, nn=1):
    """Production XLA non-local ECP energy (identity mesh); holomorphic for a complex twist."""
    complex_wf = _is_twist(ham)
    fn = (
        compute_ecp_non_local_parts_nearest_neighbors_holomorphic
        if complex_wf
        else compute_ecp_non_local_parts_nearest_neighbors
    )
    value = fn(ham.coulomb_potential_data, ham.wavefunction_data, jnp.asarray(r_up), jnp.asarray(r_dn), jnp.eye(3), NN=nn)[3]
    return complex(np.asarray(value))


def _is_twist(ham):
    aos = ham.wavefunction_data.geminal_data.orb_data_up_spin.aos_data
    k_point = getattr(aos, "k_point", None)
    return k_point is not None and any(k != 0 for k in k_point)


def _assert_high_l_live(ham, r_up, r_dn, atol, rtol, label):
    """The l >= 1 coefficients change the XLA non-local energy by more than the envelope."""
    full = _xla_nonlocal(ham, r_up, r_dn)
    ablated = _xla_nonlocal(ablate_high_l(ham), r_up, r_dn)
    envelope = atol + rtol * abs(full)
    assert abs(full - ablated) > envelope, (
        f"{label}: the non-local l >= 1 channels change V_NL by {abs(full - ablated)}, inside the envelope {envelope}",
        full,
        ablated,
    )


def _assert_complex_close(actual, reference, atol, rtol, label):
    actual, reference = complex(actual), complex(reference)
    assert np.isfinite(actual) and np.isfinite(reference), (label, actual, reference)
    for part in ("real", "imag"):
        a, r = getattr(actual, part), getattr(reference, part)
        assert np.isclose(a, r, atol=atol, rtol=rtol), f"{label} ({part}): {a!r} vs {r!r}, |d| = {abs(a - r)}"


def _assert_e_L_close(native, ham, r_up, r_dn, g_inv, label):
    """Native e_L vs XLA e_L (same supplied inverse) at the strict pair of every summed term.

    e_L = T + (bare Coulomb + local ECP) + V_NL; each term is a strict-parity quantity,
    so the envelope is the strict pair applied to the sum of the absolute XLA terms.
    Cancellation between the terms (e_L is a few 0.1 Ha against terms of several Ha
    here) then does not tighten the bound below what each term carries.
    """
    xla = complex(np.asarray(compute_local_energy_fast(ham, r_up, r_dn, jnp.eye(3), jnp.asarray(g_inv), None)))
    kinetic = complex(np.asarray(compute_kinetic_energy(ham.wavefunction_data, jnp.asarray(r_up), jnp.asarray(r_dn))))
    nonlocal_ = _xla_nonlocal(ham, r_up, r_dn)
    rest = xla - kinetic - nonlocal_
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES_EL, level="strict")
    scale = abs(kinetic) + abs(rest) + abs(nonlocal_)
    native = complex(native)
    assert np.isfinite(native) and np.isfinite(xla), (label, native, xla)
    for part in ("real", "imag"):
        a, r = getattr(native, part), getattr(xla, part)
        assert abs(a - r) <= atol + rtol * scale, f"{label} ({part}): {a!r} vs {r!r}, |d| = {abs(a - r)}"


def _fixed_inputs(ham, seed, placement):
    r_up, r_dn = _configuration(ham, seed, placement)
    offsets = _image_offsets(ham, r_up, r_dn)
    if placement == "shifted":
        assert np.all(np.any(offsets != 0, axis=1)), f"shifted electrons must all leave their nucleus' image: {offsets}"
    else:
        assert np.all(offsets == 0), f"near electrons must sit at their nucleus' minimum image: {offsets}"
    weights = np.asarray(_MESH.weights, dtype=np.float64)
    grid_points = np.asarray(_MESH.grid_points, dtype=np.float64)
    return r_up, r_dn, weights, grid_points


@pytest.mark.light
@pytest.mark.parametrize("placement", ["near", "shifted"])
@pytest.mark.parametrize("seed", [1, 2])
def test_real_gamma_high_l_ecp_e_L_and_nonlocal_match_xla_at_unwrapped_electrons(seed, placement):
    """Native real-Gamma e_L and non-local ECP energy with live p and d channels equal XLA and brute force.

    The native FAST local energy and the XLA one, both given the same inverse of the
    base geminal, are compared at the strict pair of the summed terms, and the native nearest-nucleus non-local energy
    with the XLA one and with the brute-force numpy quadrature, at the same
    configuration near the nuclei and moved by whole lattice vectors.
    """
    ham = _ham("real")
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    r_up, r_dn, weights, grid_points = _fixed_inputs(ham, seed, placement)
    atol_nl, rtol_nl = get_tolerance_xla_rust_consistency(_ZONES_NONLOCAL, level="strict")
    _assert_high_l_live(ham, r_up, r_dn, atol_nl, rtol_nl, f"real {placement} seed {seed}")

    g_inv = np.linalg.inv(np.asarray(compute_geminal_all_elements(wf.geminal_data, r_up, r_dn)))
    native_e_L = float(jqmc_rs.compute_local_energy_fast(ham, r_up, r_dn, weights, grid_points, g_inv))
    _assert_e_L_close(native_e_L, ham, r_up, r_dn, g_inv, f"real {placement} seed {seed}: native vs XLA e_L")

    native_nl = float(
        jqmc_rs.compute_ecp_nonlocal_parts_all_pairs(
            wf.geminal_data, wf.jastrow_data, cp, r_up, r_dn, weights, grid_points, False, nn=1
        )
    )
    xla_nl = _xla_nonlocal(ham, r_up, r_dn)
    brute_nl = complex(np.asarray(_compute_ecp_non_local_parts_nearest_neighbors_debug(cp, wf, r_up, r_dn, np.eye(3))[3]))
    label = f"real {placement} seed {seed}: native non-local ECP"
    _assert_complex_close(native_nl, xla_nl, atol_nl, rtol_nl, f"{label} vs XLA")
    _assert_complex_close(native_nl, brute_nl, atol_nl, rtol_nl, f"{label} vs brute-force quadrature")


@pytest.mark.light
@pytest.mark.parametrize("placement", ["near", "shifted"])
@pytest.mark.parametrize("seed", [1, 2])
def test_complex_twist_high_l_ecp_e_L_and_nonlocal_match_xla_at_unwrapped_electrons(seed, placement):
    """Native complex-twist e_L and non-local ECP energy with live p and d channels equal XLA and brute force.

    The native complex FAST local energy and the XLA one, both given the same inverse
    of the base geminal, are compared (Re and Im) at the strict pair of the summed terms. The native complex non-local energy over every (electron, nucleus) pair is
    compared with the holomorphic XLA non-local energy and with the brute-force numpy
    quadrature, both with every nucleus as a neighbour, near the nuclei and with the
    electrons moved by whole lattice vectors (the Bloch phase of the move cancels in
    every ratio).
    """
    ham = _ham("twist")
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    assert _is_twist(ham)
    r_up, r_dn, weights, grid_points = _fixed_inputs(ham, seed, placement)
    atol_nl, rtol_nl = get_tolerance_xla_rust_consistency(_ZONES_NONLOCAL, level="strict")
    _assert_high_l_live(ham, r_up, r_dn, atol_nl, rtol_nl, f"twist {placement} seed {seed}")

    g_inv = np.linalg.inv(np.asarray(compute_geminal_all_elements(wf.geminal_data, r_up, r_dn)))
    g_inv = g_inv.astype(np.complex128)
    re, im = jqmc_rs.compute_local_energy_fast_complex(ham, r_up, r_dn, weights, grid_points, g_inv)
    _assert_e_L_close(complex(re, im), ham, r_up, r_dn, g_inv, f"twist {placement} seed {seed}: native vs XLA e_L")

    num_nuclei = len(ham.structure_data.positions)
    native_nl = complex(
        *jqmc_rs.compute_ecp_nonlocal_withJ_complex(wf.geminal_data, wf.jastrow_data, cp, r_up, r_dn, weights, grid_points)
    )
    xla_nl = _xla_nonlocal(ham, r_up, r_dn, nn=num_nuclei)
    brute_nl = complex(
        np.asarray(_compute_ecp_non_local_parts_nearest_neighbors_debug(cp, wf, r_up, r_dn, np.eye(3), NN=num_nuclei)[3])
    )
    label = f"twist {placement} seed {seed}: native all-pairs non-local ECP"
    _assert_complex_close(native_nl, xla_nl, atol_nl, rtol_nl, f"{label} vs XLA")
    _assert_complex_close(native_nl, brute_nl, atol_nl, rtol_nl, f"{label} vs brute-force quadrature")


def _shift_walkers(ham, r_walkers, seed):
    """Move every electron of every walker by its own whole-lattice translation."""
    r = np.asarray(r_walkers, dtype=np.float64)
    rng = np.random.default_rng(seed)
    shifts = _lattice_shifts(rng, r.shape[0] * r.shape[1], ham.structure_data.cell)
    return r + shifts.reshape(r.shape)


@pytest.mark.heavy
@pytest.mark.parametrize("kind", ["real", "twist"])
def test_periodic_high_l_mcmc_chunk_energy_matches_xla_at_unwrapped_walkers(kind, monkeypatch):
    """The production native MCMC energy chunk with live p and d channels equals XLA at its returned walkers.

    Production energy-only MCMC (two walkers, fixed quadrature mesh) on the default
    CPU backend starts from its own initial walkers moved by whole lattice vectors and
    runs three calls of three steps. After each call, the last stored e_L of every
    walker equals the XLA local energy recomputed from scratch at the returned walker,
    within the MCMC Rust/XLA driver policy; for the twist both are complex and the full
    complex values are compared. At every returned walker set some electron
    is away from its nucleus' minimum image and the l >= 1 channels are live.
    """
    ham = _ham(kind)
    monkeypatch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
    driver = MCMC(
        hamiltonian_data=ham,
        Dt=2.0,
        mcmc_seed=_SEED,
        epsilon_AS=1.0e-6,
        num_walkers=2,
        comput_position_deriv=False,
        comput_log_WF_param_deriv=False,
        comput_e_L_param_deriv=False,
        random_discretized_mesh=False,
    )
    driver._MCMC__latest_r_up_carts = jnp.asarray(_shift_walkers(ham, driver._MCMC__latest_r_up_carts, 1))
    driver._MCMC__latest_r_dn_carts = jnp.asarray(_shift_walkers(ham, driver._MCMC__latest_r_dn_carts, 2))
    atol_nl, rtol_nl = get_tolerance_xla_rust_consistency(_ZONES_NONLOCAL, level="strict")
    for call in range(3):
        driver.run(num_mcmc_steps=3)
        r_up = np.asarray(driver._MCMC__latest_r_up_carts)
        r_dn = np.asarray(driver._MCMC__latest_r_dn_carts)
        label = f"{kind} MCMC call {call}"
        _assert_unwrapped(ham, label, r_up, r_dn)
        actual = np.asarray(driver.e_L)[-1]
        with monkeypatch.context() as reference_context:
            reference_context.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
            reference = np.asarray(
                [
                    compute_local_energy(ham, jnp.asarray(up), jnp.asarray(dn), jnp.eye(3))
                    for up, dn in zip(r_up, r_dn, strict=True)
                ]
            )
            for walker, (up, dn) in enumerate(zip(r_up, r_dn, strict=True)):
                _assert_high_l_live(ham, up, dn, atol_nl, rtol_nl, f"{label} walker {walker}")
        assert actual.shape == reference.shape == (2,)
        assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference))
        complex_expected = kind == "twist"
        assert np.iscomplexobj(reference) == complex_expected, f"{label}: XLA e_L dtype {reference.dtype}"
        assert np.iscomplexobj(actual) == complex_expected, (
            f"{label}: stored e_L dtype {actual.dtype}, expected {'complex' if complex_expected else 'real'}"
        )
        # Full complex values for the twist: |actual - reference| includes the imaginary part.
        _assert_mcmc_value_parity(actual, reference, f"{label}: native chunk e_L vs XLA at the returned walkers")


def _gfmc_t(ham, rust_on, monkeypatch):
    """Production GFMC_t (one walker, fixed mesh, T-move) from its initial walker moved by lattice vectors."""
    if rust_on:
        monkeypatch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
    else:
        monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "0")
    driver = GFMC_t(
        hamiltonian_data=ham,
        num_walkers=1,
        num_gfmc_collect_steps=GFMC_MIN_COLLECT_STEPS,
        mcmc_seed=_SEED,
        tau=0.05,
        alat=0.30,
        non_local_move="tmove",
        random_discretized_mesh=False,
        comput_position_deriv=False,
        comput_stress=False,
        use_swct=False,
    )
    driver._latest_r_up_carts = jnp.asarray(_shift_walkers(ham, driver._latest_r_up_carts, 1))
    driver._latest_r_dn_carts = jnp.asarray(_shift_walkers(ham, driver._latest_r_dn_carts, 2))
    start = (np.asarray(driver._latest_r_up_carts), np.asarray(driver._latest_r_dn_carts))
    driver.run(num_mcmc_steps=_STEPS_STAT)
    monkeypatch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
    return driver, start


@pytest.mark.heavy
@pytest.mark.parametrize("kind", ["real", "twist"])
def test_periodic_high_l_gfmc_t_matches_xla_from_unwrapped_walkers(kind, monkeypatch):
    """Production GFMC_t with live p and d channels from lattice-shifted walkers: Rust == XLA.

    Both backends start from the same initial walker moved by whole lattice vectors
    (fixed quadrature mesh, T-move). Keys and walkers stay identical and the stored
    w_L, e_L, e_L^2 and the public energy agree within the periodic GFMC driver policy.
    At the start every electron is away from its nucleus' minimum image and the l >= 1
    channels are live.
    """
    ham = _ham(kind)
    xla, start = _gfmc_t(ham, False, monkeypatch)
    rust, rust_start = _gfmc_t(ham, True, monkeypatch)
    for a, b in zip(start, rust_start, strict=True):
        np.testing.assert_array_equal(a, b)
    offsets = _image_offsets(ham, *start)
    assert np.all(np.any(offsets != 0, axis=1)), f"{kind} GFMC_t: shifted start keeps a minimum-image electron: {offsets}"
    atol_nl, rtol_nl = get_tolerance_xla_rust_consistency(_ZONES_NONLOCAL, level="strict")
    _assert_high_l_live(ham, start[0][0], start[1][0], atol_nl, rtol_nl, f"{kind} GFMC_t start")
    _assert_deterministic_driver_parity(rust, xla, "t", periodic=True)
