"""The AGP / AGPn pairing matrix is stored normalized, <G|G> = N_pairs.

``<G|G> = Tr(lambda_p^H M_up lambda_p M_dn^T)`` with ``lambda_p`` the paired
block and ``M`` the Gram matrix of the orbitals the geminal is written in.

* Every load route and the Hamiltonian sanity check refuse a pairing matrix
  that is not normalized, at the bound of
  :py:func:`jqmc.determinant.lambda_normalization_atol`.
* HF-converted geminals are normalized as they are produced.
* Every producer that changes ``<G|G>`` (the rank truncations, the spherical
  projection, ``normalized()`` and ``canonicalized()`` after a basis step)
  stores the normalized pairing matrix; compared with the same route without
  the normalization, the determinant changes by one constant factor.
* Every optimizer step stores the normalized pairing matrix; without time
  reversal a complex pairing matrix keeps the global phase of the preceding
  state (``<G_old|G_new>`` real and positive), which changes the wave function
  by a constant factor only.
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

from pathlib import Path

import h5py
import jax
import numpy as np
import pytest

from jqmc._precision import get_tolerance, get_tolerance_min
from jqmc._setting import RTOL_PYTHON_FP64_ZERO
from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.determinant import (
    AGP_data,
    AGPn_data,
    compute_det_geminal_all_elements,
    lambda_normalization_atol,
    to_AGP,
    to_AGPn,
)
from jqmc.hamiltonians import Hamiltonian_data, _save_dataclass_to_hdf5
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.molecular_orbital import MOs_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data
from tests._pairing_matrix_norm import normalized_pairing

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

_TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
_REFUSAL = "pairing matrix is not normalized"


def _load(name):
    structure, _aos, _mos_up, _mos_dn, sd, coulomb = read_trexio_file(str(_TREXIO_DIR / name), store_tuple=True)
    return structure, sd, coulomb


def _gram(orb):
    """Independent dense Gram matrix <phi_a|phi_b> of one spin channel."""
    if isinstance(orb, MOs_data):
        C = np.asarray(orb.mo_coefficients)
        return np.conj(C) @ np.asarray(compute_overlap_matrix(orb.aos_data)) @ C.T
    return np.asarray(compute_overlap_matrix(orb))


def _pair_overlap(bra, ket):
    """Independent <G_bra|G_ket> of two geminals in the same orbitals: sum conj(l_ab) M_up,ac l'_cd M_dn,bd."""
    m_up, m_dn = _gram(bra.orb_data_up_spin), _gram(bra.orb_data_dn_spin)
    a = np.asarray(bra.lambda_matrix)[:, : bra.orb_num_dn]
    b = np.asarray(ket.lambda_matrix)[:, : ket.orb_num_dn]
    return complex(np.einsum("ab,ac,cd,bd->", np.conj(a), m_up, b, m_dn))


def _assert_normalized(geminal):
    norm = _pair_overlap(geminal, geminal)
    assert abs(norm / int(geminal.num_electron_dn) - 1.0) <= lambda_normalization_atol(), norm


def _configurations(structure, geminal, seed, count=6):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        if structure.pbc_flag:
            cell = np.asarray(structure.cell)
            up = rng.random((geminal.num_electron_up, 3)) @ cell
            dn = rng.random((geminal.num_electron_dn, 3)) @ cell
        else:
            positions = np.asarray(structure.positions)
            up = positions[np.arange(geminal.num_electron_up) % len(positions)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_up, 3)
            )
            dn = positions[np.arange(geminal.num_electron_dn) % len(positions)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_dn, 3)
            )
        out.append((up, dn))
    return out


def _assert_constant_det_ratio(new, old, structure, seed):
    """``det(new) / det(old)`` is one constant (modulus and phase) at seeded configurations."""
    ratios = np.array(
        [
            complex(compute_det_geminal_all_elements(new, up, dn)) / complex(compute_det_geminal_all_elements(old, up, dn))
            for up, dn in _configurations(structure, new, seed)
        ]
    )
    atol, rtol = get_tolerance_min(("ao_eval", "mo_eval", "det_eval"), "strict")
    assert np.all(np.isfinite(ratios))
    np.testing.assert_allclose(ratios / ratios[0], np.ones(ratios.size), atol=atol, rtol=rtol)


def _hamiltonian(structure, geminal, coulomb):
    return Hamiltonian_data.build(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(jastrow_data=Jastrow_data(), geminal_data=geminal),
    )


def _with_paired_scale(geminal, scale):
    lam = np.array(geminal.lambda_matrix, copy=True)
    lam[:, : geminal.orb_num_dn] *= scale
    return geminal.replace(lambda_matrix=lam)


def _identity(self):
    return self


def _without_normalization():
    """The production routes with every ``normalized()`` replaced by the identity."""
    patch = pytest.MonkeyPatch()
    patch.setattr(AGP_data, "normalized", _identity)
    patch.setattr(AGPn_data, "normalized", _identity)
    return patch


# ---------------------------------------------------------------------------
# Refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["build", "load_from_hdf5", "load_twist", "checkpoint"])
def test_unnormalized_pairing_matrix_is_refused_on_every_route(tmp_path, route):
    """The sanity check and every HDF5 load route refuse a pairing matrix with <G|G> != N_pairs.

    An MO-basis AGP of the periodic H4 k = 1/4 fixture (complex, time
    reversal, occupations ``sqrt(3/2), sqrt(1/2)`` so that the twist loader
    keeps a pairing matrix) is accepted as stored; its paired block scaled by ``sqrt(1 + 2 atol)``
    is refused and by ``sqrt(1 + atol / 2)`` accepted (``atol`` the strict ``det_eval``
    atol, no relative slack),
    built directly (``Hamiltonian_data.build``), written as a Hamiltonian file,
    as a two-twist combined file and as a driver checkpoint.
    """
    from jqmc._checkpoint import load_hamiltonian_from_checkpoint
    from jqmc._twist_average import load_twist, save_twist_average_input

    structure, sd, coulomb = _load("H4_pbc_ae_k025_cart.h5")
    geminal = to_AGPn(sd).replace(lambda_diag=np.sqrt(np.array([1.5, 0.5]))).to_AGP()
    atol = get_tolerance("det_eval", "strict")[0]  # the bound of the MO orthonormality refusal
    for scale, refused in ((np.sqrt(1.0 + 0.5 * atol), False), (np.sqrt(1.0 + 2.0 * atol), True)):
        scaled = _with_paired_scale(geminal, scale)
        path = tmp_path / f"{route}_{refused}.h5"
        unchecked = Hamiltonian_data(
            structure_data=structure,
            coulomb_potential_data=coulomb,
            wavefunction_data=Wavefunction_data(jastrow_data=Jastrow_data(), geminal_data=scaled),
        )
        if route == "build":
            load = lambda _path: _hamiltonian(structure, scaled, coulomb)  # noqa: E731
        elif route == "load_from_hdf5":
            unchecked.save_to_hdf5(str(path))
            load = Hamiltonian_data.load_from_hdf5
        elif route == "checkpoint":
            with h5py.File(path, "w") as f:
                _save_dataclass_to_hdf5(f.create_group("hamiltonian_data"), unchecked)
            load = load_hamiltonian_from_checkpoint
        else:
            k_point = tuple(float(v) for v in scaled.orb_data_up_spin.aos_data.k_point)
            up = np.asarray(scaled.orb_data_up_spin.mo_coefficients)
            dn = np.asarray(scaled.orb_data_dn_spin.mo_coefficients)
            lam = np.asarray(scaled.lambda_matrix)
            save_twist_average_input(
                filepath=str(path),
                template_hamiltonian=unchecked,
                k_points=[k_point, tuple(-v for v in k_point)],
                weights=[0.5, 0.5],
                mo_coefficients_up_per_twist=[up, np.conj(up)],
                mo_coefficients_dn_per_twist=[dn, np.conj(dn)],
                lambda_matrix_per_twist=[lam, np.conj(lam)],
            )
            load = lambda p: load_twist(str(p), 1)  # noqa: E731
        if refused:
            with pytest.raises(ValueError, match=_REFUSAL):
                load(path)
        else:
            load(path)


# ---------------------------------------------------------------------------
# HF-converted geminals
# ---------------------------------------------------------------------------

_HF_FIXTURES = ["H2_ae_ccpvdz_cart.h5", "N_ae_ccpvdz_cart.h5", "H4_pbc_ae_k025_cart.h5", "lithium_k025_cart.h5"]


def _hf_routes(sd):
    agp = to_AGP(sd)
    routes = {"to_AGP": agp, "AO-to-MO": AGP_data.convert_from_AOs_to_MOs(agp), "AO-AGP-to-AGPn": to_AGPn(agp)}
    if sd.num_electron_up == sd.num_electron_dn:
        routes["SD-to-AGPn"] = to_AGPn(sd)
    return routes


@pytest.mark.parametrize("trexio_file", _HF_FIXTURES)
def test_hf_converted_geminals_are_normalized_and_unchanged(trexio_file):
    """An HF-converted AGP / AGPn already satisfies <G|G> = N_pairs: the normalization changes nothing.

    Routes: SD to AO-basis AGP, its MO factorization, AO-basis AGP to AGPn and
    (closed shell) SD to AGPn; molecular closed and open shell, periodic
    complex closed and open shell.
    """
    _structure, sd, _coulomb = _load(trexio_file)
    produced = _hf_routes(sd)
    patch = _without_normalization()
    try:
        plain = _hf_routes(sd)
    finally:
        patch.undo()
    atol = lambda_normalization_atol()
    for name, geminal in produced.items():
        _assert_normalized(geminal)
        np.testing.assert_allclose(
            np.asarray(geminal.lambda_matrix),
            np.asarray(plain[name].lambda_matrix),
            atol=atol,
            rtol=RTOL_PYTHON_FP64_ZERO,
            err_msg=name,
        )


# ---------------------------------------------------------------------------
# Producers that change <G|G>
# ---------------------------------------------------------------------------


def _rank_rich_agp(name, seed):
    """AO-basis AGP of ``name`` with a seeded full-rank symmetric admixture, normalized, and its structure."""
    structure, sd, coulomb = _load(name)
    agp = to_AGP(sd)
    lam = np.asarray(agp.lambda_matrix)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=lam.shape)
    noise = 0.5 * (noise + noise.T) if agp.time_reversal else noise
    # Constructed normalized: <G|G> = N_dn in the AO overlap (independent dense Gram).
    lam = normalized_pairing(
        lam + 0.3 * float(np.max(np.abs(lam))) * noise,
        agp.orb_num_dn,
        int(agp.num_electron_dn),
        _gram(agp.orb_data_up_spin),
        _gram(agp.orb_data_dn_spin),
    )
    return structure, agp.replace(lambda_matrix=lam)


def _produce(case):
    """``(structure, input, output)`` of one producer route."""
    if case == "normalized-ao-agp-complex":
        structure, sd, _ = _load("lithium_k025_cart.h5")
        agp = to_AGP(sd).replace(time_reversal=False)
        agp = _with_paired_scale(agp, 1.7 * np.exp(0.4j))
        return structure, agp, agp.normalized()
    if case == "truncated-ao-agp-to-agpn":
        structure, agp = _rank_rich_agp("H2_ae_ccpvdz_cart.h5", 3)
        return structure, agp, to_AGPn(agp, n=3)
    if case == "truncated-mo-agp-to-agpn":
        structure, agp = _rank_rich_agp("H2_ae_ccpvdz_cart.h5", 5)
        return structure, agp, to_AGPn(AGP_data.convert_from_AOs_to_MOs(agp), n=3)
    if case == "truncated-agpn":
        structure, agp = _rank_rich_agp("H2_ae_ccpvdz_cart.h5", 7)
        agpn = to_AGPn(agp)
        return structure, agpn, to_AGPn(agpn, n=3)
    if case == "to-spherical":
        structure, agp = _rank_rich_agp("N_ae_ccpvdz_cart.h5", 9)
        return structure, agp, agp.to_spherical()
    if case == "canonicalized-after-basis-step":
        structure, sd, _ = _load("H2_ae_ccpvdz_cart.h5")
        agp = to_AGP(sd)
        stepped = agp.with_updated_ao_exponents(1.2 * np.asarray(agp.ao_exponents_up), 1.2 * np.asarray(agp.ao_exponents_dn))
        wf = Wavefunction_data(jastrow_data=Jastrow_data(), geminal_data=stepped)
        return structure, stepped, wf.canonicalized().geminal_data
    raise AssertionError(case)


_PRODUCER_CASES = [
    "normalized-ao-agp-complex",
    "truncated-ao-agp-to-agpn",
    "truncated-mo-agp-to-agpn",
    "truncated-agpn",
    "to-spherical",
    "canonicalized-after-basis-step",
]


@pytest.mark.parametrize("case", _PRODUCER_CASES)
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_producers_store_normalized_lambda_and_keep_the_state(case):
    """A producer that changes <G|G> stores <G|G> = N_pairs; the determinant changes by one constant factor.

    The reference is the same route with ``normalized()`` replaced by the
    identity. Routes: ``normalized()`` of a complex AO-basis AGP, the rank
    truncation from an AO-basis AGP, an MO-basis AGP and an AGPn, the
    Cartesian-to-spherical projection of an AO-basis AGP, and
    ``canonicalized()`` after a Gaussian-exponent step of an AO-basis AGP.
    """
    structure, source, produced = _produce(case)
    patch = _without_normalization()
    try:
        _, plain_source, plain = _produce(case)
    finally:
        patch.undo()
    _assert_normalized(produced)
    assert abs(_pair_overlap(plain, plain) / int(plain.num_electron_dn) - 1.0) > 1.0e-3, "the route left <G|G> unchanged"
    _assert_constant_det_ratio(produced, plain, structure, seed=17)


# ---------------------------------------------------------------------------
# Optimizer steps
# ---------------------------------------------------------------------------


def _optimizer_hamiltonian(case):
    name = {
        "h2-agp": "H2_ae_ccpvdz_cart.h5",
        "h2-agpn": "H2_ae_ccpvdz_cart.h5",
        "li-k025-agp-independent": "lithium_k025_cart.h5",
    }[case]
    structure, sd, coulomb = _load(name)
    if case == "h2-agpn":
        geminal = to_AGPn(_rank_rich_agp(name, 31)[1], n=3)  # three natural orbitals, so the occupations can move
    elif case == "h2-agp":
        geminal = to_AGP(sd)
    else:
        geminal = to_AGP(sd).replace(time_reversal=False)
    jastrow = Jastrow_data(
        jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(jastrow_2b_param=0.5, structure_data=structure)
    )
    return Hamiltonian_data.build(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal),
    )


@pytest.mark.parametrize("case", ["h2-agp", "h2-agpn", "li-k025-agp-independent"])
def test_optimizer_steps_store_normalized_lambda_with_a_continuous_phase(case):
    """Every SR step of the pairing matrix ends with <G|G> = N_pairs; a complex non-time-reversal lambda keeps its phase.

    Three production ``run_optimize`` steps (geminal only): a real
    time-reversal AO-basis AGP and a complex AO-basis AGP without
    time reversal (Li k = 1/4, open shell), whose global phase is a gauge.
    After every step the pairing matrix moved, is normalized, and for the
    complex case ``<G_old|G_new>`` is real and positive. The three-orbital
    AGPn (H2) is refused before any step: the optimization of AGPn MO
    coefficients is refused (see issue #1425 for the analysis), and its step
    assertions would return if it is re-enabled.
    """
    from jqmc.jqmc_mcmc import MCMC

    hamiltonian = _optimizer_hamiltonian(case)
    mcmc = MCMC(
        hamiltonian_data=hamiltonian,
        Dt=2.0,
        mcmc_seed=11,
        num_walkers=4,
        comput_position_deriv=False,
        comput_log_WF_param_deriv=True,
        comput_e_L_param_deriv=False,
        epsilon_AS=1e-6,
    )
    previous = hamiltonian.wavefunction_data.geminal_data
    run = dict(
        num_mcmc_steps=20,
        num_opt_steps=1,
        num_mcmc_warmup_steps=4,
        num_mcmc_bin_blocks=2,
        opt_J1_param=False,
        opt_J2_param=False,
        opt_J3_param=False,
        opt_geminal=True,
        dump_wavefunction=False,
        optimizer_kwargs={"method": "sr", "delta": 2e-2, "epsilon": 1e-3, "cg_flag": False},
    )
    if case == "h2-agpn":
        with pytest.raises(ValueError, match=r"opt_geminal is refused for an AGPn_data geminal"):
            mcmc.run_optimize(**run)
        assert mcmc.hamiltonian_data is hamiltonian
        return
    for _ in range(3):
        mcmc.run_optimize(**run)
        current = mcmc.hamiltonian_data.wavefunction_data.geminal_data
        assert not np.allclose(np.asarray(current.lambda_matrix), np.asarray(previous.lambda_matrix)), "no step"
        _assert_normalized(current)
        if case == "li-k025-agp-independent":
            overlap = _pair_overlap(previous, current)
            assert overlap.real > 0.0
            assert abs(overlap.imag) <= lambda_normalization_atol() * abs(overlap), overlap
        previous = current


@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_complex_lambda_step_changes_psi_by_a_constant_only():
    """The phase-continuous, normalized lambda step equals the plain additive step up to one constant factor.

    A seeded complex step of the AO-basis pairing matrix of Li k = 1/4 without
    time reversal goes through the production block update and the canonical
    form. Its determinant over that of the geminal ``lambda + delta`` is one
    constant at seeded configurations, and ``<G_old|G_new>`` is real and positive.
    """
    structure, sd, _ = _load("lithium_k025_cart.h5")
    agp = to_AGP(sd).replace(time_reversal=False)
    wf = Wavefunction_data(jastrow_data=Jastrow_data(), geminal_data=agp)
    (block,) = wf.get_variational_blocks(
        state_token=("lambda-step", 0),
        opt_J1_param=False,
        opt_J2_param=False,
        opt_J3_param=False,
        opt_geminal=True,
        opt_JDTN_u_param=False,
        opt_JDTN_chi_param=False,
        opt_JDTN_f_param=False,
    )
    rng = np.random.default_rng(23)
    lam = np.asarray(agp.lambda_matrix)
    delta = 0.05 * float(np.max(np.abs(lam))) * (rng.normal(size=lam.shape) + 1j * rng.normal(size=lam.shape))
    stepped = wf.apply_block_updates([block], delta.reshape(-1), learning_rate=1.0).geminal_data
    plain = agp.replace(lambda_matrix=lam + delta)
    _assert_normalized(stepped)
    overlap = _pair_overlap(agp, stepped)
    assert overlap.real > 0.0
    assert abs(overlap.imag) <= lambda_normalization_atol() * abs(overlap), overlap
    assert abs(np.angle(_pair_overlap(agp, plain))) > 1.0e-3, "the step did not move the phase"
    _assert_constant_det_ratio(stepped, plain, structure, seed=29)
