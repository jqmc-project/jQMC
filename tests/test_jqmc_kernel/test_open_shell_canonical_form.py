"""Open-shell canonical form of the unpaired orbitals after ``Wavefunction_data.canonicalized()`` (issue #1218).

Independent references, formed here with NumPy in AO coordinates: the paired
block ``L`` and the unpaired columns ``U`` of the AO geminal
``[Phi_up^T L Phi_dn | Phi_up^T U]``, and the dense overlap ``S`` of the up AO
leaf. The canonical form is ``U^H S U = 1`` and ``U^H S L Q^H = 0``, with
``Q = 1`` without time reversal and ``Q = U (U^H S U)^{-1} U^H S`` with it.
The state is kept when the determinant ratio after/before is the same at every
electron configuration.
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
from pathlib import Path

import h5py
import jax
import numpy as np
import pytest

from jqmc._precision import get_tolerance
from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.determinant import AGP_data, AGPn_data, SD_data, compute_geminal_all_elements, to_AGPn
from jqmc.hamiltonians import Hamiltonian_data, _save_dataclass_to_hdf5
from jqmc.jastrow_factor import Jastrow_data
from jqmc.molecular_orbital import MOs_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
BASES = {"real": "N_ae_ccpvdz_cart.h5", "complex": "lithium_k025_cart.h5"}
NUM_UP, NUM_DN = 4, 2
NUM_MO = 7
NUM_CONFIGURATIONS = 8

GEMINALS = ["sd", "agp-ao", "agp-mo", "agpn"]
SPINS = ["independent-spin", "time-reversal"]
CASES = [(g, b, s) for g in GEMINALS for b in BASES for s in SPINS]
CASE_IDS = [f"{g}-{b}-{s}" for g, b, s in CASES]


def _load(name):
    structure, _, _, _, geminal, _ = read_trexio_file(trexio_file=os.path.join(TREXIO_DIR, name), store_tuple=True)
    return structure, geminal


def _hamiltonian(structure, coulomb, geminal, *, checked):
    """A Hamiltonian of ``geminal``: through ``build`` (runs ``sanity_check``) or the plain constructor (no check)."""
    wavefunction = Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data())
    if checked:
        return Hamiltonian_data.build(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wavefunction)
    return Hamiltonian_data(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wavefunction)


def _overlap(aos):
    s = np.asarray(compute_overlap_matrix(aos))
    return 0.5 * (s + s.conj().T)


def _orthonormal_rows(rows, overlap):
    gram = rows.conj() @ overlap @ rows.T
    w, v = np.linalg.eigh(0.5 * (gram + gram.conj().T))
    return np.ascontiguousarray(np.conj((v / np.sqrt(w)) @ v.conj().T) @ rows)


def _random_open_shell(geminal_kind, basis, spin, seed):
    """A seeded open-shell geminal (4 up / 2 dn) off the canonical form, on the AO leaves of a TREXIO fixture."""
    structure, sd = _load(BASES[basis])
    up_aos, dn_aos = sd.orb_data_up_spin.aos_data, sd.orb_data_dn_spin.aos_data
    tr = spin == "time-reversal"
    rng = np.random.default_rng(seed)

    def rnd(*shape):
        x = rng.normal(size=shape)
        return x + 1j * rng.normal(size=shape) if basis == "complex" else x

    def mos(rows, aos):
        return MOs_data(num_mo=rows.shape[0], aos_data=aos, mo_coefficients=np.ascontiguousarray(rows))

    if geminal_kind == "sd":
        up = rnd(NUM_UP, up_aos.num_ao)
        dn = np.conj(up[:NUM_DN]) if tr else rnd(NUM_DN, dn_aos.num_ao)
        geminal = SD_data.build(
            num_electron_up=NUM_UP, num_electron_dn=NUM_DN, mos_up=mos(up, up_aos), mos_dn=mos(dn, dn_aos), time_reversal=tr
        )
        return structure, geminal
    up = _orthonormal_rows(rnd(NUM_MO, up_aos.num_ao), _overlap(up_aos))
    dn = np.conj(up) if tr else _orthonormal_rows(rnd(NUM_MO, dn_aos.num_ao), _overlap(dn_aos))
    if geminal_kind == "agpn":
        geminal = AGPn_data.build(
            num_electron_up=NUM_UP,
            num_electron_dn=NUM_DN,
            mos_up=mos(up, up_aos),
            mos_dn=mos(dn, dn_aos),
            lambda_diag=rng.uniform(0.2, 1.5, size=NUM_MO),
            lambda_unpaired=rnd(NUM_MO, NUM_UP - NUM_DN),
            time_reversal=tr,
        )
        return structure, geminal
    if geminal_kind == "agp-ao":
        orb_up, orb_dn, n = up_aos, dn_aos, up_aos.num_ao
    else:
        orb_up, orb_dn, n = mos(up, up_aos), mos(dn, dn_aos), NUM_MO
    paired = rnd(n, n)
    if tr:
        paired = 0.5 * (paired + paired.conj().T)
    geminal = AGP_data.build(
        num_electron_up=NUM_UP,
        num_electron_dn=NUM_DN,
        orb_data_up_spin=orb_up,
        orb_data_dn_spin=orb_dn,
        lambda_matrix=np.hstack([paired, rnd(n, NUM_UP - NUM_DN)]),
        time_reversal=tr,
    )
    return structure, geminal


def _ao_pairing(geminal):
    """``(L, U)`` of the AO geminal ``[Phi_up^T L Phi_dn | Phi_up^T U]`` in the up / dn AO coordinates."""
    if isinstance(geminal, AGP_data) and not isinstance(geminal.orb_data_up_spin, MOs_data):
        lam = np.asarray(geminal.lambda_matrix)
        return lam[:, : geminal.orb_num_dn], lam[:, geminal.orb_num_dn :]
    c_up = np.asarray(geminal.orb_data_up_spin.mo_coefficients)
    c_dn = np.asarray(geminal.orb_data_dn_spin.mo_coefficients)
    if isinstance(geminal, SD_data):
        return c_up[: geminal.num_electron_dn].T @ c_dn, c_up[geminal.num_electron_dn :].T
    if isinstance(geminal, AGPn_data):
        return c_up.T @ np.diag(np.asarray(geminal.lambda_diag)) @ c_dn, c_up.T @ np.asarray(geminal.lambda_unpaired)
    lam = np.asarray(geminal.lambda_matrix)
    n = geminal.orb_num_dn
    return c_up.T @ lam[:, :n] @ c_dn, c_up.T @ lam[:, n:]


def _canonical_residuals(geminal):
    """``(U^H S U - 1, U^H S L Q^H / ||L||_F)`` in AO coordinates."""
    overlap = _overlap(
        geminal.orb_data_up_spin.aos_data if isinstance(geminal.orb_data_up_spin, MOs_data) else geminal.orb_data_up_spin
    )
    paired, unpaired = _ao_pairing(geminal)
    gram = unpaired.conj().T @ overlap @ unpaired
    q = np.eye(paired.shape[0])
    if geminal.time_reversal:
        q = unpaired @ np.linalg.solve(gram, unpaired.conj().T @ overlap)
    shift = unpaired.conj().T @ overlap @ paired @ q.conj().T / np.linalg.norm(paired)
    return gram - np.eye(gram.shape[0]), shift


def _canonicalized(geminal):
    return Wavefunction_data(jastrow_data=None, geminal_data=geminal).canonicalized().geminal_data


def _configurations(structure, geminal):
    rng = np.random.default_rng(11)
    positions = np.asarray(structure.positions)
    out = []
    for _ in range(NUM_CONFIGURATIONS):
        if structure.pbc_flag:
            cell = np.vstack([structure.vec_a, structure.vec_b, structure.vec_c])
            up = rng.random((geminal.num_electron_up, 3)) @ cell
            dn = rng.random((geminal.num_electron_dn, 3)) @ cell
        else:
            up = positions[rng.integers(len(positions), size=geminal.num_electron_up)] + rng.normal(
                scale=1.0, size=(geminal.num_electron_up, 3)
            )
            dn = positions[rng.integers(len(positions), size=geminal.num_electron_dn)] + rng.normal(
                scale=1.0, size=(geminal.num_electron_dn, 3)
            )
        out.append((up, dn))
    return out


@pytest.mark.parametrize("geminal_kind,basis,spin", CASES, ids=CASE_IDS)
def test_canonicalized_open_shell_is_in_the_canonical_form(geminal_kind, basis, spin):
    """SD, AGP and AGPn satisfy U^H S U = 1 and U^H S L Q^H = 0 after canonicalized(); a time-reversal AGP keeps a Hermitian L."""
    _, geminal = _random_open_shell(geminal_kind, basis, spin, seed=CASES.index((geminal_kind, basis, spin)))
    before = _canonical_residuals(geminal)
    assert max(float(np.max(np.abs(r))) for r in before) > 1.0e-2
    result = _canonicalized(geminal)
    assert type(result) is type(geminal) and result.time_reversal == geminal.time_reversal
    atol, rtol = get_tolerance("det_eval", "strict")
    for name, residual in zip(("U^H S U - 1", "U^H S L Q^H"), _canonical_residuals(result), strict=True):
        np.testing.assert_allclose(residual, np.zeros_like(residual), atol=atol, rtol=rtol, err_msg=name)
    if isinstance(result, AGP_data) and result.time_reversal:
        lam = np.asarray(result.lambda_matrix)
        paired = lam[:, : result.orb_num_dn]
        np.testing.assert_allclose(paired, paired.conj().T, atol=atol, rtol=rtol)


@pytest.mark.parametrize("geminal_kind,basis,spin", CASES, ids=CASE_IDS)
def test_canonicalized_open_shell_keeps_the_state_up_to_a_constant(geminal_kind, basis, spin):
    """The determinant ratio after/before canonicalized() is the same at every electron configuration."""
    structure, geminal = _random_open_shell(geminal_kind, basis, spin, seed=CASES.index((geminal_kind, basis, spin)))
    result = _canonicalized(geminal)
    ratios = []
    for up, dn in _configurations(structure, geminal):
        new = np.asarray(compute_geminal_all_elements(result, up, dn))
        old = np.asarray(compute_geminal_all_elements(geminal, up, dn))
        ratios.append(np.linalg.det(new) / np.linalg.det(old))
    ratios = np.asarray(ratios)
    atol, rtol = get_tolerance("det_eval", "strict")
    np.testing.assert_allclose(ratios, np.full_like(ratios, ratios[0]), atol=atol, rtol=rtol)


def _hf_open_shell(kind):
    """The N UHF determinant (5 up / 2 dn) or a time-reversal ROHF one with mixed occupied rows."""
    _, sd = _load("N_ae_ccpvdz_cart.h5")
    if kind == "uhf":
        return SD_data.build(
            num_electron_up=5, num_electron_dn=2, mos_up=sd.orb_data_up_spin, mos_dn=sd.orb_data_dn_spin, time_reversal=False
        )
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))
    rows = np.ascontiguousarray(q @ np.asarray(sd.orb_data_up_spin.mo_coefficients))
    # An orthogonal mixing of orthonormal rows keeps them orthonormal.
    return SD_data.build(
        num_electron_up=5, num_electron_dn=2, mos_up=sd.orb_data_up_spin.replace(mo_coefficients=rows), time_reversal=True
    )


HF_CASES = [(hf, target) for hf in ("uhf", "rohf") for target in ("agp", "agpn")]


@pytest.mark.parametrize("hf,target", HF_CASES, ids=[f"{hf}-to-{target}" for hf, target in HF_CASES])
def test_hf_converted_open_shell_geminals_are_unchanged(hf, target):
    """UHF / ROHF converted to AGP or AGPn are in the canonical form already: canonicalized() keeps every parameter."""
    agp = _hf_open_shell(hf).to_AGP()
    geminal = agp if target == "agp" else to_AGPn(agp)
    result = _canonicalized(geminal)
    atol, rtol = get_tolerance("det_eval", "strict")
    if target == "agp":
        pairs = [("lambda_matrix", geminal.lambda_matrix, result.lambda_matrix)]
    else:
        pairs = [
            ("lambda_diag", geminal.lambda_diag, result.lambda_diag),
            ("lambda_unpaired", geminal.lambda_unpaired, result.lambda_unpaired),
            ("mo_up", geminal.orb_data_up_spin.mo_coefficients, result.orb_data_up_spin.mo_coefficients),
            ("mo_dn", geminal.orb_data_dn_spin.mo_coefficients, result.orb_data_dn_spin.mo_coefficients),
        ]
    for name, old, new in pairs:
        np.testing.assert_allclose(np.asarray(new), np.asarray(old), atol=atol, rtol=rtol, err_msg=name)


def _periodic_agpn_off_the_form(violation):
    """A complex-twist AGPn (H4, k = 1/4; 3 up / 1 dn, independent spins) off the canonical form in one condition.

    The canonical state is constructed directly: S-orthonormal natural orbitals
    (NumPy Loewdin), occupations ``(0.8, 0.6, 0, 0)`` (``<G|G> = N_dn = 1``) and
    ``lambda_unpaired = [0; 1]`` on the two zero-occupation natural orbitals.
    ``unpaired-not-orthonormal`` doubles ``lambda_unpaired``
    (``U^H S U = 4``); ``paired-not-projected`` gives those natural orbitals an
    occupation of 0.3 (``U^H S L != 0``, with ``U`` still orthonormal);
    ``build-default-unpaired`` is ``AGPn_data.build`` without
    ``lambda_unpaired`` and with every occupation non-zero, whose default
    unpaired columns sit on occupied natural orbitals.
    """
    structure, _, _, _, sd, coulomb = read_trexio_file(str(TREXIO_DIR / "H4_pbc_ae_k025_cart.h5"), store_tuple=True)
    up_aos, dn_aos = sd.orb_data_up_spin.aos_data, sd.orb_data_dn_spin.aos_data
    rng = np.random.default_rng(23)

    def rows(aos):
        x = rng.normal(size=(4, aos.num_ao)) + 1j * rng.normal(size=(4, aos.num_ao))
        return MOs_data(num_mo=4, aos_data=aos, mo_coefficients=_orthonormal_rows(x, _overlap(aos)))

    def agpn(lambda_diag, lambda_unpaired):
        return AGPn_data.build(
            num_electron_up=3,
            num_electron_dn=1,
            mos_up=mos_up,
            mos_dn=mos_dn,
            lambda_diag=np.asarray(lambda_diag),
            lambda_unpaired=lambda_unpaired,
            time_reversal=False,
        )

    mos_up, mos_dn = rows(up_aos), rows(dn_aos)
    selector = np.zeros((4, 2), dtype=np.complex128)
    selector[2, 0] = selector[3, 1] = 1.0
    canonical = agpn([0.8, 0.6, 0.0, 0.0], selector)
    off_form = [0.8, 0.5, 0.3, np.sqrt(0.02)]  # also <G|G> = 1: only the open-shell form is violated
    broken = {
        "unpaired-not-orthonormal": lambda: agpn([0.8, 0.6, 0.0, 0.0], 2.0 * selector),
        "paired-not-projected": lambda: agpn(off_form, selector),
        "build-default-unpaired": lambda: agpn(off_form, None),
    }[violation]()
    return structure, coulomb, canonical, broken


def _write_twist_file(path, structure, coulomb, geminal):
    from jqmc._twist_average import save_twist_average_input

    k_point = tuple(float(v) for v in geminal.orb_data_up_spin.aos_data.k_point)
    up = np.asarray(geminal.orb_data_up_spin.mo_coefficients)
    dn = np.asarray(geminal.orb_data_dn_spin.mo_coefficients)
    lam = np.hstack([np.diag(np.asarray(geminal.lambda_diag)), np.asarray(geminal.lambda_unpaired)])
    save_twist_average_input(
        filepath=str(path),
        template_hamiltonian=_hamiltonian(structure, coulomb, geminal, checked=False),
        k_points=[k_point, tuple(-v for v in k_point)],
        weights=[0.5, 0.5],
        mo_coefficients_up_per_twist=[up, np.conj(up)],
        mo_coefficients_dn_per_twist=[dn, np.conj(dn)],
        lambda_matrix_per_twist=[lam, lam],
    )


REFUSAL_ROUTES = ["sanity_check", "load_from_hdf5", "load_twist", "checkpoint"]
VIOLATIONS = ["unpaired-not-orthonormal", "paired-not-projected", "build-default-unpaired"]


@pytest.mark.parametrize("violation", VIOLATIONS)
@pytest.mark.parametrize("route", REFUSAL_ROUTES)
def test_open_shell_geminal_off_the_canonical_form_is_refused(tmp_path, route, violation):
    """sanity_check and every HDF5 load route refuse an open shell off the canonical form and accept the canonical one.

    The routes are ``Hamiltonian_data.build`` (``sanity_check``),
    ``Hamiltonian_data.load_from_hdf5``, ``_twist_average.load_twist`` (a
    two-twist combined file) and ``_checkpoint.load_hamiltonian_from_checkpoint``
    (the ``hamiltonian_data`` group of a restart checkpoint). The broken
    states violate one condition each and keep orthonormal MOs, so only the
    open-shell refusal can reject them.
    """
    from jqmc._checkpoint import load_hamiltonian_from_checkpoint
    from jqmc._twist_average import load_twist

    structure, coulomb, canonical, broken = _periodic_agpn_off_the_form(violation)
    for name, geminal in (("canonical", canonical), ("broken", broken)):
        path = tmp_path / f"{name}.h5"
        if route == "sanity_check":
            load = lambda _path, g=geminal: _hamiltonian(structure, coulomb, g, checked=True)  # noqa: E731
        elif route == "load_twist":
            _write_twist_file(path, structure, coulomb, geminal)
            load = lambda p: load_twist(str(p), 1)  # noqa: E731
        elif route == "load_from_hdf5":
            _hamiltonian(structure, coulomb, geminal, checked=False).save_to_hdf5(str(path))
            load = Hamiltonian_data.load_from_hdf5
        else:
            with h5py.File(path, "w") as f:
                _save_dataclass_to_hdf5(
                    f.create_group("hamiltonian_data"), _hamiltonian(structure, coulomb, geminal, checked=False)
                )
            load = load_hamiltonian_from_checkpoint
        if name == "canonical":
            load(path)
        else:
            with pytest.raises(ValueError, match=r"not in the open-shell canonical form.*canonicalized\(\)"):
                load(path)


def _optimizer_step(geminal, seed):
    """One random step of every geminal block through ``Wavefunction_data.apply_block_updates``."""
    wavefunction = Wavefunction_data(geminal_data=geminal, jastrow_data=Jastrow_data())
    blocks = wavefunction.get_variational_blocks(
        state_token=("open-shell-step", 0), opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, opt_geminal=True
    )
    rng = np.random.default_rng(seed)
    deltas = []
    for block in blocks:
        values = np.asarray(block.values)
        delta = 5.0e-2 * rng.normal(size=values.size)
        if np.iscomplexobj(values):
            delta = delta + 5.0e-2j * rng.normal(size=values.size)
        deltas.append(delta.astype(values.dtype))
    return wavefunction.apply_block_updates(blocks, np.concatenate(deltas), learning_rate=1.0).geminal_data


def _producer(route, tmp_path):
    """``(structure, coulomb, geminal)`` emitted by one producer route."""
    if route.startswith("optimizer-step-"):
        kind, spin = route.removeprefix("optimizer-step-").split("+")
        structure, geminal = _random_open_shell(kind, "real", spin, seed=31)
        coulomb = read_trexio_file(str(TREXIO_DIR / BASES["real"]), store_tuple=True)[5]
        return structure, coulomb, _optimizer_step(geminal, seed=32)
    if route == "average-wf-ao-agp":
        from jqmc.jqmc_tool import average_opt_step_wavefunctions

        structure, geminal = _random_open_shell("agp-ao", "real", "independent-spin", seed=33)
        coulomb = read_trexio_file(str(TREXIO_DIR / BASES["real"]), store_tuple=True)[5]
        inputs = []
        for step in range(2):
            path = tmp_path / f"step_{step}.h5"
            stepped = _optimizer_step(geminal, seed=34 + step)
            _hamiltonian(structure, coulomb, stepped, checked=True).save_to_hdf5(str(path))
            inputs.append(str(path))
        average_opt_step_wavefunctions(inputs, str(tmp_path / "average.h5"))
        return structure, coulomb, Hamiltonian_data.load_from_hdf5(str(tmp_path / "average.h5")).wavefunction_data.geminal_data
    name = "Li_ae_ccpvdz_cart.h5" if route == "ao-agp-to-spherical" else "N_ae_ccpvdz_cart.h5"
    structure, _, _, _, _, coulomb = read_trexio_file(str(TREXIO_DIR / name), store_tuple=True)
    if route == "trexio-sd":
        return structure, coulomb, _load(name)[1]
    if route == "ao-agp-to-spherical":
        return structure, coulomb, AGP_data.convert_from_MOs_to_AOs(_load(name)[1]).to_spherical()
    hf, conversion = route.split(":")
    agp = AGP_data.convert_from_MOs_to_AOs(_hf_open_shell(hf))
    geminal = {
        "ao-agp": lambda: agp,
        "agpn": lambda: to_AGPn(agp),
        "truncated-agpn": lambda: to_AGPn(agp, n=agp.num_electron_up),
        "mo-agp": lambda: AGP_data.convert_from_AOs_to_MOs(agp),
        "agpn-to-mo-agp": lambda: to_AGPn(agp).to_AGP(),
    }[conversion]()
    return structure, coulomb, geminal


PRODUCER_ROUTES = [
    "trexio-sd",
    "uhf:ao-agp",
    "rohf:ao-agp",
    "uhf:agpn",
    "rohf:agpn",
    "uhf:truncated-agpn",
    "uhf:mo-agp",
    "rohf:mo-agp",
    "uhf:agpn-to-mo-agp",
    "ao-agp-to-spherical",
    "optimizer-step-agp-ao+independent-spin",
    "optimizer-step-agp-ao+time-reversal",
    "optimizer-step-agpn+independent-spin",
    "optimizer-step-agpn+time-reversal",
    "average-wf-ao-agp",
]


@pytest.mark.parametrize("route", PRODUCER_ROUTES)
def test_producers_emit_the_open_shell_canonical_form(tmp_path, route):
    """Every producer of an open-shell geminal emits it in the canonical form, which sanity_check accepts.

    The routes: the TREXIO import (N, UHF), the SD -> AO-basis AGP conversion
    and the AGPn / MO-basis AGP conversions of UHF and ROHF determinants (also
    a rank truncation to N_up), the AGPn -> MO-basis AGP conversion, the
    Cartesian-to-spherical projection of an AO-basis AGP (Li, which has
    Cartesian components outside the spherical subspace), an optimizer step
    of every geminal block of an AO-basis AGP and an AGPn with and without
    time reversal from a random state off the form, and ``jqmc-tool vmc average-wf`` of two such AGP steps.
    """
    structure, coulomb, geminal = _producer(route, tmp_path)
    assert geminal.num_electron_up > geminal.num_electron_dn
    atol, rtol = get_tolerance("det_eval", "strict")
    for name, residual in zip(("U^H S U - 1", "U^H S L Q^H"), _canonical_residuals(geminal), strict=True):
        np.testing.assert_allclose(residual, np.zeros_like(residual), atol=atol, rtol=rtol, err_msg=name)
    _hamiltonian(structure, coulomb, geminal, checked=True)


def _li_cartesian_sp_agp(paired_entry):
    """Molecular AO-basis AGP (2 up / 1 dn, independent spins) on one Li centre with s, px, py, pz (exponent 1).

    ``lambda[0, 0] = 1`` and the unpaired column is px (``lambda[1, 4] = 1``),
    so the AGP is in the canonical form when ``lambda[1, 0] = 0``;
    ``paired_entry`` sets ``lambda[1, 0]``.
    """
    from jqmc.atomic_orbital import AOs_cart_gto_data
    from jqmc.coulomb_potential import Coulomb_potential_data
    from jqmc.structure import Structure_data

    structure = Structure_data.build(
        pbc_flag=False, positions=np.zeros((1, 3)), atomic_numbers=(3,), element_symbols=("Li",), atomic_labels=("Li1",)
    )
    aos = AOs_cart_gto_data._from_full_basis(
        structure_data=structure,
        nucleus_index=(0, 0, 0, 0),
        num_ao=4,
        num_ao_prim=4,
        orbital_indices=(0, 1, 2, 3),
        exponents=np.ones(4),
        coefficients=np.ones(4),
        angular_momentums=(0, 1, 1, 1),
        polynominal_order_x=(0, 1, 0, 0),
        polynominal_order_y=(0, 0, 1, 0),
        polynominal_order_z=(0, 0, 0, 1),
    )
    lam = np.zeros((4, 5))
    lam[0, 0] = 1.0
    lam[1, 4] = 1.0
    lam[1, 0] = paired_entry
    geminal = AGP_data.build(
        num_electron_up=2, num_electron_dn=1, orb_data_up_spin=aos, orb_data_dn_spin=aos, lambda_matrix=lam, time_reversal=False
    )
    return structure, Coulomb_potential_data(structure_data=structure), geminal


NON_FINITE_ROUTES = ["build", "load_from_hdf5"]
PAIRED_ENTRIES = {"zero": 0.0, "nan": np.nan, "inf": np.inf}


@pytest.mark.parametrize("entry", list(PAIRED_ENTRIES))
@pytest.mark.parametrize("route", NON_FINITE_ROUTES)
def test_open_shell_geminal_with_a_non_finite_pairing_entry_is_refused(tmp_path, route, entry):
    """A NaN or Inf in the paired block of an open-shell AGP is refused by build and by load_from_hdf5.

    The canonical form cannot be evaluated, so the residual is not finite and
    the refusal rejects it; the same AGP with a zero entry is in the canonical
    form and accepted.
    """
    structure, coulomb, geminal = _li_cartesian_sp_agp(PAIRED_ENTRIES[entry])
    if route == "build":
        load = lambda: _hamiltonian(structure, coulomb, geminal, checked=True)  # noqa: E731
    else:
        path = tmp_path / "hamiltonian.h5"
        _hamiltonian(structure, coulomb, geminal, checked=False).save_to_hdf5(str(path))
        load = lambda: Hamiltonian_data.load_from_hdf5(str(path))  # noqa: E731
    if entry == "zero":
        load()
    else:
        with pytest.raises(ValueError, match="not in the open-shell canonical form"):
            load()


def _ao_pair_norm(geminal):
    """``<G|G> = Tr(L^H S_up L S_dn^T)`` of the AO-coordinate paired block (dense NumPy overlaps)."""
    paired, _ = _ao_pairing(geminal)
    up = geminal.orb_data_up_spin.aos_data if isinstance(geminal.orb_data_up_spin, MOs_data) else geminal.orb_data_up_spin
    dn = geminal.orb_data_dn_spin.aos_data if isinstance(geminal.orb_data_dn_spin, MOs_data) else geminal.orb_data_dn_spin
    return float(np.real(np.einsum("ab,ac,cd,bd->", np.conj(paired), _overlap(up), paired, _overlap(dn))))


def _assert_both_conditions(geminal):
    atol, rtol = get_tolerance("det_eval", "strict")
    for name, residual in zip(("U^H S U - 1", "U^H S L Q^H"), _canonical_residuals(geminal), strict=True):
        np.testing.assert_allclose(residual, np.zeros_like(residual), atol=atol, rtol=rtol, err_msg=name)
    np.testing.assert_allclose(_ao_pair_norm(geminal), geminal.num_electron_dn, atol=atol, rtol=rtol, err_msg="<G|G>")


def _li_cart_agp_off_both():
    """Li cc-pVDZ (Cartesian, with a d shell) UHF as an AO-basis AGP, perturbed off the open-shell form and off <G|G>."""
    structure, sd = _load("Li_ae_ccpvdz_cart.h5")
    agp = AGP_data.convert_from_MOs_to_AOs(sd)
    lam = np.array(agp.lambda_matrix)
    n = agp.orb_num_dn
    lam[:, :n] = 1.7 * lam[:, :n] + 0.2 * np.random.default_rng(43).normal(size=(lam.shape[0], n))
    return structure, agp.replace(lambda_matrix=lam)


COMBINED_PRODUCERS = ["canonicalized", "to_spherical"]


@pytest.mark.parametrize("producer", COMBINED_PRODUCERS)
def test_open_shell_producers_project_then_normalize(producer):
    """canonicalized() and to_spherical() of an AGP off the open-shell form and off <G|G> = N_dn satisfy both conditions.

    The projection of the open-shell gauge changes the paired block, so the
    pairing matrix has to be normalized after it; normalizing first leaves
    ``<G|G> != N_dn``. Both conditions are checked with dense NumPy overlaps in
    AO coordinates.
    """
    _, geminal = _li_cart_agp_off_both()
    assert max(float(np.max(np.abs(r))) for r in _canonical_residuals(geminal)) > 1.0e-3
    assert abs(_ao_pair_norm(geminal) - geminal.num_electron_dn) > 1.0e-1
    result = _canonicalized(geminal) if producer == "canonicalized" else geminal.to_spherical()
    _assert_both_conditions(result)


SINGLE_VIOLATIONS = ["pair-norm-only", "open-shell-only"]


@pytest.mark.parametrize("violation", SINGLE_VIOLATIONS)
@pytest.mark.parametrize("route", NON_FINITE_ROUTES)
def test_each_condition_alone_is_refused(tmp_path, route, violation):
    """A state that violates only <G|G> = N_dn, or only the open-shell form, is refused by build and by load_from_hdf5.

    On the Li s, px, py, pz AO-basis AGP (2 up / 1 dn; ``S = 1`` on these
    orbitals): ``lambda[0, 0] = 2`` is in the open-shell form with
    ``<G|G> = 4``; ``lambda[0, 0] = 0.8, lambda[1, 0] = 0.6`` has
    ``<G|G> = 1`` but a paired component along the unpaired px orbital.
    """
    if violation == "pair-norm-only":
        structure, coulomb, geminal = _li_cartesian_sp_agp(0.0)
        lam = np.array(geminal.lambda_matrix)
        lam[0, 0] = 2.0
        match = "pairing matrix is not normalized"
    else:
        structure, coulomb, geminal = _li_cartesian_sp_agp(0.6)
        lam = np.array(geminal.lambda_matrix)
        lam[0, 0] = 0.8
        match = "not in the open-shell canonical form"
    geminal = geminal.replace(lambda_matrix=lam)
    if route == "build":
        load = lambda: _hamiltonian(structure, coulomb, geminal, checked=True)  # noqa: E731
    else:
        path = tmp_path / "hamiltonian.h5"
        _hamiltonian(structure, coulomb, geminal, checked=False).save_to_hdf5(str(path))
        load = lambda: Hamiltonian_data.load_from_hdf5(str(path))  # noqa: E731
    with pytest.raises(ValueError, match=match):
        load()
