"""Unit-norm Gaussian AOs: the convention, its converters and the contraction-coefficient optimization."""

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

import copy
import itertools
import os
import shutil
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import toml
import trexio

from jqmc._precision import get_tolerance
from jqmc._setting import (
    ATOL_BIT_EXACT,
    ATOL_PYTHON_FP64_AGGREGATOR_INVARIANT,
    ATOL_PYTHON_FP64_LOOSE,
    RTOL_PYTHON_FP64_LOOSE,
    RTOL_PYTHON_FP64_ZERO,
)
from jqmc.atomic_orbital import (
    AOs_cart_gto_data,
    AOs_GTO_base_data,
    AOs_sphe_gto_data,
    compute_AOs,
    compute_overlap_matrix,
)
from jqmc.determinant import Geminal_data, to_AGPn
from jqmc.hamiltonians import Hamiltonian_data, compute_local_energy
from jqmc.jastrow_factor import Jastrow_data, Jastrow_three_body_data
from jqmc.molecular_orbital import MOs_data, compute_MOs
from jqmc.structure import Structure_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data, evaluate_ln_wavefunction
from tests._pairing_matrix_norm import normalized_pairing, orbital_gram

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]

TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
POINTS = np.array([[0.27, 0.41, 0.63], [0.91, -0.38, 1.29], [-0.43, 0.67, -0.91], [0.12, -0.75, 0.33], [1.4, 0.2, -0.6]])


def _one_atom_structure() -> Structure_data:
    return Structure_data(
        pbc_flag=False,
        positions=np.zeros((1, 3)),
        atomic_numbers=(8,),
        element_symbols=("O",),
        atomic_labels=("O",),
    )


def _two_primitive_d_shell(kind: str, coefficients: list[float]) -> AOs_cart_gto_data | AOs_sphe_gto_data:
    """One d shell of two primitives, every component reading the same contraction."""
    exponents = [3.1, 0.7]
    if kind == "cart":
        orders = [(nx, ny, 2 - nx - ny) for nx in range(2, -1, -1) for ny in range(2 - nx, -1, -1)]
        angular = {
            "polynominal_order_x": [o[0] for o in orders],
            "polynominal_order_y": [o[1] for o in orders],
            "polynominal_order_z": [o[2] for o in orders],
        }
        cls = AOs_cart_gto_data
    else:
        orders = [0, 1, -1, 2, -2]
        angular = {"magnetic_quantum_numbers": list(orders)}
        cls = AOs_sphe_gto_data
    num_ao = len(orders)
    return cls.build(
        structure_data=_one_atom_structure(),
        nucleus_index=[0] * num_ao,
        num_ao=num_ao,
        num_ao_prim=2 * num_ao,
        orbital_indices=[ao for ao in range(num_ao) for _ in range(2)],
        exponents=np.array(exponents * num_ao),
        coefficients=np.array(coefficients * num_ao),
        angular_momentums=[2] * num_ao,
        **angular,
    )


@pytest.mark.light
@pytest.mark.parametrize("kind", ["cart", "sphe"])
def test_contracted_ao_is_normalized_for_any_contraction(kind):
    """Every AO of a stored, unnormalized contraction has unit norm and depends only on the contraction's direction."""
    a = np.array([3.1, 0.7])
    raw = np.array([1.0, 0.5])
    overlap = (2 * np.sqrt(np.outer(a, a)) / np.add.outer(a, a)) ** 3.5
    unit = raw / np.sqrt(raw @ overlap @ raw)
    aos_raw = _two_primitive_d_shell(kind, list(raw))
    aos_scaled = _two_primitive_d_shell(kind, list(3.7 * raw))
    aos_unit = _two_primitive_d_shell(kind, list(unit))
    atol, rtol = get_tolerance("ao_eval", "strict")
    np.testing.assert_allclose(np.diag(np.asarray(compute_overlap_matrix(aos_raw))), 1.0, atol=atol, rtol=rtol)
    points = jnp.asarray(POINTS)
    reference = np.asarray(compute_AOs(aos_unit, points))
    assert np.any(np.abs(reference) > 1e-3)
    np.testing.assert_allclose(np.asarray(compute_AOs(aos_raw, points)), reference, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(compute_AOs(aos_scaled, points)), reference, atol=atol, rtol=rtol)


def _raw_trexio_cartesian_mos(path: Path, points: np.ndarray) -> np.ndarray:
    """MO values from the raw TREXIO records: chi = N_ao N_shell sum_k f_k a_k x^nx y^ny z^nz exp(-alpha r^2)."""
    with trexio.File(str(path), "r", trexio.TREXIO_HDF5) as f:
        assert trexio.read_ao_cartesian(f)
        shell_atom = trexio.read_basis_nucleus_index(f)
        shell_l = trexio.read_basis_shell_ang_mom(f)
        shell_factor = trexio.read_basis_shell_factor(f)
        prim_shell = trexio.read_basis_shell_index(f)
        exponents = trexio.read_basis_exponent(f)
        coefficients = trexio.read_basis_coefficient(f)
        prim_factor = trexio.read_basis_prim_factor(f)
        ao_shell = trexio.read_ao_shell(f)
        ao_normalization = trexio.read_ao_normalization(f)
        positions = trexio.read_nucleus_coord(f)
        mo = trexio.read_mo_coefficient(f)
    aos = np.zeros((len(ao_shell), len(points)))
    for shell in range(len(shell_l)):
        l = int(shell_l[shell])
        members = np.flatnonzero(ao_shell == shell)
        orders = ["".join(p) for p in itertools.combinations_with_replacement("xyz", l)]
        d = points - positions[shell_atom[shell]]
        r2 = np.sum(d**2, axis=1)
        radial = np.zeros(len(points))
        for k in np.flatnonzero(prim_shell == shell):
            radial += prim_factor[k] * coefficients[k] * np.exp(-exponents[k] * r2)
        for ao, order in zip(members, orders, strict=True):
            poly = d[:, 0] ** order.count("x") * d[:, 1] ** order.count("y") * d[:, 2] ** order.count("z")
            aos[ao] = ao_normalization[ao] * shell_factor[shell] * poly * radial
    return mo @ aos


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["N_ae_ccpvdz_cart.h5", "Cl2_ecp_ccpvtz_cart.h5"])
def test_trexio_cartesian_import_keeps_every_mo(fixture):
    """Every imported MO equals the raw TREXIO MO evaluated independently, and every AO has unit norm.

    The fixtures are PySCF Cartesian exports with d (and f) shells, whose source
    AOs are not unit-normalized (d_xx and d_xy differ), so the import must move
    each source norm into its MO coefficient column.
    """
    path = TREXIO_DIR / fixture
    _, aos, mos_up, _, _, _ = read_trexio_file(str(path), store_tuple=True)
    assert max(aos.angular_momentums) >= 2
    atol, rtol = get_tolerance("ao_eval", "strict")
    np.testing.assert_allclose(np.diag(np.asarray(compute_overlap_matrix(aos))), 1.0, atol=atol, rtol=rtol)
    reference = _raw_trexio_cartesian_mos(path, POINTS)[: mos_up.num_mo]
    actual = np.asarray(compute_MOs(mos_up, jnp.asarray(POINTS)))
    atol, rtol = get_tolerance("mo_eval", "strict")
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol)


def _redistribute_trexio_normalization(source: Path, target: Path, seed: int) -> None:
    """Write the same functions with the normalization moved between the TREXIO factors and the MO columns.

    Primitive factors are moved into the contraction coefficients, a shell
    factor into the AO normalizations, and each AO is rescaled by ``h_mu`` with
    its MO coefficient column divided by ``h_mu``; every MO stays the same
    function, as the TREXIO specification allows.
    """
    shutil.copyfile(source, target)
    rng = np.random.default_rng(seed)
    with trexio.File(str(target), "u", trexio.TREXIO_HDF5) as f:
        prim_factor = trexio.read_basis_prim_factor(f)
        coefficients = trexio.read_basis_coefficient(f)
        shell_factor = trexio.read_basis_shell_factor(f)
        ao_normalization = trexio.read_ao_normalization(f)
        mo = trexio.read_mo_coefficient(f)
        if trexio.has_ao_shell(f):
            ao_shell = trexio.read_ao_shell(f)
        else:
            shell_l = trexio.read_basis_shell_ang_mom(f)
            sizes = [
                (l + 1) * (l + 2) // 2 if trexio.read_ao_cartesian(f) else 2 * l + 1 for l in np.asarray(shell_l, dtype=int)
            ]
            ao_shell = np.repeat(np.arange(len(sizes)), sizes)
        f_prim = rng.uniform(0.5, 2.0, size=prim_factor.shape)
        g_shell = rng.uniform(0.5, 2.0, size=shell_factor.shape)
        h_ao = rng.uniform(0.5, 2.0, size=ao_normalization.shape)
        trexio.write_basis_prim_factor(f, prim_factor / f_prim)
        trexio.write_basis_coefficient(f, coefficients * f_prim)
        trexio.write_basis_shell_factor(f, shell_factor * g_shell)
        trexio.write_ao_normalization(f, ao_normalization / g_shell[ao_shell] * h_ao)
        trexio.write_mo_coefficient(f, mo / h_ao[None, :])
        if trexio.has_mo_coefficient_im(f):
            trexio.write_mo_coefficient_im(f, trexio.read_mo_coefficient_im(f) / h_ao[None, :])


@pytest.mark.light
@pytest.mark.parametrize("fixture", ["N_ae_ccpvdz_cart.h5", "Ar_ae_ccpvdz_sphe.h5", "H2_pbc_ae_k025_sphe.h5"])
def test_trexio_import_accepts_any_normalization_distribution(tmp_path, fixture):
    """Redistributing the normalization over prim_factor / shell_factor / ao.normalization / MO leaves every MO unchanged."""
    source = TREXIO_DIR / fixture
    target = tmp_path / fixture
    _redistribute_trexio_normalization(source, target, seed=1218)
    _, aos_a, mos_a, _, _, _ = read_trexio_file(str(source), store_tuple=True)
    _, aos_b, mos_b, _, _, _ = read_trexio_file(str(target), store_tuple=True)
    np.testing.assert_allclose(
        np.asarray(aos_b.radial.coefficients),
        np.asarray(aos_a.radial.coefficients),
        atol=ATOL_BIT_EXACT,
        rtol=RTOL_PYTHON_FP64_LOOSE,
    )
    points = jnp.asarray(POINTS + np.asarray(aos_a.structure_data.positions)[0])
    atol, rtol = get_tolerance("mo_eval", "strict")
    np.testing.assert_allclose(
        np.asarray(compute_MOs(mos_b, points)), np.asarray(compute_MOs(mos_a, points)), atol=atol, rtol=rtol
    )


def _agp_with_basis(name: str = "N_ae_ccpvdz_cart.h5") -> Wavefunction_data:
    structure, _, _, _, sd, _ = read_trexio_file(str(TREXIO_DIR / name), store_tuple=True)
    agp = Geminal_data.convert_from_MOs_to_AOs(sd)
    return Wavefunction_data(geminal_data=agp)


@pytest.mark.light
def test_contraction_scale_is_neither_a_parameter_nor_a_gauge():
    """The contracted-AO scale has left the wave function.

    Per configuration, the derivative along the scale of a contraction is zero,
    so the scale direction of the coefficients carries no information; and the
    former cross-family redundancy (scale a shell, compensate in lambda)
    changes the wave function.
    """
    wf = _agp_with_basis()
    gem = wf.geminal_data
    leaf = gem.orb_data_up_spin
    rad = leaf.radial
    rng = np.random.default_rng(7)
    nup, ndn = gem.num_electron_up, gem.num_electron_dn
    r = rng.normal(scale=1.0, size=(64, nup + ndn, 3))
    r_up, r_dn = jnp.asarray(r[:, :nup]), jnp.asarray(r[:, nup:])
    grads = jax.vmap(jax.grad(evaluate_ln_wavefunction), in_axes=(None, 0, 0))(wf, r_up, r_dn)
    g_c = np.asarray(grads.geminal_data.orb_data_up_spin.radial.coefficients) + np.asarray(
        grads.geminal_data.orb_data_dn_spin.radial.coefficients
    )
    c = np.asarray(rad.coefficients)
    sh = np.asarray(rad.shell_prim_to_shell)
    contracted = [s for s, _ in rad.contracted_shells()]
    assert contracted
    scale = np.stack([g_c[:, sh == s] @ c[sh == s] for s in range(rad.num_shell)], axis=1)
    magnitude = np.max(np.abs(g_c))
    np.testing.assert_allclose(scale, 0.0, atol=ATOL_PYTHON_FP64_AGGREGATOR_INVARIANT * magnitude, rtol=RTOL_PYTHON_FP64_ZERO)

    # Former redundancy: c_s -> t c_s with lambda rows / columns of the shell -> lambda / t.
    s = contracted[0]
    t = 1.3
    ao_shell = np.empty(leaf.num_ao, dtype=int)
    ao_shell[np.asarray(leaf.orbital_indices)] = sh[np.asarray(leaf.ao_prim_to_shell_prim)]
    d = np.where(ao_shell == s, 1.0 / t, 1.0)
    lam = np.asarray(gem.lambda_matrix)
    n = lam.shape[0]
    new_lam = lam.copy()
    new_lam[:, :n] = d[:, None] * lam[:, :n] * d[None, :]
    new_lam[:, n:] = d[:, None] * lam[:, n:]
    new_c = c.copy()
    new_c[sh == s] *= t
    moved_leaf = leaf.replace(radial=rad.replace(coefficients=new_c))
    moved = wf.replace(
        geminal_data=gem.replace(orb_data_up_spin=moved_leaf, orb_data_dn_spin=moved_leaf, lambda_matrix=new_lam)
    )
    f = jax.vmap(evaluate_ln_wavefunction, in_axes=(None, 0, 0))
    change = np.asarray(f(moved, r_up, r_dn)) - np.asarray(f(wf, r_up, r_dn))
    assert np.std(change) > 1e-3


def _rescaled_contractions(aos, rng):
    """``aos`` with every stored contraction multiplied by its own positive factor."""
    rad = aos.radial
    scale = rng.uniform(0.5, 2.0, size=rad.num_shell)[np.asarray(rad.shell_prim_to_shell)]
    return aos.replace(radial=rad.replace(coefficients=np.asarray(rad.coefficients) * scale))


def _non_canonical_wavefunction(ansatz: str) -> tuple[Wavefunction_data, Hamiltonian_data]:
    """A wave function with non-unit stored contractions and (for MO geminals) non-orthonormal MO rows."""
    # An AGPn needs a closed shell here (SD -> AGPn of an open shell needs virtual rows).
    fixture = "H2_ae_ccpvdz_cart.h5" if ansatz == "AGPn" else "N_ae_ccpvdz_cart.h5"
    structure, aos, _, _, sd, coulomb = read_trexio_file(str(TREXIO_DIR / fixture), store_tuple=True)
    rng = np.random.default_rng(11)
    scaled = _rescaled_contractions(aos, rng)

    def mixed(orb: MOs_data) -> MOs_data:
        C = np.asarray(orb.mo_coefficients)
        A = np.eye(C.shape[0]) + 0.2 * rng.standard_normal((C.shape[0], C.shape[0]))
        return orb.replace(aos_data=scaled, mo_coefficients=A @ C)

    jastrow = Jastrow_data()
    if ansatz == "SD":
        geminal = sd.replace(orb_data_up_spin=mixed(sd.orb_data_up_spin), orb_data_dn_spin=mixed(sd.orb_data_dn_spin))
    elif ansatz == "AGPn":
        agpn = to_AGPn(sd)
        geminal = agpn.replace(orb_data_up_spin=mixed(agpn.orb_data_up_spin), orb_data_dn_spin=mixed(agpn.orb_data_dn_spin))
    elif ansatz == "AO-AGP":
        agp = Geminal_data.convert_from_MOs_to_AOs(sd)
        geminal = agp.replace(orb_data_up_spin=scaled, orb_data_dn_spin=scaled)
    else:  # J3 on a rescaled AO basis, with a canonical SD
        geminal = sd
        j3 = Jastrow_three_body_data.init_jastrow_three_body_data(orb_data=scaled, random_init=True, random_scale=0.3, seed=5)
        jastrow = Jastrow_data(jastrow_three_body_data=j3)
    wf = Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal)
    return wf, Hamiltonian_data(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wf)


def _gto_leaves(wf: Wavefunction_data) -> list:
    leaves = []
    for orb in (wf.geminal_data.orb_data_up_spin, wf.geminal_data.orb_data_dn_spin):
        leaves.append(orb.aos_data if isinstance(orb, MOs_data) else orb)
    if wf.jastrow_data.jastrow_three_body_data is not None:
        leaves.append(wf.jastrow_data.jastrow_three_body_data.orb_data)
    return [leaf for leaf in leaves if isinstance(leaf, AOs_GTO_base_data)]


@pytest.mark.light
@pytest.mark.parametrize("ansatz", ["SD", "AGPn", "AO-AGP", "J3"])
def test_canonicalized_is_idempotent_and_keeps_the_state(ansatz):
    """canonicalized(): unit-norm stored contractions, orthonormal MO rows, ln|Psi| up to a constant, the same E_L."""
    wf, ham = _non_canonical_wavefunction(ansatz)
    assert any(np.max(np.abs(leaf.radial.shell_norms_squared() - 1.0)) > 0.1 for leaf in _gto_leaves(wf))
    canonical = wf.canonicalized()
    atol_ao, _ = get_tolerance("ao_eval", "strict")
    for leaf in _gto_leaves(canonical):
        np.testing.assert_allclose(leaf.radial.shell_norms_squared(), 1.0, atol=atol_ao, rtol=RTOL_PYTHON_FP64_ZERO)
    if ansatz in ("SD", "AGPn"):
        for orb in (canonical.geminal_data.orb_data_up_spin, canonical.geminal_data.orb_data_dn_spin):
            C = np.asarray(orb.mo_coefficients)
            gram = np.conj(C) @ np.asarray(compute_overlap_matrix(orb.aos_data)) @ C.T
            np.testing.assert_allclose(gram, np.eye(C.shape[0]), atol=atol_ao, rtol=RTOL_PYTHON_FP64_ZERO)
    # Idempotent bitwise: a canonical wave function is returned unchanged, so
    # leaves an optimizer step did not move never drift.
    twice = canonical.canonicalized()
    for a, b in zip(jax.tree_util.tree_leaves(canonical), jax.tree_util.tree_leaves(twice), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    rng = np.random.default_rng(3)
    nup, ndn = wf.geminal_data.num_electron_up, wf.geminal_data.num_electron_dn
    r = rng.normal(scale=1.0, size=(6, nup + ndn, 3))
    canonical_ham = ham.replace(wavefunction_data=canonical)
    shift, e_old, e_new = [], [], []
    for config in r:
        r_up, r_dn = jnp.asarray(config[:nup]), jnp.asarray(config[nup:])
        shift.append(float(evaluate_ln_wavefunction(canonical, r_up, r_dn) - evaluate_ln_wavefunction(wf, r_up, r_dn)))
        e_old.append(float(compute_local_energy(ham, r_up, r_dn, jnp.eye(3))))
        e_new.append(float(compute_local_energy(canonical_ham, r_up, r_dn, jnp.eye(3))))
    atol_wf, rtol_wf = get_tolerance("wf_eval", "strict")
    np.testing.assert_allclose(np.asarray(shift) - shift[0], 0.0, atol=atol_wf, rtol=RTOL_PYTHON_FP64_ZERO)
    atol_e, rtol_e = get_tolerance("local_energy", "strict")
    np.testing.assert_allclose(e_new, e_old, atol=atol_e, rtol=rtol_e)


def _write_vmc_input(run: Path, flags: dict, steps: int) -> None:
    from jqmc import jqmc_cli

    vmc = copy.deepcopy(jqmc_cli.cli_parameters["vmc"])
    vmc.update(
        num_mcmc_steps=40,
        num_mcmc_per_measurement=2,
        num_mcmc_warmup_steps=4,
        num_mcmc_bin_blocks=2,
        num_opt_steps=steps,
        wf_dump_freq=1,
        opt_J1_param=False,
        opt_J2_param=False,
        opt_J3_param=False,
        **flags,
    )
    payload = {
        "control": {
            "mcmc_seed": 34456,
            "number_of_walkers": 4,
            "restart": False,
            "verbosity": "low",
            "job_type": "vmc",
            "hamiltonian_h5": "hamiltonian_data.h5",
            "restart_chk": "vmc.h5",
        },
        "vmc": vmc,
    }
    (run / "vmc.toml").write_text(toml.dumps(payload), encoding="utf-8")


@pytest.mark.light
@pytest.mark.parametrize("ansatz", ["AGP", "SD"])
def test_cli_optimization_output_is_canonical(tmp_path, ansatz):
    """``jqmc`` optimizes the basis (and SD MO rows); every step is stored in canonical form while the parameters move."""
    import sys

    from jqmc import jqmc_cli

    flags = {"opt_geminal": True, "opt_lambda_basis_coeff": True}
    if ansatz == "SD":
        flags["opt_lambda_basis_exp"] = True

    structure, _, _, _, sd, coulomb = read_trexio_file(str(TREXIO_DIR / "H2_ae_ccpvdz_cart.h5"), store_tuple=True)
    wf = _agp_with_basis("H2_ae_ccpvdz_cart.h5") if ansatz == "AGP" else Wavefunction_data(geminal_data=sd)
    Hamiltonian_data.build(structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wf).save_to_hdf5(
        tmp_path / "hamiltonian_data.h5"
    )
    _write_vmc_input(tmp_path, flags, steps=3)
    os.chdir(tmp_path)
    argv = sys.argv
    sys.argv = ["jqmc", "vmc.toml"]
    try:
        jqmc_cli._cli()
    finally:
        sys.argv = argv
    base = Hamiltonian_data.load_from_hdf5(tmp_path / "hamiltonian_data.h5").wavefunction_data.geminal_data
    base_aos = base.orb_data_up_spin if ansatz == "AGP" else base.orb_data_up_spin.aos_data
    assert [shell for shell, _ in base_aos.radial.contracted_shells()]
    for step in (1, 2, 3):
        geminal = Hamiltonian_data.load_from_hdf5(
            tmp_path / f"hamiltonian_data_opt_step_{step}.h5"
        ).wavefunction_data.geminal_data
        aos = geminal.orb_data_up_spin if ansatz == "AGP" else geminal.orb_data_up_spin.aos_data
        np.testing.assert_allclose(
            aos.radial.shell_norms_squared(), 1.0, atol=ATOL_PYTHON_FP64_LOOSE, rtol=RTOL_PYTHON_FP64_ZERO
        )
        if ansatz == "SD":
            C = np.asarray(geminal.orb_data_up_spin.mo_coefficients)
            gram = np.conj(C) @ np.asarray(compute_overlap_matrix(aos)) @ C.T
            np.testing.assert_allclose(gram, np.eye(C.shape[0]), atol=ATOL_PYTHON_FP64_LOOSE, rtol=RTOL_PYTHON_FP64_ZERO)
    assert not np.allclose(np.asarray(aos.radial.coefficients), np.asarray(base_aos.radial.coefficients))


@pytest.mark.light
def test_average_wf_keeps_the_mean_contraction_at_unit_norm(tmp_path):
    """The averaged contraction is the unit-norm direction of the mean of the inputs' contractions."""
    from jqmc.jqmc_tool import average_opt_step_wavefunctions

    wf = _agp_with_basis("H2_ae_ccpvdz_cart.h5")
    structure, _, _, _, _, coulomb = read_trexio_file(str(TREXIO_DIR / "H2_ae_ccpvdz_cart.h5"), store_tuple=True)
    leaf = wf.geminal_data.orb_data_up_spin
    rad = leaf.radial
    shell, idx = rad.contracted_shells()[0]
    overlap = rad.shell_overlap(shell)
    rows, paths = [], []
    for step, angle in enumerate((0.0, 0.2, -0.1)):
        c = np.asarray(rad.coefficients, dtype=np.float64).copy()
        row = c[idx] + angle * np.roll(c[idx], 1)
        row = row / np.sqrt(row @ overlap @ row)
        c[idx] = row
        rows.append(row)
        moved = leaf.replace(radial=rad.replace(coefficients=c))
        # The pairing matrix constructed normalized in the moved basis: <G|G> = N_dn in its AO overlap.
        lam = normalized_pairing(
            wf.geminal_data.lambda_matrix,
            wf.geminal_data.orb_num_dn,
            int(wf.geminal_data.num_electron_dn),
            orbital_gram(moved),
            orbital_gram(moved),
        )
        gem = wf.geminal_data.replace(orb_data_up_spin=moved, orb_data_dn_spin=moved, lambda_matrix=lam)
        path = tmp_path / f"hamiltonian_data_opt_step_{step + 1}.h5"
        Hamiltonian_data.build(
            structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=wf.replace(geminal_data=gem)
        ).save_to_hdf5(path)
        paths.append(str(path))
    output = tmp_path / "averaged.h5"
    average_opt_step_wavefunctions(paths, str(output))
    averaged = Hamiltonian_data.load_from_hdf5(output).wavefunction_data.geminal_data.orb_data_up_spin.radial
    mean = np.mean(rows, axis=0)
    np.testing.assert_allclose(
        np.asarray(averaged.coefficients)[idx],
        mean / np.sqrt(mean @ overlap @ mean),
        atol=ATOL_BIT_EXACT,
        rtol=RTOL_PYTHON_FP64_LOOSE,
    )


@pytest.mark.light
def test_hdf5_in_an_older_layout_is_refused(tmp_path):
    """A Hamiltonian file carrying a field this version does not define (an older layout) is refused at load."""
    structure, aos, _, _, sd, coulomb = read_trexio_file(str(TREXIO_DIR / "N_ae_ccpvdz_cart.h5"), store_tuple=True)
    path = tmp_path / "old.h5"
    Hamiltonian_data.build(
        structure_data=structure, coulomb_potential_data=coulomb, wavefunction_data=Wavefunction_data(geminal_data=sd)
    ).save_to_hdf5(path)
    with h5py.File(path, "a") as f:
        f["wavefunction_data/geminal_data/orb_data_up_spin/aos_data"]["ao_coefficient_scales"] = np.ones(aos.num_ao)
    with pytest.raises(ValueError, match="older layout"):
        Hamiltonian_data.load_from_hdf5(path)


_CHAIN_FIXTURES = ("N_ae_ccpvdz_cart.h5", "water_ccecp_ccpvqz.h5", "Li_pbc_ae_ccpvdz_cart.h5", "Li_pbc_ae_ccpvdz_sphe.h5")


def _defining_unit_contraction(radial, exponents, coefficients):
    """``u = c (c_s^T S_l c_s)^{-1/2}`` per shell-primitive from the definition (plain jnp, no jQMC helper)."""
    shells = np.asarray(radial.shell_prim_to_shell)
    unit = jnp.zeros_like(coefficients)
    for shell, l in enumerate(radial.angular_momentum):
        idx = np.flatnonzero(shells == shell)
        a, c = exponents[idx], coefficients[idx]
        overlap = (2.0 * jnp.sqrt(jnp.outer(a, a)) / jnp.add.outer(a, a)) ** (l + 1.5)
        unit = unit.at[idx].set(c * (c @ overlap @ c) ** -0.5)
    return unit


@pytest.mark.light
@pytest.mark.parametrize("fixture", _CHAIN_FIXTURES)
def test_contraction_normalization_chain_is_the_derivative_of_its_definition(fixture):
    """The analytic normalization chain equals the derivative of u = c (c^T S_l c)^{-1/2}.

    The chain the analytic derivative routines apply (derivatives taken with
    the unit-norm contraction held fixed, mapped to the stored exponents and
    coefficients) is checked against plain automatic differentiation of the
    defining formula, and its forward tangent of the unit-norm contraction
    u = N_c c (fp64 in both modes) against a central finite difference in one
    exponent and one coefficient of a contracted shell with three or more
    primitives, the leaf rebuilt through ``replace``.
    """
    _, aos, *_ = read_trexio_file(str(TREXIO_DIR / fixture), store_tuple=True)
    rng = np.random.default_rng(23)
    rad = aos.radial
    a = np.asarray(rad.exponents) * rng.uniform(0.95, 1.05, rad.num_shell_prim)
    c = np.asarray(rad.coefficients) * rng.uniform(0.7, 1.3, rad.num_shell_prim)
    aos = aos.replace(radial=rad.replace(exponents=a, coefficients=c))
    rad = aos.radial
    g_exp = rng.normal(size=rad.num_shell_prim)
    g_unit = rng.normal(size=rad.num_shell_prim)
    chain_exp, chain_coef = aos._normalized_radial_gradient(g_exp, g_unit, aos._contraction_normalization_chain_jnp())

    def objective(aa, cc):
        return jnp.asarray(g_exp) @ aa + jnp.asarray(g_unit) @ _defining_unit_contraction(rad, aa, cc)

    ref_exp, ref_coef = jax.grad(objective, (0, 1))(jnp.asarray(a), jnp.asarray(c))
    atol, rtol = get_tolerance("ao_eval", "strict")
    np.testing.assert_allclose(chain_exp, ref_exp, atol=atol, rtol=rtol, err_msg="exponents")
    np.testing.assert_allclose(chain_coef, ref_coef, atol=atol, rtol=rtol, err_msg="coefficients")

    shells = np.asarray(rad.shell_prim_to_shell)
    shell = int(np.flatnonzero(np.bincount(shells) >= 3)[0])
    members = np.flatnonzero(shells == shell)
    chain = aos._contraction_normalization_chain_jnp()

    def unit(field, values):
        return np.asarray(aos.replace(radial=rad.replace(**{field: values}))._unit_norm_contractions_jnp())

    for field, index in (("exponents", members[1]), ("coefficients", members[2])):
        values = np.array(getattr(rad, field), dtype=np.float64)
        step = np.zeros_like(values)
        step[index] = 1.0e-4 * abs(float(values[index]))
        central = (unit(field, values + step) - unit(field, values - step)) / (2.0 * step[index])
        direction = step / step[index]
        zero = np.zeros_like(values)
        tangent = (direction, zero) if field == "exponents" else (zero, direction)
        _, analytic = aos._normalized_radial_tangent(*tangent, chain)
        np.testing.assert_allclose(analytic, central, atol=atol, rtol=rtol, err_msg=field)


@pytest.mark.light
def test_canonical_form_keeps_the_ao_leaf_unless_a_contraction_changes():
    """After an MO step the AO leaf is the same object; after a contraction step it is a new, canonical one."""
    _, _, _, _, sd, _ = read_trexio_file(str(TREXIO_DIR / "N_ae_ccpvdz_cart.h5"), store_tuple=True)
    wf = Wavefunction_data(geminal_data=sd).canonicalized()
    aos = wf.geminal_data.orb_data_up_spin.aos_data
    assert wf.canonicalized().geminal_data.orb_data_up_spin.aos_data is aos
    flags = dict(opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, opt_JDTN_u_param=False)
    flags.update(opt_JDTN_chi_param=False, opt_JDTN_f_param=False)
    rng = np.random.default_rng(3)

    def step(**opt):
        blocks = wf.get_variational_blocks(state_token=("canonical-identity", 0), **flags, **opt)
        delta = 1.0e-2 * rng.normal(size=sum(b.size for b in blocks))
        return wf.apply_block_updates(blocks, delta, learning_rate=1.0).geminal_data.orb_data_up_spin.aos_data

    assert step(opt_geminal=True) is aos
    moved = step(opt_geminal=False, opt_lambda_basis_coeff=True)
    assert moved is not aos
    np.testing.assert_allclose(moved.radial.shell_norms_squared(), 1.0, atol=ATOL_PYTHON_FP64_LOOSE, rtol=RTOL_PYTHON_FP64_ZERO)
    with pytest.raises(TypeError, match="host-side"):
        jax.jit(lambda c: aos.radial.replace(coefficients=c).normalized().coefficients)(jnp.asarray(aos.radial.coefficients))
