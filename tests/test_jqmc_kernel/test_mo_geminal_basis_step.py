"""AO-basis steps on SD geminals: re-expression in the updated overlap; AGPn basis and MO optimization are refused."""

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

import jax
import numpy as np
import pytest

from jqmc._precision import get_tolerance
from jqmc._setting import OPT_STEP_AVERAGE_MIN_MO_ROW_COHERENCE
from jqmc.atomic_orbital import compute_overlap_matrix
from jqmc.determinant import SD_data, compute_geminal_all_elements, to_AGPn
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]

TREXIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "trexio_example_files")
NUM_CONFIGURATIONS = 8
BASIS_STEP = 1.0e-2


def _load(name):
    structure, _, _, _, geminal, _ = read_trexio_file(trexio_file=os.path.join(TREXIO_DIR, name), store_tuple=True)
    return structure, geminal


def _rotated_rohf(geminal):
    """Time-reversal open-shell SD (5 up / 2 dn) whose occupied rows are mixed, so paired and unpaired rows share symmetry."""
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))
    rows = q @ np.asarray(geminal.orb_data_up_spin.mo_coefficients)
    mos = geminal.orb_data_up_spin.replace(mo_coefficients=np.ascontiguousarray(rows))
    return SD_data.build(num_electron_up=5, num_electron_dn=2, mos_up=mos, time_reversal=True)


def _sd_case(case):
    if case == "h2-closed-shell":
        return _load("H2_ae_ccpvdz_cart.h5")
    if case == "n-independent-spin":
        return _load("N_ae_ccpvdz_cart.h5")
    if case == "n-time-reversal-open-shell":
        structure, geminal = _load("N_ae_ccpvdz_cart.h5")
        return structure, _rotated_rohf(geminal)
    if case == "h4-twist-complex":
        return _load("H4_pbc_ae_k025_cart.h5")
    raise ValueError(case)


SD_CASES = ["h2-closed-shell", "n-independent-spin", "n-time-reversal-open-shell", "h4-twist-complex"]


def _blocks(geminal, **flags):
    wf = Wavefunction_data(jastrow_data=Jastrow_data(), geminal_data=geminal)
    return wf, wf.get_variational_blocks(
        state_token=("basis-step", 0), opt_J1_param=False, opt_J2_param=False, opt_J3_param=False, **flags
    )


def _storage_delta(block, rng):
    """A random storage step; the halves of a time-reversal basis block move together, as its linear tie maps them."""
    values = np.asarray(block.values)
    if block.name not in ("lambda_basis_exp", "lambda_basis_coeff"):
        delta = BASIS_STEP * rng.normal(size=values.size)
        if np.iscomplexobj(values):
            delta = delta + 1j * BASIS_STEP * rng.normal(size=values.size)
        return delta.astype(values.dtype)
    z = rng.normal(size=values.size)
    if block.tangent_spec.kind == "linear_tie":
        z[values.size // 2 :] = z[: values.size // 2]
    scale = values if block.name == "lambda_basis_exp" else np.abs(values)
    return BASIS_STEP * scale * z


def _basis_step(geminal, seed=0):
    """One lambda_basis_exp + lambda_basis_coeff step through Wavefunction_data.apply_block_updates."""
    wf, blocks = _blocks(geminal, opt_geminal=False, opt_lambda_basis_exp=True, opt_lambda_basis_coeff=True)
    rng = np.random.default_rng(seed)
    thetas = np.concatenate([_storage_delta(block, rng) for block in blocks])
    return wf.apply_block_updates(blocks, thetas, learning_rate=1.0).geminal_data


def _with_coefficients(geminal, reference):
    """``geminal``'s AO basis with ``reference``'s MO coefficients (the fixed-C wavefunction of the step)."""
    return reference.replace(
        orb_data_up_spin=reference.orb_data_up_spin.replace(aos_data=geminal.orb_data_up_spin.aos_data),
        orb_data_dn_spin=reference.orb_data_dn_spin.replace(aos_data=geminal.orb_data_dn_spin.aos_data),
    )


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
                scale=0.8, size=(geminal.num_electron_up, 3)
            )
            dn = positions[rng.integers(len(positions), size=geminal.num_electron_dn)] + rng.normal(
                scale=0.8, size=(geminal.num_electron_dn, 3)
            )
        out.append((up, dn))
    return out


def _geminal_matrices(geminal, configurations):
    return [np.asarray(compute_geminal_all_elements(geminal, up, dn)) for up, dn in configurations]


def _assert_rows_orthonormal(geminal):
    atol, rtol = get_tolerance("det_eval", "strict")
    for orb in (geminal.orb_data_up_spin, geminal.orb_data_dn_spin):
        rows = np.asarray(orb.mo_coefficients)
        if rows.shape[0] == 0:
            continue
        overlap = np.asarray(compute_overlap_matrix(orb.aos_data))
        np.testing.assert_allclose(rows.conj() @ overlap @ rows.T, np.eye(rows.shape[0]), atol=atol, rtol=rtol)


def _assert_basis_moved_and_shared(before, after):
    for name in ("ao_exponents_up", "ao_coefficients_up"):
        assert not np.array_equal(np.asarray(getattr(before, name)), np.asarray(getattr(after, name))), f"{name} did not move"
    if after.time_reversal:
        np.testing.assert_array_equal(np.asarray(after.ao_exponents_up), np.asarray(after.ao_exponents_dn))
        np.testing.assert_array_equal(np.asarray(after.ao_coefficients_up), np.asarray(after.ao_coefficients_dn))


def _min_row_coherence(before, after):
    coherence = []
    for spin in ("orb_data_up_spin", "orb_data_dn_spin"):
        old = np.asarray(getattr(before, spin).mo_coefficients)
        new = np.asarray(getattr(after, spin).mo_coefficients)
        if old.shape[0]:
            coherence.append(np.linalg.norm(old + new, axis=1) / (np.linalg.norm(old, axis=1) + np.linalg.norm(new, axis=1)))
    return float(np.min(np.concatenate(coherence)))


@pytest.mark.light
@pytest.mark.parametrize("case", SD_CASES, ids=SD_CASES)
def test_sd_basis_step_reorthonormalizes_and_keeps_the_determinant_up_to_a_constant(case):
    """An SD basis step moves the basis, makes the rows orthonormal in the new overlap, and only rescales the determinant."""
    structure, geminal = _sd_case(case)
    stepped = _basis_step(geminal)
    _assert_basis_moved_and_shared(geminal, stepped)
    _assert_rows_orthonormal(stepped)
    fixed_c = _with_coefficients(stepped, geminal)
    configurations = _configurations(structure, geminal)
    ratios = np.array(
        [
            np.linalg.det(new) / np.linalg.det(old)
            for new, old in zip(
                _geminal_matrices(stepped, configurations), _geminal_matrices(fixed_c, configurations), strict=True
            )
        ]
    )
    atol, rtol = get_tolerance("det_eval", "strict")
    np.testing.assert_allclose(ratios, np.full_like(ratios, ratios[0]), atol=atol, rtol=rtol)
    assert _min_row_coherence(geminal, stepped) >= OPT_STEP_AVERAGE_MIN_MO_ROW_COHERENCE


@pytest.mark.light
def test_joint_mo_and_basis_step_ends_orthonormal_in_the_new_overlap():
    """SD MO blocks (retracted in the overlap of the derivatives) precede the basis blocks, so one joint step ends S'-orthonormal."""
    _, geminal = _load("H2_ae_ccpvdz_cart.h5")
    wf, blocks = _blocks(geminal, opt_geminal=True, opt_lambda_basis_exp=True, opt_lambda_basis_coeff=True)
    names = [block.name for block in blocks]
    assert names.index("mo_coefficients_up") < names.index("lambda_basis_exp")
    rng = np.random.default_rng(3)
    thetas = np.concatenate([_storage_delta(block, rng) for block in blocks])
    stepped = wf.apply_block_updates(blocks, thetas, learning_rate=1.0).geminal_data
    _assert_basis_moved_and_shared(geminal, stepped)
    _assert_rows_orthonormal(stepped)


def _hamiltonian(geminal):
    structure, _, _, _, _, coulomb = read_trexio_file(
        trexio_file=os.path.join(TREXIO_DIR, "H2_ae_ccpvdz_cart.h5"), store_tuple=True
    )
    jastrow = Jastrow_data(jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(jastrow_2b_param=0.5))
    return Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal),
    )


def _mcmc(geminal):
    from jqmc.jqmc_mcmc import MCMC

    return MCMC(
        hamiltonian_data=_hamiltonian(geminal),
        Dt=2.0,
        mcmc_seed=7,
        num_walkers=4,
        comput_position_deriv=False,
        comput_log_WF_param_deriv=True,
        comput_e_L_param_deriv=False,
        epsilon_AS=1e-6,
    )


_RUN = dict(num_mcmc_steps=40, num_opt_steps=2, num_mcmc_warmup_steps=0, num_mcmc_bin_blocks=1)
_SR = {"method": "sr", "delta": 2e-3, "epsilon": 1e-3, "cg_flag": True}


@pytest.mark.light
def test_run_optimize_optimizes_the_basis_of_an_sd_geminal():
    """run_optimize with opt_geminal and both basis flags moves the basis of an SD and keeps its rows S'-orthonormal."""
    _, sd = _load("H2_ae_ccpvdz_cart.h5")
    mcmc = _mcmc(sd)
    mcmc.run_optimize(
        **_RUN,
        opt_J1_param=False,
        opt_J2_param=True,
        opt_J3_param=False,
        opt_geminal=True,
        opt_lambda_basis_exp=True,
        opt_lambda_basis_coeff=True,
        optimizer_kwargs=_SR,
    )
    optimized = mcmc.hamiltonian_data.wavefunction_data.geminal_data
    assert type(optimized).__name__ == "SD_data"
    _assert_basis_moved_and_shared(sd, optimized)
    _assert_rows_orthonormal(optimized)


REJECTED_CASES = [
    "AGPn_data-opt_lambda_basis_exp",
    "AGPn_data-opt_lambda_basis_coeff",
    "AGP_data-fix_geminal_rank-opt_lambda_basis_exp",
]


@pytest.mark.light
@pytest.mark.parametrize("case", REJECTED_CASES, ids=REJECTED_CASES)
def test_basis_optimization_of_an_agpn_geminal_is_rejected_before_sampling(case):
    """An AGPn geminal, or an AGP that fix_geminal_rank converts to AGPn, refuses basis optimization before any step."""
    _, sd = _load("H2_ae_ccpvdz_cart.h5")
    converted = case.startswith("AGP_data-fix_geminal_rank")
    mcmc = _mcmc(sd.to_AGP() if converted else to_AGPn(sd))
    hamiltonian = mcmc.hamiltonian_data
    flag = case.rsplit("-", 1)[1]
    with pytest.raises(ValueError, match=r"opt_lambda_basis_exp / opt_lambda_basis_coeff .* AGPn_data"):
        mcmc.run_optimize(
            **_RUN,
            opt_J1_param=False,
            opt_J2_param=False,
            opt_J3_param=False,
            opt_geminal=converted,
            fix_geminal_rank=1 if converted else None,
            optimizer_kwargs=_SR,
            **{flag: True},
        )
    assert mcmc._MCMC__mcmc_counter == 0, "no step was sampled"
    assert mcmc.hamiltonian_data is hamiltonian


GEMINAL_CASES = ["AGPn_data", "AGP_data-fix_geminal_rank", "SD_data", "AGP_data", "AGPn_data-jastrow-only"]


@pytest.mark.light
@pytest.mark.parametrize("case", GEMINAL_CASES, ids=GEMINAL_CASES)
def test_geminal_optimization_of_an_agpn_geminal_is_rejected_before_sampling(case):
    """opt_geminal refuses an AGPn, or an AGP that fix_geminal_rank converts to AGPn, before any step.

    SD and AGP geminals still take geminal steps, and the Jastrow of an AGPn
    wave function is still optimized with opt_geminal false (issue #1425).
    """
    _, sd = _load("H2_ae_ccpvdz_cart.h5")
    geminal = to_AGPn(sd) if case.startswith("AGPn_data") else sd if case == "SD_data" else sd.to_AGP()
    mcmc = _mcmc(geminal)
    hamiltonian = mcmc.hamiltonian_data
    jastrow_only = case == "AGPn_data-jastrow-only"
    run = dict(
        **_RUN,
        opt_J1_param=False,
        opt_J2_param=jastrow_only,
        opt_J3_param=False,
        opt_geminal=not jastrow_only,
        fix_geminal_rank=1 if case == "AGP_data-fix_geminal_rank" else None,
        optimizer_kwargs=_SR,
    )
    if case in ("AGPn_data", "AGP_data-fix_geminal_rank"):
        with pytest.raises(
            ValueError,
            match=r"opt_geminal is refused for an (AGPn_data geminal|AGP_data geminal that fix_geminal_rank converts)",
        ):
            mcmc.run_optimize(**run)
        assert mcmc._MCMC__mcmc_counter == 0, "no step was sampled"
        assert mcmc.hamiltonian_data is hamiltonian
        return
    mcmc.run_optimize(**run)
    optimized = mcmc.hamiltonian_data.wavefunction_data
    if jastrow_only:
        assert optimized.geminal_data is geminal
        j2_before = hamiltonian.wavefunction_data.jastrow_data.jastrow_two_body_data.jastrow_2b_param
        assert optimized.jastrow_data.jastrow_two_body_data.jastrow_2b_param != j2_before
        return
    assert type(optimized.geminal_data).__name__ == case
    before = _blocks(geminal, opt_geminal=True)[1]
    after = _blocks(optimized.geminal_data, opt_geminal=True)[1]
    assert [block.name for block in after] == [block.name for block in before]
    assert any(not np.array_equal(np.asarray(a.values), np.asarray(b.values)) for a, b in zip(after, before, strict=True))


@pytest.mark.light
@pytest.mark.parametrize("flag", ["opt_lambda_basis_exp", "opt_lambda_basis_coeff"])
def test_agpn_block_update_refuses_a_basis_block(flag):
    """A lambda_basis_* block applied directly to an AGPn geminal raises instead of being dropped."""
    _, sd = _load("H2_ae_ccpvdz_cart.h5")
    wf, blocks = _blocks(to_AGPn(sd), opt_geminal=False, **{flag: True})
    thetas = np.concatenate([_storage_delta(block, np.random.default_rng(0)) for block in blocks])
    with pytest.raises(NotImplementedError, match=r"lambda_basis_.*AGPn_data"):
        wf.apply_block_updates(blocks, thetas, learning_rate=1.0)


def _composite_sd(kind):
    """Li Gamma QE orbitals projected on windowed pGTO + PW (or + B-spline): a time-reversal SD on a composite AO leaf."""
    from jqmc.pw_pgto_projection import project_pw_to_mixed, project_pw_to_pgto_spline
    from jqmc.qe_to_jqmc import build_wavefunction_from_projection
    from jqmc.qe_wrapper import load_qe_reference
    from jqmc.upf_wrapper import UPFExponentInit
    from tests._test_data_cache import qe_example_files_root
    from tests.test_jqmc_kernel._grad_fidelity_harness import _QE_PGTO_ALPHA_WINDOW, _QE_PW_G_CUT_FRACTION, _window_shells

    save = os.path.join(qe_example_files_root(), "Li_gamma", "out", "li.save")
    reference = load_qe_reference(save)
    g_max = float(np.sqrt(2.0 * reference.ecutwfc))
    exponents = UPFExponentInit({"li": os.path.join(save, "Li.ccECP.upf")}, g_target=g_max)
    shells = _window_shells([exponents.shells_for_element(label) for label in reference.atom_labels], *_QE_PGTO_ALPHA_WINDOW)
    if kind == "pgto+pw":
        projection = project_pw_to_mixed(reference, shells, g_cut=_QE_PW_G_CUT_FRACTION * g_max, drop_diffuse=False)
    else:
        projection = project_pw_to_pgto_spline(reference, shells, mesh_factor=0.5, order=5)
    _, _, geminal = build_wavefunction_from_projection(reference, projection, kind=kind)
    return geminal


@pytest.mark.light
@pytest.mark.parametrize("kind", ["pgto+pw", "pgto+bspline"])
def test_composite_sd_basis_step_moves_only_the_gaussian_child_and_reorthonormalizes(kind):
    """On a composite AO leaf only the Gaussian child moves, and the rows are orthonormal in the full overlap (cross blocks included)."""
    geminal = _composite_sd(kind)
    assert isinstance(geminal, SD_data) and geminal.time_reversal
    stepped = _basis_step(geminal)
    before, after = geminal.orb_data_up_spin.aos_data.children, stepped.orb_data_up_spin.aos_data.children
    assert [type(child).__name__ for child in after] == [type(child).__name__ for child in before]
    for old, new in zip(before, after, strict=True):
        old_leaves, new_leaves = jax.tree_util.tree_leaves(old), jax.tree_util.tree_leaves(new)
        unchanged = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(old_leaves, new_leaves, strict=True))
        assert unchanged != hasattr(old, "radial"), f"{type(old).__name__}: only the Gaussian child may move"
    _assert_rows_orthonormal(stepped)
