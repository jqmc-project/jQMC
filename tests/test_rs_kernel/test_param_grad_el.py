"""Layer-1 equivalence: d(e_L)/dc = d(T)/dc (Rust) vs jax.grad(compute_kinetic_energy)
-- the production `_auto` oracle. Covers geminal lambda / mo_coefficients (jnone +
withJ), Jastrow J1/J2 param, J3 j_matrix. Real /
Gamma, molecular (CART + SPHE).

Hamiltonians come from the committed-fixture builders
(``tests.test_rs_kernel._rs_fixtures.rs_ham``), J3 rows are selected by an explicit
``is_j3`` parametrize flag, and tolerances come from the dedicated XLA--Rust
consistency helper.

Local pattern extensions (not yet named in the committed ``_rs_fixtures._PATTERNS``
registry) are built directly via ``_build_ham_for_cell`` -- the SAME shared builder
``rs_ham`` wraps, imported read-only from ``_generated_matrix_base``
-- covering: dense-AO-AGP + ECP + sphe (well-conditioned by AO family alone, see
``_agp_dense_constructible``), dense-AO-AGP + active J3 on cart AE (a plain
``with_jastrow=True`` AGP build), and SD/AGP + ECP + sphe + active J3/DTN (J3 kind
is AO-family-keyed -- ``sphe_gto`` resolves to the same ``"pgto"`` leaf as
``cart_gto``; DTN only needs ``structure_data``, so it's AO-family independent).
All three were verified buildable before use (see the sibling files'
docstrings for the same rationale).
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

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jqmc_rs  # noqa: E402

from jqmc._precision import get_tolerance_min, is_mixed_precision_enabled
from jqmc._precision import get_tolerance_xla_rust_consistency as _backend_consistency_tolerance
from jqmc._setting import RTOL_RS_ECP_PARAMETER_SM_REBUILD
from jqmc.derivatives.kinetic import grad_T_wrt_mo_withJ  # noqa: E402
from jqmc.determinant import compute_geminal_all_elements  # noqa: E402
from jqmc.wavefunction import Wavefunction_data  # noqa: E402
from jqmc.wavefunction import compute_kinetic_energy as CK

get_tolerance_xla_rust_consistency = partial(_backend_consistency_tolerance, level="medium")

from tests._ecp_high_l import assert_fixture_has_live_high_l_channel
from tests._ecp_min_image_reference import min_image_distances
from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell
from tests.test_rs_kernel._rs_fixtures import draw_well_conditioned_cfg, rs_ham

# Every rs test declares its cost tier (light/heavy, per test) and CWD policy
# (with_chdir here -- autouse _isolate_cwd chdirs into a per-test tmp_path for
# xdist safety; committed fixtures load via absolute paths so cwd is irrelevant).
pytestmark = pytest.mark.with_chdir

_LOCAL_PATTERNS = {
    "mol_ecp_sphe_agp_jnone": ("water_ccecp_ccpvqz.h5", False, None, "AGP"),
    "mol_ecp_sphe_agp_j123": ("water_ccecp_ccpvqz.h5", True, {"j3": "pgto"}, "AGP"),
    "mol_cart_agp_j12": ("H2_ae_ccpvdz_cart.h5", True, None, "AGP"),
    "mol_cl2_ecp_cart_j3dtn": ("Cl2_ecp_ccpvtz_cart.h5", True, {"j3": "cart_gto"}, "SD"),
    "mol_ecp_sphe_j123": ("water_ccecp_ccpvqz.h5", True, {"j3": "pgto"}, "SD"),
    "mol_ecp_sphe_jdtn": ("water_ccecp_ccpvqz.h5", True, {"dtn": True}, "SD"),
    # Periodic real-Gamma AGPn (natural-orbital diagonal form) for the lambda_diag map.
    "pbc_agpn_sphepgto": ("lithium.h5", False, None, "AGPn"),
    "mol_ecp_sphe_j3dtn": ("water_ccecp_ccpvqz.h5", True, {"j3": "sphe_gto", "dtn": True}, "SD"),
    "pbc_gamma_sphepgto_j3dtn": ("lithium.h5", True, {"j3": "pgto", "dtn": True}, "SD"),
    "twist_agp_jnone": ("lithium_k025.h5", False, None, "AGP"),
}


def _ham(pattern):
    if pattern in _LOCAL_PATTERNS:
        return _build_ham_for_cell(*_LOCAL_PATTERNS[pattern])
    return rs_ham(pattern)


def _config(ham, seed=1):
    gem = ham.wavefunction_data.geminal_data
    nu, nd = int(gem.num_electron_up), int(gem.num_electron_dn)
    R = np.asarray(ham.structure_data.positions, dtype=np.float64)
    rng = np.random.default_rng(seed)
    r_up = R[np.arange(nu) % len(R)] + rng.normal(scale=1.0, size=(nu, 3))
    r_dn = R[np.arange(nd) % len(R)] + rng.normal(scale=1.0, size=(nd, 3))
    return r_up, r_dn


def _close(a, b, atol, rtol):
    """PER-ELEMENT parity check; raises with the offending indices.

    A GLOBAL max-norm check -- ``max|a-b| <= atol or max|a-b| <= rtol * max|b|`` -- would
    set the tolerance band of every element by the LARGEST element of the reference, so a
    small component carrying a 100% relative error would pass as long as some other
    component is orders of magnitude bigger.

    This delegates to ``np.testing.assert_allclose``: each element is judged against ITS
    OWN magnitude (``|a-b| <= atol + rtol*|b|``), a shape mismatch fails, NaN on either
    side fails (the suite-wide tests/_nan_guard.py guard removes the ``equal_nan=True`` default),
    and the failure report names the mismatching indices instead of one global number.
    Returns True so the existing ``assert _close(...)`` call sites keep their context
    message; a violation raises from inside.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0 and b.size == 0:
        return True
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)
    return True


def _rand_j3(ham, seed=7):
    """Inject a numpy (non-zero) j_matrix; committed j123 fixtures ship zeros."""
    wf = ham.wavefunction_data
    j3 = wf.jastrow_data.jastrow_three_body_data
    n = np.asarray(j3.j_matrix).shape[0]
    jm = np.random.default_rng(seed).normal(scale=0.2, size=(n, n + 1))
    # Production invariant: the J3 coupling block is symmetric (bosonic Jastrow);
    # Jastrow_three_body_data.sanity_check RAISES otherwise, and several jqmc
    # streaming/ratio kernels exploit it (j3_mat.T @ x == j3_mat @ x). A .replace()
    # bypasses sanity_check, so symmetrize here or we test an invalid regime.
    jm[:, :-1] = 0.5 * (jm[:, :-1] + jm[:, :-1].T)
    jd = wf.jastrow_data.replace(jastrow_three_body_data=j3.replace(j_matrix=jm))
    return jd


_KINETIC_ZONES = ("ao_eval", "mo_eval", "mo_grad", "mo_lap", "det_grad_lap", "wf_kinetic", "jastrow_grad_lap")


@pytest.mark.light
@pytest.mark.parametrize(
    "pattern,is_j3",
    [
        ("mol_cart_agp_jnone", False),
        ("mol_ecp_sphe_agp_jnone", False),
        ("mol_cart_agp_j12", False),
        ("mol_ecp_sphe_agp_j123", True),
    ],
)
def test_grad_el_lambda(pattern, is_j3):
    """Grad el lambda."""
    ham = _ham(pattern)
    jd = _rand_j3(ham) if is_j3 else ham.wavefunction_data.jastrow_data
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    ana = jqmc_rs.grad_eL_wrt_lambda(gem, jd, ru, rd)
    ref = jax.grad(lambda g: CK(Wavefunction_data(jastrow_data=jd, geminal_data=g), ru, rd))(gem).lambda_matrix
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(ana), np.asarray(ref)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0


@pytest.mark.light
@pytest.mark.parametrize(
    "pattern,is_j3",
    [
        ("mol_cart_sd_jnone", False),
        ("mol_ecp_sphe_jnone", False),
        ("mol_cart_sd_j12", False),
        ("mol_ecp_sphe_j123", True),
    ],
)
def test_grad_el_mo(pattern, is_j3):
    """Grad el MO."""
    ham = _ham(pattern)
    jd = _rand_j3(ham) if is_j3 else ham.wavefunction_data.jastrow_data
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    au, ad = jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd)
    g = jax.grad(lambda G: CK(Wavefunction_data(jastrow_data=jd, geminal_data=G), ru, rd))(gem)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(au), np.asarray(g.orb_data_up_spin.mo_coefficients)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    comparison_actual_2, comparison_reference_2 = np.asarray(ad), np.asarray(g.orb_data_dn_spin.mo_coefficients)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.light
def test_grad_el_mo_consumes_supplied_geminal_inverse():
    """The optional inverse is data, not a signature-only production argument."""
    ham = _ham("mol_cart_sd_jdtn")
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    # A fixed point with cond(G) ~= 1.4e7 would let the deliberately perturbed
    # inverse amplify backend rounding instead of testing whether the supplied
    # inverse was consumed.  Acceptance depends only on XLA G.
    ru, rd = draw_well_conditioned_cfg(ham, seed=13, scale=1.0, cond_max=700.0)
    g = np.asarray(compute_geminal_all_elements(gem, jnp.asarray(ru), jnp.asarray(rd)))
    supplied = np.linalg.inv(g)
    supplied[0, 0] += 0.01

    fresh = tuple(np.asarray(x) for x in jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd))
    native = tuple(np.asarray(x) for x in jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd, supplied))
    reference = tuple(
        np.asarray(x)
        for x in grad_T_wrt_mo_withJ(
            gem,
            jd,
            jnp.asarray(ru),
            jnp.asarray(rd),
            geminal_inv=jnp.asarray(supplied),
        )
    )
    assert any(not np.array_equal(with_inv, without_inv) for with_inv, without_inv in zip(native, fresh, strict=True))
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    for spin, with_inv, expected in zip(("up", "dn"), native, reference, strict=True):
        np.testing.assert_allclose(
            with_inv,
            expected,
            atol=atol,
            rtol=rtol,
            err_msg=f"supplied geminal inverse was not consumed on the {spin} MO block",
        )


@pytest.mark.light
@pytest.mark.parametrize("pattern", ["mol_cart_agpn_jnone", "pbc_agpn_sphepgto"])
def test_grad_el_lambda_diag(pattern):
    """AGPn dE_L on the natural-orbital leaves: ``grad_eL_wrt_lambda_diag`` (paired-block
    diagonal + unpaired columns of the dense-``lambda`` kinetic gradient) equals
    ``jax.grad(compute_kinetic_energy)`` on ``lambda_diag`` / ``lambda_unpaired``."""
    ham = _ham(pattern)
    jd = ham.wavefunction_data.jastrow_data
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    d, u = jqmc_rs.grad_eL_wrt_lambda_diag(gem, jd, ru, rd)
    g = jax.grad(lambda G: CK(Wavefunction_data(jastrow_data=jd, geminal_data=G), ru, rd))(gem)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(d), np.asarray(g.lambda_diag)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    if np.asarray(gem.lambda_unpaired).size:
        comparison_actual_2, comparison_reference_2 = np.asarray(u), np.asarray(g.lambda_unpaired)
        if comparison_actual_2.size or comparison_reference_2.size:
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.light
def test_grad_el_lambda_diag_non_full_rank_does_not_take_structural_zero_branch():
    """A virtual-occupation AGPn must execute the reverse pass, not return zero."""
    from jqmc.determinant import AGPn_data, _smetric_polar_retract
    from jqmc.molecular_orbital import MOs_data

    ham = _ham("mol_h2_cart_sd_jnone")
    sd = ham.wavefunction_data.geminal_data
    occupied = np.asarray(sd.orb_data_up_spin.mo_coefficients)
    for basis_row in np.eye(occupied.shape[1]):
        seed = np.vstack([occupied, basis_row])
        if np.linalg.matrix_rank(seed) == seed.shape[0]:
            break
    else:
        raise AssertionError("could not construct a linearly independent virtual test orbital")
    coefficients = _smetric_polar_retract(seed, sd.orb_data_up_spin.aos_data)
    mos_up = MOs_data(
        num_mo=coefficients.shape[0],
        aos_data=sd.orb_data_up_spin.aos_data,
        mo_coefficients=np.ascontiguousarray(coefficients),
    )
    gem = AGPn_data.build(
        num_electron_up=int(sd.num_electron_up),
        num_electron_dn=int(sd.num_electron_dn),
        mos_up=mos_up,
        time_reversal=True,
    )
    jd = ham.wavefunction_data.jastrow_data
    ru, rd = _config(ham)
    assert gem.lambda_unpaired.size == 0
    assert gem.orb_num_up > len(ru) and gem.orb_num_dn > len(rd)

    diag_native, unpaired_native = jqmc_rs.grad_eL_wrt_lambda_diag(gem, jd, ru, rd)
    grad_ref = jax.grad(lambda value: CK(Wavefunction_data(jastrow_data=jd, geminal_data=value), ru, rd))(gem)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    assert np.any(np.abs(np.asarray(diag_native)) > atol), "false-predicate branch returned the structural zero"
    comparison_actual_1, comparison_reference_1 = np.asarray(diag_native), np.asarray(grad_ref.lambda_diag)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    assert np.asarray(unpaired_native).size == 0


@pytest.mark.light
@pytest.mark.parametrize("pattern", ["pw_gamma_jnone", "pbc_composite_jnone", "pgto_bspline_gamma_jnone"])
def test_grad_el_mo_pw_composite(pattern):
    """SD dE_L (= dT/dC) on the mo_coefficients for the real-Gamma pure plane-wave,
    pGTO(+)PW and pGTO(+)B-spline composite leaves: ``grad_eL_wrt_mo_coeff`` contracts the
    FULL AO stack (the gto block and the PW or B-spline child in the composite's basis
    order) via ``aos_stack_value_grad_lap``, matching ``jax.grad(compute_kinetic_energy)``
    with a fresh inverse, and the XLA kinetic reverse pass given the same supplied inverse
    of the XLA geminal at a well-conditioned configuration."""
    ham = _ham(pattern)
    jd = ham.wavefunction_data.jastrow_data
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    au, ad = jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd)
    g = jax.grad(lambda G: CK(Wavefunction_data(jastrow_data=jd, geminal_data=G), ru, rd))(gem)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(au), np.asarray(g.orb_data_up_spin.mo_coefficients)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    comparison_actual_2, comparison_reference_2 = np.asarray(ad), np.asarray(g.orb_data_dn_spin.mo_coefficients)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0

    ru, rd = draw_well_conditioned_cfg(ham, seed=1)
    supplied = np.linalg.inv(np.asarray(compute_geminal_all_elements(gem, jnp.asarray(ru), jnp.asarray(rd))))
    su, sd = jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd, supplied)
    ref_u, ref_d = grad_T_wrt_mo_withJ(gem, jd, jnp.asarray(ru), jnp.asarray(rd), geminal_inv=jnp.asarray(supplied))
    comparison_actual_3, comparison_reference_3 = np.asarray(su), np.asarray(ref_u)
    assert comparison_reference_3.size > 0
    np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
    comparison_actual_4, comparison_reference_4 = np.asarray(sd), np.asarray(ref_d)
    assert comparison_reference_4.size > 0
    np.testing.assert_allclose(comparison_actual_4, comparison_reference_4, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("pattern", ["mol_cart_sd_j12", "mol_ecp_sphe_j12"])
def test_grad_el_jastrow_12(pattern):
    """Grad el jastrow 12."""
    ham = _ham(pattern)
    jd = ham.wavefunction_data.jastrow_data
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    a1 = jqmc_rs.grad_eL_wrt_jastrow_1b_param(gem, jd, ru, rd)
    r1 = jax.grad(lambda d: CK(Wavefunction_data(jastrow_data=d, geminal_data=gem), ru, rd))(
        jd
    ).jastrow_one_body_data.jastrow_1b_param
    comparison_actual_1, comparison_reference_1 = np.asarray(a1), np.asarray(r1)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    a2 = jqmc_rs.grad_eL_wrt_jastrow_2b_param(gem, jd, ru, rd)
    r2 = jax.grad(lambda d: CK(Wavefunction_data(jastrow_data=d, geminal_data=gem), ru, rd))(
        jd
    ).jastrow_two_body_data.jastrow_2b_param
    comparison_actual_2, comparison_reference_2 = np.asarray(a2), np.asarray(r2)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.light
@pytest.mark.parametrize("pattern", ["mol_cart_sd_j123", "mol_ecp_sphe_j123"])
def test_grad_el_j3(pattern):
    """Grad el j3."""
    ham = _ham(pattern)
    jd = _rand_j3(ham)
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    ana = jqmc_rs.grad_eL_wrt_jastrow_3b_jmatrix(gem, jd, ru, rd)
    ref = jax.grad(lambda d: CK(Wavefunction_data(jastrow_data=d, geminal_data=gem), ru, rd))(
        jd
    ).jastrow_three_body_data.j_matrix
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(ana), np.asarray(ref)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0


# ---- ECP non-local parameter gradient (d(V_ecp)/dc; completes d(e_L)/dc for ECP) ----


def _one_move_mesh():
    from jqmc.coulomb_potential import icosahedron_sym_mesh_Nv12

    w = np.array(icosahedron_sym_mesh_Nv12.weights, float)
    gp = np.array(icosahedron_sym_mesh_Nv12.grid_points, float)  # RT = eye
    return w, gp


_ECP_ZONES = ("coulomb", "ao_eval", "mo_eval", "det_eval", "jastrow_eval")


@pytest.mark.light
def test_grad_ecp_lambda():
    """Grad ECP lambda."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    ham = _ham("mol_ecp_sphe_agp_jnone")
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    w, gp = _one_move_mesh()
    RT = np.eye(3)
    ru, rd = _config(ham)
    ana = jqmc_rs.grad_eL_ecp_wrt_lambda(gem, jd, cd, ru, rd, w, gp)
    ref = jax.grad(
        lambda lam: compute_ecp_non_local_parts_nearest_neighbors(
            cd, Wavefunction_data(jastrow_data=jd, geminal_data=gem.replace(lambda_matrix=lam)), ru, rd, RT
        )[3]
    )(np.asarray(gem.lambda_matrix))
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(ana), np.asarray(ref)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0


@pytest.mark.light
def test_grad_ecp_mo():
    """Grad ECP MO."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    ham = _ham("mol_ecp_sphe_jnone")
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    w, gp = _one_move_mesh()
    RT = np.eye(3)
    ru, rd = _config(ham)
    au, ad = jqmc_rs.grad_eL_ecp_wrt_mo_coeff(gem, jd, cd, ru, rd, w, gp)

    def fwd(Cu, Cd):
        ou = gem.orb_data_up_spin.replace(mo_coefficients=Cu)
        od = gem.orb_data_dn_spin.replace(mo_coefficients=Cd)
        g2 = gem.replace(orb_data_up_spin=ou, orb_data_dn_spin=od)
        return compute_ecp_non_local_parts_nearest_neighbors(
            cd, Wavefunction_data(jastrow_data=jd, geminal_data=g2), ru, rd, RT
        )[3]

    ru_, rd_ = jax.grad(fwd, argnums=(0, 1))(
        np.asarray(gem.orb_data_up_spin.mo_coefficients), np.asarray(gem.orb_data_dn_spin.mo_coefficients)
    )
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(au), np.asarray(ru_)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    comparison_actual_2, comparison_reference_2 = np.asarray(ad), np.asarray(rd_)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0


# ---- SM-incremental O_k reduce: node candidates and the rebuild kernel ----
# The ECP-nl mo/lambda O_k reduce (``grad_ecp_{mo,lambda}``) folds each mesh candidate
# into a rank-1 Sherman-Morrison increment off the SINGLE base ``G^{-1}``, weighted by the
# ratio-free mesh weight (the det ratio ``d`` cancels the SM denominator), so a candidate
# on a node of the moved geminal (``d -> 0``) contributes its finite limit. A node
# candidate is built inside the conditioning bound: the base configuration is drawn
# with ``cond(G) < geminal_cond_max()``, then up electron 1 is placed on mesh point 3 of
# up electron 0 (plus ``delta``), so moving electron 0 there duplicates a geminal row.
# The reference is the XLA jax.grad of ``compute_ecp_non_local_parts_nearest_neighbors``.


# ``jqmc_rs.route_predicate_counters()`` indices of ``param_grad_ecp::sm_ratio_ok``
# mesh candidates that took the SM increment, and those
# whose ``sm_ratio_ok`` declined to the fresh per-point rebuild.
_SM_RATIO_ENGAGED = 8
_SM_RATIO_DECLINED = 9
_NODE_MESH_POINT = 3


def _sm_ratio_routes(call):
    """Run ``call`` in a fresh counter window; return (result, SM increments, rebuild declines)."""
    jqmc_rs.gfmc_route_counters_reset()
    out = call()
    counters = list(jqmc_rs.route_predicate_counters())
    return out, counters[_SM_RATIO_ENGAGED], counters[_SM_RATIO_DECLINED]


def _node_config(ham, seed, delta):
    """Well-conditioned base with one ECP mesh candidate on a node of the moved geminal.

    Returns ``(r_up, r_dn, cond_g, d_node)``: the configuration, its cond_2(G) and the
    test-side det ratio of the node candidate (up electron 0 moved to mesh point
    ``_NODE_MESH_POINT`` around its nearest nucleus), both evaluated in fp64.
    """
    from jqmc._precision import configure

    from tests._det_gradlap_chain_fixtures import geminal_cond_max

    gd = ham.wavefunction_data.geminal_data
    w, gp = _one_move_mesh()
    del w
    R = np.asarray(ham.structure_data.positions, dtype=np.float64)
    r_up, r_dn = draw_well_conditioned_cfg(ham, seed=seed)
    r_up = np.array(r_up)
    ia = int(np.argmin(np.linalg.norm(R - r_up[0], axis=1)))
    node = R[ia] + np.linalg.norm(R[ia] - r_up[0]) * gp[_NODE_MESH_POINT]
    r_up[1] = node + delta
    moved = r_up.copy()
    moved[0] = node
    was_mixed = is_mixed_precision_enabled()
    configure("full")
    try:
        G = np.asarray(compute_geminal_all_elements(gd, r_up, r_dn), dtype=np.float64)
        G_node = np.asarray(compute_geminal_all_elements(gd, moved, r_dn), dtype=np.float64)
    finally:
        configure("mixed" if was_mixed else "full")
    cond_g = float(np.linalg.cond(G))
    assert np.isfinite(cond_g) and cond_g < geminal_cond_max(), (seed, delta, cond_g)
    d_node = float(np.linalg.det(G_node) / np.linalg.det(G))
    return np.ascontiguousarray(r_up), np.ascontiguousarray(r_dn), cond_g, d_node


def _xla_ecp_mo_grad(ham, ru, rd):
    """XLA reference dV_ecp(non-local)/dC_{up,dn} (per-point reduce, jax.grad)."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data

    def fwd(Cu, Cd):
        ou = gem.orb_data_up_spin.replace(mo_coefficients=Cu)
        od = gem.orb_data_dn_spin.replace(mo_coefficients=Cd)
        g2 = gem.replace(orb_data_up_spin=ou, orb_data_dn_spin=od)
        return compute_ecp_non_local_parts_nearest_neighbors(
            cd, Wavefunction_data(jastrow_data=jd, geminal_data=g2), ru, rd, np.eye(3)
        )[3]

    gu, gd = jax.grad(fwd, argnums=(0, 1))(
        np.asarray(gem.orb_data_up_spin.mo_coefficients), np.asarray(gem.orb_data_dn_spin.mo_coefficients)
    )
    return np.asarray(gu), np.asarray(gd)


def _xla_ecp_lambda_grad(ham, ru, rd):
    """XLA reference dV_ecp(non-local)/dlambda (per-point reduce, jax.grad)."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    return np.asarray(
        jax.grad(
            lambda lam: compute_ecp_non_local_parts_nearest_neighbors(
                cd, Wavefunction_data(jastrow_data=jd, geminal_data=gem.replace(lambda_matrix=lam)), ru, rd, np.eye(3)
            )[3]
        )(np.asarray(gem.lambda_matrix))
    )


_NODE_CASES = [
    pytest.param("mo", 1, 0.0, id="mo-exact-node"),
    pytest.param("mo", 1, 1.0e-10, id="mo-node-1e-10"),
    pytest.param("lambda", 1, 0.0, id="lambda-exact-node"),
    pytest.param("lambda", 1, 1.0e-10, id="lambda-node-1e-10"),
]


def _node_gradient(kind, seed, delta):
    """Native ECP parameter gradient at the node configuration, with its route counts."""
    ham = _ham("mol_ecp_sphe_jnone" if kind == "mo" else "mol_ecp_sphe_agp_jnone")
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    w, gp = _one_move_mesh()
    ru, rd, cond_g, d_node = _node_config(ham, seed, delta)
    assert abs(d_node) < np.sqrt(np.finfo(np.float64).eps), (cond_g, d_node)
    if kind == "mo":
        out, n_sm, n_rb = _sm_ratio_routes(lambda: jqmc_rs.grad_eL_ecp_wrt_mo_coeff(gem, jd, cd, ru, rd, w, gp))
        actual = [np.asarray(x) for x in out]
    else:
        out, n_sm, n_rb = _sm_ratio_routes(lambda: jqmc_rs.grad_eL_ecp_wrt_lambda(gem, jd, cd, ru, rd, w, gp))
        actual = [np.asarray(out)]
    return ham, ru, rd, actual, n_sm, n_rb, (len(ru) + len(rd)) * len(w)


@pytest.mark.light
@pytest.mark.parametrize("kind, seed, delta", _NODE_CASES)
def test_grad_ecp_param_node_candidate_is_finite_on_the_sm_route(kind, seed, delta):
    """ECP dV/dC (SD) and dV/dlambda (AGP) stay finite with a mesh candidate on a node.

    Water ccECP cc-pVQZ (SD for C, AGP for lambda), no Jastrow, 12-point mesh, one
    nearest nucleus. The base is drawn by ``draw_well_conditioned_cfg`` and stays inside
    the conditioning bound; the node candidate's fp64 det ratio, computed here, is below
    ``sqrt(eps)``. The output is finite and every one of the (electron, mesh point)
    decisions takes the SM increment (no rebuild), in both precision modes.
    """
    _, _, _, actual, n_sm, n_rb, n_decisions = _node_gradient(kind, seed, delta)
    for got in actual:
        assert got.size and np.isfinite(got).all(), "native ECP parameter gradient is not finite at a node candidate"
    # One sm_ratio_ok decision per (electron, mesh point): nearest-neighbour count one.
    assert (n_sm, n_rb) == (n_decisions, 0), (n_sm, n_rb)


@pytest.mark.light
@pytest.mark.parametrize("kind, seed, delta", _NODE_CASES)
def test_grad_ecp_param_node_candidate_matches_xla(kind, seed, delta):
    """ECP dV/dC (SD) and dV/dlambda (AGP) with a mesh candidate on a node equal the XLA reference.

    The node configuration of ``test_grad_ecp_param_node_candidate_is_finite_on_the_sm_route``;
    the reference is XLA's per-point reduce, compared at the strict XLA--Rust tier.
    """
    ham, ru, rd, actual, _, _, _ = _node_gradient(kind, seed, delta)
    reference = list(_xla_ecp_mo_grad(ham, ru, rd)) if kind == "mo" else [_xla_ecp_lambda_grad(ham, ru, rd)]
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="strict")
    for got, ref in zip(actual, reference, strict=True):
        assert np.isfinite(got).all(), "native ECP parameter gradient is not finite at a node candidate"
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("kind", ["mo", "lambda"])
def test_ecp_param_rebuild_kernel_matches_xla(kind):
    """The rebuild kernel of the ECP parameter reduce equals XLA on a well-conditioned geminal.

    ``param_grad_ecp::grad_ecp_mo`` / ``grad_ecp_lambda`` take the fresh per-point rebuild
    in the ``else`` branch of ``sm_ratio_ok`` (a ratio above the conditioning-aware upper
    guard), which evaluates ``grad_ln_det_mo_from_ao`` / ``grad_ln_det_lambda_from_orb`` on
    the moved orbital matrix. ``grad_ln_det_wrt_mo_coeff`` / ``grad_ln_det_wrt_lambda`` run
    the same kernel on the orbital matrix of a configuration; the predicate itself is
    pinned by the cargo test ``sm_ratio_ok_splits_at_the_conditioning_upper_guard``.
    Water ccECP cc-pVQZ (SD / AGP), configuration from ``draw_well_conditioned_cfg``;
    the reference is jax.grad of ``compute_ln_det_geminal_all_elements``.
    """
    from jqmc.determinant import compute_ln_det_geminal_all_elements

    ham = _ham("mol_ecp_sphe_jnone" if kind == "mo" else "mol_ecp_sphe_agp_jnone")
    gd = ham.wavefunction_data.geminal_data
    ru, rd = draw_well_conditioned_cfg(ham, seed=1)
    ref = jax.grad(lambda g: compute_ln_det_geminal_all_elements(g, ru, rd))(gd)
    if kind == "mo":
        actual = [np.asarray(x) for x in jqmc_rs.grad_ln_det_wrt_mo_coeff(gd, ru, rd)]
        reference = [np.asarray(ref.orb_data_up_spin.mo_coefficients), np.asarray(ref.orb_data_dn_spin.mo_coefficients)]
    else:
        actual = [np.asarray(jqmc_rs.grad_ln_det_wrt_lambda(gd, ru, rd))]
        reference = [np.asarray(ref.lambda_matrix)]
    atol, rtol = _backend_consistency_tolerance(("ao_eval", "det_eval"), level="strict")
    for got, want in zip(actual, reference, strict=True):
        assert got.size and np.any(want != 0)
        np.testing.assert_allclose(got, want, atol=atol, rtol=rtol)


# ---- DTN kinetic d(T)/d{alpha,beta,gamma}_indep (u/chi/f channels) ----


def _randomize_dtn(ham, seed=7, scale=0.1):
    """Randomize-then-perturb the DTN parameters (committed jdtn fixtures ship all-zero
    alpha/beta/gamma_indep, which makes a DTN kinetic parameter-gradient test vacuous):
    perturb via ``.replace()``."""
    d = ham.wavefunction_data.jastrow_data.jastrow_dtn_data
    rng = np.random.default_rng(seed)
    kw = {}
    for k in ("alpha_indep", "beta_indep", "gamma_indep"):
        v = getattr(d, k, None)
        if v is not None:
            kw[k] = rng.normal(scale=scale, size=np.asarray(v).shape)
    return ham.wavefunction_data.jastrow_data.replace(jastrow_dtn_data=d.replace(**kw))


def _assert_dtn_liveness(d):
    """Guard against the fixture's use_u/use_chi/use_f flags going all-False,
    which would make every ``if d.use_*:`` branch below a silent no-op and the
    whole test vacuously pass with zero blocks actually compared."""
    assert d.use_u or d.use_chi or d.use_f, (
        "DTN fixture has use_u/use_chi/use_f all False -- no block was compared, this test would otherwise pass vacuously"
    )


def _j3_dtn_input(pattern, *, seed=1, dtn_scale=0.1):
    """Canonical J1+J2+J3+DTN interaction on molecular and Gamma ECP inputs.

    Use the reported u8/chi8/f4 orders so every DTN channel is represented.
    Conditioning depends only on the XLA geminal, never parity outcomes.
    """
    from jqmc.jastrow_factor import Jastrow_DTN_data

    ham = _ham(pattern)
    structure, coulomb = ham.structure_data, ham.coulomb_potential_data
    numbers = np.asarray(structure.atomic_numbers)
    effective = np.asarray(coulomb._effective_charges)
    species = np.unique(numbers)
    dtn = Jastrow_DTN_data.build(
        structure_data=structure,
        z_eff_per_species=tuple(float(np.mean(effective[numbers == z])) for z in species),
        pseudized_per_species=tuple(bool(np.all(coulomb.pseudized_per_atom[numbers == z])) for z in species),
        use_u=True,
        use_chi=True,
        use_f=True,
        cutoff_smoothness=4,
        n_order_u=8,
        n_order_chi=8,
        n_order_eN=4,
        n_order_ee=4,
        random_init=True,
        seed=13,
    )
    wf = ham.wavefunction_data
    ham = ham.replace(wavefunction_data=wf.replace(jastrow_data=wf.jastrow_data.replace(jastrow_dtn_data=dtn)))
    jd = _randomize_dtn(ham, scale=dtn_scale).replace(jastrow_three_body_data=_rand_j3(ham).jastrow_three_body_data)
    ham = ham.replace(wavefunction_data=ham.wavefunction_data.replace(jastrow_data=jd))
    ham.sanity_check()
    assert jd.jastrow_three_body_data is not None
    assert np.any(np.asarray(jd.jastrow_three_body_data.j_matrix) != 0)
    assert all(np.any(np.asarray(getattr(jd.jastrow_dtn_data, k)) != 0) for k in ("alpha_indep", "beta_indep", "gamma_indep"))
    ru, rd = draw_well_conditioned_cfg(ham, seed=seed, scale=1.0, cond_max=100.0)
    return ham, jd, ru, rd


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param("mol_cart_sd_jdtn", marks=pytest.mark.light),
        pytest.param("mol_ecp_sphe_jdtn", marks=pytest.mark.light),
        pytest.param("mol_ecp_sphe_j3dtn", marks=pytest.mark.heavy),
        pytest.param("pbc_gamma_sphepgto_j3dtn", marks=pytest.mark.heavy),
    ],
)
def test_grad_el_dtn_kinetic(pattern):
    """Grad el DTN kinetic."""
    if pattern.endswith("j3dtn"):
        ham, jd, ru, rd = _j3_dtn_input(pattern)
    else:
        ham = _ham(pattern)
        jd = _randomize_dtn(ham)
        ru, rd = _config(ham)
    d = jd.jastrow_dtn_data
    gem = ham.wavefunction_data.geminal_data
    a, b, g = jqmc_rs.grad_eL_dtn_kinetic_params(gem, jd, ru, rd)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")

    def ref(field, val):
        def fwd(x):
            jd2 = jd.replace(jastrow_dtn_data=d.replace(**{field: x}))
            return CK(Wavefunction_data(jastrow_data=jd2, geminal_data=gem), ru, rd)

        return jax.grad(fwd)(np.asarray(val))

    _assert_dtn_liveness(d)
    if d.use_u:
        comparison_actual_1, comparison_reference_1 = np.asarray(a), np.asarray(ref("alpha_indep", d.alpha_indep))
        if comparison_actual_1.size or comparison_reference_1.size:
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
    if d.use_chi:
        comparison_actual_2, comparison_reference_2 = np.asarray(b), np.asarray(ref("beta_indep", d.beta_indep))
        if comparison_actual_2.size or comparison_reference_2.size:
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0
    if d.use_f:
        comparison_actual_3, comparison_reference_3 = np.asarray(g), np.asarray(ref("gamma_indep", d.gamma_indep))
        if comparison_actual_3.size or comparison_reference_3.size:
            np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_3.size == comparison_reference_3.size == 0


@pytest.mark.light
def test_grad_ecp_radial():
    """Basis (geminal radial exp/coeff) e_L on molecular ECP jnone: the Rust
    d(T_det)/d(radial) (jnone kinetic) + d(V_ecp_nl)/d(radial) (mesh-O_k det) vs the
    XLA-analytic Basis e_L c-axis leaf (cart-GTO only)."""
    import jax.numpy as jnp

    from jqmc import derivatives

    ham = _build_ham_for_cell("H2_ecp_ccpvdz_cart.h5", False, None, "SD")  # cart-GTO ECP jnone
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    rz = jqmc_rs.grad_eL_wrt_radial(gem, ru, rd)
    erz = jqmc_rs.grad_eL_ecp_wrt_radial(gem, jd, cd, ru, rd, w, gp)
    xla = derivatives.compute_grad_e_L(
        ham, ru, rd, jnp.eye(3), {"opt_lambda_basis_exp": True, "opt_lambda_basis_coeff": True}, analytic=True
    )["c"]
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    for side in ("orb_data_up_spin", "orb_data_dn_spin"):
        aZ = np.asarray(rz[side][0]) + np.asarray(erz[side][0])
        ac = np.asarray(rz[side][1]) + np.asarray(erz[side][1])
        orb = getattr(xla.geminal_data, side)
        rad = (orb.aos_data if type(orb).__name__ == "MOs_data" else orb).radial
        comparison_actual_1, comparison_reference_1 = np.asarray(aZ), np.asarray(rad.exponents)
        if comparison_actual_1.size or comparison_reference_1.size:
            comparison_label = f"{side}"  # noqa: F841 - captured by the GDD iteration receipt
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
        comparison_actual_2, comparison_reference_2 = np.asarray(ac), np.asarray(rad.coefficients)
        if comparison_actual_2.size or comparison_reference_2.size:
            comparison_label = f"{side}"  # noqa: F841 - captured by the GDD iteration receipt
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.light
def test_grad_ecp_radial_periodic():
    """Basis (geminal radial exp/coeff) e_L on the PERIODIC real-pGTO ECP jnone
    leaf: d(T_det)/d(radial) (home-cell-wrapped, image-folded jnone kinetic) +
    d(V_ecp_nl)/d(radial) (min-image mesh-O_k det) vs the XLA-analytic Basis e_L
    c-axis leaf. Medium zone (pGTO far-image cutoff / min-image approximation)."""
    import jax.numpy as jnp

    from jqmc import derivatives

    ham = rs_ham("pbc_gamma_sphepgto_jnone")  # periodic real-Gamma sphe-pGTO ECP jnone
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    rz = jqmc_rs.grad_eL_wrt_radial(gem, ru, rd)
    erz = jqmc_rs.grad_eL_ecp_wrt_radial(gem, jd, cd, ru, rd, w, gp)
    xla = derivatives.compute_grad_e_L(
        ham, ru, rd, jnp.eye(3), {"opt_lambda_basis_exp": True, "opt_lambda_basis_coeff": True}, analytic=True
    )["c"]
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    for side in ("orb_data_up_spin", "orb_data_dn_spin"):
        aZ = np.asarray(rz[side][0]) + np.asarray(erz[side][0])
        ac = np.asarray(rz[side][1]) + np.asarray(erz[side][1])
        orb = getattr(xla.geminal_data, side)
        rad = (orb.aos_data if type(orb).__name__ == "MOs_data" else orb).radial
        comparison_actual_1, comparison_reference_1 = np.asarray(aZ), np.asarray(rad.exponents)
        if comparison_actual_1.size or comparison_reference_1.size:
            comparison_label = f"{side}"
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
        comparison_actual_2, comparison_reference_2 = np.asarray(ac), np.asarray(rad.coefficients)
        if comparison_actual_2.size or comparison_reference_2.size:
            comparison_label = f"{side}"
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0


# ---- ECP non-local d(V_ecp)/dc for the Jastrow / DTN blocks (mesh-O_k identity;
#      completes d(e_L)/dc = d(T)/dc + d(V_ecp_nl)/dc for ECP systems) ----


@pytest.mark.light
def test_grad_ecp_jastrow_12():
    """Grad ECP jastrow 12."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    ham = _ham("mol_ecp_sphe_j12")
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    w, gp = _one_move_mesh()
    RT = np.eye(3)
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")

    def sumV(d):
        return compute_ecp_non_local_parts_nearest_neighbors(
            cd, Wavefunction_data(jastrow_data=d, geminal_data=gem), ru, rd, RT
        )[3]

    a1 = jqmc_rs.grad_eL_ecp_wrt_jastrow_1b_param(gem, jd, cd, ru, rd, w, gp)
    r1 = jax.grad(sumV)(jd).jastrow_one_body_data.jastrow_1b_param
    comparison_actual_1, comparison_reference_1 = np.asarray(a1), np.asarray(r1)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    a2 = jqmc_rs.grad_eL_ecp_wrt_jastrow_2b_param(gem, jd, cd, ru, rd, w, gp)
    r2 = jax.grad(sumV)(jd).jastrow_two_body_data.jastrow_2b_param
    comparison_actual_2, comparison_reference_2 = np.asarray(a2), np.asarray(r2)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.light
def test_grad_ecp_j3():
    """Grad ECP j3."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    ham = _ham("mol_ecp_sphe_j123")
    jd = _rand_j3(ham)
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    w, gp = _one_move_mesh()
    RT = np.eye(3)
    ru, rd = _config(ham)
    ana = jqmc_rs.grad_eL_ecp_wrt_jastrow_3b_jmatrix(gem, jd, cd, ru, rd, w, gp)
    ref = jax.grad(
        lambda d: compute_ecp_non_local_parts_nearest_neighbors(
            cd, Wavefunction_data(jastrow_data=d, geminal_data=gem), ru, rd, RT
        )[3]
    )(jd).jastrow_three_body_data.j_matrix
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(ana), np.asarray(ref)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param("mol_ecp_sphe_jdtn", marks=pytest.mark.light),
        pytest.param("mol_ecp_sphe_j3dtn", marks=pytest.mark.heavy),
        pytest.param("pbc_gamma_sphepgto_j3dtn", marks=pytest.mark.heavy),
    ],
)
def test_grad_ecp_dtn(pattern):
    """Grad ECP DTN."""
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors

    if pattern.endswith("j3dtn"):
        ham, jd, ru, rd = _j3_dtn_input(pattern)
    else:
        ham = _ham(pattern)
        jd = _randomize_dtn(ham)
        ru, rd = draw_well_conditioned_cfg(ham, seed=1, scale=1.0, cond_max=100.0)
    d = jd.jastrow_dtn_data
    cd = ham.coulomb_potential_data
    gem = ham.wavefunction_data.geminal_data
    w, gp = _one_move_mesh()
    RT = np.eye(3)
    # Keep cancellation in the mixed XLA autodiff oracle below the established
    # medium parity floor; selection is based only on XLA cond(G).
    ru, rd = draw_well_conditioned_cfg(ham, seed=1, scale=1.0, cond_max=100.0)
    a, b, g = jqmc_rs.grad_eL_ecp_dtn_params(gem, jd, cd, ru, rd, w, gp)
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")

    def ref(field, val):
        def fwd(x):
            jd2 = jd.replace(jastrow_dtn_data=d.replace(**{field: x}))
            return compute_ecp_non_local_parts_nearest_neighbors(
                cd, Wavefunction_data(jastrow_data=jd2, geminal_data=gem), ru, rd, RT
            )[3]

        return jax.grad(fwd)(np.asarray(val))

    _assert_dtn_liveness(d)
    if d.use_u:
        comparison_actual_1, comparison_reference_1 = np.asarray(a), np.asarray(ref("alpha_indep", d.alpha_indep))
        if comparison_actual_1.size or comparison_reference_1.size:
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
    if d.use_chi:
        comparison_actual_2, comparison_reference_2 = np.asarray(b), np.asarray(ref("beta_indep", d.beta_indep))
        if comparison_actual_2.size or comparison_reference_2.size:
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0
    if d.use_f:
        comparison_actual_3, comparison_reference_3 = np.asarray(g), np.asarray(ref("gamma_indep", d.gamma_indep))
        if comparison_actual_3.size or comparison_reference_3.size:
            np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_3.size == comparison_reference_3.size == 0


@pytest.mark.heavy
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
def test_grad_ecp_dtn_uses_nearest_projectors():
    """Compare only the nonlocal ECP term, with two live projector centres."""
    from jqmc.derivatives.assemble import _dV_ecp_dc

    ham, jd, ru, rd = _j3_dtn_input("mol_cl2_ecp_cart_j3dtn", seed=2, dtn_scale=0.01)
    assert len(ham.structure_data.positions) == 2
    assert_fixture_has_live_high_l_channel(ham)
    gem = ham.wavefunction_data.geminal_data
    weights, points = _one_move_mesh()
    alpha, beta, gamma = jqmc_rs.grad_eL_ecp_dtn_params(gem, jd, ham.coulomb_potential_data, ru, rd, weights, points)
    gradient = jax.jit(_dV_ecp_dc)(ham, jnp.asarray(ru), jnp.asarray(rd), jnp.eye(3))
    reference = gradient.jastrow_data.jastrow_dtn_data
    assert all(block is not None and np.asarray(block).size for block in (alpha, beta, gamma))
    atol, rtol = _backend_consistency_tolerance(_ECP_ZONES, level="medium")
    np.testing.assert_allclose(alpha, reference.alpha_indep, atol=atol, rtol=rtol, err_msg="DTN u: nearest ECP projectors")
    np.testing.assert_allclose(beta, reference.beta_indep, atol=atol, rtol=rtol, err_msg="DTN chi: nearest ECP projectors")
    np.testing.assert_allclose(gamma, reference.gamma_indep, atol=atol, rtol=rtol, err_msg="DTN f: nearest ECP projectors")


# ---- PERIODIC (pbc_gamma) + ECP COMBINED d(e_L)/dc: the production lithium/silicon
#      pbc-ECP VMC-optimization case. Full d(e_L)/dc = periodic d(T)/dc + min-image
#      mesh d(V_ecp_nl)/dc, vs the XLA-analytic c-axis leaf on the lithium pbc-ECP ham.
#      Tolerance = medium (periodic pGTO far-image cutoff ~1e-6). ----


def _with_jd(ham, jd):
    return ham.replace(wavefunction_data=ham.wavefunction_data.replace(jastrow_data=jd))


def _grad_eL_c(ham, ru, rd, flag):
    import jax.numpy as jnp

    from jqmc import derivatives

    return derivatives.compute_grad_e_L(ham, ru, rd, jnp.eye(3), flag, analytic=True)["c"]


@pytest.mark.light
def test_grad_ecp_periodic_det_jastrow_12():
    """Grad ECP periodic det jastrow 12."""
    ham = _ham("pbc_gamma_sphepgto_j12")  # lithium pbc-ECP SD j12
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")

    # Det (mo_coefficients): periodic kinetic + min-image ECP mesh.
    ku = jqmc_rs.grad_eL_wrt_mo_coeff(gem, jd, ru, rd)
    eu = jqmc_rs.grad_eL_ecp_wrt_mo_coeff(gem, jd, cd, ru, rd, w, gp)
    au = np.asarray(ku[0]) + np.asarray(eu[0])
    ad = np.asarray(ku[1]) + np.asarray(eu[1])
    xdet = _grad_eL_c(ham, ru, rd, {"opt_geminal": True})
    comparison_actual_1, comparison_reference_1 = np.asarray(au), np.asarray(xdet.geminal_data.orb_data_up_spin.mo_coefficients)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    comparison_actual_2, comparison_reference_2 = np.asarray(ad), np.asarray(xdet.geminal_data.orb_data_dn_spin.mo_coefficients)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0

    # J1 / J2.
    a1 = np.asarray(jqmc_rs.grad_eL_wrt_jastrow_1b_param(gem, jd, ru, rd)) + np.asarray(
        jqmc_rs.grad_eL_ecp_wrt_jastrow_1b_param(gem, jd, cd, ru, rd, w, gp)
    )
    r1 = _grad_eL_c(ham, ru, rd, {"opt_J1_param": True}).jastrow_data.jastrow_one_body_data.jastrow_1b_param
    comparison_actual_3, comparison_reference_3 = np.asarray(a1), np.asarray(r1)
    if comparison_actual_3.size or comparison_reference_3.size:
        np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_3.size == comparison_reference_3.size == 0
    a2 = np.asarray(jqmc_rs.grad_eL_wrt_jastrow_2b_param(gem, jd, ru, rd)) + np.asarray(
        jqmc_rs.grad_eL_ecp_wrt_jastrow_2b_param(gem, jd, cd, ru, rd, w, gp)
    )
    r2 = _grad_eL_c(ham, ru, rd, {"opt_J2_param": True}).jastrow_data.jastrow_two_body_data.jastrow_2b_param
    comparison_actual_4, comparison_reference_4 = np.asarray(a2), np.asarray(r2)
    if comparison_actual_4.size or comparison_reference_4.size:
        np.testing.assert_allclose(comparison_actual_4, comparison_reference_4, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_4.size == comparison_reference_4.size == 0


@pytest.mark.light
def test_grad_ecp_periodic_j3():
    # Oracle = ``jax.grad(compute_local_energy)``: the derivative of the production
    # forward, hence unambiguously the true dE_L/dc. (An earlier revision of this comment
    # claimed jqmc's XLA-analytic route was WRONG here -- that was FALSE. It arose from
    # injecting a NON-SYMMETRIC j_matrix, which ``Jastrow_three_body_data.sanity_check``
    # rejects and which several jqmc kernels are designed to exclude
    # (``j3_mat.T @ x == j3_mat @ x``). ``_rand_j3`` symmetrizes, matching production;
    # with a valid J the analytic route agrees with ``_auto`` at ~1e-15.)
    """Grad ECP periodic j3."""
    import jax.numpy as jnp

    from jqmc.hamiltonians import compute_local_energy

    ham0 = _ham("pbc_gamma_sphepgto_j123")
    jd = _rand_j3(ham0)  # committed j123 ships zeros
    ham = _with_jd(ham0, jd)
    gem = ham.wavefunction_data.geminal_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    ana = np.asarray(jqmc_rs.grad_eL_wrt_jastrow_3b_jmatrix(gem, jd, ru, rd)) + np.asarray(
        jqmc_rs.grad_eL_ecp_wrt_jastrow_3b_jmatrix(gem, jd, cd, ru, rd, w, gp)
    )
    ref = jax.grad(lambda d: compute_local_energy(_with_jd(ham, d), ru, rd, jnp.eye(3)))(jd).jastrow_three_body_data.j_matrix
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.asarray(ana), np.asarray(ref)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0


@pytest.mark.light
def test_grad_ecp_periodic_dtn():
    """Grad ECP periodic DTN."""
    ham0 = _ham("pbc_gamma_sphepgto_jdtn")
    jd = _randomize_dtn(ham0)  # committed jdtn ships zeros
    ham = _with_jd(ham0, jd)
    d = jd.jastrow_dtn_data
    gem = ham.wavefunction_data.geminal_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    ka, kb, kg = (None if x is None else np.asarray(x) for x in jqmc_rs.grad_eL_dtn_kinetic_params(gem, jd, ru, rd))
    ea, eb, eg = jqmc_rs.grad_eL_ecp_dtn_params(gem, jd, cd, ru, rd, w, gp)
    a = ka if ea is None else ka + np.asarray(ea)
    b = kb if eb is None else kb + np.asarray(eb)
    g = kg if eg is None else kg + np.asarray(eg)
    xd = _grad_eL_c(
        ham, ru, rd, {"opt_JDTN_u_param": True, "opt_JDTN_chi_param": True, "opt_JDTN_f_param": True}
    ).jastrow_data.jastrow_dtn_data
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    _assert_dtn_liveness(d)
    if d.use_u:
        comparison_actual_1, comparison_reference_1 = np.asarray(a), np.asarray(xd.alpha_indep)
        if comparison_actual_1.size or comparison_reference_1.size:
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
    if d.use_chi:
        comparison_actual_2, comparison_reference_2 = np.asarray(b), np.asarray(xd.beta_indep)
        if comparison_actual_2.size or comparison_reference_2.size:
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0
    if d.use_f:
        comparison_actual_3, comparison_reference_3 = np.asarray(g), np.asarray(xd.gamma_indep)
        if comparison_actual_3.size or comparison_reference_3.size:
            np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_3.size == comparison_reference_3.size == 0


# ---- COMPLEX-TWIST (k != Gamma) Jastrow-param de_L/dc = Re(dT/dc).
#      At a twist the orbitals are complex but the Jastrow is REAL, so dE_L/dc = Re(dT/dc)
#      via the complex determinant drift; ECP adds the complex-mesh dV_ecp_nl/dc. Oracle =
#      jax.grad(Re(compute_local_energy)) (the unambiguous e_L derivative -- the jqmc
#      analytic route has a known J3+ECP bug). Tolerance = medium (complex pGTO cutoff). ----


def _twist_ref(ham, ru, rd):
    """jax.grad(Re(compute_local_energy)) wrt the jastrow_data pytree, at a twist."""
    import jax.numpy as jnp

    from jqmc.hamiltonians import compute_local_energy

    jd = ham.wavefunction_data.jastrow_data
    return jax.grad(lambda d: jnp.real(compute_local_energy(_with_jd(ham, d), ru, rd, jnp.eye(3))))(jd)


@pytest.mark.heavy
def test_grad_el_twist_ae_j123():
    """AE (non-ECP) twist: J1/J2/J3 dE_L/dc = Re(dT/dc). No V dependence (V is real,
    jastrow-independent), so the whole gradient is the complex-kinetic reduction."""
    ham0 = _build_ham_for_cell("H2_pbc_ae_k025_sphe.h5", True, {"j3": "pgto"}, "SD")
    jd = _rand_j3(ham0)  # committed j123 ships a zero j_matrix
    ham = _with_jd(ham0, jd)
    gem = ham.wavefunction_data.geminal_data
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    ref = _twist_ref(ham, ru, rd)
    a1 = jqmc_rs.grad_eL_wrt_jastrow_1b_param_complex(gem, jd, ru, rd)
    comparison_actual_1, comparison_reference_1 = np.asarray(a1), np.asarray(ref.jastrow_one_body_data.jastrow_1b_param)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    a2 = jqmc_rs.grad_eL_wrt_jastrow_2b_param_complex(gem, jd, ru, rd)
    comparison_actual_2, comparison_reference_2 = np.asarray(a2), np.asarray(ref.jastrow_two_body_data.jastrow_2b_param)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0
    a3 = np.asarray(jqmc_rs.grad_eL_wrt_jastrow_3b_jmatrix_complex(gem, jd, ru, rd))
    r3 = np.asarray(ref.jastrow_three_body_data.j_matrix)
    comparison_actual_3, comparison_reference_3 = np.asarray(a3), np.asarray(r3)
    if comparison_actual_3.size or comparison_reference_3.size:
        np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_3.size == comparison_reference_3.size == 0


@pytest.mark.heavy
def test_grad_el_twist_ecp_j12():
    """ECP twist: J1/J2 dE_L/dc = Re(dT/dc) + dV_ecp_nl/dc (complex mesh, Re-projected)."""
    ham = _ham("twist_sphepgto_j12")  # lithium_k025 pbc-ECP SD j12
    gem = ham.wavefunction_data.geminal_data
    jd = ham.wavefunction_data.jastrow_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    ref = _twist_ref(ham, ru, rd)
    a1 = jqmc_rs.grad_eL_wrt_jastrow_1b_param_complex(gem, jd, ru, rd) + jqmc_rs.grad_eL_ecp_wrt_jastrow_1b_param_complex(
        gem, jd, cd, ru, rd, w, gp
    )
    comparison_actual_1, comparison_reference_1 = np.asarray(a1), np.asarray(ref.jastrow_one_body_data.jastrow_1b_param)
    if comparison_actual_1.size or comparison_reference_1.size:
        np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_1.size == comparison_reference_1.size == 0
    a2 = jqmc_rs.grad_eL_wrt_jastrow_2b_param_complex(gem, jd, ru, rd) + jqmc_rs.grad_eL_ecp_wrt_jastrow_2b_param_complex(
        gem, jd, cd, ru, rd, w, gp
    )
    comparison_actual_2, comparison_reference_2 = np.asarray(a2), np.asarray(ref.jastrow_two_body_data.jastrow_2b_param)
    if comparison_actual_2.size or comparison_reference_2.size:
        np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    else:
        assert comparison_actual_2.size == comparison_reference_2.size == 0


@pytest.mark.heavy
def test_grad_el_twist_ecp_dtn():
    """ECP twist: DTN u/chi/f dE_L/dc = Re(dT/dc) + complex-mesh dV_ecp_nl/dc."""
    ham0 = _ham("twist_sphepgto_jdtn")  # lithium_k025 pbc-ECP SD jdtn
    jd = _randomize_dtn(ham0)  # committed jdtn ships zeros
    ham = _with_jd(ham0, jd)
    d = jd.jastrow_dtn_data
    gem = ham.wavefunction_data.geminal_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    ref = _twist_ref(ham, ru, rd).jastrow_dtn_data
    ka, kb, kg = (None if x is None else np.asarray(x) for x in jqmc_rs.grad_eL_dtn_kinetic_params_complex(gem, jd, ru, rd))
    ea, eb, eg = jqmc_rs.grad_eL_ecp_dtn_params_complex(gem, jd, cd, ru, rd, w, gp)
    a = ka if ea is None else ka + np.asarray(ea)
    b = kb if eb is None else kb + np.asarray(eb)
    g = kg if eg is None else kg + np.asarray(eg)
    _assert_dtn_liveness(d)
    if d.use_u:
        comparison_actual_1, comparison_reference_1 = np.asarray(a), np.asarray(ref.alpha_indep)
        if comparison_actual_1.size or comparison_reference_1.size:
            np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_1.size == comparison_reference_1.size == 0
    if d.use_chi:
        comparison_actual_2, comparison_reference_2 = np.asarray(b), np.asarray(ref.beta_indep)
        if comparison_actual_2.size or comparison_reference_2.size:
            np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_2.size == comparison_reference_2.size == 0
    if d.use_f:
        comparison_actual_3, comparison_reference_3 = np.asarray(g), np.asarray(ref.gamma_indep)
        if comparison_actual_3.size or comparison_reference_3.size:
            np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)
        else:
            assert comparison_actual_3.size == comparison_reference_3.size == 0


@pytest.mark.heavy
@pytest.mark.parametrize(
    "fixture_path, has_ecp",
    [
        pytest.param("tests/trexio_example_files/lithium_k025.h5", True, id="li-ecp"),
        pytest.param("tests/trexio_example_files/H4_pbc_ae_k025_cart.h5", False, id="h4-ae"),
    ],
)
def test_grad_el_twist_dtn_with_j3(fixture_path, has_ecp):
    """DTN energy derivatives include the active real J3 drift at a complex twist."""
    from jqmc.atomic_orbital import is_complex_aos

    ham = _build_ham_for_cell(Path(fixture_path).name, True, {"j3": "pgto", "dtn": True})
    jd = _randomize_dtn(ham).replace(jastrow_three_body_data=_rand_j3(ham).jastrow_three_body_data)
    ham = _with_jd(ham, jd)
    gem = ham.wavefunction_data.geminal_data
    orbitals = gem.orb_data_up_spin.aos_data
    assert is_complex_aos(orbitals) and orbitals.k_point is not None and any(orbitals.k_point)
    assert np.any(np.asarray(jd.jastrow_three_body_data.j_matrix) != 0)
    assert jd.jastrow_dtn_data.use_u and jd.jastrow_dtn_data.use_chi and jd.jastrow_dtn_data.use_f

    cd = ham.coulomb_potential_data
    assert bool(np.any(cd.pseudized_per_atom)) == has_ecp
    if has_ecp:
        ru, rd = _config(ham)
    else:
        # Put one up/down pair near each H2 fragment, inside its DTN f cutoff.
        assert gem.num_electron_up == gem.num_electron_dn == 2
        centres = np.asarray(ham.structure_data.positions)[[0, 2]]
        ru = centres + np.array([[0.5, -0.4, 0.3], [-0.7, 0.5, 0.6]])
        rd = centres + np.array([[-0.3, 0.6, 0.8], [0.6, -0.7, 0.4]])
        assert np.linalg.cond(np.asarray(compute_geminal_all_elements(gem, ru, rd))) < 100

    native = jqmc_rs.grad_eL_dtn_kinetic_params_complex(gem, jd, ru, rd, True)
    if has_ecp:
        w, gp = _one_move_mesh()
        ecp = jqmc_rs.grad_eL_ecp_dtn_params_complex(gem, jd, cd, ru, rd, w, gp, True)
        native = tuple(kinetic + mesh for kinetic, mesh in zip(native, ecp, strict=True))

    ref = _twist_ref(ham, ru, rd).jastrow_dtn_data
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="medium")
    comparison_actual_1, comparison_reference_1 = np.real(native[2]), np.asarray(ref.gamma_indep)
    if not has_ecp:
        # The Li configuration has no active f pair. The H4 configuration must witness it.
        assert np.any(np.abs(comparison_reference_1) > atol), "the H4 DTN f derivative must be nonzero"
    np.testing.assert_allclose(comparison_actual_1, comparison_reference_1, atol=atol, rtol=rtol)
    comparison_actual_2, comparison_reference_2 = np.real(native[0]), np.asarray(ref.alpha_indep)
    np.testing.assert_allclose(comparison_actual_2, comparison_reference_2, atol=atol, rtol=rtol)
    comparison_actual_3, comparison_reference_3 = np.real(native[1]), np.asarray(ref.beta_indep)
    np.testing.assert_allclose(comparison_actual_3, comparison_reference_3, atol=atol, rtol=rtol)


@pytest.mark.heavy
def test_grad_el_twist_real_j3_source_matches_xla():
    """The Rust complex-twist J3 e_L c-sources keep the imaginary part of a real J3 leaf.

    A twist determinant (Li k=1/4, ECP) with the real (phase-free) periodic J3 pGTO leaf. The
    Rust sources requested with ``source_mode=True`` -- kinetic plus ECP non-local, for the J3
    ``j_matrix`` and the J3 radial exponents and coefficients -- equal the XLA e_L c-source
    (``assemble.compute_grad_e_L(wrt="c", source_mode=True)``), real and imaginary parts. The
    imaginary part of each reference block is live. Full only (Rust computes in fp64).
    """
    from jqmc.derivatives import assemble
    from tests.test_jqmc_kernel.test_jqmc_derivatives import _twist_real_j3_case

    ham, r_up, r_dn = _twist_real_j3_case()
    ru, rd = np.asarray(r_up), np.asarray(r_dn)
    gem, jd, cd = ham.wavefunction_data.geminal_data, ham.wavefunction_data.jastrow_data, ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    jm = np.asarray(jqmc_rs.grad_eL_wrt_jastrow_3b_jmatrix_complex(gem, jd, ru, rd, True)) + np.asarray(
        jqmc_rs.grad_eL_ecp_wrt_jastrow_3b_jmatrix_complex(gem, jd, cd, ru, rd, w, gp, True)
    )
    kz, kc = jqmc_rs.grad_eL_wrt_jastrow_3b_radial_complex(gem, jd, ru, rd, True)
    ez, ec = jqmc_rs.grad_eL_ecp_wrt_jastrow_3b_radial_complex(gem, jd, cd, ru, rd, w, gp, True)
    ref = assemble.compute_grad_e_L(ham, r_up, r_dn, jnp.eye(3), wrt="c", source_mode=True).jastrow_data
    ref3 = ref.jastrow_three_body_data
    atol, rtol = _backend_consistency_tolerance(_KINETIC_ZONES, level="strict")
    for name, actual, reference in (
        ("j_matrix", jm, ref3.j_matrix),
        ("radial.exponents", np.asarray(kz) + np.asarray(ez), ref3.orb_data.radial.exponents),
        ("radial.coefficients", np.asarray(kc) + np.asarray(ec), ref3.orb_data.radial.coefficients),
    ):
        reference = np.asarray(reference)
        assert np.max(np.abs(np.imag(reference))) > atol, f"inactive imaginary J3 source {name}"
        np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol, err_msg=f"twist real-J3 source {name}")


# ---- Fast ECP parameter-gradient mesh + independent Python/XLA oracle ----
# Every ECP non-local mesh candidate moves ONE electron. The production kernels use
# rank-one determinant / incremental-Jastrow candidate meshes and exact one-electron
# O_k increments. Their numerical oracle below differentiates the full-recompute XLA
# non-local ECP sum with respect to each parameter leaf, so it shares no native mesh or
# parameter-gradient implementation with production.


def _twist_ecp_call(kernel):
    def call(gem, jd, cd, ru, rd, w, gp):
        return getattr(jqmc_rs, kernel)(gem, jd, cd, ru, rd, w, gp, True)

    return call


def _ecp_call(kernel):
    def call(gem, jd, cd, ru, rd, w, gp):
        return getattr(jqmc_rs, kernel)(gem, jd, cd, ru, rd, w, gp)

    return call


# case -> (fixture pattern, kernel call, twist mesh?, J1/J2/J3 j_matrix O_k reduce?)
_ECP_INCREMENTAL_CASES = {
    "twist_j1": ("twist_sphepgto_j123", _twist_ecp_call("grad_eL_ecp_wrt_jastrow_1b_param_complex"), True, True),
    "twist_j2": ("twist_sphepgto_j123", _twist_ecp_call("grad_eL_ecp_wrt_jastrow_2b_param_complex"), True, True),
    "twist_j3": ("twist_sphepgto_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_3b_jmatrix_complex"), True, True),
    "twist_j3_radial": ("twist_sphepgto_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_3b_radial_complex"), True, False),
    "twist_geminal_radial": ("twist_sphepgto_j123", _twist_ecp_call("grad_eL_ecp_wrt_radial_complex"), True, False),
    "twist_dtn": ("twist_sphepgto_jdtn", _twist_ecp_call("grad_eL_ecp_dtn_params_complex"), True, False),
    "gamma_j1": ("pbc_gamma_sphepgto_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_1b_param"), False, True),
    "gamma_j2": ("pbc_gamma_sphepgto_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_2b_param"), False, True),
    "gamma_j3": ("pbc_gamma_sphepgto_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_3b_jmatrix"), False, True),
    "mol_j1": ("mol_ecp_sphe_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_1b_param"), False, True),
    "mol_j2": ("mol_ecp_sphe_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_2b_param"), False, True),
    "mol_j3": ("mol_ecp_sphe_j123", _ecp_call("grad_eL_ecp_wrt_jastrow_3b_jmatrix"), False, True),
}


_ECP_INCREMENTAL_LATTICE_CASES = {
    "twist_j2_lattice_shifted": ("twist_sphepgto_j12", _twist_ecp_call("grad_eL_ecp_wrt_jastrow_2b_param_complex"), True, True),
    "twist_lambda_lattice_shifted": ("twist_agp_jnone", _ecp_call("grad_eL_ecp_wrt_lambda_complex"), True, False),
}


_ECP_COMPLEX_SOURCE_CASES = {
    "twist_j1",
    "twist_j2",
    "twist_geminal_radial",
    "twist_dtn",
    "twist_j2_lattice_shifted",
}


def _flatten_payload(x):
    """Flatten a kernel payload (scalar / array / nested tuple / dict, possibly with None
    DTN channels) into one complex vector, in a deterministic order."""
    if x is None:
        return np.zeros(0, dtype=np.complex128)
    if isinstance(x, dict):
        return np.concatenate([_flatten_payload(x[k]) for k in sorted(x)])
    if isinstance(x, (tuple, list)):
        parts = [_flatten_payload(v) for v in x]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.complex128)
    return np.asarray(x, dtype=np.complex128).ravel()


@pytest.mark.heavy
@pytest.mark.gdd_electron_configuration(mode="required", position_source="explicit")
def test_complex_twist_ecp_j2_gradient_uses_production_nearest_nuclei():
    """The native mesh differentiates the default nonlocal ECP operator.

    Use the committed non-Gamma lithium wavefunction with a wider nonlocal
    projector reach so the second centre changes the J2 derivative by more
    than the backend-consistency budget in either precision.
    """
    from jqmc.coulomb_potential import (
        compute_ecp_non_local_parts_nearest_neighbors_holomorphic,
        icosahedron_sym_mesh_Nv12,
    )

    ham = _ham("twist_sphepgto_j123")
    wf, coulomb = ham.wavefunction_data, ham.coulomb_potential_data
    coulomb = coulomb.replace(
        exponents=tuple(
            0.1 * float(exponent) if ell >= 0 else float(exponent)
            for exponent, ell in zip(coulomb.exponents, coulomb.ang_moms, strict=True)
        )
    )
    coulomb.sanity_check()
    centres = np.asarray(ham.structure_data.positions)
    assert centres.shape == (2, 3)
    separation = centres[1] - centres[0]
    ru = (centres[0] + 0.45 * separation + np.array([0.09, -0.13, 0.07]))[None, :]
    rd = (centres[0] + 0.36 * separation + np.array([-0.12, 0.07, 0.03]))[None, :]
    mesh = icosahedron_sym_mesh_Nv12
    weights, grid = np.asarray(mesh.weights), np.asarray(mesh.grid_points)
    jastrow = wf.jastrow_data
    j2 = jastrow.jastrow_two_body_data

    def nonlocal_energy(j2_param, **kwargs):
        updated = wf.replace(jastrow_data=jastrow.replace(jastrow_two_body_data=j2.replace(jastrow_2b_param=j2_param)))
        return compute_ecp_non_local_parts_nearest_neighbors_holomorphic(coulomb, updated, ru, rd, jnp.eye(3), **kwargs)[3].real

    derivative = jax.grad(nonlocal_energy)
    expected = float(derivative(j2.jastrow_2b_param))
    all_pairs = float(derivative(j2.jastrow_2b_param, NN=len(centres)))
    zones = ("coulomb", "ao_eval", "mo_eval", "det_eval", "jastrow_eval")
    atol, rtol = _backend_consistency_tolerance(zones, level="medium")
    assert np.isfinite([expected, all_pairs]).all()
    assert abs(expected) > atol
    assert abs(expected - all_pairs) > atol + rtol * abs(expected), "the second centre must affect the derivative"

    def native():
        return jqmc_rs.grad_eL_ecp_wrt_jastrow_2b_param_complex(wf.geminal_data, jastrow, coulomb, ru, rd, weights, grid)

    actual = _flatten_payload(native()).real
    reference = np.full(actual.shape, expected)
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol, equal_nan=False)
    jax.clear_caches()


def _incremental_case_data(case, *, home=False):
    pattern, call, twist, jastrow_ok = (_ECP_INCREMENTAL_CASES | _ECP_INCREMENTAL_LATTICE_CASES)[case]
    ham = _ham(pattern)
    jd = ham.wavefunction_data.jastrow_data
    if case == "twist_dtn":
        # Committed jdtn fixtures ship all-zero DTN parameters; perturb them so the
        # DTN ratio entering every mesh weight is live.
        jd = _randomize_dtn(ham)
    gem = ham.wavefunction_data.geminal_data
    cd = ham.coulomb_potential_data
    w, gp = _one_move_mesh()
    ru, rd = _config(ham)
    if case.endswith("_lattice_shifted"):
        # Independent lattice invariance: a Bloch phase acquired by translating
        # one electron cancels from E_L and its wavefunction-parameter derivatives.
        # Exhaustive image search proves that raw Cartesian ranking would select
        # a different ECP nucleus; no production minimum-image helper is used.
        assert (int(gem.num_electron_up), int(gem.num_electron_dn)) == (1, 1)
        nuclei = np.asarray(ham.structure_data.positions, dtype=np.float64)
        cell = np.asarray(ham.structure_data.cell, dtype=np.float64)
        rng = np.random.default_rng(5)
        home_up = (nuclei[0] + rng.normal(scale=0.3, size=3))[None]
        home_dn = (nuclei[1] + rng.normal(scale=0.3, size=3))[None]
        # Translate one electron: the other stays in the home cell. This
        # well-conditioned witness separates the nucleus rankings without
        # amplifying finite-image AO truncation in the AGP parameter payload.
        ru = home_up + np.array([1, 1, 0]) @ cell
        rd = home_dn
        translated = np.vstack([ru, rd])
        near = np.argmin(min_image_distances(nuclei, cell, translated), axis=1)
        raw = np.argmin(np.linalg.norm(nuclei[None] - translated[:, None], axis=-1), axis=1)
        np.testing.assert_array_equal(near, [0, 1])
        assert np.any(raw != near), "geometry must distinguish raw and periodic nearest nuclei"
        home_raw = np.argmin(np.linalg.norm(nuclei[None] - np.vstack([home_up, home_dn])[:, None], axis=-1), axis=1)
        np.testing.assert_array_equal(home_raw, near)
        if home:
            ru, rd = home_up, home_dn
    return gem, jd, cd, ru, rd, w, gp, call, twist, jastrow_ok


def _incremental_inputs(case, *, home=False):
    gem, jd, cd, ru, rd, w, gp, call, twist, jastrow_ok = _incremental_case_data(case, home=home)
    return (lambda: call(gem, jd, cd, ru, rd, w, gp)), twist, jastrow_ok


def _replace_radial(orbital, exponents, coefficients):
    """Replace the radial leaf of either an AO object or an MO-wrapped AO object."""
    if hasattr(orbital, "aos_data"):
        aos = orbital.aos_data
        return orbital.replace(aos_data=aos.replace(radial=aos.radial.replace(exponents=exponents, coefficients=coefficients)))
    return orbital.replace(radial=orbital.radial.replace(exponents=exponents, coefficients=coefficients))


def _ecp_param_debug(case, *, home=False):
    """Full-recompute XLA non-local ECP derivative for one parameter family.

    ``compute_ecp_non_local_parts_nearest_neighbors_holomorphic`` rebuilds every
    displaced wavefunction. Forward AD is applied directly to the family leaf (or
    to the real and imaginary directions of the complex dense-AGP lambda leaf).
    Complex source cases differentiate the unprojected complex ECP sum; the other
    cases differentiate its real projection. The returned structure matches the
    corresponding native kernel payload.
    """
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors_holomorphic

    gem, jd, cd, ru, rd, _w, _gp, _call, _twist, _jastrow_ok = _incremental_case_data(case, home=home)

    def energy(geminal, jastrow):
        wf = Wavefunction_data(jastrow_data=jastrow, geminal_data=geminal)
        value = compute_ecp_non_local_parts_nearest_neighbors_holomorphic(cd, wf, ru, rd, jnp.eye(3))[3]
        return value if case in _ECP_COMPLEX_SOURCE_CASES else jnp.real(value)

    if "geminal_radial" in case:
        up, dn = gem.orb_data_up_spin, gem.orb_data_dn_spin
        up_radial = up.aos_data.radial if hasattr(up, "aos_data") else up.radial
        dn_radial = dn.aos_data.radial if hasattr(dn, "aos_data") else dn.radial

        def radial_energy(up_exp, up_coeff, dn_exp, dn_coeff):
            updated = gem.replace(
                orb_data_up_spin=_replace_radial(up, up_exp, up_coeff),
                orb_data_dn_spin=_replace_radial(dn, dn_exp, dn_coeff),
            )
            return energy(updated, jd)

        up_exp, up_coeff, dn_exp, dn_coeff = jax.jacfwd(radial_energy, argnums=(0, 1, 2, 3))(
            up_radial.exponents,
            up_radial.coefficients,
            dn_radial.exponents,
            dn_radial.coefficients,
        )
        return {
            "orb_data_up_spin": (up_exp, up_coeff),
            "orb_data_dn_spin": (dn_exp, dn_coeff),
        }

    if "j3_radial" in case:
        j3 = jd.jastrow_three_body_data
        orbital, radial = j3.orb_data, j3.orb_data.radial

        def radial_energy(exponents, coefficients):
            updated_j3 = j3.replace(orb_data=_replace_radial(orbital, exponents, coefficients))
            return energy(gem, jd.replace(jastrow_three_body_data=updated_j3))

        return jax.jacfwd(radial_energy, argnums=(0, 1))(radial.exponents, radial.coefficients)

    if "dtn" in case:
        dtn = jd.jastrow_dtn_data

        def dtn_energy(alpha, beta, gamma):
            updated = dtn.replace(alpha_indep=alpha, beta_indep=beta, gamma_indep=gamma)
            return energy(gem, jd.replace(jastrow_dtn_data=updated))

        return jax.jacfwd(dtn_energy, argnums=(0, 1, 2))(dtn.alpha_indep, dtn.beta_indep, dtn.gamma_indep)

    if "lambda" in case:
        lam = jnp.asarray(gem.lambda_matrix)

        def lambda_energy(real, imag):
            return energy(gem.replace(lambda_matrix=real + 1j * imag), jd)

        dreal, dimag = jax.jacfwd(lambda_energy, argnums=(0, 1))(jnp.real(lam), jnp.imag(lam))
        return dreal - 1j * dimag

    if "_j1" in case:
        j1 = jd.jastrow_one_body_data

        def j1_energy(param):
            updated = jd.replace(jastrow_one_body_data=j1.replace(jastrow_1b_param=param))
            return energy(gem, updated)

        return jax.jacfwd(j1_energy)(j1.jastrow_1b_param)

    if "_j2" in case:
        j2 = jd.jastrow_two_body_data

        def j2_energy(param):
            updated = jd.replace(jastrow_two_body_data=j2.replace(jastrow_2b_param=param))
            return energy(gem, updated)

        return jax.jacfwd(j2_energy)(j2.jastrow_2b_param)

    if "_j3" in case:
        j3 = jd.jastrow_three_body_data

        def j3_energy(j_matrix):
            updated = jd.replace(jastrow_three_body_data=j3.replace(j_matrix=j_matrix))
            return energy(gem, updated)

        return jax.jacfwd(j3_energy)(j3.j_matrix)

    raise AssertionError(f"no ECP parameter debug leaf for {case!r}")


@pytest.mark.light
@pytest.mark.parametrize("case", sorted(_ECP_INCREMENTAL_CASES))
def test_ecp_param_grad_fast_vs_debug(case):
    """The fast native parameter mesh equals the full-recompute Python/XLA Jacobian.

    The native rank-one determinant ratio, incremental Jastrow ratio and one-electron
    O_k increment are independent of the oracle's forward AD through a fresh wavefunction
    evaluation at every mesh candidate. Existing precision budgets are preserved.
    """
    call, _twist, _jastrow_ok = _incremental_inputs(case)
    fast = _flatten_payload(call())
    ref = _flatten_payload(_ecp_param_debug(case))
    assert fast.shape == ref.shape and fast.size > 0, (fast.shape, ref.shape)
    assert np.isfinite(fast).all() and np.isfinite(ref).all()
    assert np.abs(ref).max() > 0.0, "vacuous case: the reference payload is identically zero"
    scale = max(np.abs(ref).max(), 1.0)
    gap = np.abs(fast - ref).max()
    if is_mixed_precision_enabled():
        atol, rtol = get_tolerance_min(_ECP_ZONES, "strict")
        bound = atol + rtol * scale
    else:
        bound = RTOL_RS_ECP_PARAMETER_SM_REBUILD * scale
    if case in _ECP_COMPLEX_SOURCE_CASES:
        assert np.abs(ref.imag).max() > bound, "vacuous complex source: the imaginary derivative is inactive"
    assert gap <= bound, (case, gap, scale, bound)


@pytest.mark.light
@pytest.mark.parametrize("case", sorted(_ECP_INCREMENTAL_LATTICE_CASES))
def test_ecp_param_grad_debug_lattice_translation(case):
    """Pin production NN=1 ranking with XLA parity and Bloch lattice invariance.

    Preserve the original parameter-family cases and their GDD node contracts.
    These off-cell witnesses compare production with the full-recompute debug
    Jacobian at the translated placement, then production translated with
    production in the home cell under the same prescribed precision budgets.
    """
    call, _, _ = _incremental_inputs(case)
    fast = _flatten_payload(call())
    reference = _flatten_payload(_ecp_param_debug(case))
    home_call, _, _ = _incremental_inputs(case, home=True)
    home_reference = _flatten_payload(home_call())
    assert fast.shape == reference.shape == home_reference.shape and reference.size > 0
    for payload in (fast, reference, home_reference):
        assert np.isfinite(payload).all()
        assert np.max(np.abs(payload)) > 0.0
    # Production/debug equality and home/translated Bloch invariance are checked
    # separately. Each parameter-family payload is a homogeneous complex block.
    for actual, expected in ((fast, reference), (fast, home_reference)):
        scale = max(np.max(np.abs(expected)), 1.0)
        if is_mixed_precision_enabled():
            atol, rtol = get_tolerance_min(_ECP_ZONES, "strict")
            bound = atol + rtol * scale
        else:
            bound = RTOL_RS_ECP_PARAMETER_SM_REBUILD * scale
        if case in _ECP_COMPLEX_SOURCE_CASES:
            assert np.max(np.abs(expected.imag)) > bound, "vacuous complex source: the imaginary derivative is inactive"
        assert np.max(np.abs(actual - expected)) <= bound, (case, actual, expected, bound)


# ---- Complex Jastrow c-axis methods on the once-built native context ----
# The free complex kernels re-parse the complex geminal, the Jastrow, the J3 orbital
# and the ECP tables on every walker and family. A context built by
# ``build_obs_ctx(complex=True, want_param_deriv=True)`` (the driver's context)
# parses them once and serves the same kernels as ``NativeObsCtx.pd_*_complex``; the
# adapter routes through them when the context reports ``has_complex_param_deriv()``.
# Same kernels on the same data: the two routes must agree to reduction-order class
# (``get_tolerance_reduction_order``).


def _free_complex(kernel, *, ecp, source_mode):
    def call(gem, jd, cd, ru, rd, w, gp):
        args = (gem, jd, cd, ru, rd, w, gp) if ecp else (gem, jd, ru, rd)
        return getattr(jqmc_rs, kernel)(*args, *((True,) if source_mode else ()))

    return call


# case -> (NativeObsCtx method, free-kernel reference, takes the ECP mesh?)
_NATIVE_CTX_METHODS = {
    "ok_j3": (
        "pd_ok_j3_complex",
        lambda gem, jd, cd, ru, rd, w, gp: jqmc_rs.grad_ln_Psi_jastrow_3b_jmatrix_complex(jd.jastrow_three_body_data, ru, rd),
        False,
    ),
    "el_j1": (
        "pd_el_j1_complex",
        _free_complex("grad_eL_wrt_jastrow_1b_param_complex", ecp=False, source_mode=True),
        False,
    ),
    "el_j2": (
        "pd_el_j2_complex",
        _free_complex("grad_eL_wrt_jastrow_2b_param_complex", ecp=False, source_mode=True),
        False,
    ),
    "el_j3": (
        "pd_el_j3_complex",
        _free_complex("grad_eL_wrt_jastrow_3b_jmatrix_complex", ecp=False, source_mode=True),
        False,
    ),
    "el_ecp_j1": (
        "pd_el_ecp_j1_complex",
        _free_complex("grad_eL_ecp_wrt_jastrow_1b_param_complex", ecp=True, source_mode=True),
        True,
    ),
    "el_ecp_j2": (
        "pd_el_ecp_j2_complex",
        _free_complex("grad_eL_ecp_wrt_jastrow_2b_param_complex", ecp=True, source_mode=True),
        True,
    ),
    "el_ecp_j3": (
        "pd_el_ecp_j3_complex",
        _free_complex("grad_eL_ecp_wrt_jastrow_3b_jmatrix_complex", ecp=True, source_mode=True),
        True,
    ),
}


@pytest.mark.light
@pytest.mark.parametrize("method", sorted(_NATIVE_CTX_METHODS))
def test_complex_pd_adapter_native_ctx_matches_free_kernels(method):
    """The once-built native complex Jastrow tables equal the free kernels.

    Also witnesses the adapter routing: ``_RsComplexPdCtx`` holds the context for the
    Jastrow families only when it reports ``has_complex_param_deriv()``.
    """
    from jqmc._precision import get_tolerance_reduction_order
    from jqmc.jqmc_mcmc import _RsComplexPdCtx

    ham = _ham("twist_sphepgto_j123")
    wf = ham.wavefunction_data
    gem, jd, cd = wf.geminal_data, wf.jastrow_data, ham.coulomb_potential_data
    ctx = jqmc_rs.build_obs_ctx(gem, jd, cd, True, True, False, False, False, True)
    plain = jqmc_rs.build_obs_ctx(gem, jd, cd, True, True, False)
    assert ctx.has_complex_param_deriv() and not plain.has_complex_param_deriv()
    assert _RsComplexPdCtx(gem, jd, cd, ctx)._native_jastrow is ctx
    assert _RsComplexPdCtx(gem, jd, cd, plain)._native_jastrow is None
    name, free, ecp = _NATIVE_CTX_METHODS[method]
    ru, rd = _config(ham)
    w, gp = _one_move_mesh()
    got = _flatten_payload(getattr(ctx, name)(ru, rd, w, gp) if ecp else getattr(ctx, name)(ru, rd))
    ref = _flatten_payload(free(gem, jd, cd, ru, rd, w, gp))
    assert got.shape == ref.shape and got.size > 0
    assert np.isfinite(got).all() and np.isfinite(ref).all()
    assert np.abs(ref).max() > 0.0, "vacuous case: the free-kernel payload is identically zero"
    atol, rtol = get_tolerance_reduction_order(_ECP_ZONES, "strict")
    np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)


# Complex-twist Jastrow walker batches (``_pd_batch_base`` / ``_pd_batch_ecp`` on
# ``_RsComplexPdCtx``): method -> (fixture, adapter method, ECP).
_COMPLEX_PD_BATCH_METHODS = {
    "ok_j3": ("twist_sphepgto_j123", "pd_ok_j3", False),
    "el_j1": ("twist_sphepgto_j123", "pd_el_j1", False),
    "el_j2": ("twist_sphepgto_j123", "pd_el_j2", False),
    "el_j3": ("twist_sphepgto_j123", "pd_el_j3", False),
    "el_ecp_j1": ("twist_sphepgto_j123", "pd_el_ecp_j1", True),
    "el_ecp_j2": ("twist_sphepgto_j123", "pd_el_ecp_j2", True),
    "el_ecp_j3": ("twist_sphepgto_j123", "pd_el_ecp_j3", True),
    "ok_dtn": ("twist_sphepgto_jdtn", "pd_ok_dtn", False),
    "el_dtn": ("twist_sphepgto_jdtn", "pd_el_dtn", False),
    "el_ecp_dtn": ("twist_sphepgto_jdtn", "pd_el_ecp_dtn", True),
}


@pytest.mark.light
@pytest.mark.parametrize("method", sorted(_COMPLEX_PD_BATCH_METHODS))
def test_complex_pd_adapter_walker_batch_matches_per_walker(method):
    """The complex-twist adapter's walker batch equals its scalar method walker by walker.

    With the native context the batch runs on the context's rayon ``*_complex_batch``
    twin (the driver path). Each walker gets its own configuration and its own rotated
    ECP mesh, so a mis-indexed walker or mesh fails.
    """
    from jqmc._precision import get_tolerance_reduction_order
    from jqmc.jqmc_mcmc import _pd_batch_base, _pd_batch_ecp, _pd_stack, _RsComplexPdCtx

    fixture, name, ecp = _COMPLEX_PD_BATCH_METHODS[method]
    ham = _ham(fixture)
    wf = ham.wavefunction_data
    gem, jd, cd = wf.geminal_data, wf.jastrow_data, ham.coulomb_potential_data
    ctx = jqmc_rs.build_obs_ctx(gem, jd, cd, True, True, False, False, False, True)
    adapter = _RsComplexPdCtx(gem, jd, cd, ctx)
    assert adapter._native_jastrow is ctx and adapter._native_ctx is ctx
    configs = [_config(ham, seed=s) for s in (1, 2, 3)]
    ru_b = np.stack([c[0] for c in configs])
    rd_b = np.stack([c[1] for c in configs])
    w, gp = _one_move_mesh()
    rot = [np.linalg.qr(np.random.default_rng(s).normal(size=(3, 3)))[0] for s in (4, 5, 6)]
    gp_b = np.stack([gp @ (q * np.sign(np.linalg.det(q))) for q in rot])
    if ecp:
        ref = _pd_stack([getattr(adapter, name)(ru_b[k], rd_b[k], w, gp_b[k]) for k in range(3)])
    else:
        ref = _pd_stack([getattr(adapter, name)(ru_b[k], rd_b[k]) for k in range(3)])

    got = _pd_batch_ecp(adapter, name, ru_b, rd_b, w, gp_b) if ecp else _pd_batch_base(adapter, name, ru_b, rd_b)
    got_c, ref_c = _flatten_payload(got), _flatten_payload(ref)
    assert got_c.shape == ref_c.shape and got_c.size > 0
    assert np.isfinite(got_c).all() and np.isfinite(ref_c).all()
    assert np.abs(ref_c).max() > 0.0, "vacuous case: the per-walker payload is identically zero"
    walkers = [_flatten_payload(x) for x in (ref if isinstance(ref, tuple) else (ref,))]
    assert any(not np.array_equal(v.reshape(3, -1)[0], v.reshape(3, -1)[1]) for v in walkers if v.size), "walkers coincide"
    atol, rtol = get_tolerance_reduction_order(_ECP_ZONES, "strict")
    np.testing.assert_allclose(got_c, ref_c, atol=atol, rtol=rtol)
