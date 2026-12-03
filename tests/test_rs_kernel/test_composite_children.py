"""Real native AO composites keep every child in Python order."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.atomic_orbital import AOs_bspline_data, AOs_composite_data, AOs_plane_wave_data, compute_overlap_matrix
from jqmc.coulomb_potential import icosahedron_sym_mesh_Nv12
from jqmc.determinant import AGP_data, compute_geminal_all_elements
from jqmc.hamiltonians import compute_local_energy
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from jqmc.jqmc_mcmc import MCMC
from jqmc.molecular_orbital import MOs_data
from tests._orthonormal_fixture_mos import loewdin_rows
from tests.test_rs_kernel._rs_fixtures import rs_ham

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]

_DRIVER_STEPS = 2


def _walkers(ham):
    geminal = ham.wavefunction_data.geminal_data
    rng = np.random.default_rng(1456)
    up = rng.normal(scale=0.35, size=(5, geminal.num_electron_up, 3))
    down = rng.normal(scale=0.35, size=(5, geminal.num_electron_dn, 3))
    inverse = np.stack(
        [np.linalg.inv(np.asarray(compute_geminal_all_elements(geminal, u, d))) for u, d in zip(up, down, strict=True)]
    )
    return up, down, inverse


def _scaled_gto(aos):
    """Return a distinct copy of a GTO leaf with every exponent scaled by 1.7."""
    return aos._with_updated_basis_parameter("exponents", np.asarray(aos.radial.exponents) * 1.7)


def _ham(shape):
    if shape in {"mol_gto_gto", "gamma_pgto_pgto"}:
        pattern = "mol_ecp_cart_j123" if shape == "mol_gto_gto" else "pbc_gamma_sphepgto_j123"
        ham = rs_ham(pattern)
        wf = ham.wavefunction_data
        geminal = wf.geminal_data

        def duplicate(mo, seed):
            second = _scaled_gto(mo.aos_data)
            aos = AOs_composite_data.build((mo.aos_data, second))
            rng = np.random.default_rng(seed)
            trial = np.concatenate(
                (
                    np.asarray(mo.mo_coefficients),
                    rng.normal(scale=0.05, size=(mo.num_mo, int(second.num_ao))),
                ),
                axis=1,
            )
            coefficients = loewdin_rows(trial, np.asarray(compute_overlap_matrix(aos)))
            result = MOs_data(
                aos_data=aos,
                num_mo=mo.num_mo,
                mo_coefficients=coefficients,
            )
            result.sanity_check()
            return result

        geminal = geminal.replace(
            orb_data_up_spin=duplicate(geminal.orb_data_up_spin, 11),
            orb_data_dn_spin=duplicate(geminal.orb_data_dn_spin, 11),
        )
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    if shape == "gamma_pw_bspline":
        ham = rs_ham("pw_gamma_jnone")
        bspline_ham = rs_ham("bspline_gamma_jnone")
        wf = ham.wavefunction_data
        geminal = wf.geminal_data
        bspline_geminal = bspline_ham.wavefunction_data.geminal_data

        def combine(mo, bspline_mo, seed):
            aos = AOs_composite_data.build((mo.aos_data, bspline_mo.aos_data))
            rng = np.random.default_rng(seed)
            trial = np.concatenate(
                (
                    np.asarray(mo.mo_coefficients),
                    rng.normal(scale=0.05, size=(mo.num_mo, int(bspline_mo.aos_data.num_ao))),
                ),
                axis=1,
            )
            coefficients = loewdin_rows(trial, np.asarray(compute_overlap_matrix(aos)))
            result = MOs_data(aos_data=aos, num_mo=mo.num_mo, mo_coefficients=coefficients)
            result.sanity_check()
            return result

        geminal = geminal.replace(
            orb_data_up_spin=combine(geminal.orb_data_up_spin, bspline_geminal.orb_data_up_spin, 7),
            orb_data_dn_spin=combine(geminal.orb_data_dn_spin, bspline_geminal.orb_data_dn_spin, 7),
        )
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    if shape in {"gamma_pw_pw", "gamma_bspline_bspline"}:
        pattern = "pw_gamma_jnone" if shape == "gamma_pw_pw" else "bspline_gamma_jnone"
        ham = rs_ham(pattern)
        wf = ham.wavefunction_data
        geminal = wf.geminal_data

        def duplicate_extra(mo):
            children = tuple(getattr(mo.aos_data, "children", (mo.aos_data,)))
            source = children[-1]
            if isinstance(source, AOs_plane_wave_data):
                g_indices = np.asarray(source._g_indices, dtype=np.int64).reshape(-1, 3).copy()
                g_indices[:, 0] += 2 * int(np.max(np.abs(g_indices))) + 3
                second = source.replace(_g_indices=tuple(int(value) for value in g_indices.ravel()))
            elif isinstance(source, AOs_bspline_data):
                coefficients = np.asarray(source.spline_coefficients).reshape((int(source.num_ao), *source.spline_shape))
                second = source.replace(
                    spline_coefficients=np.roll(coefficients, shift=(1, 2, 3), axis=(1, 2, 3)).reshape(int(source.num_ao), -1)
                )
            else:
                raise AssertionError(f"unexpected repeated extra child {type(source).__name__}")
            start = sum(int(child.num_ao) for child in children[:-1])
            stop = start + int(source.num_ao)
            coefficients = np.asarray(mo.mo_coefficients)
            left = coefficients.copy()
            left[:, start:stop] *= 0.5
            split = left[:, start:stop].copy()
            aos = AOs_composite_data.build((*children, second))
            orthonormal = loewdin_rows(np.concatenate((left, split), axis=1), np.asarray(compute_overlap_matrix(aos)))
            second_start = coefficients.shape[1]
            assert np.linalg.norm(orthonormal[:, start:stop]) > 1.0e-8
            assert np.linalg.norm(orthonormal[:, second_start:]) > 1.0e-8
            result = MOs_data(
                aos_data=aos,
                num_mo=mo.num_mo,
                mo_coefficients=orthonormal,
            )
            result.sanity_check()
            return result

        geminal = geminal.replace(
            orb_data_up_spin=duplicate_extra(geminal.orb_data_up_spin),
            orb_data_dn_spin=duplicate_extra(geminal.orb_data_dn_spin),
        )
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    if shape == "gamma_bspline_pgto_pw":
        ham = rs_ham("pbc_composite_jnone")
        bspline_ham = rs_ham("bspline_gamma_jnone")
        wf = ham.wavefunction_data
        geminal = wf.geminal_data
        bspline_geminal = bspline_ham.wavefunction_data.geminal_data

        def insert_bspline(mo, bspline_mo, seed):
            pgto, pw = tuple(mo.aos_data.children)
            bspline = bspline_mo.aos_data
            aos = AOs_composite_data.build((bspline, pgto, pw))
            coefficients = np.asarray(mo.mo_coefficients)
            pgto_count = int(pgto.num_ao)
            rng = np.random.default_rng(seed)
            trial = np.concatenate(
                (
                    rng.normal(scale=0.05, size=(mo.num_mo, int(bspline.num_ao))),
                    coefficients[:, :pgto_count],
                    coefficients[:, pgto_count:],
                ),
                axis=1,
            )
            orthonormal = loewdin_rows(trial, np.asarray(compute_overlap_matrix(aos)))
            result = MOs_data(aos_data=aos, num_mo=mo.num_mo, mo_coefficients=orthonormal)
            result.sanity_check()
            return result

        geminal = geminal.replace(
            orb_data_up_spin=insert_bspline(geminal.orb_data_up_spin, bspline_geminal.orb_data_up_spin, 1),
            orb_data_dn_spin=insert_bspline(geminal.orb_data_dn_spin, bspline_geminal.orb_data_dn_spin, 1),
        )
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    if shape in {"gamma_raw_pw", "gamma_raw_pgto_pw"}:
        pattern = "pw_gamma_jnone" if shape == "gamma_raw_pw" else "pbc_composite_jnone"
        ham = rs_ham(pattern)
        wf = ham.wavefunction_data
        old = wf.geminal_data
        geminal = AGP_data.convert_from_MOs_to_AOs(old.to_AGP()).normalized()
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    if shape == "mol_cart_sphe":
        ham = rs_ham("mol_h2_cart_sd_jnone")
        spherical_ham = rs_ham("mol_sphe_sd_jnone")
        wf = ham.wavefunction_data
        geminal = wf.geminal_data
        spherical = spherical_ham.wavefunction_data.geminal_data

        def combine(mo, spherical_mo, seed):
            aos = AOs_composite_data.build((mo.aos_data, spherical_mo.aos_data))
            rng = np.random.default_rng(seed)
            trial = np.concatenate(
                (
                    np.asarray(mo.mo_coefficients),
                    rng.normal(scale=0.05, size=(mo.num_mo, int(spherical_mo.aos_data.num_ao))),
                ),
                axis=1,
            )
            orthonormal = loewdin_rows(trial, np.asarray(compute_overlap_matrix(aos)))
            result = MOs_data(aos_data=aos, num_mo=mo.num_mo, mo_coefficients=orthonormal)
            result.sanity_check()
            return result

        geminal = geminal.replace(
            orb_data_up_spin=combine(geminal.orb_data_up_spin, spherical.orb_data_up_spin, 3),
            orb_data_dn_spin=combine(geminal.orb_data_dn_spin, spherical.orb_data_dn_spin, 3),
        )
        ham = ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
        ham.sanity_check()
        return ham
    raise AssertionError(f"unknown composite shape {shape}")


@pytest.mark.parametrize(
    "shape",
    [
        "mol_gto_gto",
        "mol_cart_sphe",
        "gamma_pgto_pgto",
        "gamma_pw_bspline",
        "gamma_pw_pw",
        "gamma_bspline_bspline",
        "gamma_bspline_pgto_pw",
        "gamma_raw_pw",
        "gamma_raw_pgto_pw",
    ],
)
def test_composite_observables_match_xla(shape):
    """Every native observable consumes every real composite child."""
    import jax
    import jqmc_rs

    from jqmc import derivatives
    from jqmc.derivatives.bridge import _reduce_c_param_grads
    from jqmc.jqmc_mcmc import _rs_native_c_param_grads
    from tests.test_rs_kernel.test_vmc_forces import _jax_ref, _jax_ref_pulay
    from tests.test_rs_kernel.test_vmc_stress import _ATOL_PBC, _RTOL_PBC, _jax_stress

    ham = _ham(shape)
    up, down, inverse = _walkers(ham)
    wf = ham.wavefunction_data
    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        bool(ham.structure_data.pbc_flag),
        bool(ham.structure_data.pbc_flag),
        want_force=True,
    )
    mesh = icosahedron_sym_mesh_Nv12
    points = np.tile(np.asarray(mesh.grid_points)[None], (len(up), 1, 1))
    native = np.asarray(ctx.e_L_batch(up, down, np.asarray(mesh.weights), points, inverse))
    reference = np.asarray(
        [compute_local_energy(ham, jnp.asarray(u), jnp.asarray(d), jnp.eye(3)) for u, d in zip(up, down, strict=True)]
    )
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "det_eval", "jastrow_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(native, reference, atol=atol, rtol=rtol)
    if ham.structure_data.pbc_flag:
        native_force = ctx.grad_e_L_pbc_batch(up, down, np.asarray(mesh.weights), points, inverse)
        native_pulay = ctx.grad_ln_psi_pbc_batch(up, down, inverse)
        native_stress = ctx.grad_e_L_eps_pbc_batch(up, down, np.asarray(mesh.weights), points, inverse)
        native_stress_pulay = ctx.grad_ln_psi_eps_pbc_batch(up, down, inverse)
        stress_reference, stress_pulay_reference = _jax_stress(ham, up[0], down[0], np.eye(3), inverse[0])
        np.testing.assert_allclose(
            np.asarray(native_stress)[0], stress_reference, atol=_ATOL_PBC, rtol=_RTOL_PBC, err_msg=f"{shape}/HF stress"
        )
        np.testing.assert_allclose(
            np.asarray(native_stress_pulay)[0],
            stress_pulay_reference,
            atol=_ATOL_PBC,
            rtol=_RTOL_PBC,
            err_msg=f"{shape}/Pulay stress",
        )
    elif ham.coulomb_potential_data.ecp_flag:
        native_force = ctx.grad_e_L_ecp_batch(up, down, np.asarray(mesh.weights), points, inverse)
        native_pulay = ctx.grad_ln_psi_batch(up, down, inverse)
    else:
        native_force = ctx.grad_e_L_ae_batch(up, down, inverse)
        native_pulay = ctx.grad_ln_psi_batch(up, down, inverse)
    force_reference = _jax_ref(ham, up[0], down[0], inverse[0])
    pulay_reference = _jax_ref_pulay(ham, up[0], down[0], inverse[0])
    force_atol, force_rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "ao_grad_lap", "det_eval", "jastrow_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    for actual, expected in zip(native_force, force_reference, strict=True):
        np.testing.assert_allclose(np.asarray(actual)[0], expected, atol=force_atol, rtol=force_rtol)
    for actual, expected in zip(native_pulay, pulay_reference, strict=True):
        np.testing.assert_allclose(np.asarray(actual)[0], expected, atol=force_atol, rtol=force_rtol)

    flags = dict.fromkeys(derivatives._PARAM_FLAG_KEYS, False)
    flags.update(
        opt_geminal=True,
        opt_lambda_basis_exp=True,
        opt_lambda_basis_coeff=True,
    )
    declared = {
        block.name
        for block in wf.get_variational_blocks(
            state_token=(f"real-composite-param-parity-{shape}", 0),
            **flags,
        )
    }
    parameter_ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        False,
        bool(ham.structure_data.pbc_flag),
        False,
        False,
        False,
        True,
    )
    for quantity in ("ln_Psi", "e_L"):
        if quantity == "ln_Psi":
            automatic = derivatives.compute_grad_ln_Psi(ham, up[0], down[0], flags, analytic=True)["c"]
        else:
            automatic = derivatives.compute_grad_e_L(ham, up[0], down[0], jnp.eye(3), flags, analytic=True)["c"]
        automatic = _reduce_c_param_grads(
            wf,
            jax.tree_util.tree_map(lambda value: jnp.expand_dims(value, 0), automatic),
            1,
            flags,
        )
        automatic = {name: value for name, value in automatic.items() if name in declared}
        native_parameters = _rs_native_c_param_grads(
            parameter_ctx,
            ham,
            [up[0]],
            [down[0]],
            flags,
            1,
            quantity=quantity,
            ecp_flag=bool(ham.coulomb_potential_data.ecp_flag),
            ecp_w=np.asarray(mesh.weights),
            ecp_gp=np.asarray(mesh.grid_points),
            rts_b=[np.eye(3)],
            complex_twist=False,
        )
        native_parameters = {name: value for name, value in native_parameters.items() if name in declared}
        assert set(native_parameters) == set(automatic) == declared
        for name in sorted(declared):
            np.testing.assert_allclose(
                np.asarray(native_parameters[name]),
                np.asarray(automatic[name]),
                atol=force_atol,
                rtol=force_rtol,
                err_msg=f"{shape}/{quantity}/{name}",
            )


@pytest.mark.parametrize(
    "shape",
    [
        "mol_gto_gto",
        "mol_cart_sphe",
        "gamma_pgto_pgto",
        "gamma_pw_bspline",
        "gamma_pw_pw",
        "gamma_bspline_bspline",
        "gamma_bspline_pgto_pw",
        "gamma_raw_pw",
        "gamma_raw_pgto_pw",
    ],
)
def test_composite_gfmc_measurement_matches_xla(shape, monkeypatch, tmp_path):
    """The native GFMC measurement equals the production XLA measurement on one fixed walker."""
    import jqmc_rs

    from tests.test_rs_kernel.test_gfmc import _prod_eL_bL

    monkeypatch.chdir(tmp_path)
    ham = _ham(shape)
    up, down, _ = _walkers(ham)
    up, down = up[0], down[0]
    wf = ham.wavefunction_data
    if ham.coulomb_potential_data.ecp_flag:
        mesh = icosahedron_sym_mesh_Nv12
        native = jqmc_rs._gfmc_lrdmc_ecp(
            wf.geminal_data,
            wf.jastrow_data,
            ham.coulomb_potential_data,
            up,
            down,
            0.3,
            np.eye(3),
            np.asarray(mesh.weights),
            np.asarray(mesh.grid_points),
            1,
        )[0]
    else:
        native = jqmc_rs._gfmc_lrdmc_ae(
            wf.geminal_data,
            wf.jastrow_data,
            ham.coulomb_potential_data,
            up,
            down,
            0.3,
            np.eye(3),
        )[0]
    reference = _prod_eL_bL(ham, up, down, 0.3, "tmove")[0].real
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "det_eval", "jastrow_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(native, reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize("driver", ["MCMC", "GFMC_n", "GFMC_t"])
@pytest.mark.parametrize(
    "shape",
    [
        "mol_gto_gto",
        "mol_cart_sphe",
        "gamma_pgto_pgto",
        "gamma_pw_bspline",
        "gamma_pw_pw",
        "gamma_bspline_bspline",
        "gamma_bspline_pgto_pw",
        "gamma_raw_pw",
        "gamma_raw_pgto_pw",
    ],
)
def test_composite_driver_runs(shape, driver, monkeypatch, tmp_path):
    """Each production driver accepts a two-GTO determinant and stores the XLA energy at its walkers."""
    monkeypatch.chdir(tmp_path)
    ham = _ham(shape)
    common = dict(
        hamiltonian_data=ham,
        num_walkers=1,
        mcmc_seed=1456,
        comput_position_deriv=False,
        random_discretized_mesh=False,
    )
    if driver == "MCMC":
        sampler = MCMC(**common, Dt=2.0, epsilon_AS=0.0)
        sampler.run(num_mcmc_steps=_DRIVER_STEPS)
        up = np.asarray(sampler._MCMC__latest_r_up_carts)
        down = np.asarray(sampler._MCMC__latest_r_dn_carts)
    elif driver == "GFMC_n":
        sampler = GFMC_n(
            **common,
            alat=0.3,
            non_local_move="tmove",
            num_mcmc_per_measurement=1,
            E_scf=-1.0,
            num_gfmc_collect_steps=1,
        )
        sampler.run(num_mcmc_steps=_DRIVER_STEPS)
        up = np.asarray(sampler._latest_r_up_carts)
        down = np.asarray(sampler._latest_r_dn_carts)
    else:
        sampler = GFMC_t(
            **common,
            alat=0.3,
            tau=0.05,
            non_local_move="tmove",
            num_gfmc_collect_steps=1,
        )
        sampler.run(num_mcmc_steps=_DRIVER_STEPS)
        up = np.asarray(sampler._latest_r_up_carts)
        down = np.asarray(sampler._latest_r_dn_carts)
    stored = np.asarray(sampler.e_L if driver == "MCMC" else sampler._stored_e_L)[-1]
    assert np.all(np.isfinite(stored))
    if driver == "MCMC":
        reference = np.asarray(
            [compute_local_energy(ham, jnp.asarray(u), jnp.asarray(d), jnp.eye(3)) for u, d in zip(up, down, strict=True)]
        )
    else:
        from tests.test_rs_kernel.test_gfmc import _prod_eL_bL

        reference = np.asarray([_prod_eL_bL(ham, u, d, 0.3, "tmove")[0].real for u, d in zip(up, down, strict=True)])
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "det_eval", "jastrow_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(stored, reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize("shape", ["gamma_pgto_pgto", "gamma_raw_pw"])
def test_gfmc_position_derivatives_match_xla(shape, monkeypatch):
    """Production GFMC force/stress keeps repeated pGTO and raw PW on generic mesh paths."""
    from tests.test_rs_kernel.test_gfmc_chain_modes import _assert_gfmc_force_stress_driver_pair

    _assert_gfmc_force_stress_driver_pair(
        "t",
        shape,
        _ham(shape),
        monkeypatch,
    )
