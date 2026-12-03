"""Complex native AO composites keep every child in Python order."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc import derivatives
from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.atomic_orbital import AOs_composite_data, compute_overlap_matrix
from jqmc.coulomb_potential import icosahedron_sym_mesh_Nv12
from jqmc.derivatives.bridge import _collect_c_param_derivative_sources
from jqmc.determinant import compute_geminal_all_elements
from jqmc.hamiltonians import compute_local_energy
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from jqmc.jqmc_mcmc import MCMC, _rs_native_c_param_grads, _RsComplexPdCtx
from jqmc.molecular_orbital import MOs_data
from tests._orthonormal_fixture_mos import loewdin_rows
from tests.test_rs_kernel._rs_fixtures import rs_ham

pytestmark = [pytest.mark.heavy, pytest.mark.with_chdir]

_DRIVER_STEPS = 2

_SHAPES = (
    "twist_pgto_pgto",
    "twist_pgto_x3",
    "twist_pw_bspline",
    "twist_pw_pgto_bspline",
    "twist_bspline_bspline",
)


def _walkers(ham):
    geminal = ham.wavefunction_data.geminal_data
    positions = np.asarray(ham.structure_data.positions, dtype=float)
    rng = np.random.default_rng(1456)
    up = positions[rng.integers(0, len(positions), (5, geminal.num_electron_up))] + rng.normal(
        scale=0.35, size=(5, geminal.num_electron_up, 3)
    )
    down = positions[rng.integers(0, len(positions), (5, geminal.num_electron_dn))] + rng.normal(
        scale=0.35, size=(5, geminal.num_electron_dn, 3)
    )
    inverse = np.stack(
        [np.linalg.inv(np.asarray(compute_geminal_all_elements(geminal, u, d))) for u, d in zip(up, down, strict=True)]
    )
    return np.ascontiguousarray(up), np.ascontiguousarray(down), np.ascontiguousarray(inverse)


def _scaled_gto(aos, factor):
    """Return a distinct pGTO child with scaled radial exponents."""
    return aos._with_updated_basis_parameter("exponents", np.asarray(aos.radial.exponents) * factor)


def _composite_mo(children, source_mos, weights):
    aos = AOs_composite_data.build(tuple(children))
    trial = np.concatenate(
        [
            np.asarray(mo.mo_coefficients)[:, : int(child.num_ao)] * weight
            for child, mo, weight in zip(children, source_mos, weights, strict=True)
        ],
        axis=1,
    )
    coefficients = loewdin_rows(trial, np.asarray(compute_overlap_matrix(aos)))
    result = MOs_data(aos_data=aos, num_mo=source_mos[0].num_mo, mo_coefficients=coefficients)
    result.sanity_check()
    return result


def _ham(shape):
    pgto_ham = rs_ham("twist_sphepgto_jnone")
    pw_ham = rs_ham("pw_twist_jnone")
    bspline_ham = rs_ham("bspline_twist_jnone")
    wf = pgto_ham.wavefunction_data
    geminal = wf.geminal_data

    def combine_spin(pgto_mo, pw_mo, bspline_mo):
        pgto = pgto_mo.aos_data
        pw = pw_mo.aos_data.replace(structure_data=pgto.structure_data)
        bspline = bspline_mo.aos_data.replace(structure_data=pgto.structure_data)
        if shape == "twist_pgto_pgto":
            children = (pgto, _scaled_gto(pgto, 1.7))
            sources = (pgto_mo, pgto_mo)
            weights = (0.8, 0.2)
        elif shape == "twist_pgto_x3":
            children = (pgto, _scaled_gto(pgto, 1.7), _scaled_gto(pgto, 2.3))
            sources = (pgto_mo, pgto_mo, pgto_mo)
            weights = (0.75, 0.2, 0.05)
        elif shape == "twist_pw_bspline":
            children = (pw, bspline)
            sources = (pw_mo, bspline_mo)
            weights = (0.8, 0.2)
        elif shape == "twist_pw_pgto_bspline":
            children = (pw, pgto, bspline)
            sources = (pw_mo, pgto_mo, bspline_mo)
            weights = (0.65, 0.25, 0.1)
        elif shape == "twist_bspline_bspline":
            children = (bspline, bspline)
            sources = (bspline_mo, bspline_mo)
            weights = (0.75, 0.25)
        else:
            raise AssertionError(f"unknown complex composite shape {shape}")
        return _composite_mo(children, sources, weights)

    pw_geminal = pw_ham.wavefunction_data.geminal_data
    bspline_geminal = bspline_ham.wavefunction_data.geminal_data
    geminal = geminal.replace(
        orb_data_up_spin=combine_spin(
            geminal.orb_data_up_spin,
            pw_geminal.orb_data_up_spin,
            bspline_geminal.orb_data_up_spin,
        ),
        orb_data_dn_spin=combine_spin(
            geminal.orb_data_dn_spin,
            pw_geminal.orb_data_dn_spin,
            bspline_geminal.orb_data_dn_spin,
        ),
    )
    ham = pgto_ham.replace(wavefunction_data=wf.replace(geminal_data=geminal))
    ham.sanity_check()
    return ham


@pytest.mark.parametrize("shape", _SHAPES)
def test_composite_complex_observables_match_xla(shape):
    """Complex e_L, force, stress and every published parameter block match XLA."""
    import jqmc_rs

    from jqmc.wavefunction import evaluate_ln_wavefunction
    from tests.test_rs_kernel.test_vmc_complex_extra_first_force import _ad_references
    from tests.test_rs_kernel.test_vmc_complex_extra_first_stress import _strain_ad

    ham = _ham(shape)
    up, down, inverse = _walkers(ham)
    wf = ham.wavefunction_data
    mesh = icosahedron_sym_mesh_Nv12
    weights = np.asarray(mesh.weights)
    points = np.tile(np.asarray(mesh.grid_points)[None], (len(up), 1, 1))
    ctx = jqmc_rs.build_obs_ctx(
        wf.geminal_data,
        wf.jastrow_data,
        ham.coulomb_potential_data,
        True,
        True,
        True,
        want_force=True,
    )
    native = np.asarray(ctx.e_L_complex_batch(up, down, weights, points, inverse))
    reference = np.asarray(
        [compute_local_energy(ham, jnp.asarray(u), jnp.asarray(d), jnp.eye(3)) for u, d in zip(up, down, strict=True)]
    )
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "ao_grad_lap", "det_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(native, reference, atol=atol, rtol=rtol)

    force = ctx.grad_e_L_pbc_complex_batch(up, down, weights, points, inverse)
    pulay = ctx.grad_ln_psi_pbc_complex_batch(up, down, inverse)
    pulay_r, force_r, force_up, force_down = _ad_references(ham, up[0], down[0])
    np.testing.assert_allclose(np.asarray(pulay[0])[0], pulay_r, atol=atol, rtol=rtol)
    for actual, expected in zip(force, (force_r, force_up, force_down), strict=True):
        np.testing.assert_allclose(np.asarray(actual)[0], expected, atol=atol, rtol=rtol)
    # Phase boundary. Kept to the end of the case, the XLA executables of twist_pgto_x3 hold
    # about 37.7k of the 65530 ``vm.max_map_count`` VMAs, more than the half that
    # ``tests/conftest.py::_bound_xla_executable_address_space`` guarantees free at a test
    # boundary. The compared values are NumPy now, so the executables are released here and
    # after the stress phase.
    jax.clear_caches()

    stress = np.asarray(ctx.grad_e_L_eps_pbc_complex_batch(up, down, weights, points, inverse))[0]
    stress_pulay = np.asarray(ctx.grad_ln_psi_eps_pbc_complex_batch(up, down, inverse))[0]
    stress_reference = _strain_ad(
        ham,
        up[0],
        down[0],
        lambda strained, u, d: jnp.real(compute_local_energy(strained, u, d, jnp.eye(3))),
    )
    stress_pulay_reference = _strain_ad(
        ham,
        up[0],
        down[0],
        lambda strained, u, d: jnp.real(evaluate_ln_wavefunction(strained.wavefunction_data, u, d)),
    )
    np.testing.assert_allclose(stress, stress_reference, atol=atol, rtol=rtol)
    np.testing.assert_allclose(stress_pulay, stress_pulay_reference, atol=atol, rtol=rtol)
    jax.clear_caches()

    flags = dict.fromkeys(derivatives._PARAM_FLAG_KEYS, False)
    flags.update(opt_geminal=True, opt_lambda_basis_exp=True, opt_lambda_basis_coeff=True)
    blocks = tuple(wf.get_variational_blocks(state_token=(f"complex-composite-param-parity-{shape}", 0), **flags))
    declared = {block.name for block in blocks}
    parameter_ctx = _RsComplexPdCtx(wf.geminal_data, wf.jastrow_data, ham.coulomb_potential_data)
    for quantity in ("ln_Psi", "e_L"):
        if quantity == "ln_Psi":
            automatic = derivatives.compute_grad_ln_Psi(ham, up[0], down[0], flags, analytic=True, source_mode=True)["c"]
        else:
            automatic = derivatives.compute_grad_e_L(
                ham,
                up[0],
                down[0],
                jnp.eye(3),
                flags,
                analytic=True,
                source_mode=True,
            )["c"]
        automatic = _collect_c_param_derivative_sources(
            wf,
            jax.tree_util.tree_map(lambda value: jnp.expand_dims(value, 0), automatic),
            blocks,
            1,
            flags,
        )
        native_parameters = _rs_native_c_param_grads(
            parameter_ctx,
            ham,
            [up[0]],
            [down[0]],
            flags,
            1,
            quantity=quantity,
            ecp_flag=bool(ham.coulomb_potential_data.ecp_flag),
            ecp_w=weights,
            ecp_gp=np.asarray(mesh.grid_points),
            rts_b=[np.eye(3)],
            complex_twist=True,
            source_blocks=blocks,
        )
        assert {source.name for source in native_parameters} == {source.name for source in automatic} == declared
        for native_source, automatic_source in zip(native_parameters, automatic, strict=True):
            assert native_source.name == automatic_source.name
            for component in ("direct", "d_p", "d_pbar"):
                actual = getattr(native_source, component)
                expected = getattr(automatic_source, component)
                assert (actual is None) == (expected is None)
                if expected is not None:
                    np.testing.assert_allclose(
                        np.asarray(actual),
                        np.asarray(expected),
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"{shape}/{quantity}/{native_source.name}.{component}",
                    )


@pytest.mark.parametrize("shape", _SHAPES)
def test_composite_complex_gfmc_measurement_matches_xla(shape, monkeypatch, tmp_path):
    """The native complex GFMC measurement equals the production XLA measurement."""
    import jqmc_rs

    from tests.test_rs_kernel.test_gfmc import _prod_eL_bL

    monkeypatch.chdir(tmp_path)
    ham = _ham(shape)
    up, down, _ = _walkers(ham)
    up, down = up[0], down[0]
    wf = ham.wavefunction_data
    mesh = icosahedron_sym_mesh_Nv12
    native_re, native_im, *_ = jqmc_rs._gfmc_lrdmc_ecp_complex(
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
    )
    reference = _prod_eL_bL(ham, up, down, 0.3, "tmove")[0]
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "ao_grad_lap", "det_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(complex(native_re, native_im).real, reference.real, atol=atol, rtol=rtol)


@pytest.mark.parametrize("driver", ["MCMC", "GFMC_n", "GFMC_t"])
@pytest.mark.parametrize("shape", _SHAPES)
def test_composite_complex_driver_runs(shape, driver, monkeypatch, tmp_path):
    """Each production driver accepts the complex composite and stores XLA e_L at its final walkers."""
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
    if driver == "MCMC":
        reference = np.asarray(
            [compute_local_energy(ham, jnp.asarray(u), jnp.asarray(d), jnp.eye(3)) for u, d in zip(up, down, strict=True)]
        )
    else:
        from tests.test_rs_kernel.test_gfmc import _prod_eL_bL

        reference = np.asarray([_prod_eL_bL(ham, u, d, 0.3, "tmove")[0] for u, d in zip(up, down, strict=True)])
    atol, rtol = get_tolerance_xla_rust_consistency(
        ("ao_eval", "ao_grad_lap", "det_eval", "coulomb", "wf_kinetic"), level="strict"
    )
    np.testing.assert_allclose(stored, reference, atol=atol, rtol=rtol)
