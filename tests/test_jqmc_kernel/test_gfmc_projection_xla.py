"""XLA rows moved from ``tests/test_rs_kernel/test_gfmc_projection.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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

from __future__ import annotations


from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell
from tests.test_rs_kernel.conftest import assert_native_ran
from tests.test_rs_kernel.conftest import assert_no_native_ran
from tests.test_rs_kernel.conftest import native_ctx_spy
import jax.numpy as jnp
import numpy as np
import pytest
from tests.test_rs_kernel.test_gfmc_projection import (
    _EL_ZONES,
    _backend_env,
    _cfg,
    _gfmc_projection_tolerance,
    _xla_interval_n,
    _xla_step,
)

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.heavy
@pytest.mark.parametrize("algorithm", ["conventional", "load-balanced"])
@pytest.mark.parametrize("backend", ["xla"])
def test_novar0_propagation_and_measurement_energies_are_routed_separately(algorithm, backend):
    """At novar=0, both production GFMC algorithms and both backends must use the
    clipped lattice local energy only for propagation, while storing the continuum
    local energy as the measurement observable.

    The committed ``tests/trexio_example_files/N_ae_ccpvdz_cart.h5`` fixture is
    evaluated at seed 0, scale 0.5, ``alat=0.30``, and ``tau=0.001``. This forces a mixed
    per-electron sign-flip mask and separates the two local energies by about 21 Ha,
    so swapping the routes cannot pass through a zero-variance coincidence. The
    XLA replay gives the expected measurement and propagation weight, using the
    production closure for the propagation energy. The same GDD guarantee also
    requires ``test_novar0_propagation_matches_independent_leaf_assembly`` to
    anchor that closure against independently summed leaf terms at the initial
    and first-hop states. This routing test rejects the two deliberately swapped
    formulas and proves that the requested production backend interval ran.
    """
    ham = _build_ham_for_cell("N_ae_ccpvdz_cart.h5", False, None, "SD")
    r_up0, r_dn0 = _cfg(ham, seed=0, scale=0.5)
    alat = 0.30
    # The fixed-key first escape time is about 0.00429, so 0.001 guarantees one
    # no-hop sub-step while keeping the two exponential weights well separated
    # even under the centrally declared mixed-precision tolerance.
    tau = 1.0e-3
    e_scf = -1.0
    atol, rtol = _gfmc_projection_tolerance(_EL_ZONES)
    initial = _xla_step(ham, r_up0, r_dn0, alat, np.eye(3), "tmove")

    n_flip = int(np.count_nonzero(initial["sign_flip"]))
    assert 0 < n_flip < int(initial["sign_flip"].size), "fixture must force the mixed sign-flip branch"
    assert not np.isclose(initial["e_L"], initial["e_L_meas"], atol=atol, rtol=rtol), (
        "propagation and measurement energies are degenerate; the split test is vacuous",
        initial["e_L"],
        initial["e_L_meas"],
    )

    env_mode = "jax" if backend == "xla" else "fast"
    with _backend_env(env_mode):
        if algorithm == "conventional":
            from jqmc.jqmc_gfmc import GFMC_t

            g = GFMC_t(
                hamiltonian_data=ham,
                num_walkers=1,
                num_gfmc_collect_steps=2,
                mcmc_seed=34,
                tau=tau,
                alat=alat,
                random_discretized_mesh=False,
                non_local_move="tmove",
            )
            g._latest_r_up_carts = jnp.asarray(r_up0[np.newaxis, ...])
            g._latest_r_dn_carts = jnp.asarray(r_dn0[np.newaxis, ...])
            expected_measurement = initial["e_L_meas"]
            expected_propagation = initial["e_L"]
            expected_weight = float(np.exp(-tau * expected_propagation))
            wrong_weight = float(np.exp(-tau * expected_measurement))
            expected_r_up = r_up0
            expected_r_dn = r_dn0
            with native_ctx_spy() as counts:
                g.run(num_mcmc_steps=1)
        else:
            from jqmc.jqmc_gfmc import GFMC_n

            g = GFMC_n(
                hamiltonian_data=ham,
                num_walkers=1,
                num_mcmc_per_measurement=1,
                num_gfmc_collect_steps=2,
                mcmc_seed=34,
                E_scf=e_scf,
                alat=alat,
                random_discretized_mesh=False,
                non_local_move="tmove",
            )
            g._latest_r_up_carts = jnp.asarray(r_up0[np.newaxis, ...])
            g._latest_r_dn_carts = jnp.asarray(r_dn0[np.newaxis, ...])
            initial_key = np.asarray(g._jax_PRNG_key_list[0], dtype=np.uint32).copy()
            ref = _xla_interval_n(ham, r_up0, r_dn0, alat, e_scf, 1, initial_key, "tmove")
            expected_measurement = ref["e_L"]
            expected_propagation = ref["e_L_propagation"]
            expected_weight = ref["w_L"]
            wrong_v_diag = initial["e_L_meas"] - initial["b_L"]
            wrong_weight = (-initial["b_L"]) / (wrong_v_diag - e_scf)
            expected_r_up = ref["r_up"]
            expected_r_dn = ref["r_dn"]
            with native_ctx_spy() as counts:
                g.run(num_mcmc_steps=1)

    assert_backend_route = assert_no_native_ran if backend == "xla" else assert_native_ran
    assert_backend_route(counts, f"GFMC {algorithm} novar=0 split {backend} route")

    e_driver = float(np.real(np.asarray(g._stored_e_L).ravel()[0]))
    w_driver = float(np.asarray(g._stored_w_L).ravel()[0])
    np.testing.assert_allclose(np.asarray(g._latest_r_up_carts)[0], expected_r_up, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(g._latest_r_dn_carts)[0], expected_r_dn, atol=atol, rtol=rtol)
    assert not np.isclose(expected_measurement, expected_propagation, atol=atol, rtol=rtol), (
        "final measurement and propagation energies must remain distinguishable",
        expected_measurement,
        expected_propagation,
    )
    assert not np.isclose(expected_weight, wrong_weight, atol=atol, rtol=rtol), (
        "propagation and measurement weight formulas are degenerate",
        expected_weight,
        wrong_weight,
    )
    np.testing.assert_allclose(e_driver, expected_measurement, atol=atol, rtol=rtol)
    np.testing.assert_allclose(w_driver, expected_weight, atol=atol, rtol=rtol)
    assert not np.isclose(e_driver, expected_propagation, atol=atol, rtol=rtol)
    assert not np.isclose(w_driver, wrong_weight, atol=atol, rtol=rtol)
