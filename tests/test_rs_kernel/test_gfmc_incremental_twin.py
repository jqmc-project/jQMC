"""Incremental interval potential of the native GFMC drivers versus the debug drivers.

IMPL-GFMC-INCREMENTAL-TWIN-001. The native projection interval carries the
diagonal potential across hops -- the Ewald ee structure-factor state plus
per-electron ei / local-ECP rows on periodic cells, the one-electron
bare-Coulomb deltas on molecules -- each advanced by a one-electron delta after
the categorical hop. The oracle is the debug driver of the same algorithm
(``_GFMC_t_debug`` / ``_GFMC_n_debug``), which recomputes every diagonal
potential at every sub-step with the XLA kernels and has no carried state.

The production ``GFMC_t`` / ``GFMC_n`` run on the native CPU backend (asserted
by the route spy) and the debug driver run with the same Hamiltonian, seed,
walkers, start and number of steps. Under the GFMC Rust-vs-XLA parity policy
(``get_tolerance_xla_rust_consistency(zones, "medium")`` with the zones of
``test_gfmc_projection.py``; ``e_L2`` with the squared-observable widening):

1. **Walk.** PRNG keys are byte-identical; walkers agree within
   ``ATOL_PYTHON_FP64_LOOSE`` / ``RTOL_PYTHON_FP64_ZERO``.
2. **Stored observables.** The stored per-step ``w_L`` / ``e_L`` / ``e_L2``
   agree, real and imaginary parts separately.
3. **Liveness (anti-vacuity).** The native interval ran, and the driver reports
   positive per-walker applied-update counts ``_latest_gfmc_pot_updates``
   (exactly ``num_mcmc_per_measurement`` for GFMC_n, which hops unconditionally),
   so the carried route actually ran.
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

import numpy as np
import pytest

from jqmc._precision import get_tolerance_squared_observable, get_tolerance_xla_rust_consistency
from jqmc._setting import ATOL_PYTHON_FP64_LOOSE, RTOL_PYTHON_FP64_ZERO
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t, _GFMC_n_debug, _GFMC_t_debug
from tests.test_jqmc_kernel.test_gfmc_incremental_twin_xla import _driver
from tests.test_rs_kernel._route_spy import assert_native_ran, install_ctx_spy
from tests.test_rs_kernel.test_gfmc_projection import _EL_ZONES_J, _EL_ZONES_PBC, _cell_state

pytestmark = [pytest.mark.with_chdir]

_TWIN_CELLS = ["pbc_gamma", "pbc_gamma_far", "mol_ecp_tmove", "h4_skew_ae"]
# Zones of the Rust-vs-XLA pair per cell (``_CELL_ZONES`` of test_gfmc_projection.py; skewed H4 is periodic).
_TWIN_ZONES = {
    "pbc_gamma": _EL_ZONES_PBC,
    "pbc_gamma_far": _EL_ZONES_PBC,
    "mol_ecp_tmove": _EL_ZONES_J,
    "h4_skew_ae": _EL_ZONES_PBC,
}
_STEPS = 3
_NUM_MCMC_PER_MEASUREMENT = 6  # GFMC_n setting of ``_driver``


def _twin_cell(cellname):
    """``(ham, (r_up, r_dn), non_local_move)`` for a twin cell."""
    if cellname == "h4_skew_ae":
        from tests._gfmc_twin_fixtures import far_start, skewed_h4_ham

        ham = skewed_h4_ham(twist=False)
        return ham, far_start(ham), "tmove"
    ham, r_up, r_dn, nlm = _cell_state(cellname)
    return ham, (r_up, r_dn), nlm


def _native_pair(driver, ham, start, monkeypatch, non_local_move="tmove", random_mesh=True):
    """Debug driver, then the production driver on the native backend (route asserted)."""
    production_cls, debug_cls = (GFMC_t, _GFMC_t_debug) if driver == "t" else (GFMC_n, _GFMC_n_debug)
    debug = _driver(debug_cls, driver, ham, start, non_local_move, random_mesh)
    debug.run(num_mcmc_steps=_STEPS)
    production = _driver(production_cls, driver, ham, start, non_local_move, random_mesh)
    complex_ = np.iscomplexobj(np.asarray(debug._stored_e_L))
    with monkeypatch.context() as patch:
        patch.delenv("JQMC_FLAG_RUST_ON_CPU", raising=False)
        spy = install_ctx_spy(patch)
        production.run(num_mcmc_steps=_STEPS)
    assert_native_ran(spy, f"run_gfmc_projection_{driver}{'_complex' if complex_ else ''}_batch", at_least=_STEPS)
    updates = np.asarray(production._latest_gfmc_pot_updates)
    assert updates.size and np.all(updates > 0), updates
    if driver == "n":
        np.testing.assert_array_equal(updates, np.full(updates.shape, float(_NUM_MCMC_PER_MEASUREMENT)))
    return production, debug


def _stored(production, debug, name):
    actual = np.asarray(getattr(production, name))
    reference = np.asarray(getattr(debug, name))
    assert actual.shape == reference.shape and actual.size > 0, name
    assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference)), name
    return actual, reference


def _assert_native_debug_parity(production, debug, atol, rtol, label):
    """Stored diagonal observables (real and imaginary parts), then the walk, native production vs debug driver.

    ``(atol, rtol)`` is the Rust-vs-XLA medium pair of the case's zones; ``e_L2``
    takes its squared-observable widening.
    """
    for name in ("_stored_w_L", "_stored_e_L"):
        actual, reference = _stored(production, debug, name)
        for part, take in (("Re", np.real), ("Im", np.imag)):
            np.testing.assert_allclose(
                take(actual),
                take(reference),
                atol=atol,
                rtol=rtol,
                equal_nan=False,
                err_msg=f"{part}({name}): native production vs debug driver ({label})",
            )
    actual, reference = _stored(production, debug, "_stored_e_L2")
    square_atol, square_rtol = get_tolerance_squared_observable(atol, rtol)
    for part, take in (("Re", np.real), ("Im", np.imag)):
        np.testing.assert_allclose(
            take(actual),
            take(reference),
            atol=square_atol,
            rtol=square_rtol,
            equal_nan=False,
            err_msg=f"{part}(_stored_e_L2): native production vs debug driver ({label})",
        )
    for name in ("_latest_r_up_carts", "_latest_r_dn_carts"):
        np.testing.assert_allclose(
            np.asarray(getattr(production, name)),
            np.asarray(getattr(debug, name)),
            atol=ATOL_PYTHON_FP64_LOOSE,
            rtol=RTOL_PYTHON_FP64_ZERO,
            err_msg=f"{name} ({label})",
        )
    np.testing.assert_array_equal(
        np.asarray(production._jax_PRNG_key_list), np.asarray(debug._jax_PRNG_key_list), err_msg=f"PRNG keys ({label})"
    )


@pytest.mark.light
@pytest.mark.parametrize("cell", _TWIN_CELLS)
def test_gfmc_t_incremental_twin(cell, monkeypatch):
    """Native GFMC_t (carried potential) == ``_GFMC_t_debug`` + liveness."""
    ham, start, nlm = _twin_cell(cell)
    production, debug = _native_pair("t", ham, start, monkeypatch, nlm)
    atol, rtol = get_tolerance_xla_rust_consistency(_TWIN_ZONES[cell], "medium")
    _assert_native_debug_parity(production, debug, atol, rtol, cell)


@pytest.mark.light
@pytest.mark.parametrize("cell", _TWIN_CELLS)
def test_gfmc_n_incremental_twin(cell, monkeypatch):
    """Native GFMC_n (carried potential) == ``_GFMC_n_debug`` + liveness."""
    ham, start, nlm = _twin_cell(cell)
    production, debug = _native_pair("n", ham, start, monkeypatch, nlm)
    atol, rtol = get_tolerance_xla_rust_consistency(_TWIN_ZONES[cell], "medium")
    _assert_native_debug_parity(production, debug, atol, rtol, cell)
