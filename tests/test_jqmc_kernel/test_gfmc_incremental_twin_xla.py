"""Incremental interval potential of the XLA GFMC drivers versus the debug drivers.

The production XLA projection bodies (``_projection_t_core`` / GFMC_n
``_body_step_core``) carry the diagonal interval potential across hops
(``_gfmc_build_interval_pot_state`` / ``_gfmc_advance_interval_pot_state``) on
every periodic Hamiltonian. The oracle is the debug driver of the same
algorithm (``_GFMC_t_debug`` / ``_GFMC_n_debug``), which recomputes every
diagonal potential at every sub-step and has no carried state. Both runs use
the same Hamiltonian, seed, walkers, start and number of steps.

Contract:

1. **Walk.** The PRNG keys are byte-identical. GFMC_t walkers are
   byte-identical; GFMC_n walkers agree within the debug-parity walker pair
   ``ATOL_PYTHON_FP64_MEDIUM`` / ``RTOL_PYTHON_FP64_ZERO`` (they differ in the
   last bit of a coordinate).
2. **Stored observables.** The stored per-step ``w_L`` / ``e_L`` / ``e_L2``
   agree, real and imaginary parts separately, at the production-vs-debug
   policy of ``test_jqmc_gfmc.py``: the medium zone pair of
   ``("ao_eval", "jastrow_eval", "det_eval", "coulomb", "wf_kinetic")``, its
   cancelling-mean rebase for ``e_L`` and its squared-observable widening for
   ``e_L2``.
3. **Liveness (anti-vacuity).** The trace witness ``_GFMC_POT_TRACE_WITNESS``
   advances during the production run and the driver reports strictly positive
   per-walker ``_latest_gfmc_pot_updates``, so the incremental branch was traced
   and executed.

The witness and a patched ``_gfmc_advance_interval_pot_state`` act only when the
production body is traced, and JAX reuses the cached traces of the module-level
jits (inner jits included). The production run therefore clears the JAX caches
before it, so it is traced, and again after it, so a patched trace never stays
in the production caches. The debug drivers are not cached and are run as is.

This suite drives the XLA projection (the autouse conftest fixture pins
``JQMC_FLAG_RUST_ON_CPU=0`` for non-rs-kernel tests); the native intervals are
covered by ``tests/test_rs_kernel/test_gfmc_incremental_twin.py``.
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = [pytest.mark.with_chdir]

from jqmc._precision import get_tolerance_cancelling_mean, get_tolerance_min, get_tolerance_squared_observable
from jqmc._setting import (
    ATOL_PYTHON_FP64_MEDIUM,
    GFMC_MIN_COLLECT_STEPS,
    RTOL_PYTHON_FP64_ZERO,
)
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import (
    Jastrow_data,
    Jastrow_one_body_data,
    Jastrow_two_body_data,
)
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t, _GFMC_n_debug, _GFMC_t_debug
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data
from tests._ecp_core_electrons import core_electrons_of

jax.config.update("jax_enable_x64", True)

_STEPS = 3
# Production-vs-debug policy of tests/test_jqmc_kernel/test_jqmc_gfmc.py.
_ZONES = ("ao_eval", "jastrow_eval", "det_eval", "coulomb", "wf_kinetic")


def _build_ham(filename):
    """``filename`` (periodic TREXIO fixture) + J1 (exp) / J2 (pade)."""
    structure_data, _, _mos, _, geminal_mo_data, coulomb_potential_data = read_trexio_file(
        trexio_file=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "trexio_example_files",
            filename,
        ),
        store_tuple=True,
    )
    j1 = Jastrow_one_body_data.init_jastrow_one_body_data(
        jastrow_1b_param=1.0,
        structure_data=structure_data,
        core_electrons=core_electrons_of(coulomb_potential_data, len(structure_data.atomic_numbers)),
        jastrow_1b_type="exp",
    )
    j2 = Jastrow_two_body_data.init_jastrow_two_body_data(
        jastrow_2b_param=1.0, jastrow_2b_type="pade", structure_data=structure_data
    )
    jastrow_data = Jastrow_data(jastrow_one_body_data=j1, jastrow_two_body_data=j2, jastrow_three_body_data=None)
    wf = Wavefunction_data(jastrow_data=jastrow_data, geminal_data=geminal_mo_data)
    ham = Hamiltonian_data(
        structure_data=structure_data,
        coulomb_potential_data=coulomb_potential_data,
        wavefunction_data=wf,
    )
    ham.sanity_check()
    return ham


def _build_lithium_ham():
    """lithium.h5 (2-atom Li ccECP, PBC) + J1/J2 -- the PBC Ewald fixture."""
    return _build_ham("lithium.h5")


def _build_h4_pbc_ae_ham():
    """H4_pbc_ae_cart.h5 (4-atom H chain, all-electron, PBC) + J1/J2 -- the AE Ewald ``ei_disc`` fixture."""
    return _build_ham("H4_pbc_ae_cart.h5")


def _driver(cls, driver, ham, start, non_local_move="tmove", random_discretized_mesh=True):
    """One driver of either algorithm; ``start`` optionally replaces every walker's initial ``(r_up, r_dn)``."""
    common = dict(
        hamiltonian_data=ham,
        num_walkers=2,
        num_gfmc_collect_steps=GFMC_MIN_COLLECT_STEPS,
        mcmc_seed=3446,
        alat=0.30,
        non_local_move=non_local_move,
        random_discretized_mesh=random_discretized_mesh,
    )
    g = cls(**common, tau=0.05) if driver == "t" else cls(**common, num_mcmc_per_measurement=6, E_scf=-1.0)
    if start is not None:
        r_up, r_dn = start
        n_walkers = g._latest_r_up_carts.shape[0]
        dtype = g._latest_r_up_carts.dtype
        g._latest_r_up_carts = jnp.asarray(np.broadcast_to(r_up, (n_walkers,) + r_up.shape), dtype=dtype)
        g._latest_r_dn_carts = jnp.asarray(np.broadcast_to(r_dn, (n_walkers,) + r_dn.shape), dtype=dtype)
    return g


def _run_pair(driver, ham, start=None, advance=None):
    """Debug driver, then the production driver (optionally with a replaced carried-state advance)."""
    import jqmc.jqmc_gfmc as gfmc_mod

    production_cls, debug_cls = (GFMC_t, _GFMC_t_debug) if driver == "t" else (GFMC_n, _GFMC_n_debug)
    debug = _driver(debug_cls, driver, ham, start)
    debug.run(num_mcmc_steps=_STEPS)
    production = _driver(production_cls, driver, ham, start)
    witness_before = gfmc_mod._GFMC_POT_TRACE_WITNESS
    # Trace this run, and never leave a patched trace in the production caches.
    jax.clear_caches()
    try:
        with pytest.MonkeyPatch.context() as patch:
            if advance is not None:
                patch.setattr(gfmc_mod, "_gfmc_advance_interval_pot_state", advance)
            production.run(num_mcmc_steps=_STEPS)
    finally:
        jax.clear_caches()
    assert gfmc_mod._GFMC_POT_TRACE_WITNESS > witness_before, "incremental branch was never traced"
    assert np.all(np.asarray(production._latest_gfmc_pot_updates) > 0), production._latest_gfmc_pot_updates
    return production, debug


def _assert_debug_parity(production, debug, driver, label):
    """Stored diagonal observables (real and imaginary parts), then the walk, production vs debug driver."""
    atol, rtol = get_tolerance_min(_ZONES, "medium")
    for name in ("_stored_w_L", "_stored_e_L", "_stored_e_L2"):
        actual = np.asarray(getattr(production, name))
        reference = np.asarray(getattr(debug, name))
        assert actual.shape == reference.shape and actual.size > 0, name
        assert np.all(np.isfinite(actual)) and np.all(np.isfinite(reference)), name
        if name == "_stored_e_L":
            pair = get_tolerance_cancelling_mean(atol, rtol, np.max(np.abs(reference)))
        elif name == "_stored_e_L2":
            pair = get_tolerance_squared_observable(atol, rtol)
        else:
            pair = (atol, rtol)
        for part, take in (("Re", np.real), ("Im", np.imag)):
            np.testing.assert_allclose(
                take(actual),
                take(reference),
                atol=pair[0],
                rtol=pair[1],
                equal_nan=False,
                err_msg=f"{part}({name}): production vs debug driver ({label})",
            )
    for name in ("_latest_r_up_carts", "_latest_r_dn_carts"):
        actual, reference = np.asarray(getattr(production, name)), np.asarray(getattr(debug, name))
        if driver == "t":
            np.testing.assert_array_equal(actual, reference, err_msg=f"{name} ({label})")
        else:
            np.testing.assert_allclose(
                actual, reference, atol=ATOL_PYTHON_FP64_MEDIUM, rtol=RTOL_PYTHON_FP64_ZERO, err_msg=f"{name} ({label})"
            )
    np.testing.assert_array_equal(
        np.asarray(production._jax_PRNG_key_list), np.asarray(debug._jax_PRNG_key_list), err_msg=f"PRNG keys ({label})"
    )


@pytest.mark.heavy
@pytest.mark.parametrize("driver", ["t", "n"])
def test_gfmc_xla_incremental_twin(driver):
    """XLA production (incremental potential) == debug driver on lithium.h5, with liveness."""
    production, debug = _run_pair(driver, _build_lithium_ham())
    _assert_debug_parity(production, debug, driver, "lithium.h5")


@pytest.mark.heavy
@pytest.mark.parametrize("driver", ["t", "n"])
def test_gfmc_xla_incremental_twin_ae_pbc(driver):
    """Production (incremental potential) == debug driver on the periodic all-electron H4 cell.

    Same contract as ``test_gfmc_xla_incremental_twin`` on a second periodic
    fixture: 4 nuclei, no ECP, so the AE Ewald ion-electron rows (the
    ``ei_disc`` floor branch) are the carried potential.
    """
    ham = _build_h4_pbc_ae_ham()
    assert bool(ham.structure_data.pbc_flag), "H4_pbc_ae_cart.h5 must be periodic"
    assert not bool(ham.coulomb_potential_data.ecp_flag), "H4_pbc_ae_cart.h5 must be all-electron"
    assert len(ham.structure_data.atomic_numbers) == 4
    production, debug = _run_pair(driver, ham)
    _assert_debug_parity(production, debug, driver, "H4 AE PBC")


def _floor_start(ham):
    """Same-spin pairs at +-0.1 bohr along z around protons 0 (up) and 2 (dn).

    Every electron starts inside the ``alat`` floor of a proton and across the
    same-spin exchange node from its partner, so hops of these electrons flip
    kinetic signs and the ``max(ZV, ei_disc)`` composition selects carried
    ``ei_disc`` rows of moved electrons. From the default random start of
    ``test_gfmc_xla_incremental_twin_ae_pbc`` the stored observables are
    bit-identical under both carried-row faults below (the branch is never
    selected), which is why this start is imposed.
    """
    nuclei = np.asarray(ham.structure_data.positions, dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0])
    r_up = np.stack([nuclei[0] + 0.1 * ez, nuclei[0] - 0.1 * ez])
    r_dn = np.stack([nuclei[2] + 0.1 * ez, nuclei[2] - 0.1 * ez])
    return r_up, r_dn


@pytest.mark.light
@pytest.mark.parametrize("driver", ["t", "n"])
def test_gfmc_xla_incremental_twin_ae_pbc_ei_disc_live(driver):
    """Production vs debug driver on H4 AE PBC from a start where the carried ``ei_disc`` rows are consumed.

    GFMC_t and GFMC_n production runs (incremental interval potential) and the
    debug drivers run with the seed, walkers and steps of ``_driver`` from
    ``_floor_start``, under the contract of the module docstring. That the moved
    electrons' carried ``ei_disc`` rows reach the stored observables in this
    configuration is the verdict of
    ``test_gfmc_xla_ei_disc_twin_detects_carried_row_faults``.
    """
    ham = _build_h4_pbc_ae_ham()
    assert bool(ham.structure_data.pbc_flag) and not bool(ham.coulomb_potential_data.ecp_flag)
    production, debug = _run_pair(driver, ham, start=_floor_start(ham))
    _assert_debug_parity(production, debug, driver, "H4 AE PBC, floor start")


def _faulty_advance(original, fault):
    """Carried-state advance with a fault in the moved electron's ``ei_disc`` row.

    ``row_times_1p5`` writes 1.5 x the new row; ``row_not_written`` drops the
    ``.at[gi].set`` (the row stays stale).
    """

    def advance(*args, **kwargs):
        old = args[1]
        new = original(*args, **kwargs)
        if fault == "row_times_1p5":
            ei_disc = jnp.where(new[4] != old[4], 1.5 * new[4], new[4])
        else:
            ei_disc = old[4]
        return new[:4] + (ei_disc,) + new[5:]

    return advance


@pytest.mark.light
@pytest.mark.parametrize("fault", ["row_times_1p5", "row_not_written"])
@pytest.mark.parametrize("driver", ["t", "n"])
def test_gfmc_xla_ei_disc_twin_detects_carried_row_faults(driver, fault):
    """Negative control and liveness proof for the floor-start production-vs-debug comparison.

    The production route runs with ``_gfmc_advance_interval_pot_state``
    replaced by a copy whose moved ``ei_disc`` row is either scaled by 1.5 or
    left unwritten; the debug driver is unchanged. The stored-observable
    comparison of ``test_gfmc_xla_incremental_twin_ae_pbc_ei_disc_live`` must
    fail, which proves that in this configuration the carried ``ei_disc`` rows
    of moved electrons are consumed by both drivers.
    """
    import jqmc.jqmc_gfmc as gfmc_mod

    advance = _faulty_advance(gfmc_mod._gfmc_advance_interval_pot_state, fault)
    ham = _build_h4_pbc_ae_ham()
    production, debug = _run_pair(driver, ham, start=_floor_start(ham), advance=advance)
    with pytest.raises(AssertionError, match=r"Re\(_stored_(w_L|e_L)\): production vs debug driver"):
        _assert_debug_parity(production, debug, driver, "H4 AE PBC, floor start")


def _periodic_twin_ham(fixture):
    from tests._gfmc_twin_fixtures import skewed_h4_ham
    from tests.test_rs_kernel._rs_fixtures import rs_ham

    patterns = {
        "lithium_j12": "pbc_gamma_sphepgto_j12",
        "lithium_jdtn": "pbc_gamma_sphepgto_jdtn",
        "lithium_k025_j12": "twist_sphepgto_j12",
        "lithium_k025_jdtn": "twist_sphepgto_jdtn",
    }
    if fixture == "h4_skew_k025":
        return skewed_h4_ham(twist=True)
    return rs_ham(patterns[fixture])


@pytest.mark.parametrize(
    "fixture",
    [
        pytest.param("lithium_j12", marks=pytest.mark.heavy),
        pytest.param("lithium_jdtn", marks=pytest.mark.heavy),
        pytest.param("lithium_k025_j12", marks=pytest.mark.heavy),
        pytest.param("lithium_k025_jdtn", marks=pytest.mark.heavy),
        pytest.param("h4_skew_k025", marks=pytest.mark.light),
    ],
)
@pytest.mark.parametrize("driver", ["t", "n"])
def test_gfmc_xla_incremental_twin_periodic_complex(fixture, driver):
    """Production vs debug driver over {lithium.h5, lithium_k025.h5} x {J1J2, JDTN} and a skewed-cell complex twist.

    Contract of the module docstring, with the seed, walkers and steps of
    ``_driver``; stored w_L, e_L and e_L2 are compared separately in real and
    imaginary parts (no real projection). ``h4_skew_k025`` is
    ``H4_pbc_ae_k025_cart.h5`` on the strongly skewed triclinic basis
    (``tests/_gfmc_twin_fixtures.py``): the carried ee state is advanced through
    the general nearest-image search and the ``ei_disc`` rows are carried; its
    walkers start unwrapped, each electron translated by its own lattice vector
    (``far_start``), so electron-electron displacements span several cells. At
    k != Gamma the stored e_L must have a non-zero imaginary part, so the
    imaginary comparison is not vacuous.
    """
    from tests._gfmc_twin_fixtures import far_start

    ham = _periodic_twin_ham(fixture)
    assert bool(ham.structure_data.pbc_flag)
    start = far_start(ham) if fixture == "h4_skew_k025" else None
    production, debug = _run_pair(driver, ham, start=start)
    _assert_debug_parity(production, debug, driver, fixture)
    if "k025" in fixture:
        atol, _ = get_tolerance_min(_ZONES, "medium")
        assert np.max(np.abs(np.imag(np.asarray(debug._stored_e_L)))) > atol, "twist e_L is real"
