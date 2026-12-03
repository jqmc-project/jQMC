"""The restart-checkpoint size limit and the block-mean history in the MCMC driver."""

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

import math

import h5py
import numpy as np
import pytest

from jqmc._block_history import HISTORY_BLOCK_LENGTH_ATTR, HISTORY_PARTIAL_BLOCK_STEPS_ATTR, RestartSizeTerms
from jqmc._checkpoint import checkpoint_array_nbytes
from jqmc._precision import get_tolerance_min, get_tolerance_reduction_order
from jqmc._setting import MCMC_MAX_WARMUP_UNIT_FRACTION, RESTART_CHK_BYTES_PER_GB
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from jqmc.jqmc_mcmc import MCMC
from tests.canonical_wavefunction_fixtures import build_canonical_hamiltonian
from tests.test_jqmc_kernel.test_integration_checkpoint_mcmc import _build_hamiltonian, _save_merge


_RUST_FP64_ONLY = pytest.mark.skip_mixed_precision(
    reason="the Rust route computes in fp64 only; mixed precision on it is refused",
    alternative_guarantee_ref="IMPL-DRVH-RUST-ROUTE-MIXED-REFUSAL-001",
)

pytestmark = [pytest.mark.with_chdir]

_SEED = 97531
_WALKERS = 2


def _two_block_steps():
    """The smallest number of steps for which block length 2 is within the allowed fraction."""
    return math.ceil(2 / MCMC_MAX_WARMUP_UNIT_FRACTION)


def _history_nbytes(terms, num_steps, block_length):
    row_nbytes = terms.row_nbytes if block_length == 1 else terms.blocked_row_nbytes
    return math.ceil(num_steps / block_length) * row_nbytes


def _limit_gb(terms, num_steps, block_length):
    """A limit under which ``num_steps`` steps need exactly ``block_length``.

    The midpoint between what this block length needs and what the previous
    ladder value needs, so the conversion from GB cannot cross either bound.
    """
    previous = {2: 1, 10: 2}[block_length]
    needed = terms.fixed_nbytes + _history_nbytes(terms, num_steps, block_length)
    needed_previous = terms.fixed_nbytes + _history_nbytes(terms, num_steps, previous)
    assert needed < needed_previous
    return ((needed + needed_previous) // 2) / RESTART_CHK_BYTES_PER_GB


def _driver(hamiltonian, **kwargs):
    return MCMC(hamiltonian_data=hamiltonian, mcmc_seed=_SEED, num_walkers=_WALKERS, num_mcmc_per_measurement=2, **kwargs)


def _blocked_empty_checkpoint(hamiltonian, tmp_path, **kwargs):
    """A checkpoint of the real writer, holding no steps, whose stored block length is 2."""
    merged = _save_merge(_driver(hamiltonian, **kwargs), hamiltonian, tmp_path)
    with h5py.File(merged, "r+") as checkpoint:
        checkpoint["rank_0/observables"].attrs[HISTORY_BLOCK_LENGTH_ATTR] = 2
    return merged


_REFUSALS = (
    "warmup-off-block-boundary",
    "bins-above-blocks",
    "block-above-fraction",
    "stored-block-above-fraction",
    "fixed-part-above-limit",
    "optimization-needs-blocks",
    "optimization-on-blocked-checkpoint",
    "invalid-limit",
    "checkpoint-without-block-attributes",
)


@pytest.mark.light
@pytest.mark.parametrize("case", _REFUSALS)
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="No step is sampled; the initial walkers are counted.",
)
def test_driver_refuses_before_sampling(case, tmp_path):
    """Every size-limit refusal of the MCMC driver is raised before a single step is sampled.

    H2 with an ECP and a one- and two-body Jastrow, two walkers. The limit is
    built from the driver's own size terms so that the smallest step count
    that allows block length 2 (from MCMC_MAX_WARMUP_UNIT_FRACTION) needs
    exactly block length 2. Refused, with the block length and the valid
    values in the message: a warmup off a block boundary; more bins than
    blocks; a block length above the fraction; a stored block length above
    the fraction (a checkpoint of the real writer whose stored length is set
    to 2); a fixed part above the limit; an optimization that would need
    blocks, and one continued from a blocked checkpoint; a limit that is not
    a positive number; and a checkpoint from which the two block attributes
    were removed. After each refusal the driver holds no step.
    """
    hamiltonian = _build_hamiltonian("H2_ecp_ccpvdz_cart.h5", "1b+2b")
    steps = _two_block_steps()
    terms = _driver(hamiltonian)._restart_size_terms()
    blocked_limit = _limit_gb(terms, steps, 2)
    driver = None
    if case == "warmup-off-block-boundary":
        driver = _driver(hamiltonian, max_restart_chk_size_gb=blocked_limit)
        with pytest.raises(
            ValueError, match=r"(?s)num_mcmc_warmup_steps = 41 is not a multiple.*L = 2.*40 and 42.*Nothing was sampled"
        ):
            driver.run(num_mcmc_steps=steps, num_mcmc_warmup_steps=41, num_mcmc_bin_blocks=10)
    elif case == "bins-above-blocks":
        driver = _driver(hamiltonian, max_restart_chk_size_gb=blocked_limit)
        blocks = steps // 2 - 20
        with pytest.raises(
            ValueError, match=rf"(?s)num_mcmc_bin_blocks = {blocks + 1} is larger.*largest valid value is {blocks}.*Nothing"
        ):
            driver.run(num_mcmc_steps=steps, num_mcmc_warmup_steps=40, num_mcmc_bin_blocks=blocks + 1)
    elif case == "block-above-fraction":
        short = steps - 2
        driver = _driver(hamiltonian, max_restart_chk_size_gb=_limit_gb(terms, short, 2))
        with pytest.raises(
            ValueError, match=rf"(?s)L = 2 for {short} measurement steps.*must not exceed.*block length 1.*Nothing"
        ):
            driver.run(num_mcmc_steps=short)
    elif case == "stored-block-above-fraction":
        driver = MCMC.load_from_hdf5(_blocked_empty_checkpoint(hamiltonian, tmp_path), rank=0)
        assert driver.history_block_length == 2
        with pytest.raises(
            ValueError, match=rf"(?s)block length L = 2, which cannot be lowered.*Request at least {steps} steps"
        ):
            driver.run(num_mcmc_steps=10)
    elif case == "fixed-part-above-limit":
        driver = _driver(hamiltonian, max_restart_chk_size_gb=terms.fixed_nbytes / 2 / RESTART_CHK_BYTES_PER_GB)
        with pytest.raises(ValueError, match=r"(?s)below the part of the restart checkpoint that does not grow.*Nothing"):
            driver.run(num_mcmc_steps=steps)
    elif case == "optimization-needs-blocks":
        sampling_terms = _driver(hamiltonian, comput_log_WF_param_deriv=True)._restart_size_terms(for_optimization=True)
        limit = _limit_gb(sampling_terms, steps, 2)
        driver = _driver(hamiltonian, comput_log_WF_param_deriv=True, max_restart_chk_size_gb=limit)
        with pytest.raises(
            ValueError, match=rf"(?s)Wavefunction optimization needs one history row.*{steps} measurement steps.*L = 2"
        ):
            driver.run_optimize(num_mcmc_steps=steps, num_opt_steps=1, dump_wavefunction=False)
    elif case == "optimization-on-blocked-checkpoint":
        merged = _blocked_empty_checkpoint(hamiltonian, tmp_path, comput_log_WF_param_deriv=True)
        driver = MCMC.load_from_hdf5(merged, rank=0)
        with pytest.raises(ValueError, match=r"(?s)the checkpoint history has block length L = 2.*from the Hamiltonian file"):
            driver.run_optimize(num_mcmc_steps=steps, num_opt_steps=1, dump_wavefunction=False)
    elif case == "invalid-limit":
        for invalid in (0.0, -1.0, float("nan"), True):
            with pytest.raises(ValueError, match="max_restart_chk_size_gb"):
                _driver(hamiltonian, max_restart_chk_size_gb=invalid)
    else:
        merged = _save_merge(_driver(hamiltonian), hamiltonian, tmp_path)
        MCMC.load_from_hdf5(merged, rank=0)
        with h5py.File(merged, "r+") as checkpoint:
            for name in (HISTORY_BLOCK_LENGTH_ATTR, HISTORY_PARTIAL_BLOCK_STEPS_ATTR):
                del checkpoint["rank_0/observables"].attrs[name]
        with pytest.raises(ValueError, match=r"(?s)no history block attributes.*there is no conversion"):
            MCMC.load_from_hdf5(merged, rank=0)
    if driver is not None:
        assert driver.mcmc_counter == 0
        assert driver.w_L.shape == (0, _WALKERS)


def _blocked_driver(num_steps=7):
    """A driver that carries a fixed history with block length 2, without sampling.

    Four rows of two walkers: three complete blocks and a partial block of
    one step. Integer weights and values; one two-parameter derivative block.
    """
    from mpi4py import MPI

    driver = MCMC.__new__(MCMC)
    driver._mpi_comm, driver._mpi_rank, driver._mpi_size = MPI.COMM_SELF, 0, 1
    rows = math.ceil(num_steps / 2)
    grid = np.arange(rows * _WALKERS, dtype=np.float64).reshape(rows, _WALKERS)
    driver._MCMC__history_block_length = 2
    driver._MCMC__mcmc_counter = num_steps
    driver._MCMC__num_walkers = _WALKERS
    driver._MCMC__stored_w_L = 2.0 + grid % 3
    driver._MCMC__stored_e_L = -1.0 - 0.25 * grid
    driver._MCMC__stored_e_L2 = driver._MCMC__stored_e_L**2
    driver._MCMC__stored_log_WF_param_grads = {"j1_param": [0.5 * grid[row][:, None] * np.ones(2) for row in range(rows)]}
    driver._MCMC__stored_e_L_param_grads = {}
    driver._MCMC__comput_log_WF_param_deriv = True
    driver._MCMC__comput_e_L_param_deriv = True
    return driver


@pytest.mark.light
def test_estimators_refuse_what_a_blocked_history_cannot_represent():
    """With block length 2 the estimators accept an aligned warmup and name every violation.

    A fixed seven-step history with block length 2 (three blocks and a
    partial one) is attached to a driver without sampling. An even warmup is
    accepted and uses all remaining blocks, the partial one included. An odd
    warmup is refused with both neighbouring values, and more bins than
    blocks with the largest count, by the energy and the derivative-matrix
    readers. The per-sample consumers (the Hessian-type estimator and the
    optimization batch) refuse a block length above one.
    """
    driver = _blocked_driver()
    assert driver.history_block_length == 2
    energy = driver.get_E(num_mcmc_warmup_steps=2, num_mcmc_bin_blocks=3)
    weights, energies = driver.w_L[1:], driver.e_L[1:]
    assert np.isfinite(energy).all()
    np.testing.assert_array_equal(driver.get_dln_WF(blocks=[], num_mcmc_warmup_steps=2).shape, (3, _WALKERS, 0))
    assert weights.shape == energies.shape == (3, _WALKERS)
    with pytest.raises(ValueError, match="num_mcmc_warmup_steps = 3 is not a multiple.*L = 2 of the stored history.*2 and 4"):
        driver.get_E(num_mcmc_warmup_steps=3, num_mcmc_bin_blocks=2)
    with pytest.raises(ValueError, match="num_mcmc_bin_blocks = 4 is larger.*3 blocks of L = 2.*largest valid value is 3"):
        driver.get_E(num_mcmc_warmup_steps=2, num_mcmc_bin_blocks=4)
    with pytest.raises(ValueError, match="not a multiple of the history block length L = 2"):
        driver.get_dln_WF(blocks=[], num_mcmc_warmup_steps=1)
    with pytest.raises(ValueError, match="get_aH needs one history row per measurement step.*L = 2"):
        driver.get_aH(blocks=[], g=np.zeros(0), num_mcmc_warmup_steps=2)
    with pytest.raises(ValueError, match="optimization batch needs one history row per measurement step.*L = 2"):
        driver.optimization_batch(num_warmup_steps=2, num_bin_blocks=2, blocks=[], need_local_energy_derivatives=False)


@pytest.mark.heavy
@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="production-driver-generated", reason="Two walkers, six fixed-seed measurements."
)
def test_predicted_checkpoint_bytes_equal_written_bytes(tmp_path):
    """The size terms of the driver give exactly the array bytes of the checkpoint it writes.

    H2 with an ECP and a one- and two-body Jastrow, two walkers, atomic
    forces and the stress buffers, six measurements with one row per step.
    The prediction is the fixed part plus six rows from the driver's size
    terms; the written value is the sum of size times item size over every
    dataset of the merged checkpoint (Hamiltonian, walker and random-number
    state, history). Integer equality: this checks the accounting that the
    block-length selection relies on, not a size bound.
    """
    hamiltonian = _build_hamiltonian("H2_ecp_ccpvdz_cart.h5", "1b+2b")
    driver = _driver(hamiltonian, comput_position_deriv=True, comput_stress=True)
    driver.run(num_mcmc_steps=6)
    terms = driver._restart_size_terms()
    predicted_nbytes = terms.fixed_nbytes + 6 * terms.row_nbytes
    written_nbytes = checkpoint_array_nbytes(_save_merge(driver, hamiltonian, tmp_path))
    assert driver.history_block_length == 1
    assert terms.row_nbytes == terms.blocked_row_nbytes
    np.testing.assert_array_equal(predicted_nbytes, written_nbytes)


@pytest.mark.light
@pytest.mark.parametrize("driver_kind", ["GFMC_t", "GFMC_n"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="No step is sampled; the initial walkers are counted.",
)
def test_lrdmc_refuses_a_run_whose_checkpoint_would_exceed_the_limit(driver_kind):
    """Both LRDMC drivers stop before sampling when the predicted restart checkpoint exceeds the limit.

    H2 with an ECP and a one- and two-body Jastrow, two walkers, atomic
    forces. The limit is the fixed part plus nine and a half history rows of
    the driver's own size terms. Ten requested steps are refused with a
    message that names the ten rows and a sufficient limit; that limit,
    given back, is accepted by the same check. The history layout is one row
    per step and nothing is stored by the refusal.
    """
    hamiltonian = _build_hamiltonian("H2_ecp_ccpvdz_cart.h5", "1b+2b")
    common = dict(hamiltonian_data=hamiltonian, mcmc_seed=_SEED, num_walkers=_WALKERS, comput_position_deriv=True)
    specific = dict(tau=0.1) if driver_kind == "GFMC_t" else dict(num_mcmc_per_measurement=2, E_scf=-1.0)
    cls = GFMC_t if driver_kind == "GFMC_t" else GFMC_n
    terms = cls(**common, **specific)._restart_size_terms()
    assert terms.row_nbytes == terms.blocked_row_nbytes > 0
    limit = (terms.fixed_nbytes + 9.5 * terms.row_nbytes) / RESTART_CHK_BYTES_PER_GB
    driver = cls(**common, **specific, max_restart_chk_size_gb=limit)
    with pytest.raises(
        ValueError, match=r"(?s)10 history rows after 10 requested steps.*not merged.*Nothing was sampled"
    ) as refusal:
        driver.run(num_mcmc_steps=10)
    assert driver._mcmc_counter == 0
    assert driver._stored_w_L.shape == (0, 1)
    needed = float(str(refusal.value).split("to at least ")[1].split(",")[0])
    accepted = cls(**common, **specific, max_restart_chk_size_gb=needed)
    accepted._refuse_oversized_restart_checkpoint(10)
    with pytest.raises(ValueError, match="max_restart_chk_size_gb"):
        cls(**common, **specific, max_restart_chk_size_gb=0.0)


# --------------------------------------------------------------------------------------
# Block length 2 against block length 1 on the canonical wavefunction fixtures.
# --------------------------------------------------------------------------------------

# case -> (canonical pattern, native route, observables)
#   "energy": no optional observable (the native backend runs it through its chunk route)
#   "obs":    atomic force, and stress and MPC where the fixture is periodic
#   "all":    "obs" plus the ln Psi parameter derivatives (a per-step run on both backends)
#   "all-el": "all" plus the e_L parameter derivatives
_EQUIVALENCE_CASES = {
    "p01-native-energy": ("WF-PATTERN-001", True, "energy"),
    "p01-xla-all": ("WF-PATTERN-001", False, "all"),
    "p02-native-all-el": ("WF-PATTERN-002", True, "all-el"),
    "p03-xla-all": ("WF-PATTERN-003", False, "all"),
    "p04-native-all": ("WF-PATTERN-004", True, "all"),
    "p05-xla-all": ("WF-PATTERN-005", False, "all"),
    "p05-native-obs": ("WF-PATTERN-005", True, "obs"),
    "p06-native-all": ("WF-PATTERN-006", True, "all"),
    "p07-native-obs": ("WF-PATTERN-007", True, "obs"),
    "p08-native-all": ("WF-PATTERN-008", True, "all"),
    "p09-xla-all": ("WF-PATTERN-009", False, "all"),
    "p10-native-all": ("WF-PATTERN-010", True, "all"),
    "p10-native-energy": ("WF-PATTERN-010", True, "energy"),
    "p11-xla-all": ("WF-PATTERN-011", False, "all"),
    "p12-native-all": ("WF-PATTERN-012", True, "all"),
    "p13-native-obs": ("WF-PATTERN-013", True, "obs"),
    "p14-native-all": ("WF-PATTERN-014", True, "all"),
    "p15-native-obs": ("WF-PATTERN-015", True, "obs"),
    "p15-xla-energy": ("WF-PATTERN-015", False, "energy"),
    "p16-xla-all": ("WF-PATTERN-016", False, "all"),
    "p16-native-all-el": ("WF-PATTERN-016", True, "all-el"),
    "p17-xla-all": ("WF-PATTERN-017", False, "all"),
    "p17-native-obs": ("WF-PATTERN-017", True, "obs"),
}
# The MPC observable needs a closed-shell AO geminal; this open-shell pattern has none.
_NO_MPC = ("WF-PATTERN-007",)
# The AS factor of every canonical pattern spans both sides of this value, so the weights vary.
_EPSILON_AS = 0.5
_LIGHT_CASE = "p01-native-energy"
_ARRAY_NAMES = ("e_L", "e_L2", "mpc_dV", "force_HF", "force_PP", "E_L_force_PP", "stress_HF", "stress_PP", "E_L_stress_PP")
_BINS = 10
_WARMUP = 40


def _aligned_steps():
    """The smallest step count that allows block length 2 and splits, after the warmup, into ten bins of whole blocks."""
    return 2 * _BINS * math.ceil(_two_block_steps() / (2 * _BINS))


def _canonical_driver_kwargs(case):
    """Driver arguments of one fixture: every observable of the requested set that the fixture supports."""
    pattern, _native, observables = _EQUIVALENCE_CASES[case]
    hamiltonian = build_canonical_hamiltonian(pattern)
    periodic = bool(hamiltonian.structure_data.pbc_flag)
    kwargs = dict(epsilon_AS=_EPSILON_AS)
    if observables != "energy":
        kwargs.update(comput_position_deriv=True, comput_stress=periodic, mpc=periodic and pattern not in _NO_MPC)
    if observables.startswith("all"):
        kwargs.update(comput_log_WF_param_deriv=True, retain_derivative_sources=False)
    if observables == "all-el":
        kwargs.update(comput_e_L_param_deriv=True)
    return hamiltonian, kwargs


def _summed_terms(driver, comm=None):
    """The driver's size terms summed over the ranks of its sampling communicator."""
    terms = np.asarray(driver._restart_size_terms(), dtype=np.int64)
    if comm is not None:
        from mpi4py import MPI

        terms = comm.allreduce(terms, op=MPI.SUM)
    return RestartSizeTerms(*(int(value) for value in terms))


def _sampled_pair(hamiltonian, driver_kwargs, num_steps, comm=None):
    """The same seeded run twice: one row per step, and block length 2 forced by the limit."""
    common = dict(driver_kwargs, **({} if comm is None else {"mpi_comm_in": comm}))
    per_step = _driver(hamiltonian, **common)
    limit = _limit_gb(_summed_terms(per_step, comm), num_steps, 2)
    per_step.run(num_mcmc_steps=num_steps)
    blocked = _driver(hamiltonian, max_restart_chk_size_gb=limit, **common)
    blocked.run(num_mcmc_steps=num_steps, num_mcmc_warmup_steps=_WARMUP, num_mcmc_bin_blocks=_BINS)
    return per_step, blocked


def _block_means(weights, values, block_length):
    """Weighted block means formed directly from per-step arrays (plain NumPy; the driver's weights are positive)."""
    values = np.asarray(values)
    starts = np.arange(0, weights.shape[0], block_length)
    expanded = weights.reshape(weights.shape + (1,) * (values.ndim - 2))
    weight_sums = np.add.reduceat(expanded, starts, axis=0)
    return np.add.reduceat(expanded * values, starts, axis=0) / weight_sums


def _driver_blocks(driver):
    """The variational blocks whose derivatives the driver samples."""
    return driver.hamiltonian_data.wavefunction_data.get_variational_blocks(
        state_token=driver.wavefunction_state_token, **driver._MCMC__resolve_param_grad_mask_kwargs()
    )


def _assert_same_sampling(per_step, blocked):
    """The block length does not touch the sampling: positions and random-number keys are bit-identical."""
    for name in ("_MCMC__latest_r_up_carts", "_MCMC__latest_r_dn_carts", "_MCMC__jax_PRNG_key_list"):
        np.testing.assert_array_equal(np.asarray(getattr(blocked, name)), np.asarray(getattr(per_step, name)), err_msg=name)
    assert blocked.mcmc_counter == per_step.mcmc_counter


def _assert_rows_are_contracted_steps(per_step, blocked, block_length, tolerance=None):
    """Every stored row of the blocked history is the direct contraction of the per-step arrays.

    ``tolerance`` is ``(atol, rtol)``; the default is the reduction-order pair of a history written once.
    """
    atol, rtol = get_tolerance_reduction_order(("local_energy",), "strict") if tolerance is None else tolerance
    close = dict(atol=atol, rtol=rtol, equal_nan=False)
    assert per_step.history_block_length == 1 and blocked.history_block_length == block_length
    weights = per_step._MCMC__stored_w_L
    num_rows = math.ceil(per_step.mcmc_counter / block_length)
    assert np.ptp(weights) > 0, "all weights are equal: the comparison cannot see the weighting"
    assert np.all(weights > 0)
    weight_sums = np.add.reduceat(weights, np.arange(0, weights.shape[0], block_length), axis=0)
    np.testing.assert_allclose(blocked._MCMC__stored_w_L, weight_sums, err_msg="w_L", **close)
    compared = ["w_L"]
    for name in _ARRAY_NAMES:
        steps, rows = getattr(per_step, "_MCMC__stored_" + name), getattr(blocked, "_MCMC__stored_" + name)
        assert rows.dtype == steps.dtype, name
        if steps.shape[0] == 0:
            assert rows.shape == steps.shape, name
            continue
        assert rows.shape == (num_rows, *steps.shape[1:]), name
        np.testing.assert_allclose(rows, _block_means(weights, steps, block_length), err_msg=name, **close)
        compared.append(name)

    def flat(driver):
        stores = {}
        for label, attribute in (("ln_Psi", "_MCMC__stored_log_WF_param_grads"), ("e_L", "_MCMC__stored_e_L_param_grads")):
            stores.update({f"{label}/{key}": rows for key, rows in getattr(driver, attribute).items() if len(rows)})
        for label, attribute in (
            ("ln_Psi", "_MCMC__stored_log_WF_derivative_sources"),
            ("e_L", "_MCMC__stored_e_L_derivative_sources"),
        ):
            for key, components in getattr(driver, attribute).items():
                stores.update({f"{label}/{key}/{part}": rows for part, rows in components.items() if len(rows)})
        return stores

    step_lists, row_lists = flat(per_step), flat(blocked)
    assert sorted(row_lists) == sorted(step_lists)
    for key, steps in step_lists.items():
        rows = np.asarray(row_lists[key])
        assert rows.shape[0] == num_rows, key
        np.testing.assert_allclose(rows, _block_means(weights, np.asarray(steps), block_length), err_msg=key, **close)
        compared.append(key)

    products = blocked._MCMC__stored_e_L_conj_log_WF_param_grads
    assert not any(len(rows) for rows in per_step._MCMC__stored_e_L_conj_log_WF_param_grads.values())
    if per_step.compute_log_WF_param_deriv:
        # The per-step product e_L conj(O) of the generalized-force estimator, O being the
        # tie-projected derivative matrix that the per-step driver returns.
        blocks = _driver_blocks(per_step)
        projected = per_step.get_dln_WF(blocks=blocks, num_mcmc_warmup_steps=0)
        per_step_product = per_step.e_L[:, :, None] * np.conj(projected)
        folded = blocked.dln_Psi_dc
        stored = np.concatenate(
            [np.asarray(products[block.name]).reshape(num_rows, _WALKERS, -1) for block in blocks if block.name in folded],
            axis=2,
        )
        np.testing.assert_allclose(
            stored, _block_means(weights, per_step_product, block_length), err_msg="e_L conj(O)", **close
        )
        compared.append("e_L conj(O)")
    else:
        assert not products
    return compared


def _assert_same_estimates(per_step, blocked):
    """With an aligned warmup and bins of whole blocks, every estimator agrees in mean and jackknife error."""
    atol, rtol = get_tolerance_min(("local_energy",), "strict")
    window = dict(num_mcmc_warmup_steps=_WARMUP, num_mcmc_bin_blocks=_BINS)

    def same(label, method, **arguments):
        expected = getattr(per_step, method)(**window, **{key: value(per_step) for key, value in arguments.items()})
        actual = getattr(blocked, method)(**window, **{key: value(blocked) for key, value in arguments.items()})
        for index, (actual_part, expected_part) in enumerate(zip(np.atleast_1d(actual), np.atleast_1d(expected), strict=True)):
            assert np.all(np.isfinite(np.asarray(expected_part))), label
            np.testing.assert_allclose(
                np.asarray(actual_part),
                np.asarray(expected_part),
                atol=atol,
                rtol=rtol,
                equal_nan=False,
                err_msg=f"{label}[{index}]",
            )
        return label

    compared = [same("energy and variance", "get_E")]
    if per_step._MCMC__mpc:
        compared += [same("MPC correction", "get_dE_mpc"), same("MPC energy", "get_E_mpc")]
    if per_step.comput_position_deriv:
        compared.append(same("atomic force", "get_aF"))
    if per_step.comput_stress:
        compared += [same("stress", "get_aT"), same("pressure", "get_aP"), same("hydrostatic pressure", "get_P_hydrostatic")]
    if per_step.compute_log_WF_param_deriv:
        compared.append(same("generalized force", "get_gF", blocks=_driver_blocks))
    return compared


def _assert_blocked_run_equals_per_step_run(hamiltonian, driver_kwargs, observables, comm=None):
    """Run the pair and apply the three comparisons; return what was compared."""
    per_step, blocked = _sampled_pair(hamiltonian, driver_kwargs, _aligned_steps(), comm=comm)
    _assert_same_sampling(per_step, blocked)
    rows = _assert_rows_are_contracted_steps(per_step, blocked, 2)
    estimates = _assert_same_estimates(per_step, blocked)
    # The fixture stored and estimated what the case declares (a comparison of nothing is not a pass).
    periodic = bool(hamiltonian.structure_data.pbc_flag)
    if observables != "energy":
        assert {"force_HF", "force_PP", "E_L_force_PP"} <= set(rows) and "atomic force" in estimates
        assert ("stress_HF" in rows) == periodic and ("stress" in estimates) == periodic
        assert ("mpc_dV" in rows) == bool(driver_kwargs["mpc"])
    if observables.startswith("all"):
        assert "e_L conj(O)" in rows and "generalized force" in estimates
        assert any(key.startswith("ln_Psi/") for key in rows)
    if observables == "all-el":
        assert any(key.startswith("e_L/") for key in rows)
    return per_step, blocked


def _blocked_history_equals_contracted_per_step_history(case, monkeypatch):
    """A history with block length 2 is the contraction of the per-step history of the same seeded run.

    Each case takes one canonical wavefunction pattern, one backend and one
    set of observables, and samples the same seeded calculation twice with
    two walkers: with one row per step, and with a limit, built from the
    driver's own size terms, under which the step count needs exactly block
    length 2. The step count is the smallest one that allows block length 2
    and splits, after a warmup of forty steps, into ten bins of whole
    blocks. Asserted: (1) the final walker positions and random-number keys
    are bit-identical, so the block length does not touch the sampling;
    (2) every stored row of the blocked run (weights, energies, MPC, force
    and stress arrays, folded derivatives, kept derivative sources and the
    e_L conj(O) rows) equals the contraction of the per-step arrays formed
    here with NumPy, at the reduction-order tolerance, with the stored
    dtypes unchanged; (3) energy and variance, MPC energy, atomic force,
    stress and pressure, and the generalized force agree in mean and in
    jackknife error at the strict local-energy tolerance. The weights are
    required to vary, and each case must have stored what it declares.
    The patterns cover real and complex wavefunctions, a molecule, Gamma
    and a general twist, every determinant kind and orbital family of the
    catalogue, the tied real and the tied complex lambda block, a tiled
    cell, and both backends with their per-step and chunk routes.
    """
    _pattern, native, observables = _EQUIVALENCE_CASES[case]
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if native else "0")
    hamiltonian, driver_kwargs = _canonical_driver_kwargs(case)
    _assert_blocked_run_equals_per_step_run(hamiltonian, driver_kwargs, observables)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(name, marks=pytest.mark.light if name == _LIGHT_CASE else pytest.mark.heavy)
        for name in _EQUIVALENCE_CASES
        if not _EQUIVALENCE_CASES[name][1]
    ],
)
@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="production-driver-generated", reason="Two walkers, the same fixed seed in both runs."
)
def test_blocked_history_equals_contracted_per_step_history(case, monkeypatch):
    """XLA route of ``_blocked_history_equals_contracted_per_step_history``."""
    _blocked_history_equals_contracted_per_step_history(case=case, monkeypatch=monkeypatch)


@_RUST_FP64_ONLY
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(name, marks=pytest.mark.light if name == _LIGHT_CASE else pytest.mark.heavy)
        for name in _EQUIVALENCE_CASES
        if _EQUIVALENCE_CASES[name][1]
    ],
)
@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="production-driver-generated", reason="Two walkers, the same fixed seed in both runs."
)
def test_blocked_history_equals_contracted_per_step_history_rust(case, monkeypatch):
    """Rust route of ``_blocked_history_equals_contracted_per_step_history``; the Rust route computes in fp64 only."""
    _blocked_history_equals_contracted_per_step_history(case=case, monkeypatch=monkeypatch)


def _assert_same_history(actual, expected):
    """Two drivers hold the same blocked history (continued against uninterrupted)."""
    zones = ("ao_eval", "det_eval", "det_grad_lap", "coulomb", "local_energy")
    atol, rtol = get_tolerance_min(zones, "strict")
    close = dict(atol=atol, rtol=rtol, equal_nan=False)
    assert actual.mcmc_counter == expected.mcmc_counter
    assert actual.history_block_length == expected.history_block_length
    for name in ("w_L", *_ARRAY_NAMES):
        ours, theirs = getattr(actual, "_MCMC__stored_" + name), getattr(expected, "_MCMC__stored_" + name)
        assert ours.shape == theirs.shape and ours.dtype == theirs.dtype, name
        np.testing.assert_allclose(ours, theirs, err_msg=name, **close)
    for attribute in (
        "_MCMC__stored_log_WF_param_grads",
        "_MCMC__stored_e_L_param_grads",
        "_MCMC__stored_e_L_conj_log_WF_param_grads",
    ):
        ours, theirs = getattr(actual, attribute), getattr(expected, attribute)
        assert sorted(key for key in ours if len(ours[key])) == sorted(key for key in theirs if len(theirs[key])), attribute
        for key, rows in theirs.items():
            if len(rows):
                np.testing.assert_allclose(np.asarray(ours[key]), np.asarray(rows), err_msg=f"{attribute}/{key}", **close)
    window = dict(num_mcmc_warmup_steps=_WARMUP, num_mcmc_bin_blocks=_BINS)
    np.testing.assert_allclose(actual.get_E(**window), expected.get_E(**window), err_msg="energy", **close)
    if expected.comput_position_deriv:
        np.testing.assert_allclose(actual.get_aF(**window), expected.get_aF(**window), err_msg="atomic force", **close)
    if expected.compute_log_WF_param_deriv:
        ours = actual.get_gF(**window, blocks=_driver_blocks(actual))
        theirs = expected.get_gF(**window, blocks=_driver_blocks(expected))
        np.testing.assert_allclose(ours, theirs, err_msg="generalized force", **close)


@pytest.mark.heavy
@_RUST_FP64_ONLY
@pytest.mark.parametrize("case", ["p02-native-all-el", "p16-native-all-el"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="Two walkers, one seed; three segments against one run.",
)
def test_continuation_with_merge_and_partial_block_equals_single_run(case, tmp_path, monkeypatch):
    """A history that is merged on a restart and continues a stored partial block equals the single run.

    One real fixture (molecule, determinant and Jastrow derivative blocks,
    e_L derivatives) and one complex fixture (twist, the tied complex lambda
    block), native backend, forces and parameter derivatives. One limit is
    used throughout, between what half as many blocked rows as total steps
    need and what the first two segments would need with one row per step.
    The single run samples all steps with block length 2. The continued run
    samples 75 steps (one row per step); after save, merge and load, the
    second segment needs block length 2, so the 75 rows are merged into 37
    blocks and a partial one, and e_L conj(O) is formed from the per-step
    rows; it ends on an odd step count, so a partial block is written to the
    checkpoint with its step count; the third segment continues that block.
    Arrays, derivative rows, counters, block length and the energy, force
    and generalized-force estimates of the two drivers agree at the strict
    tolerance of the existing continuation tests.
    """
    _pattern, native, _observables = _EQUIVALENCE_CASES[case]
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if native else "0")
    hamiltonian, driver_kwargs = _canonical_driver_kwargs(case)
    total = _aligned_steps() + 100
    first, third = 75, 19
    second = total - first - third
    assert (first + second) % 2 == 1 and first + second >= _two_block_steps()
    terms = _summed_terms(_driver(hamiltonian, **driver_kwargs))
    needed_blocked = terms.fixed_nbytes + _history_nbytes(terms, total, 2)
    needed_per_step = terms.fixed_nbytes + _history_nbytes(terms, first + second, 1)
    assert needed_blocked < needed_per_step
    limit = ((needed_blocked + needed_per_step) // 2) / RESTART_CHK_BYTES_PER_GB

    single = _driver(hamiltonian, max_restart_chk_size_gb=limit, **driver_kwargs)
    single.run(num_mcmc_steps=total)
    assert single.history_block_length == 2 and single.w_L.shape[0] == total // 2

    continued = _driver(hamiltonian, max_restart_chk_size_gb=limit, **driver_kwargs)
    continued.run(num_mcmc_steps=first)
    assert continued.history_block_length == 1 and continued.w_L.shape[0] == first
    for segment, directory in ((second, "first"), (third, "second")):
        (tmp_path / directory).mkdir()
        merged = _save_merge(continued, hamiltonian, tmp_path / directory)
        with h5py.File(merged, "r") as checkpoint:
            stored = dict(checkpoint["rank_0/observables"].attrs)
        assert stored[HISTORY_BLOCK_LENGTH_ATTR] == continued.history_block_length
        assert stored[HISTORY_PARTIAL_BLOCK_STEPS_ATTR] == continued.mcmc_counter % continued.history_block_length
        continued = MCMC.load_from_hdf5(merged, rank=0, max_restart_chk_size_gb=limit)
        continued.run(num_mcmc_steps=segment)
        assert continued.history_block_length == 2
        assert continued.w_L.shape[0] == math.ceil(continued.mcmc_counter / 2)
    assert stored[HISTORY_PARTIAL_BLOCK_STEPS_ATTR] == 1 and stored[HISTORY_BLOCK_LENGTH_ATTR] == 2
    _assert_same_history(continued, single)


@pytest.mark.heavy
@_RUST_FP64_ONLY
@pytest.mark.parametrize("case", ["p02-native-all-el", "p16-native-all-el"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="production-driver-generated",
    reason="Two walkers, one seed; three segments against the per-step run.",
)
def test_restart_chain_one_two_ten_equals_contracted_per_step_run(case, tmp_path, monkeypatch):
    """A restart chain whose block length goes 1 -> 2 -> 10 holds the contraction of the per-step run.

    Same real and complex fixtures as the continuation test above. One
    limit, built from the driver's own size terms, is used throughout: the
    first 301 steps fit with one row per step; after save, merge and load the
    stored 601 steps need block length 2 (so the per-step rows are merged and
    e_L conj(O) is formed from the steps); after the next restart the 1040
    steps need block length 10, so the already blocked history (301 rows of
    two steps, the last a partial block) is merged by a factor of five. The
    reference is the uninterrupted per-step run of the same seed, contracted
    here with NumPy: walker positions and random-number keys are
    bit-identical; every stored row, the e_L conj(O) rows included, equals
    the weighted block mean of ten per-step values at the strict
    local-energy tolerance (the rows went through two merges, so the
    reduction-order pair of a history written once does not apply); and
    with a warmup of forty steps and ten bins of a hundred steps (whole
    blocks) energy and variance, atomic force and the generalized force
    agree in mean and jackknife error at the strict local-energy tolerance.
    """
    _pattern, native, _observables = _EQUIVALENCE_CASES[case]
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if native else "0")
    hamiltonian, driver_kwargs = _canonical_driver_kwargs(case)
    segments = (301, 300, 439)
    total = sum(segments)
    assert total >= math.ceil(10 / MCMC_MAX_WARMUP_UNIT_FRACTION) and (total - _WARMUP) % (10 * _BINS) == 0
    assert _WARMUP % 10 == 0
    per_step = _driver(hamiltonian, **driver_kwargs)
    terms = _summed_terms(per_step)
    # (stored steps at the end of a segment, block length that must fit / the shorter one that must not)
    fits = [_history_nbytes(terms, 301, 1), _history_nbytes(terms, 601, 2), _history_nbytes(terms, total, 10)]
    refused = [_history_nbytes(terms, 601, 1), _history_nbytes(terms, total, 2)]
    assert max(fits) < min(refused)
    limit = (terms.fixed_nbytes + (max(fits) + min(refused)) // 2) / RESTART_CHK_BYTES_PER_GB

    per_step.run(num_mcmc_steps=total)
    continued = _driver(hamiltonian, max_restart_chk_size_gb=limit, **driver_kwargs)
    continued.run(num_mcmc_steps=segments[0])
    lengths = [continued.history_block_length]
    for index, segment in enumerate(segments[1:]):
        directory = tmp_path / f"restart{index}"
        directory.mkdir()
        merged = _save_merge(continued, hamiltonian, directory)
        continued = MCMC.load_from_hdf5(merged, rank=0, max_restart_chk_size_gb=limit)
        continued.run(num_mcmc_steps=segment, num_mcmc_warmup_steps=_WARMUP, num_mcmc_bin_blocks=_BINS)
        lengths.append(continued.history_block_length)
    assert lengths == [1, 2, 10]

    _assert_same_sampling(per_step, continued)
    # The rows were merged twice (means of two steps, then means of five such means), so they differ from the
    # direct contraction by the rounding of each merge, not by summation order alone: the strict local-energy
    # policy of the continuation and estimate comparisons applies (in mixed precision it is the default anyway).
    rows = _assert_rows_are_contracted_steps(per_step, continued, 10, tolerance=get_tolerance_min(("local_energy",), "strict"))
    estimates = _assert_same_estimates(per_step, continued)
    assert "e_L conj(O)" in rows and any(key.startswith("e_L/") for key in rows)
    assert {"energy and variance", "atomic force", "generalized force"} <= set(estimates)
