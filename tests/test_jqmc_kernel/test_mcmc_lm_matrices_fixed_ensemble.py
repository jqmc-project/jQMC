"""Linear-method matrices of MCMC.get_aH on a fixed weighted ensemble against the definitions."""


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

import numpy as np
import pytest
from mpi4py import MPI

from jqmc._precision import get_tolerance_min
from jqmc.jqmc_mcmc import MCMC
from jqmc.wavefunction import ParameterTangentSpec, VariationalParameterBlock

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

STEPS = 7
WARMUP = 2
WALKERS = 4  # global walkers; a two-rank run gives each rank two of them
NUM_PARAMS = 6  # j2_param (2) followed by lambda_matrix (2 x 2), storage order
_TOKEN = ("lm-fixed-ensemble", 0)

# chosen_param_index forms: all parameters by default, the explicit identity, a full-length
# permutation and an unsorted proper subset.
INDEX_CASES = {
    "default": None,
    "identity": [0, 1, 2, 3, 4, 5],
    "permuted": [4, 1, 5, 0, 3, 2],
    "subset": [3, 0, 4],
}
CALL_FORMS = ("without-g", "g", "collective-obs")
OUTPUT_NAMES = ("H_0", "f", "S", "K", "B", "bra_row")


def lm_blocks(complex_values):
    """One real two-parameter Jastrow block and one 2 x 2 determinant block, both Euclidean."""

    def block(name, values, field, policy):
        spec = ParameterTangentSpec.build(
            kind="euclidean", metric_sqrt=None, metric_inv_sqrt=None, linear_tie=None, state_token=_TOKEN
        )
        return VariationalParameterBlock(
            name=name,
            values=values,
            shape=values.shape,
            size=values.size,
            field=field,
            derivative_policy=policy,
            sync_scope="sampler",
            tangent_spec=spec,
            state_token=_TOKEN,
        )

    if complex_values:
        det = block("lambda_matrix", np.zeros((2, 2), dtype=np.complex128), "complex", "wirtinger_pair")
    else:
        det = block("lambda_matrix", np.zeros((2, 2)), "real", "direct_real")
    return [block("j2_param", np.zeros(2), "real", "direct_real"), det]


def lm_ensemble(complex_values):
    """Raw global ensemble: weights, local energies and per-sample parameter derivatives.

    Shapes are ``(STEPS, WALKERS)`` and ``(STEPS, WALKERS, NUM_PARAMS)``; the weights span
    more than two decades, and every mean parameter derivative differs from the others.
    """
    rng = np.random.default_rng(20261127)
    t = np.arange(STEPS)[:, None]
    walker = np.arange(WALKERS)[None, :]
    weights = 0.03 + 4.0 * np.sin(0.8 * t + 1.7 * walker + 0.3) ** 2 + 0.05 * walker
    weights[4, 2] = 7.5
    energy = -1.9 + 0.4 * np.cos(0.6 * t + 1.2 * walker) + 0.05 * t
    shape = (STEPS, WALKERS, NUM_PARAMS)
    log_derivative = rng.normal(size=shape)
    energy_derivative = rng.normal(size=shape) + 0.5 * (1 + np.arange(NUM_PARAMS))
    if complex_values:
        energy = energy + 1j * (0.15 * np.sin(0.5 * t - 0.7 * walker) + 0.04)
        imaginary = np.zeros((2,) + shape)
        imaginary[..., 2:] = rng.normal(size=(2, STEPS, WALKERS, 4))  # the Jastrow block stays real
        log_derivative = log_derivative + 1j * imaginary[0]
        energy_derivative = energy_derivative + 1j * imaginary[1]
    direction = rng.normal(size=NUM_PARAMS) + (1j * rng.normal(size=NUM_PARAMS) if complex_values else 0.0)
    return {"w": weights, "e": energy, "O": log_derivative, "dE": energy_derivative, "g": direction}


def lm_reference(ensemble, index, call_form):
    """``(H_0, f, S, K, B, bra_row)`` from the definitions on the raw global ensemble.

    Columns are the collective variable ``(O - <O>) . g`` (when ``g`` is given) followed by
    the parameters of ``index`` in that order. With weighted means ``<x> = sum w x / sum w``:
    ``f_a = -2 <(e - E) conj(dO_a)>``, ``S_ab = <conj(dO_a) dO_b>``,
    ``K_ab = <e conj(dO_a) dO_b>``, ``B_ab = <conj(ddE_a) dO_b>`` and
    ``bra_a = <(e - E) dO_a> + <de_L/dc_a>``, where ``E = Re<e>``, ``dO = O - <O>``,
    ``ddE = de_L/dc - <de_L/dc>`` and the collective variable's mean derivative is
    ``<de_L/dc> . g``.
    """
    w = ensemble["w"][WARMUP:].reshape(-1)
    e = ensemble["e"][WARMUP:].reshape(-1)
    log_derivative = ensemble["O"][WARMUP:].reshape(w.size, NUM_PARAMS)
    energy_derivative = ensemble["dE"][WARMUP:].reshape(w.size, NUM_PARAMS)
    total = w.sum()

    def mean(values):
        return np.tensordot(w, values, axes=(0, 0)) / total

    energy = np.real(mean(e))
    d_log = log_derivative - mean(log_derivative)
    d_energy = energy_derivative - mean(energy_derivative)
    mean_energy_derivative = mean(energy_derivative)
    chosen = list(range(NUM_PARAMS)) if index is None else list(index)
    columns = [d_log[:, k] for k in chosen]
    energy_columns = [d_energy[:, k] for k in chosen]
    mean_derivatives = [mean_energy_derivative[k] for k in chosen]
    if call_form != "without-g":
        g = ensemble["g"]
        columns.insert(0, d_log @ g)
        energy_columns.insert(0, d_energy @ g)
        mean_derivatives.insert(0, mean_energy_derivative @ g)
    p = len(columns)
    f = np.array([-2.0 * mean((e - energy) * np.conj(columns[a])) for a in range(p)])
    S = np.array([[mean(np.conj(columns[a]) * columns[b]) for b in range(p)] for a in range(p)])
    K = np.array([[mean(e * np.conj(columns[a]) * columns[b]) for b in range(p)] for a in range(p)])
    B = np.array([[mean(np.conj(energy_columns[a]) * columns[b]) for b in range(p)] for a in range(p)])
    bra = np.array([mean((e - energy) * columns[a]) + mean_derivatives[a] for a in range(p)])
    return energy, f, S, K, B, bra


def lm_driver(ensemble, comm, walkers, complex_values):
    """A stored-history MCMC holding the given global walkers of the ensemble on ``comm``."""
    driver = MCMC.__new__(MCMC)
    driver._mpi_comm = driver._world_comm = comm
    driver._mpi_rank, driver._mpi_size = comm.Get_rank(), comm.Get_size()
    driver._MCMC__mcmc_counter = STEPS
    driver._MCMC__num_walkers = len(walkers)
    driver._MCMC__history_block_length = 1
    driver._MCMC__comput_log_WF_param_deriv = True
    driver._MCMC__comput_e_L_param_deriv = True
    driver._MCMC__stored_w_L = ensemble["w"][:, walkers].copy()
    driver._MCMC__stored_e_L = ensemble["e"][:, walkers].copy()

    def per_block(values):
        values = values[:, walkers]
        j2 = np.ascontiguousarray(np.real(values[..., :2]))
        det = values[..., 2:] if complex_values else np.real(values[..., 2:])
        return {"j2_param": j2, "lambda_matrix": det.reshape(STEPS, len(walkers), 2, 2).copy()}

    driver._MCMC__stored_log_WF_param_grads = per_block(ensemble["O"])
    driver._MCMC__stored_e_L_param_grads = per_block(ensemble["dE"])
    return driver


def lm_matrices(ensemble, comm, walkers, complex_values, index, call_form):
    """Production ``get_aH(return_matrices=True)`` for one call form on the given walkers."""
    driver = lm_driver(ensemble, comm, walkers, complex_values)
    kwargs = {}
    if call_form != "without-g":
        kwargs["g"] = ensemble["g"]
    if call_form == "collective-obs":
        w = ensemble["w"][WARMUP:]
        log_derivative = ensemble["O"][WARMUP:]
        global_mean = np.tensordot(w, log_derivative, axes=([0, 1], [0, 1])) / w.sum()
        kwargs["collective_obs"] = ((log_derivative[:, walkers] - global_mean) @ ensemble["g"]).reshape(-1)
    return driver.get_aH(
        blocks=lm_blocks(complex_values),
        num_mcmc_warmup_steps=WARMUP,
        chosen_param_index=index,
        return_matrices=True,
        **kwargs,
    )


def assert_lm_matrices(actual, expected, label):
    atol, rtol = get_tolerance_min(("local_energy",), "strict")
    for name, actual_value, expected_value in zip(OUTPUT_NAMES, actual, expected, strict=True):
        np.testing.assert_allclose(
            actual_value, expected_value, atol=atol, rtol=rtol, equal_nan=False, err_msg=f"{label}: {name}"
        )


@pytest.mark.parametrize("index_case", list(INDEX_CASES))
@pytest.mark.parametrize("complex_values", [False, True])
def test_get_aH_lm_matrices_match_weighted_ensemble_definitions(complex_values, index_case):
    """get_aH linear-method matrices equal their definitions on a fixed weighted ensemble.

    Parameter-set input, no wavefunction or sampling: seven stored steps (two warmup) of four
    walkers with unequal weights between 0.03 and 7.5, real or complex local energies, a real
    two-parameter Jastrow block and a real or complex 2 x 2 determinant block whose mean
    local-energy derivatives all differ. On one rank, get_aH(return_matrices=True) is called
    without g, with g (the collective variable is formed from the full derivatives) and with
    g plus the caller's collective_obs, for chosen_param_index None, the explicit identity, a
    full-length permutation and an unsorted proper subset. H_0, f, S, K, B and the
    non-symmetric bra row must equal a plain numpy transcription of their weighted-mean
    definitions on the raw ensemble, built column by column in the requested order (the
    collective variable first), at same-mode local_energy strict tolerances. This covers the
    estimator reduction of the stored samples, not sampling or the optimizer's own pencil.
    """
    ensemble = lm_ensemble(complex_values)
    index = INDEX_CASES[index_case]
    walkers = list(range(WALKERS))
    for call_form in CALL_FORMS:
        actual = lm_matrices(ensemble, MPI.COMM_SELF, walkers, complex_values, index, call_form)
        expected = lm_reference(ensemble, index, call_form)
        assert_lm_matrices(actual, expected, f"{index_case}/{call_form}")
