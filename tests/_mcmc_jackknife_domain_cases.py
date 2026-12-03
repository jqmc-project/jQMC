"""Shared cases and the independent closed-form oracle for the MCMC jackknife domain.

The delete-one estimate of binned sample ``m`` is ``(S - s_m) / (W - w_m)``
over the ``M = bins x walkers x ranks`` binned samples, and its error bar is
``sqrt((M - 1) / M * sum_m (theta_m - mean)**2)``. It needs ``M >= 2`` and a
finite, positive delete-one weight sum ``W - w_m`` for every ``m``.

* With one walker, one rank and one bin (``M = 1``) the delete-one mean is
  ``0/0``; with every walker weight zero (``epsilon_AS`` so large that the
  Attaccalite-Sorella weight underflows) every ``W - w_m`` is zero. The driver
  estimators and the ``jqmc`` command refuse both; a ``nan`` result followed
  by a normal end is not accepted.
* With two walkers and one bin (``M = 2``) each delete-one sample is the other
  walker's own weighted mean ``a`` or ``b``, so the jackknife mean is
  ``(a + b) / 2`` and the error bar ``|a - b| / 2``. This closed form, taken
  from the stored per-step histories, is the independent reference.

The XLA route is run in ``tests/test_jqmc_kernel/test_mcmc_jackknife_domain.py``
and the XLA + Rust route in
``tests/test_rs_kernel/test_mcmc_jackknife_domain_native.py``; both use these
cases, tolerances and the same reference.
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

import copy
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import toml

import jqmc.jqmc_cli as jqmc_cli
from jqmc._precision import get_tolerance_min, is_mixed_precision_enabled
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.jqmc_mcmc import MCMC
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data

_TREXIO_FILE = Path(__file__).resolve().parent / "trexio_example_files" / "H2_ae_ccpvdz_cart.h5"
NUM_STEPS = 10
WARMUP = 2
# A finite, positive regularization whose square overflows: every
# Attaccalite-Sorella weight R^2 / (R^2 + epsilon^2) is exactly zero.
UNDERFLOWING_EPSILON_AS = 1.0e200
SINGLE_SAMPLE = r"the jackknife needs at least 2 binned samples, got 1\."
ZERO_WEIGHT = r"a delete-one-bin weight sum is zero, negative or non-finite\."


def _hamiltonian() -> Hamiltonian_data:
    structure, _, _, _, geminal, coulomb = read_trexio_file(str(_TREXIO_FILE), store_tuple=True)
    jastrow = Jastrow_data(
        jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(
            jastrow_2b_param=1.0, jastrow_2b_type="pade", structure_data=structure
        )
    )
    return Hamiltonian_data(
        structure_data=structure,
        coulomb_potential_data=coulomb,
        wavefunction_data=Wavefunction_data(geminal_data=geminal, jastrow_data=jastrow),
    )


def sampled_driver(monkeypatch, rust_enabled: bool, *, num_walkers: int, epsilon_AS: float = 0.0) -> MCMC:
    """An H2 MCMC driver sampled for ``NUM_STEPS`` steps on the requested route (XLA, or XLA + Rust)."""
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if rust_enabled else "0")
    driver = MCMC(
        hamiltonian_data=_hamiltonian(),
        num_walkers=num_walkers,
        mcmc_seed=34456,
        num_mcmc_per_measurement=2,
        epsilon_AS=epsilon_AS,
        comput_position_deriv=True,
        use_swct=False,
    )
    driver.run(num_mcmc_steps=NUM_STEPS)
    return driver


def check_single_binned_sample_refused(driver: MCMC) -> None:
    """One walker, one rank and one bin: get_E and get_aF raise instead of returning nan."""
    assert np.isfinite(driver.e_L).all() and np.all(driver.w_L > 0.0)
    with pytest.raises(ValueError, match=r"MCMC\.get_E: " + SINGLE_SAMPLE):
        driver.get_E(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)
    with pytest.raises(ValueError, match=r"MCMC\.get_aF: " + SINGLE_SAMPLE):
        driver.get_aF(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)


def check_zero_delete_one_weight_sums_refused(driver: MCMC) -> None:
    """Two walkers with every weight zero: get_E and get_aF raise instead of returning nan."""
    assert driver.w_L.shape == (NUM_STEPS, 2) and np.all(driver.w_L == 0.0)
    with pytest.raises(ValueError, match=r"MCMC\.get_E: " + ZERO_WEIGHT):
        driver.get_E(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)
    with pytest.raises(ValueError, match=r"MCMC\.get_aF: " + ZERO_WEIGHT):
        driver.get_aF(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)


def two_sample_jackknife_reference(driver: MCMC) -> dict[str, tuple]:
    """Independent closed-form jackknife of a two-walker, one-bin run from the stored per-step histories.

    Each delete-one sample is the other walker's own weighted mean ``a`` or
    ``b``, so the jackknife mean is ``(a + b) / 2`` and the error bar
    ``|a - b| / 2``. No production estimator or binning helper is used.
    Returns ``{"E": (mean, err), "Var": (mean, err), "F": (mean, err)}``.
    """
    w = driver.w_L[WARMUP:]
    e = driver.e_L[WARMUP:]
    e2 = driver.e_L2[WARMUP:]
    f_hf = driver.force_HF_stored[WARMUP:]
    f_pp = driver.force_PP_stored[WARMUP:]
    e_f_pp = driver.E_L_force_PP_stored[WARMUP:]
    assert w.shape == e.shape == (NUM_STEPS - WARMUP, 2)

    def walker_mean(values, k):
        return np.average(values[:, k], axis=0, weights=w[:, k])

    energy = [walker_mean(e, k) for k in range(2)]
    variance = [walker_mean(e2, k) - energy[k] ** 2 for k in range(2)]
    force = [-walker_mean(f_hf, k) - 2.0 * (walker_mean(e_f_pp, k) - energy[k] * walker_mean(f_pp, k)) for k in range(2)]

    def two_sample_jackknife(a, b):
        return (a + b) / 2.0, np.abs(a - b) / 2.0

    return {
        "E": two_sample_jackknife(*energy),
        "Var": two_sample_jackknife(*variance),
        "F": two_sample_jackknife(*force),
    }


def check_two_walker_single_bin_closed_form(driver: MCMC) -> None:
    """get_E and get_aF of a two-walker, one-bin run equal :func:`two_sample_jackknife_reference`."""
    reference = two_sample_jackknife_reference(driver)
    E_ref, E_err_ref = reference["E"]
    Var_ref, Var_err_ref = reference["Var"]
    F_ref, F_err_ref = reference["F"]

    E_mean, E_std, Var_mean, Var_std = driver.get_E(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)
    F_mean, F_std = driver.get_aF(num_mcmc_warmup_steps=WARMUP, num_mcmc_bin_blocks=1)

    atol, rtol = get_tolerance_min(("local_energy",), "strict")
    np.testing.assert_allclose(
        [E_mean, E_std, Var_mean, Var_std], [E_ref, E_err_ref, Var_ref, Var_err_ref], atol=atol, rtol=rtol
    )
    atol, rtol = get_tolerance_min(("local_energy", "det_grad_lap", "coulomb"), "strict")
    np.testing.assert_allclose(np.stack([F_mean, F_std]), np.stack([F_ref, F_err_ref]), atol=atol, rtol=rtol)
    assert E_std > 0.0 and np.all(np.isfinite(F_std))


def _write_cli_input(tmp_path, job_type: str, *, number_of_walkers: int, epsilon_AS: float) -> tuple[Path, Path]:
    hamiltonian_h5 = tmp_path / "hamiltonian_data.h5"
    _hamiltonian().save_to_hdf5(str(hamiltonian_h5))
    restart_chk = tmp_path / "restart.h5"
    section = {
        "num_mcmc_steps": NUM_STEPS,
        "num_mcmc_per_measurement": 2,
        "num_mcmc_warmup_steps": WARMUP,
        "num_mcmc_bin_blocks": 1,
        "epsilon_AS": epsilon_AS,
    }
    if job_type == "mcmc":
        section.update(atomic_force=True, use_swct=False)
    else:
        section.update(num_opt_steps=2, opt_J1_param=False, opt_J3_param=False)
    payload = {
        "control": {
            "job_type": job_type,
            "mcmc_seed": 34456,
            "number_of_walkers": number_of_walkers,
            "hamiltonian_h5": str(hamiltonian_h5),
            "restart": False,
            "restart_chk": str(restart_chk),
            "verbosity": "low",
        },
        "precision": {"mode": "mixed" if is_mixed_precision_enabled() else "full"},
        job_type: section,
    }
    input_file = tmp_path / f"{job_type}.toml"
    input_file.write_text(toml.dumps(payload), encoding="utf-8")
    return input_file, restart_chk


def _run_cli(input_file, monkeypatch):
    """Run ``jqmc <input_file>`` in-process; restore the jqmc logger afterwards."""
    logger = logging.getLogger("jqmc")
    handlers, level = list(logger.handlers), logger.level
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["jqmc", str(input_file)])
            patch.setattr(jqmc_cli, "cli_parameters", copy.deepcopy(jqmc_cli.cli_parameters))
            jqmc_cli._cli()
    finally:
        for handler in logger.handlers:
            if handler not in handlers and isinstance(handler, logging.FileHandler):
                handler.close()
        logger.handlers, logger.level = handlers, level


def check_cli_single_binned_sample_refused(tmp_path, monkeypatch, capsys, job_type: str, rust_enabled: bool) -> None:
    """``number_of_walkers = 1`` on one rank with one bin exits with an error before any sample or checkpoint."""
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if rust_enabled else "0")
    input_file, restart_chk = _write_cli_input(tmp_path, job_type, number_of_walkers=1, epsilon_AS=0.0)
    with pytest.raises(ValueError, match=rf"\[{job_type}\] number_of_walkers \(1\) x MPI processes \(1\) x .*{SINGLE_SAMPLE}"):
        _run_cli(input_file, monkeypatch)
    assert not restart_chk.exists()
    out = capsys.readouterr().out
    assert f"Execution backend = {'XLA + Rust' if rust_enabled else 'XLA'}." in out
    assert "Total Energy" not in out and "E = nan" not in out and "Program ends" not in out


def check_cli_zero_walker_weights_refused(tmp_path, monkeypatch, capsys, job_type: str, rust_enabled: bool) -> None:
    """All walker weights zero: the job exits with the delete-one weight error, never ``E = nan`` and a normal end."""
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1" if rust_enabled else "0")
    input_file, _restart_chk = _write_cli_input(tmp_path, job_type, number_of_walkers=2, epsilon_AS=UNDERFLOWING_EPSILON_AS)
    with pytest.raises(ValueError, match=r"MCMC\.get_E: " + ZERO_WEIGHT):
        _run_cli(input_file, monkeypatch)
    out = capsys.readouterr().out
    assert f"Execution backend = {'XLA + Rust' if rust_enabled else 'XLA'}." in out
    assert re.search(r"\bnan\b", out, flags=re.IGNORECASE) is None
    assert "Program ends" not in out and "Final output" not in out
