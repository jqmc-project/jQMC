"""Domain of the Attaccalite-Sorella regularization parameter ``epsilon_AS``.

``epsilon_AS = 0`` samples ``|Psi|^2`` directly (every walker weight is 1) and a
positive finite value samples the regularized guiding distribution with the
walker weight ``(R_AS / max(R_AS, epsilon_AS))**2``. No other value is defined:
a negative or NaN value used to run silently as ``0`` and ``inf`` drove every
weight to zero. The ``MCMC`` driver (Python API; CLI ``mcmc`` and ``vmc``), its
debug sibling and its checkpoint load must therefore refuse such a value before
sampling, while ``0`` and positive values keep their documented weights.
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
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from jqmc._checkpoint import merge_rank_checkpoints
from jqmc._precision import get_tolerance_min, is_mixed_precision_enabled
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jastrow_factor import Jastrow_data, Jastrow_two_body_data
from jqmc.jqmc_mcmc import MCMC, _MCMC_debug
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data


_RUST_FP64_ONLY = pytest.mark.skip_mixed_precision(
    reason="the Rust route computes in fp64 only; mixed precision on it is refused",
    alternative_guarantee_ref="IMPL-DRVH-RUST-ROUTE-MIXED-REFUSAL-001",
)

pytestmark = [pytest.mark.with_chdir]

_H2_TREXIO = Path(__file__).resolve().parents[1] / "trexio_example_files" / "H2_ae_ccpvdz_cart.h5"
_MESSAGE = "epsilon_AS must be a finite number >= 0"
_AS_ZONES = ("det_eval", "det_ratio")


def _h2_hamiltonian() -> Hamiltonian_data:
    """All-electron H2 cc-pVDZ (one up, one down electron) with a two-body Jastrow."""
    structure_data, _, _, _, geminal_data, coulomb_potential_data = read_trexio_file(
        trexio_file=str(_H2_TREXIO), store_tuple=True
    )
    jastrow_data = Jastrow_data(
        jastrow_two_body_data=Jastrow_two_body_data.init_jastrow_two_body_data(jastrow_2b_param=1.0),
    )
    return Hamiltonian_data(
        structure_data=structure_data,
        coulomb_potential_data=coulomb_potential_data,
        wavefunction_data=Wavefunction_data(jastrow_data=jastrow_data, geminal_data=geminal_data),
    )


def _driver_kwargs(hamiltonian_data: Hamiltonian_data, epsilon_AS) -> dict:
    return {
        "hamiltonian_data": hamiltonian_data,
        "num_walkers": 2,
        "mcmc_seed": 12345,
        "num_mcmc_per_measurement": 2,
        "Dt": 1.0,
        "epsilon_AS": epsilon_AS,
    }


@pytest.mark.light
@pytest.mark.parametrize("boundary", ["constructor", "debug_constructor", "checkpoint"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(-3.0, id="negative"),
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="inf"),
        pytest.param(-np.inf, id="minus_inf"),
    ],
)
def test_mcmc_drivers_reject_epsilon_as_outside_its_domain(tmp_path, boundary, value):
    """MCMC, its debug sibling and the MCMC checkpoint load refuse a negative, NaN or infinite epsilon_AS."""
    hamiltonian_data = _h2_hamiltonian()
    if boundary == "constructor":
        with pytest.raises(ValueError, match=_MESSAGE):
            MCMC(**_driver_kwargs(hamiltonian_data, value))
        return
    if boundary == "debug_constructor":
        with pytest.raises(ValueError, match=_MESSAGE):
            _MCMC_debug(**_driver_kwargs(hamiltonian_data, value))
        return

    valid = MCMC(**_driver_kwargs(hamiltonian_data, 0.0))
    rank_file = tmp_path / "._restart_rank0.h5"
    valid.save_to_hdf5(str(rank_file))
    merged = tmp_path / "restart.h5"
    merge_rank_checkpoints(
        output_path=str(merged),
        mpi_size=1,
        driver_type="MCMC",
        hamiltonian_data=hamiltonian_data,
        tmp_pattern=str(tmp_path / "._restart_rank{rank}.h5"),
    )
    with h5py.File(merged, "r+") as checkpoint:
        checkpoint["rank_0/driver_config"].attrs["epsilon_AS"] = value
    with pytest.raises(ValueError, match=_MESSAGE):
        MCMC.load_from_hdf5(str(merged), rank=0)


def assert_reference_walker_weights(epsilon_AS) -> None:
    """Run the H2 driver on the active backend; every stored w_L equals the AS reference weight.

    H2 has one up and one down electron, so the geminal G is 1x1 and the AS factor
    R_AS = (S F)^(-3/8) with S = G^2 and F = G^-2 equals 1 at every configuration.
    The reference weight is therefore (1 / max(1, epsilon_AS))**2: exactly 1 for
    epsilon_AS = 0, 1 for 0.5 and 1/9 for 3.0, independent of the sampled walkers.
    """
    driver = MCMC(**_driver_kwargs(_h2_hamiltonian(), epsilon_AS))
    driver.run(num_mcmc_steps=4)
    weights = np.asarray(driver.w_L)
    assert weights.size > 0
    if epsilon_AS == 0.0:
        np.testing.assert_array_equal(weights, np.ones_like(weights))
        return
    reference = (1.0 / max(1.0, epsilon_AS)) ** 2
    atol, rtol = get_tolerance_min(_AS_ZONES, "strict")
    np.testing.assert_allclose(weights, np.full_like(weights, reference), atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.parametrize("epsilon_AS", [0.0, 0.5, 3.0])
def test_mcmc_valid_epsilon_as_gives_the_reference_walker_weight(epsilon_AS):
    """Zero and positive epsilon_AS still run on the XLA driver, with the stored walker weights of the AS formula.

    The native driver is checked in ``tests/test_rs_kernel/test_epsilon_as_domain_native.py``.
    """
    assert_reference_walker_weights(epsilon_AS)


_JOB_SECTIONS = {
    "mcmc": "num_mcmc_steps = 12\nnum_mcmc_warmup_steps = 2\nnum_mcmc_bin_blocks = 5\nDt = 1.0\n",
    "vmc": (
        "num_mcmc_steps = 12\nnum_mcmc_warmup_steps = 2\nnum_mcmc_bin_blocks = 5\nDt = 1.0\n"
        "num_opt_steps = 2\nwf_dump_freq = 1\n"
    ),
}


def _cli_rejects_epsilon_as_outside_its_domain(tmp_path, backend, job_type, value):
    """The console entry exits non-zero naming epsilon_AS and writes no checkpoint or wavefunction."""
    _h2_hamiltonian().save_to_hdf5(str(tmp_path / "hamiltonian.h5"))
    precision = "mixed" if is_mixed_precision_enabled() else "full"
    (tmp_path / "input.toml").write_text(
        f"""
[control]
job_type = "{job_type}"
number_of_walkers = 2
mcmc_seed = 12345
hamiltonian_h5 = "hamiltonian.h5"
restart_chk = "restart.h5"
restart = false

[precision]
mode = "{precision}"

[{job_type}]
num_mcmc_per_measurement = 2
epsilon_AS = {value}
{_JOB_SECTIONS[job_type]}""",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[2]
    environment = {
        **os.environ,
        "PYTHONPATH": str(repo_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "JQMC_FLAG_RUST_ON_CPU": "1" if backend == "rust" else "0",
    }
    completed = subprocess.run(
        [sys.executable, "-c", "from jqmc._cli_entry import main; main()", "input.toml"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode != 0, completed.stdout[-4000:]
    assert f"{_MESSAGE} (got {value})" in completed.stderr, completed.stderr[-4000:]
    assert not (tmp_path / "restart.h5").exists()
    assert not list(tmp_path.glob("hamiltonian_data_opt_step_*.h5"))


@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
@pytest.mark.parametrize(
    "value",
    [pytest.param("-3.0", id="negative"), pytest.param("nan", id="nan"), pytest.param("inf", id="inf")],
)
def test_cli_rejects_epsilon_as_outside_its_domain(tmp_path, job_type, value):
    """XLA route of ``_cli_rejects_epsilon_as_outside_its_domain``."""
    _cli_rejects_epsilon_as_outside_its_domain(tmp_path=tmp_path, backend="xla", job_type=job_type, value=value)


@_RUST_FP64_ONLY
@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
@pytest.mark.parametrize(
    "value",
    [pytest.param("-3.0", id="negative"), pytest.param("nan", id="nan"), pytest.param("inf", id="inf")],
)
def test_cli_rejects_epsilon_as_outside_its_domain_rust(tmp_path, job_type, value):
    """Rust route of ``_cli_rejects_epsilon_as_outside_its_domain``; the Rust route computes in fp64 only."""
    _cli_rejects_epsilon_as_outside_its_domain(tmp_path=tmp_path, backend="rust", job_type=job_type, value=value)
