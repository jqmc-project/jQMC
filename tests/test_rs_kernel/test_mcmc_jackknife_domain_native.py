"""The MCMC jackknife is refused where it is undefined, and exact where it is defined (XLA + Rust route).

The same cases as ``tests/test_jqmc_kernel/test_mcmc_jackknife_domain.py``,
with the histories sampled on the XLA + Rust route (``JQMC_FLAG_RUST_ON_CPU=1``):
a single binned sample and all-zero walker weights are refused by the driver
estimators and the ``jqmc`` mcmc and vmc jobs instead of reported as ``nan``,
and a two-walker, one-bin run equals the closed-form two-sample jackknife
``(a + b) / 2``, ``|a - b| / 2`` of the per-walker weighted means of the stored
histories. The cases, tolerances and the reference are in
``tests/_mcmc_jackknife_domain_cases.py``.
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

import pytest

from tests._mcmc_jackknife_domain_cases import (
    UNDERFLOWING_EPSILON_AS,
    check_cli_single_binned_sample_refused,
    check_cli_zero_walker_weights_refused,
    check_single_binned_sample_refused,
    check_two_walker_single_bin_closed_form,
    check_zero_delete_one_weight_sums_refused,
    sampled_driver,
)

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.light
def test_driver_estimators_refuse_a_single_binned_sample(monkeypatch):
    """XLA + Rust sampling, one walker, one rank and one bin: get_E and get_aF raise instead of returning nan."""
    check_single_binned_sample_refused(sampled_driver(monkeypatch, True, num_walkers=1))


@pytest.mark.light
def test_driver_estimators_refuse_zero_delete_one_weight_sums(monkeypatch):
    """XLA + Rust sampling, all walker weights zero: get_E and get_aF raise instead of returning nan."""
    check_zero_delete_one_weight_sums_refused(
        sampled_driver(monkeypatch, True, num_walkers=2, epsilon_AS=UNDERFLOWING_EPSILON_AS)
    )


@pytest.mark.light
def test_two_walker_single_bin_estimators_match_closed_form_jackknife(monkeypatch):
    """XLA + Rust sampling, two walkers and one bin: E, Var and the force equal the two-sample jackknife."""
    check_two_walker_single_bin_closed_form(sampled_driver(monkeypatch, True, num_walkers=2))


@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
def test_cli_refuses_a_single_binned_sample_before_sampling(tmp_path, monkeypatch, capsys, job_type):
    """XLA + Rust: number_of_walkers = 1 on one rank with one bin exits with an error before any sample or checkpoint."""
    check_cli_single_binned_sample_refused(tmp_path, monkeypatch, capsys, job_type, rust_enabled=True)


@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
def test_cli_refuses_zero_walker_weights_instead_of_reporting_nan(tmp_path, monkeypatch, capsys, job_type):
    """XLA + Rust sampling, all walker weights zero: mcmc and vmc exit with the weight error, never ``E = nan``."""
    check_cli_zero_walker_weights_refused(tmp_path, monkeypatch, capsys, job_type, rust_enabled=True)
