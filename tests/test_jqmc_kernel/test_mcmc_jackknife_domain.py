"""The MCMC jackknife is refused where it is undefined, and exact where it is defined (XLA route).

With one walker, one rank and one bin there is a single binned sample, and with
every walker weight zero every delete-one weight sum is zero: the driver
estimators and the ``jqmc`` mcmc and vmc jobs refuse both instead of reporting
``nan``. With two walkers and one bin the estimators equal the closed-form
two-sample jackknife ``(a + b) / 2``, ``|a - b| / 2`` of the per-walker weighted
means of the stored histories. The cases, tolerances and the reference are in
``tests/_mcmc_jackknife_domain_cases.py``; the XLA + Rust route of the same
cases is in ``tests/test_rs_kernel/test_mcmc_jackknife_domain_native.py``.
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
    """One walker, one rank and one bin give one binned sample: get_E and get_aF raise instead of returning nan."""
    check_single_binned_sample_refused(sampled_driver(monkeypatch, False, num_walkers=1))


@pytest.mark.light
def test_driver_estimators_refuse_zero_delete_one_weight_sums(monkeypatch):
    """All walker weights zero: every delete-one weight sum is zero, so get_E and get_aF raise instead of returning nan."""
    check_zero_delete_one_weight_sums_refused(
        sampled_driver(monkeypatch, False, num_walkers=2, epsilon_AS=UNDERFLOWING_EPSILON_AS)
    )


@pytest.mark.light
def test_two_walker_single_bin_estimators_match_closed_form_jackknife(monkeypatch):
    """Two walkers and one bin: E, Var and the force equal the two-sample jackknife ((a + b) / 2, |a - b| / 2)."""
    check_two_walker_single_bin_closed_form(sampled_driver(monkeypatch, False, num_walkers=2))


@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
def test_cli_refuses_a_single_binned_sample_before_sampling(tmp_path, monkeypatch, capsys, job_type):
    """number_of_walkers = 1 on one rank with num_mcmc_bin_blocks = 1 exits with an error before any sample or checkpoint."""
    check_cli_single_binned_sample_refused(tmp_path, monkeypatch, capsys, job_type, rust_enabled=False)


@pytest.mark.light
@pytest.mark.parametrize("job_type", ["mcmc", "vmc"])
def test_cli_refuses_zero_walker_weights_instead_of_reporting_nan(tmp_path, monkeypatch, capsys, job_type):
    """All walker weights zero: mcmc and vmc exit with the delete-one weight error, never ``E = nan`` and a normal end."""
    check_cli_zero_walker_weights_refused(tmp_path, monkeypatch, capsys, job_type, rust_enabled=False)
