"""Native MCMC driver: a valid epsilon_AS gives the Attaccalite-Sorella reference walker weight."""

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

from tests.test_jqmc_kernel.test_epsilon_as_domain import assert_reference_walker_weights
from tests.test_rs_kernel.conftest import assert_native_ran, native_ctx_spy

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.light
@pytest.mark.parametrize("epsilon_AS", [0.0, 0.5, 3.0])
def test_native_mcmc_valid_epsilon_as_gives_the_reference_walker_weight(monkeypatch, epsilon_AS):
    """Zero and positive epsilon_AS run on the native driver with the stored walker weights of the AS formula.

    The XLA driver and the reference are in ``tests/test_jqmc_kernel/test_epsilon_as_domain.py``.
    """
    monkeypatch.setenv("JQMC_FLAG_RUST_ON_CPU", "1")
    with native_ctx_spy() as counts:
        assert_reference_walker_weights(epsilon_AS)
    assert_native_ran(counts, f"MCMC with epsilon_AS={epsilon_AS}")
