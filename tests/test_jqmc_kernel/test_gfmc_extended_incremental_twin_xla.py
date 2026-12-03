"""Production XLA drivers versus the debug drivers for existing composite and twist inputs."""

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

from tests.test_jqmc_kernel.test_gfmc_incremental_twin_xla import _assert_debug_parity, _run_pair
from tests.test_rs_kernel._rs_fixtures import rs_ham

pytestmark = [pytest.mark.heavy, pytest.mark.with_chdir]


@pytest.mark.parametrize("pattern", ["pbc_composite_jnone", "twist_sphepgto_j12"])
@pytest.mark.parametrize("driver", ["t", "n"])
def test_xla_composite_twist_incremental_twin(pattern, driver):
    """Actual periodic composite and twist production drivers match the debug drivers.

    Both use the existing seed, two walkers and three stored steps. The
    contract and the policy are those of ``test_gfmc_incremental_twin_xla.py``:
    exact PRNG keys, the walk within the driver's walker policy, complex stored
    energies and weights compared in real and imaginary parts at the
    production-vs-debug policy, and live carried updates (trace witness and
    positive per-walker update counts) on the production run.
    """
    production, debug = _run_pair(driver, rs_ham(pattern))
    _assert_debug_parity(production, debug, driver, pattern)
