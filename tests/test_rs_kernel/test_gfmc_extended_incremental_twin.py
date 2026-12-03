"""Native GFMC drivers versus the debug drivers on additional periodic fixtures."""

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

from jqmc._precision import get_tolerance_xla_rust_consistency
from tests.test_jqmc_kernel.test_gfmc_incremental_twin_xla import _build_h4_pbc_ae_ham
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_gfmc_incremental_twin import _assert_native_debug_parity, _native_pair
from tests.test_rs_kernel.test_gfmc_projection import _EL_ZONES_PBC, _cfg

pytestmark = [pytest.mark.light, pytest.mark.with_chdir]


@pytest.mark.parametrize("pattern", ["h4_ae", "pbc_composite_jnone", "twist_sphepgto_j12"])
@pytest.mark.parametrize("driver", ["t", "n"])
@pytest.mark.parametrize("random_mesh", [False, True])
def test_extended_incremental_twin(pattern, driver, random_mesh, monkeypatch):
    """AE, composite and twist native production drivers match the debug drivers.

    Seeded positions, the same seed, walkers and steps feed both drivers; the
    contract and the policy are those of ``test_gfmc_incremental_twin.py``
    (exact PRNG keys, walkers at the loose fp64 pair, complex stored energies
    and weights in real and imaginary parts at the Rust-vs-XLA medium policy,
    native route and positive carried-update counts on the production run).
    """
    ham = _build_h4_pbc_ae_ham() if pattern == "h4_ae" else rs_ham(pattern)
    start = _cfg(ham, seed=2)
    production, debug = _native_pair(driver, ham, start, monkeypatch, random_mesh=random_mesh)
    atol, rtol = get_tolerance_xla_rust_consistency(_EL_ZONES_PBC, "medium")
    _assert_native_debug_parity(production, debug, atol, rtol, pattern)
