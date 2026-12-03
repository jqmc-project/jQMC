"""XLA rows moved from ``tests/test_rs_kernel/test_cart_gto_high_angular_momentum.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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

from __future__ import annotations


from jqmc._precision import get_tolerance_min
import numpy as np
import pytest
from tests.test_rs_kernel.test_cart_gto_high_angular_momentum import (
    _L7_EXPONENT,
    _L7_ZONES,
    _hydrogenic_cart_l7_ham,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("rust_on", [False], ids=("xla",))
def test_mcmc_local_energy_cart_l7_closed_form(rust_on):
    """Production MCMC e_L for a Cartesian x^7 hydrogenic orbital equals its closed form."""
    import os

    from jqmc.jqmc_mcmc import MCMC

    from tests.test_rs_kernel.conftest import assert_native_ran, assert_no_native_ran, native_ctx_spy

    ham = _hydrogenic_cart_l7_ham()
    previous = os.environ.get("JQMC_FLAG_RUST_ON_CPU")
    if rust_on:
        os.environ.pop("JQMC_FLAG_RUST_ON_CPU", None)
    else:
        os.environ["JQMC_FLAG_RUST_ON_CPU"] = "0"
    try:
        mcmc = MCMC(
            hamiltonian_data=ham,
            Dt=2.0,
            mcmc_seed=1,
            epsilon_AS=0.0,
            num_walkers=4,
            comput_position_deriv=False,
            comput_log_WF_param_deriv=False,
            comput_e_L_param_deriv=False,
        )
        with native_ctx_spy() as counts:
            mcmc.run(num_mcmc_steps=5)
    finally:
        if previous is None:
            os.environ.pop("JQMC_FLAG_RUST_ON_CPU", None)
        else:
            os.environ["JQMC_FLAG_RUST_ON_CPU"] = previous
    if rust_on:
        assert_native_ran(counts, "cart l=7 MCMC")
    else:
        assert_no_native_ran(counts, "cart l=7 MCMC")

    r = np.asarray(mcmc._MCMC__latest_r_up_carts, dtype=np.float64).reshape(4, 3)
    a = _L7_EXPONENT
    r2 = np.sum(r * r, axis=1)
    expected = -0.5 * (42.0 / r[:, 0] ** 2 + 4.0 * a * a * r2 - 34.0 * a) - 1.0 / np.sqrt(r2)
    got = np.asarray(mcmc.e_L, dtype=np.float64)[-1].reshape(4)
    atol, rtol = get_tolerance_min(_L7_ZONES)
    np.testing.assert_allclose(got, expected, atol=atol, rtol=rtol)
