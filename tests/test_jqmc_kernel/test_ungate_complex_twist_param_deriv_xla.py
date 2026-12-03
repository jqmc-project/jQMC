"""XLA rows moved from ``tests/test_rs_kernel/test_ungate_complex_twist_param_deriv.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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
from tests.test_rs_kernel._rs_fixtures import rs_ham
import numpy as np
import pytest
from tests.test_rs_kernel.test_ungate_complex_twist_param_deriv import (
    _OK_ZONES,
    _config,
    _ginv,
    _xla_c_block,
)

pytestmark = [pytest.mark.with_chdir]


@pytest.mark.heavy
def test_ungate_c1_reference_is_trustworthy():
    """Ungate c1 reference is trustworthy."""
    ham = rs_ham("twist_sphepgto_jnone")
    ru, rd = _config(ham)
    ginv = _ginv(ham, ru, rd)
    ana = _xla_c_block(ham, ru, rd, {"opt_geminal": True}, "ln_Psi", "mo_coefficients_up", ginv, use_auto=False)
    auto = _xla_c_block(ham, ru, rd, {"opt_geminal": True}, "ln_Psi", "mo_coefficients_up", ginv, use_auto=True)
    atol, rtol = get_tolerance_min(_OK_ZONES, level="strict")
    np.testing.assert_allclose(ana, auto, atol=atol, rtol=rtol, err_msg="assemble O_k != _auto O_k (oracle broken)")
