"""XLA rows moved from ``tests/test_rs_kernel/test_jastrow_dtn.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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

from jqmc._precision import get_dtype_np
import jqmc.jastrow_factor as jastrow_factor_module
import jax
import jax.numpy as jnp
import numpy as np
from tests.test_rs_kernel.test_jastrow_dtn import (  # noqa: F401
    _DTN_ARITHMETIC_PRIMITIVES,
    _DTN_ENTRY_ZONES,
    _dtn_entry_inputs,
    _jaxpr_float_dtypes,
    _xla_dtn_entry,
)

import pytest

pytestmark = pytest.mark.with_chdir


class TestDTNZoneDtypeConformance:
    """Each XLA DTN kernel entry point computes in its zone's declared dtype.

    Backend parity cannot see a kernel computing in another dtype (the two agree to
    fp32 accuracy), so the dtype is asserted directly by the dtype of the kernel's
    arithmetic primitives and of its result.
    """

    @pytest.mark.light
    @pytest.mark.parametrize("entry", sorted(_DTN_ENTRY_ZONES))
    @pytest.mark.parametrize("geometry", ["molecular", "periodic"])
    @pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
    def test_dtn_entry_computes_in_declared_zone_dtype(self, geometry, entry):
        """XLA arithmetic and XLA result use ``get_dtype_np(zone)``."""
        declared = str(np.dtype(get_dtype_np(_DTN_ENTRY_ZONES[entry])))
        data, r_up, r_dn, new = _dtn_entry_inputs(geometry)
        fn = _xla_dtn_entry(entry, data)
        args = (jnp.asarray(r_up), jnp.asarray(r_dn), jnp.asarray(new))

        xla_arithmetic = _jaxpr_float_dtypes(jax.make_jaxpr(fn)(*args), _DTN_ARITHMETIC_PRIMITIVES)
        assert xla_arithmetic == {declared}, (geometry, entry, "xla-arithmetic", xla_arithmetic, declared)
        xla_results = {str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(fn(*args))}
        assert xla_results == {declared}, (geometry, entry, "xla-result", xla_results, declared)
        jax.clear_caches()

    @pytest.mark.light
    @pytest.mark.parametrize("entry", ["value", "grad_lap"])
    @pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
    def test_dtype_verdict_rejects_xla_forced_to_the_other_dtype(self, monkeypatch, entry):
        """Negative control: the XLA kernel traced with the opposite zone dtype fails the verdict."""
        self.test_dtn_entry_computes_in_declared_zone_dtype("molecular", entry)
        zone = _DTN_ENTRY_ZONES[entry]
        other = jnp.float64 if np.dtype(get_dtype_np(zone)) == np.float32 else jnp.float32
        real_get_dtype_jnp = jastrow_factor_module.get_dtype_jnp
        monkeypatch.setattr(
            jastrow_factor_module,
            "get_dtype_jnp",
            lambda name: other if name == zone else real_get_dtype_jnp(name),
        )
        jax.clear_caches()
        try:
            with pytest.raises(AssertionError, match="xla-arithmetic"):
                self.test_dtn_entry_computes_in_declared_zone_dtype("molecular", entry)
        finally:
            jax.clear_caches()
