"""XLA rows moved from ``tests/test_rs_kernel/test_complex_ecp_mesh_jastrow_ratio_zone.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""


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


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._precision import get_tolerance_min, is_mixed_precision_enabled
from jqmc._setting import Nv_default
from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors_holomorphic
from tests._precision_fidelity import mixed_vs_full
from tests.test_rs_kernel import test_batch_mesh_per_walker as per_walker
from tests.test_rs_kernel._native_precision_fidelity import full_source_hamiltonian_factory
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_complex_ecp_mesh_jastrow_ratio_zone import _PATTERN, _ZONES_REFERENCE, _case

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]


def _reference_energies(ham):
    """XLA's holomorphic ECP sum of the fixture's walkers and rotations."""
    nw = per_walker._NW
    r_up, r_dn, rts, _ = _case(ham)
    natom = np.asarray(ham.structure_data.positions).shape[0]
    xla = [
        complex(
            compute_ecp_non_local_parts_nearest_neighbors_holomorphic(
                ham.coulomb_potential_data,
                ham.wavefunction_data,
                jnp.asarray(r_up[w]),
                jnp.asarray(r_dn[w]),
                jnp.asarray(rts[w]),
                NN=natom,
                Nv=Nv_default,
                flag_determinant_only=False,
            )[3]
        )
        for w in range(nw)
    ]
    return {"r_up": r_up, "r_dn": r_dn, "xla_vnl": np.asarray(xla)}


@pytest.mark.light
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
@pytest.mark.parametrize("backend", ["xla"])
def test_twist_ecp_reference_routes_match_full_precision_rebuild(backend):
    """Mixed twist XLA reference ECP energy equals the full rebuild.

    The fixture, walkers and rotations of the native reference-route test. In mixed the
    actual values come from a Hamiltonian loaded from the serialized full input under the
    mixed policy and the reference from an independently loaded full Hamiltonian; in full
    both come from the same case (a consistency check). XLA: the holomorphic
    nearest-neighbour ECP sum at the strict float64 budget of the zones it reads. Values
    must be finite and live.
    """
    factory = full_source_hamiltonian_factory(lambda: rs_ham(_PATTERN))
    if is_mixed_precision_enabled():
        result, full = mixed_vs_full(
            factory,
            _reference_energies,
        )
    else:
        result = full = _reference_energies(factory())
    np.testing.assert_array_equal(result["r_up"], full["r_up"])
    np.testing.assert_array_equal(result["r_dn"], full["r_dn"])
    atol, rtol = get_tolerance_min(_ZONES_REFERENCE, "strict")
    keys = ("xla_vnl",)
    for key in keys:
        got, ref = np.asarray(result[key]), np.asarray(full[key])
        assert got.shape == ref.shape == (per_walker._NW,)
        assert np.all(np.isfinite(got)) and np.all(np.isfinite(ref)), f"{key}: non-finite"
        assert np.max(np.abs(ref)) > 1.0, f"{key}: inactive"
        for part, f in (("Re", np.real), ("Im", np.imag)):
            np.testing.assert_allclose(f(got), f(ref), atol=atol, rtol=rtol, err_msg=f"{backend} {key} ({part})")
