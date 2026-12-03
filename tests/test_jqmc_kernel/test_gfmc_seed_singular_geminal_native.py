"""Native GFMC interval seed at an exactly singular geminal.

The native GFMC interval (real geminal) builds its determinant base and carried
``G^-1`` with one seed function, which the in-interval refresh re-runs at the
post-hop positions.
At an exactly singular geminal that inverse must be the guarded seed inverse
(the equilibrated LU inverse, replaced by the equilibrated SVD pseudo-inverse
when the LU fails its guard), so every value derived from it stays finite. Two
exactly singular configurations are built from the deterministic well-conditioned
start: two up electrons at the same position (two identical rows of ``G``) and an
up electron moved 1000 bohr out of the molecule (its orbitals underflow, an
exactly zero row). The production seed is observed through the carried
determinant gradients and Laplacians of the probe chain at hop 0. They must be
finite and equal the same contraction formed with the guarded inverse
(``determinant::geminal_inverse_guarded``, run through the production
carried-inverse refresh at threshold 0) of the native geminal at the same
positions, contracted by the XLA ``compute_grads_and_laplacian_ln_Det_fast``.
The pseudo-inverse of an exactly singular geminal keeps a round-off direction
(its smallest singular value is of order eps), so the values are compared only
against the guarded inverse of the identical native geminal; they are not exact
derivatives and are not compared with another backend.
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

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import jqmc_rs
from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.determinant import compute_grads_and_laplacian_ln_Det_fast
from tests._det_gradlap_chain_fixtures import build_case, start_configuration

pytestmark = [pytest.mark.with_chdir]

_ZONES_LNDET = ("ao_eval", "ao_grad_lap", "det_grad_lap")
_NAMES = ("grad_up", "grad_dn", "lap_up", "lap_dn")
_CASES = ("sd_real_mol_open", "agp_real_mol_open")
_FAR_SHIFT = np.array([0.0, 0.0, 1.0e3])


@pytest.fixture
def _case_tmp(tmp_path_factory):
    return str(tmp_path_factory.mktemp("gfmc_seed_singular"))


def _singular_configuration(ham, kind):
    r_up, r_dn = (np.array(r, dtype=np.float64) for r in start_configuration(ham))
    if kind == "coincident":
        r_up[1] = r_up[0]
    else:
        r_up[0] = r_up[0] + _FAR_SHIFT
    return np.ascontiguousarray(r_up), np.ascontiguousarray(r_dn)


def _guarded_inverse(G):
    refreshed, inverse = jqmc_rs._refresh_running_inverse_if_needed(np.ascontiguousarray(G), np.zeros_like(G), 0.0)
    assert refreshed
    return np.asarray(inverse)


@pytest.mark.light
@pytest.mark.skip_mixed_precision(
    reason=(
        "the pseudo-inverse of an exactly singular geminal amplifies the fp32 ao_eval rounding of the native "
        "seed geminal to O(1), which the fp64 reference geminal does not carry"
    ),
    alternative_guarantee_ref="IMPL-MCMC-NATIVE-REFRESH-SINGULAR-PINV-001",
)
@pytest.mark.parametrize("kind", ["coincident", "far"])
@pytest.mark.parametrize("case", _CASES)
def test_native_gfmc_seed_at_singular_geminal_takes_guarded_inverse(case, kind, _case_tmp):
    """Native GFMC seed at an exactly singular G: finite det grad/lap equal to the guarded inverse's."""
    ham = build_case(case, _case_tmp)
    geminal = ham.wavefunction_data.geminal_data
    r_up, r_dn = _singular_configuration(ham, kind)

    G = np.asarray(jqmc_rs.compute_geminal_all_elements(geminal, r_up, r_dn))
    if kind == "coincident":
        assert np.array_equal(G[0], G[1]), f"{case}: rows 0 and 1 of G must be identical"
    else:
        assert not np.any(G[0]), f"{case}: row 0 of G must be exactly zero"

    ctx = jqmc_rs.build_obs_ctx(
        geminal,
        ham.wavefunction_data.jastrow_data,
        ham.coulomb_potential_data,
        False,
        False,
        False,
        want_force=False,
        want_gfmc=True,
    )
    rows = ctx.debug_det_grad_lap_chain(r_up, r_dn, [], [], np.zeros((0, 3), dtype=np.float64), [0])
    assert [int(row["hop"]) for row in rows] == [0]

    reference = compute_grads_and_laplacian_ln_Det_fast(
        geminal, jnp.asarray(r_up), jnp.asarray(r_dn), jnp.asarray(_guarded_inverse(G))
    )
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES_LNDET, level="strict")
    for name, got, ref in zip(_NAMES, rows[0]["carried"], reference):
        got = np.asarray(got)
        ref = np.asarray(ref)
        label = f"{case} {kind}: {name} of the native seed vs the guarded inverse"
        assert got.shape == ref.shape, label
        assert np.all(np.isfinite(got)), f"{label}: the native seed is non-finite"
        assert np.all(np.isfinite(ref)), f"{label}: the reference is non-finite"
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol, err_msg=label)
