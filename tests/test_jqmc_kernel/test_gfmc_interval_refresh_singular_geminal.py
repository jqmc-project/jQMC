"""GFMC per-hop inverse refresh at an exactly singular geminal (XLA).

After every hop of a GFMC projection interval the carried ``G^-1`` is screened
by its probe residual against the geminal the streaming determinant caches imply
and rebuilt from scratch when the residual exceeds the refresh threshold
(``jqmc_gfmc._interval_inverse_screen``). The rebuild must be the guarded seed
inverse of that geminal (``jqmc_mcmc._geminal_pinv_batched``: the equilibrated
LU inverse, replaced by the equilibrated SVD pseudo-inverse when the LU fails
its guard), so that an exactly singular geminal gets a finite inverse. Two
exactly singular configurations are built from the deterministic
well-conditioned start: two up electrons at the same position (two identical
rows of ``G``) and an up electron moved 1000 bohr out of the molecule (its
orbitals underflow, an exactly zero row). A stale carried inverse (zero) forces
the refresh. In the single-walker form the refreshed inverse must be finite and
equal the guarded seed inverse of the same geminal up to round-off; in the
production walker ``vmap`` form (walker-global decisions over the walker axis) a
batch of the singular walker and a regular walker carrying the exact inverse of
its own geminal must return the guarded seed inverse of the batched geminals for
the singular walker, equal up to round-off, and the regular walker's carried
inverse unchanged (bit for bit: it is selected, not recomputed).

The refresh and the reference are two different XLA programs (the refresh runs
the pseudo-inverse unbatched inside ``lax.cond``, the reference as a batch), so
XLA:CPU may choose a different dot kernel for the final product of the
pseudo-inverse (it does with ``--xla_cpu_multi_thread_eigen=false``), which
changes the summation order. Their agreement is therefore fp64 round-off, not
bit equality. An inverse has a pole in the determinant, so the two are compared
in the scale-free form of pole order 1: ``X s`` with ``s = 1 / X[p]``, ``p`` the
position of the largest ``|X|`` of the reference (each side takes its own ``X``
at that ``p``), judged normwise by the same-arithmetic reduction-order pair
``ATOL_REDUCTION_ORDER`` / ``RTOL_REDUCTION_ORDER``, and ``s`` itself compared
absolutely with ``ATOL_REDUCTION_ORDER`` (``s`` is on the scale of the ``G``
entries, which are O(1) here, and close to zero at an exactly singular ``G``).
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc._setting import ATOL_REDUCTION_ORDER, RTOL_REDUCTION_ORDER
from jqmc.determinant import _geminal_from_det_ratio_state, _init_det_ratio_streaming_state
from jqmc.jqmc_gfmc import _interval_inverse_screen
from jqmc.jqmc_mcmc import _geminal_pinv_batched
from tests._det_gradlap_chain_fixtures import build_case, start_configuration

pytestmark = [pytest.mark.with_chdir]

_CASES = ("sd_real_mol_open", "agp_real_mol_open")
_FAR_SHIFT = np.array([0.0, 0.0, 1.0e3])
_WALKER_AXIS = "walker"


@pytest.fixture
def _case_tmp(tmp_path_factory):
    return str(tmp_path_factory.mktemp("gfmc_refresh_singular"))


def _singular_configuration(ham, kind):
    r_up, r_dn = (np.array(r, dtype=np.float64) for r in start_configuration(ham))
    if kind == "coincident":
        r_up[1] = r_up[0]
    else:
        r_up[0] = r_up[0] + _FAR_SHIFT
    return jnp.asarray(r_up), jnp.asarray(r_dn)


def _assert_exactly_singular(G, kind, label):
    G = np.asarray(G)
    if kind == "coincident":
        assert np.array_equal(G[0], G[1]), f"{label}: rows 0 and 1 of G must be identical"
    else:
        assert not np.any(G[0]), f"{label}: row 0 of G must be exactly zero"


def _assert_inverse_equal_to_roundoff(inverse, reference, label):
    """Two inverses of one geminal agree to round-off in the scale-free form of pole order 1."""
    # Issue #1384: at W7 P5 this comparison becomes a production-vs-debug ledger
    # row (full precision, judged by the determinant-inverse zone entry, pole order 1).
    inverse, reference = np.asarray(inverse), np.asarray(reference)
    p = np.unravel_index(np.argmax(np.abs(reference)), reference.shape)
    s, s_reference = 1.0 / inverse[p], 1.0 / reference[p]
    scaled, scaled_reference = inverse * s, reference * s_reference
    error = np.max(np.abs(scaled - scaled_reference))
    bound = ATOL_REDUCTION_ORDER + RTOL_REDUCTION_ORDER * np.max(np.abs(scaled_reference))
    assert error <= bound, f"{label}: |X s - X_ref s_ref|_inf = {error:.3e} > {bound:.3e}"
    s_error = abs(s - s_reference)
    assert s_error <= ATOL_REDUCTION_ORDER, f"{label}: |s - s_ref| = {s_error:.3e} > {ATOL_REDUCTION_ORDER:.3e}"


@pytest.mark.light
@pytest.mark.parametrize("kind", ["coincident", "far"])
@pytest.mark.parametrize("case", _CASES)
def test_interval_refresh_at_singular_geminal_equals_guarded_seed_inverse(case, kind, _case_tmp):
    """Per-hop refresh at an exactly singular G: finite and equal to the guarded seed inverse up to round-off."""
    ham = build_case(case, _case_tmp)
    geminal = ham.wavefunction_data.geminal_data
    r_up, r_dn = _singular_configuration(ham, kind)
    label = f"{case} {kind}"

    state = _init_det_ratio_streaming_state(geminal, r_up, r_dn)
    G = _geminal_from_det_ratio_state(geminal, state)
    _assert_exactly_singular(G, kind, label)
    stale = jnp.zeros_like(G)

    refreshed_inverse, _, refreshed = _interval_inverse_screen(geminal, state, stale)
    assert bool(refreshed), f"{label}: a zero carried inverse must be refreshed"
    refreshed_inverse = np.asarray(refreshed_inverse)
    assert np.all(np.isfinite(refreshed_inverse)), f"{label}: the refreshed inverse is non-finite"
    _assert_inverse_equal_to_roundoff(refreshed_inverse, _geminal_pinv_batched(G[None])[0], label)

    # Production walker-vmap form: the singular walker next to a regular walker
    # carrying the exact inverse of its own geminal.
    r_up_regular, r_dn_regular = (jnp.asarray(r) for r in start_configuration(ham))
    state_regular = _init_det_ratio_streaming_state(geminal, r_up_regular, r_dn_regular)
    carried_regular = _geminal_pinv_batched(_geminal_from_det_ratio_state(geminal, state_regular)[None])[0]
    states = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), state, state_regular)
    carried = jnp.stack([stale, carried_regular])

    def screen(walker_state, walker_inverse):
        return _interval_inverse_screen(geminal, walker_state, walker_inverse, axis_name=_WALKER_AXIS)

    batch_inverse, _, batch_refreshed = jax.vmap(screen, axis_name=_WALKER_AXIS)(states, carried)
    assert np.asarray(batch_refreshed).tolist() == [True, False], f"{label}: refresh decisions of the batch"
    batch_inverse = np.asarray(batch_inverse)
    assert np.all(np.isfinite(batch_inverse)), f"{label}: the batch refresh is non-finite"
    batch_geminals = jax.vmap(_geminal_from_det_ratio_state, in_axes=(None, 0))(geminal, states)
    _assert_inverse_equal_to_roundoff(batch_inverse[0], _geminal_pinv_batched(batch_geminals)[0], f"{label}: singular walker")
    np.testing.assert_array_equal(batch_inverse[1], np.asarray(carried_regular), err_msg=f"{label}: regular walker")
