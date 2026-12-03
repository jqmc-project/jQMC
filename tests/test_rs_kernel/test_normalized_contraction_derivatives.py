"""Radial-parameter derivatives of unit-norm contracted AOs: analytic, native and automatic differentiation agree.

The contraction normalization is evaluated from the stored coefficients, so a
stored contraction of any norm and direction is valid. The fixture rescales and
tilts every contraction (normalization factor far from 1) and adds a
contracted J3 basis; at fixed configurations the analytic (JAX) and native
(Rust) derivative routes must equal automatic differentiation through the AO
kernels, for ln|Psi| and for the local energy, geminal and J3 bases alike.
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

from jqmc._precision import get_tolerance_xla_rust_consistency
from jqmc.derivatives import compute_grad_e_L, compute_grad_ln_Psi
from jqmc.derivatives.bridge import _MASK_DEFAULTS, _reduce_c_param_grads
from jqmc.jastrow_factor import Jastrow_three_body_data
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_ungate_basis_opt_param_deriv import _batch, _native

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]

_ZONES = ("ao_eval", "mo_eval", "det_eval", "jastrow_eval")


def _tilted(leaf, rng):
    """The leaf with every contraction rescaled by a factor in [0.4, 2.5] and tilted in direction."""
    rad = leaf.radial
    c = np.array(rad.coefficients, dtype=np.float64)
    sh = np.asarray(rad.shell_prim_to_shell)
    for shell in range(rad.num_shell):
        idx = np.flatnonzero(sh == shell)
        c[idx] = rng.uniform(0.4, 2.5) * (c[idx] + 0.15 * np.abs(c[idx]).max() * rng.normal(size=idx.size))
    return leaf.replace(radial=rad.replace(coefficients=c))


def _hamiltonian():
    ham = rs_ham("mol_cart_sd_j12")
    rng = np.random.default_rng(1218)
    wf = ham.wavefunction_data
    gem = wf.geminal_data
    aos = _tilted(gem.orb_data_up_spin.aos_data, rng)
    gem = gem.replace(
        orb_data_up_spin=gem.orb_data_up_spin.replace(aos_data=aos),
        orb_data_dn_spin=gem.orb_data_dn_spin.replace(aos_data=aos),
    )
    j3_aos = _tilted(aos, rng)
    j3 = Jastrow_three_body_data.init_jastrow_three_body_data(j3_aos, random_init=True, random_scale=0.05, seed=3)
    jastrow = wf.jastrow_data.replace(jastrow_three_body_data=j3)
    factors = aos.radial.normalization_factors()
    assert np.max(np.abs(factors - 1.0)) > 0.3
    return ham.replace(wavefunction_data=wf.replace(geminal_data=gem, jastrow_data=jastrow))


def _flags():
    flags = dict(_MASK_DEFAULTS)
    flags.update(
        opt_lambda_basis_exp=True,
        opt_lambda_basis_coeff=True,
        opt_J3_basis_exp=True,
        opt_J3_basis_coeff=True,
    )
    return flags


def _routes(ham, quantity, analytic):
    ru_b, rd_b = _batch(ham, nw=2, seed=5)
    flags = _flags()
    per = []
    for ru, rd in zip(ru_b, rd_b, strict=True):
        if quantity == "ln_Psi":
            per.append(compute_grad_ln_Psi(ham, jnp.asarray(ru), jnp.asarray(rd), flags, analytic=analytic)["c"])
        else:
            per.append(compute_grad_e_L(ham, jnp.asarray(ru), jnp.asarray(rd), np.eye(3), flags, analytic=analytic)["c"])
    batched = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *per)
    return _reduce_c_param_grads(ham.wavefunction_data, batched, len(ru_b), flags), (ru_b, rd_b)


@pytest.mark.light
@pytest.mark.parametrize("quantity", ["ln_Psi", "e_L"])
def test_radial_derivatives_of_unnormalized_contractions_match_autodiff(quantity):
    """Analytic JAX and native Rust radial derivatives equal automatic differentiation."""
    ham = _hamiltonian()
    reference, (ru_b, rd_b) = _routes(ham, quantity, analytic=False)
    analytic, _ = _routes(ham, quantity, analytic=True)
    native = _native(ham, ru_b, rd_b, _flags(), quantity)
    names = sorted(name for name in reference if "basis" in name)
    blocks = {"lambda_basis_exp", "lambda_basis_coeff", "j3_basis_exp", "j3_basis_coeff"}
    assert set(names) == blocks
    live = {name for name in names if np.any(np.abs(np.asarray(reference[name])) > 1e-8)}
    assert live == blocks
    atol, rtol = get_tolerance_xla_rust_consistency(_ZONES, level="medium")
    for name in names:
        expected = np.asarray(reference[name])
        np.testing.assert_allclose(np.asarray(analytic[name]), expected, atol=atol, rtol=rtol, err_msg=f"analytic {name}")
        np.testing.assert_allclose(np.asarray(native[name]), expected, atol=atol, rtol=rtol, err_msg=f"native {name}")
