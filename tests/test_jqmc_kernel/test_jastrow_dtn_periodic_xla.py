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

from __future__ import annotations


from jqmc._precision import get_tolerance
from jqmc.jastrow_factor import compute_grads_and_laplacian_Jastrow_DTN
from tests.conftest import make_pbc_structure
from tests.test_jqmc_kernel.test_jastrow_dtn import _build_dtn
import jqmc_rs
import numpy as np
import pytest

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("backend", ["xla"])
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="fixed near-coincidence coordinates and their lattice images",
)
def test_periodic_dtn_grad_lap_preserves_close_displacements_in_lattice_images(backend):
    """The same short e-e and e-N displacements survive in different lattice images."""
    cell = np.diag([8.0, 8.0, 8.0])
    structure = make_pbc_structure(
        cell,
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        atomic_numbers=(1, 1),
        element_symbols=("H", "H"),
        atomic_labels=("H1", "H2"),
    )
    data = _build_dtn(structure, preset="u_chi_f", seed=7)
    separation = 2.0**-24
    r_up = np.array([[separation, 0.0, 0.0]])
    r_dn = np.array([[0.0, separation, 0.0]])
    evaluate = {
        "xla": compute_grads_and_laplacian_Jastrow_DTN,
        "rust": jqmc_rs.compute_grads_and_laplacian_dtn,
    }[backend]
    canonical = evaluate(data, r_up, r_dn)
    translated = evaluate(data, r_up + cell[0], r_dn - cell[1])
    atol, rtol = get_tolerance("jastrow_grad_lap", "strict")
    for actual, reference in zip(translated, canonical, strict=True):
        assert np.all(np.isfinite(reference)) and np.any(np.asarray(reference) != 0)
        np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol)
