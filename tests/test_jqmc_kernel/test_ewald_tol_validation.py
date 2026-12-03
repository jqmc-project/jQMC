"""Ewald truncation tolerance domain: finite ``0 < ewald_tol <= exp(-1)`` (issue #1045).

The automatic Ewald setup pins ``r_real_cut = sqrt(-ln tol) / eta`` and
``g_max = 2 eta sqrt(-ln tol)``. A tolerance above ``exp(-1)`` (``-ln tol < 1``),
any ``tol >= 1`` and ``inf`` used to be replaced silently by ``exp(-1)``: ``jqmc-tool qe
--ewald-tol 1`` exited 0 and wrote a Hamiltonian whose Coulomb energy was off by more
than 1 Ha, while 0, negative and NaN were rejected.

Expected outcomes, from the documented contract:

* ``build_ewald_data`` (every API route: QE / TREXIO converters, ``Ewald_data.build``)
  and ``jqmc-tool qe --ewald-tol`` reject a value outside the interval with a
  ``ValueError`` naming ``ewald_tol`` and the rejected value; the CLI writes no
  Hamiltonian file.
* An accepted tolerance, including the boundary ``exp(-1)``, keeps the pinned
  cutoffs ``r_real_cut * eta = g_max / (2 eta) = sqrt(-ln tol)`` (closed form from
  ``math.log``), and at the default tolerance the ion-ion energy of the 8-ion NaCl
  cell equals the literature Madelung energy ``-4 alpha_M``.

The Ewald setup is fp64 numpy in both precision modes.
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

import math
import re

import numpy as np
import pytest
from click.testing import CliRunner

from jqmc import jqmc_tool
from jqmc._setting import (
    ATOL_BIT_EXACT,
    ATOL_EWALD_VS_EXTERNAL_REFERENCE,
    RTOL_EWALD_VS_EXTERNAL_REFERENCE,
    RTOL_PYTHON_FP64_LOOSE,
)
from jqmc.coulomb_potential import Coulomb_potential_data, build_ewald_data, compute_ewald_potential_ii
from jqmc.structure import Structure_data
from tests._test_data_cache import qe_example_files_root

#: NaCl rocksalt Madelung constant (literature; Borwein-Glasser-McPhedran).
ALPHA_M_NACL = 1.747564594633

_REJECTION = r"ewald_tol must be a finite real scalar with 0 < ewald_tol <= exp\(-1\)"
_INVALID_TOLS = {
    "half": 0.5,
    "one": 1.0,
    "inf": float("inf"),
    "nan": float("nan"),
    "zero": 0.0,
    "negative": -1.0,
}
_VALID_TOLS = {"default": 1.0e-10, "loose": 1.0e-3, "boundary": math.exp(-1.0)}
_NO_ELECTRONS = "the Ewald setup is a lattice / point-charge computation; no electron configuration enters"


def _nacl_cell():
    """8-ion NaCl-type cell, ``Z = +-1``, nearest-neighbour distance 1 Bohr: ``E_ii = -4 alpha_M``."""
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    structure = Structure_data.build(
        pbc_flag=True,
        positions=positions,
        vec_a=(2.0, 0.0, 0.0),
        vec_b=(0.0, 2.0, 0.0),
        vec_c=(0.0, 0.0, 2.0),
        atomic_numbers=(1, 1, 1, 1, -1, -1, -1, -1),
        element_symbols=("X",) * 8,
        atomic_labels=tuple(f"X{i}" for i in range(8)),
    )
    return structure, Coulomb_potential_data(structure_data=structure, ecp_flag=False)


def _assert_names_rejected_value(error, tol):
    assert repr(tol) in str(error), f"the error must name the rejected value {tol!r}: {error}"


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("tol_case", list(_INVALID_TOLS))
def test_build_ewald_data_rejects_tol_outside_supported_range(tol_case):
    """``build_ewald_data`` refuses a tolerance that is not finite with ``0 < tol <= exp(-1)``."""
    structure, coulomb = _nacl_cell()
    tol = _INVALID_TOLS[tol_case]
    with pytest.raises(ValueError, match=_REJECTION) as excinfo:
        build_ewald_data(structure, coulomb, tol=tol)
    _assert_names_rejected_value(excinfo.value, tol)


@pytest.mark.light
@pytest.mark.with_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("tol_case", list(_INVALID_TOLS))
def test_jqmc_tool_qe_rejects_ewald_tol_outside_supported_range(tmp_path, tol_case):
    """``jqmc-tool qe --ewald-tol`` with such a value fails with the same error and writes no Hamiltonian."""
    tol = _INVALID_TOLS[tol_case]
    qe_save = qe_example_files_root() / "Li_gamma" / "out" / "li.save"
    output = tmp_path / "hamiltonian.h5"
    result = CliRunner().invoke(jqmc_tool._cli, ["qe", str(qe_save), "-k", "pw", "--ewald-tol", repr(tol), "-o", str(output)])
    assert result.exit_code != 0, result.output
    assert isinstance(result.exception, ValueError), repr(result.exception)
    assert re.search(_REJECTION, str(result.exception)), str(result.exception)
    _assert_names_rejected_value(result.exception, tol)
    assert not output.exists(), "a rejected ewald_tol must not leave a Hamiltonian file"


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("tol_case", list(_VALID_TOLS))
def test_build_ewald_data_keeps_pinned_cutoffs_for_supported_tol(tol_case):
    """An accepted tolerance, up to ``exp(-1)``, yields ``r_real_cut * eta = g_max / (2 eta) = sqrt(-ln tol)``."""
    structure, coulomb = _nacl_cell()
    tol = _VALID_TOLS[tol_case]
    ewald_data = build_ewald_data(structure, coulomb, tol=tol)
    sqrt_log = math.sqrt(-math.log(tol))
    np.testing.assert_allclose(
        ewald_data.r_real_cut * ewald_data.eta, sqrt_log, rtol=RTOL_PYTHON_FP64_LOOSE, atol=ATOL_BIT_EXACT
    )
    np.testing.assert_allclose(
        ewald_data.g_max / (2.0 * ewald_data.eta), sqrt_log, rtol=RTOL_PYTHON_FP64_LOOSE, atol=ATOL_BIT_EXACT
    )
    if tol_case == "default":
        e_ii = float(compute_ewald_potential_ii(coulomb, ewald_data))
        np.testing.assert_allclose(
            e_ii, -4.0 * ALPHA_M_NACL, atol=ATOL_EWALD_VS_EXTERNAL_REFERENCE, rtol=RTOL_EWALD_VS_EXTERNAL_REFERENCE
        )
