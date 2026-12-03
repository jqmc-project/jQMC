"""MPC cutoff domain: ``mpc_cutoff`` must be a positive finite real scalar (issue #802).

``mpc_cutoff`` keeps the reciprocal vectors with ``G^2/2 <= mpc_cutoff``.
A cutoff of 0 keeps only ``G = 0``, i.e. none of the ``G != 0`` long-range
model correction, and once shifted dE_MPC of the periodic H2 cell by about
78 mHa without any error. Negative and non-finite values failed only with
unrelated conversion errors from inside the grid resolver, or, with an
explicit grid, silently returned the bare minimum-image sum.

The expected outcome is the documented contract itself (the same one
``jqmc_tool``'s MPC extrapolation applies to stored cutoffs): every public
route that takes the cutoff -- ``build_mpc_data``, the MCMC / GFMC_t / GFMC_n
constructors with ``mpc=True`` and the ``[coulomb]`` TOML section of the CLI --
raises ``ValueError`` naming ``mpc_cutoff`` and the rejected value, and the
CLI writes no restart checkpoint.

A positive cutoff below the first non-zero reciprocal shell,
``0.5 * |G_min|^2``, keeps only ``G = 0`` exactly as a zero cutoff does
(issue #1044: dE_MPC of the same H2 cell came out about 74 percent off with
exit 0). The same routes reject it with a ``ValueError`` that names the cutoff
and the first-shell value; a cutoff just above the first shell is accepted.
The reference first-shell value is the closed form ``2 pi / L`` of the cubic
cell, computed here from the lattice vectors, independent of production's
reciprocal-lattice search.

A cutoff equal to the first shell is accepted and keeps it (issue #1062: on
a non-round orthorhombic and a skewed cell the validator accepted it while the
FFT-grid mask, one ulp away, kept only ``G = 0``). On such cells the table built
at the first shell -- the closed form ``2 pi / max_d |a_d|`` of the orthorhombic
cell, or an exhaustive integer enumeration of the skewed cell's reciprocal
lattice with a proven search box -- equals the table built just above it, below
the second shell, and so does the table built at the minimum the rejection of a
just-below cutoff states.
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

import copy
import itertools
import logging
import re
import sys
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import toml

from jqmc import _output_json, jqmc_cli
from jqmc._precision import is_mixed_precision_enabled
from jqmc._setting import (
    ATOL_BIT_EXACT,
    GFMC_MIN_BIN_BLOCKS,
    GFMC_MIN_COLLECT_STEPS,
    GFMC_MIN_STEPS,
    GFMC_MIN_WARMUP_STEPS,
    RTOL_BIT_EXACT,
    RTOL_PYTHON_FP64_LOOSE,
)
from jqmc.atomic_orbital import AOs_plane_wave_complex_data
from jqmc.determinant import SD_data
from jqmc.jqmc_gfmc import GFMC_n, GFMC_t
from jqmc.jqmc_mcmc import MCMC
from jqmc.molecular_orbital import MOs_data
from jqmc.mpc import build_mpc_data
from tests.test_jqmc_kernel._noncubic_oracles import build_structure
from tests.test_jqmc_kernel._printed_output import assert_run_output, capture_printed

jax.config.update("jax_enable_x64", True)

_REJECTION = r"mpc_cutoff must be a positive finite real scalar"
_INVALID_CUTOFFS = {"zero": 0.0, "negative": -1.0, "nan": float("nan"), "inf": float("inf")}
_FIRST_SHELL_REJECTION = r"is below the first non-zero reciprocal shell of this cell"
#: Positive cutoffs below the first shell, as fractions of ``0.5 * |G_min|^2``:
#: just below it, and the issue's tiny value regime.
_SUB_FIRST_SHELL_FRACTIONS = {"just_below": 0.99, "tiny": 1.0e-5}
#: A cutoff just above the first shell, which keeps that shell and must be accepted.
_ABOVE_FIRST_SHELL_FRACTION = 1.01
_EXPLICIT_GRID = (8, 8, 8)
#: Issue #1062 cells on which the validator accepted a cutoff equal to the first
#: shell while the FFT-grid mask, one ulp above it, kept only ``G = 0``: a
#: non-round orthorhombic cell and a skewed one (lattice vectors as rows, Bohr).
_AT_SHELL_CELLS = {
    "orthorhombic": np.diag([10.265, 12.229, 15.183]),
    "skewed": np.array([[8.752, -0.999, 1.868], [-2.474, 13.092, 1.485], [-0.16, -0.985, 9.771]]),
}
#: Cutoff cases at the first shell: the first-shell value itself, and the minimum
#: stated by the rejection of a just-below cutoff.
_AT_SHELL_CUTOFF_CASES = ("at_shell", "stated_minimum")
#: Relative offset of the comparison cutoff above the first shell; it stays below
#: the second shell on both cells (asserted), so the retained set is the same.
_JUST_ABOVE_SHELL_OFFSET = 1.0e-9
_AT_SHELL_EXPLICIT_GRID = (16, 16, 16)
#: Plane-wave density of the at-shell fixture: one MO doubly occupied (as in
#: test_mpc_independent_reference.py) over the modes 0, a first-shell vector
#: ``n_min`` and ``(1, 0, 0)`` (integer reciprocal-lattice coordinates), so the
#: density has a non-zero Fourier component on the first shell.
_AT_SHELL_EXTRA_PW_MODE = np.array([1, 0, 0])
_AT_SHELL_MO_COEFFICIENTS = np.array([[1.0, 0.5, 0.5]], dtype=np.complex128)
_NO_ELECTRONS = "the cutoff is rejected before any electron configuration is generated"

_CLI_JOB_VALUES = {
    "mcmc": {
        "num_mcmc_steps": 12,
        "num_mcmc_per_measurement": 2,
        "num_mcmc_warmup_steps": 2,
        "num_mcmc_bin_blocks": 2,
    },
    "lrdmc-bra": {
        "num_mcmc_steps": GFMC_MIN_STEPS,
        "num_mcmc_per_measurement": 2,
        "alat": 0.30,
        "num_gfmc_warmup_steps": GFMC_MIN_WARMUP_STEPS,
        "num_gfmc_bin_blocks": GFMC_MIN_BIN_BLOCKS,
        "num_gfmc_collect_steps": GFMC_MIN_COLLECT_STEPS,
    },
    "lrdmc-tau": {
        "num_mcmc_steps": GFMC_MIN_STEPS,
        "tau": 0.05,
        "alat": 0.30,
        "num_gfmc_warmup_steps": GFMC_MIN_WARMUP_STEPS,
        "num_gfmc_bin_blocks": GFMC_MIN_BIN_BLOCKS,
        "num_gfmc_collect_steps": GFMC_MIN_COLLECT_STEPS,
    },
}


@pytest.fixture(scope="module")
def h2_pbc_hamiltonian():
    """Periodic all-electron H2 cell (the issue's reproducer), no Jastrow."""
    from tests.test_jqmc_kernel._generated_matrix_base import _build_ham_for_cell

    return _build_ham_for_cell("H2_pbc_ae_cart.h5", False, None, "SD")


@pytest.fixture(scope="module")
def h2_pbc_hamiltonian_h5(h2_pbc_hamiltonian, tmp_path_factory):
    """The same Hamiltonian written with the production writer, for the CLI."""
    path = tmp_path_factory.mktemp("mpc_cutoff_ham") / "hamiltonian.h5"
    h2_pbc_hamiltonian.save_to_hdf5(str(path))
    return path


def _assert_names_rejected_value(excinfo, cutoff):
    assert repr(cutoff) in str(excinfo.value), f"the error must name the rejected value {cutoff!r}: {excinfo.value}"


def _reference_first_shell_cutoff_ha(hamiltonian):
    """``0.5 * |G_min|^2`` (Ha) of an orthogonal cell in closed form: ``G_min = 2 pi / max_d |a_d|``."""
    cell = np.asarray(hamiltonian.structure_data.cell, dtype=np.float64)
    gram = cell @ cell.T
    assert np.count_nonzero(gram - np.diag(np.diag(gram))) == 0, "the closed form below needs an orthogonal cell"
    g_min = 2.0 * np.pi / float(np.max(np.linalg.norm(cell, axis=1)))
    return 0.5 * g_min**2


def _assert_states_first_shell(excinfo, cutoff, first_shell_ha):
    """The first-shell error names the rejected cutoff and the minimum, equal to the closed-form reference."""
    _assert_names_rejected_value(excinfo, cutoff)
    match = re.search(r"0\.5 \* \|G_min\|\^2 = ([0-9.eE+-]+) Ha", str(excinfo.value))
    assert match is not None, f"the error must state the first-shell cutoff: {excinfo.value}"
    np.testing.assert_allclose(float(match.group(1)), first_shell_ha, rtol=RTOL_PYTHON_FP64_LOOSE, atol=ATOL_BIT_EXACT)


def _cli_payload(hamiltonian_h5, restart_chk, job_type, cutoff):
    return {
        "control": {
            "job_type": job_type,
            "mcmc_seed": 13,
            "number_of_walkers": 1,
            "hamiltonian_h5": str(hamiltonian_h5),
            "restart": False,
            "restart_chk": str(restart_chk),
            "verbosity": "low",
        },
        "precision": {"mode": "mixed" if is_mixed_precision_enabled() else "full"},
        job_type: dict(_CLI_JOB_VALUES[job_type]),
        "coulomb": {"mpc": True, "mpc_cutoff": cutoff},
    }


def _run_cli(input_file, monkeypatch):
    """Run ``jqmc <input_file>`` in-process; restore the jqmc logger afterwards."""
    logger = logging.getLogger("jqmc")
    handlers, level = list(logger.handlers), logger.level
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["jqmc", str(input_file)])
            patch.setattr(jqmc_cli, "cli_parameters", copy.deepcopy(jqmc_cli.cli_parameters))
            jqmc_cli._cli()
    finally:
        for handler in logger.handlers:
            if handler not in handlers and isinstance(handler, logging.FileHandler):
                handler.close()
        logger.handlers, logger.level = handlers, level


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("grid_kind", ["auto", "explicit"])
@pytest.mark.parametrize("cutoff_case", list(_INVALID_CUTOFFS))
def test_build_mpc_data_rejects_non_positive_or_non_finite_cutoff(h2_pbc_hamiltonian, cutoff_case, grid_kind):
    """``build_mpc_data`` refuses a cutoff outside ``(0, inf)``, with or without an explicit grid."""
    cutoff = _INVALID_CUTOFFS[cutoff_case]
    grid = "auto" if grid_kind == "auto" else _EXPLICIT_GRID
    with pytest.raises(ValueError, match=_REJECTION) as excinfo:
        build_mpc_data(h2_pbc_hamiltonian, cutoff_ha=cutoff, grid=grid)
    _assert_names_rejected_value(excinfo, cutoff)


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("driver", ["mcmc", "gfmc_t", "gfmc_n"])
@pytest.mark.parametrize("cutoff_case", list(_INVALID_CUTOFFS))
def test_mpc_samplers_reject_non_positive_or_non_finite_cutoff(h2_pbc_hamiltonian, cutoff_case, driver):
    """MCMC, GFMC_t and GFMC_n with ``mpc=True`` refuse the cutoff at construction, before sampling."""
    cutoff = _INVALID_CUTOFFS[cutoff_case]
    with pytest.raises(ValueError, match=_REJECTION) as excinfo:
        if driver == "mcmc":
            MCMC(hamiltonian_data=h2_pbc_hamiltonian, mcmc_seed=1, num_walkers=1, mpc=True, mpc_cutoff=cutoff)
        elif driver == "gfmc_t":
            GFMC_t(hamiltonian_data=h2_pbc_hamiltonian, num_walkers=1, mcmc_seed=1, alat=0.30, mpc=True, mpc_cutoff=cutoff)
        else:
            GFMC_n(
                hamiltonian_data=h2_pbc_hamiltonian,
                num_walkers=1,
                mcmc_seed=1,
                alat=0.30,
                num_mcmc_per_measurement=16,
                mpc=True,
                mpc_cutoff=cutoff,
            )
    _assert_names_rejected_value(excinfo, cutoff)


@pytest.mark.light
@pytest.mark.with_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
@pytest.mark.parametrize("cutoff_case", list(_INVALID_CUTOFFS))
def test_cli_rejects_non_positive_or_non_finite_mpc_cutoff(h2_pbc_hamiltonian_h5, tmp_path, monkeypatch, cutoff_case, job_type):
    """A ``[coulomb] mpc = true`` TOML with such a cutoff fails and writes no restart checkpoint."""
    cutoff = _INVALID_CUTOFFS[cutoff_case]
    restart_chk = tmp_path / "restart.h5"
    payload = {
        "control": {
            "job_type": job_type,
            "mcmc_seed": 13,
            "number_of_walkers": 1,
            "hamiltonian_h5": str(h2_pbc_hamiltonian_h5),
            "restart": False,
            "restart_chk": str(restart_chk),
            "verbosity": "low",
        },
        "precision": {"mode": "mixed" if is_mixed_precision_enabled() else "full"},
        job_type: dict(_CLI_JOB_VALUES[job_type]),
        "coulomb": {"mpc": True, "mpc_cutoff": cutoff},
    }
    input_file = tmp_path / "input.toml"
    input_file.write_text(toml.dumps(payload), encoding="utf-8")
    logger = logging.getLogger("jqmc")
    handlers, level = list(logger.handlers), logger.level
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["jqmc", str(input_file)])
            patch.setattr(jqmc_cli, "cli_parameters", copy.deepcopy(jqmc_cli.cli_parameters))
            with pytest.raises(ValueError, match=_REJECTION) as excinfo:
                jqmc_cli._cli()
    finally:
        for handler in logger.handlers:
            if handler not in handlers and isinstance(handler, logging.FileHandler):
                handler.close()
        logger.handlers, logger.level = handlers, level
    _assert_names_rejected_value(excinfo, cutoff)
    assert not restart_chk.exists(), "a rejected mpc_cutoff must not leave a restart checkpoint"


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("grid_kind", ["auto", "explicit"])
@pytest.mark.parametrize("cutoff_case", list(_SUB_FIRST_SHELL_FRACTIONS))
def test_build_mpc_data_rejects_cutoff_below_first_reciprocal_shell(h2_pbc_hamiltonian, cutoff_case, grid_kind):
    """``build_mpc_data`` refuses ``0 < cutoff < 0.5 |G_min|^2`` (only G = 0 kept) and states the first-shell value."""
    first_shell_ha = _reference_first_shell_cutoff_ha(h2_pbc_hamiltonian)
    cutoff = _SUB_FIRST_SHELL_FRACTIONS[cutoff_case] * first_shell_ha
    grid = "auto" if grid_kind == "auto" else _EXPLICIT_GRID
    with pytest.raises(ValueError, match=_FIRST_SHELL_REJECTION) as excinfo:
        build_mpc_data(h2_pbc_hamiltonian, cutoff_ha=cutoff, grid=grid)
    _assert_states_first_shell(excinfo, cutoff, first_shell_ha)


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(
    mode="not-required", reason="the MPC tables are built from the trial density on a grid; no electron configuration"
)
def test_build_mpc_data_accepts_cutoff_just_above_first_reciprocal_shell(h2_pbc_hamiltonian):
    """A cutoff just above ``0.5 |G_min|^2`` keeps the first shell and builds tables at that cutoff."""
    first_shell_ha = _reference_first_shell_cutoff_ha(h2_pbc_hamiltonian)
    cutoff = _ABOVE_FIRST_SHELL_FRACTION * first_shell_ha
    mpc_data = build_mpc_data(h2_pbc_hamiltonian, cutoff_ha=cutoff, grid=_EXPLICIT_GRID)
    assert mpc_data.cutoff_ha == cutoff
    assert np.all(np.isfinite(np.asarray(mpc_data.v_lr_grid)))


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("driver", ["mcmc", "gfmc_t", "gfmc_n"])
def test_mpc_samplers_reject_cutoff_below_first_reciprocal_shell(h2_pbc_hamiltonian, driver):
    """MCMC, GFMC_t and GFMC_n with ``mpc=True`` refuse a sub-first-shell cutoff at construction."""
    first_shell_ha = _reference_first_shell_cutoff_ha(h2_pbc_hamiltonian)
    cutoff = _SUB_FIRST_SHELL_FRACTIONS["just_below"] * first_shell_ha
    with pytest.raises(ValueError, match=_FIRST_SHELL_REJECTION) as excinfo:
        if driver == "mcmc":
            MCMC(hamiltonian_data=h2_pbc_hamiltonian, mcmc_seed=1, num_walkers=1, mpc=True, mpc_cutoff=cutoff)
        elif driver == "gfmc_t":
            GFMC_t(hamiltonian_data=h2_pbc_hamiltonian, num_walkers=1, mcmc_seed=1, alat=0.30, mpc=True, mpc_cutoff=cutoff)
        else:
            GFMC_n(
                hamiltonian_data=h2_pbc_hamiltonian,
                num_walkers=1,
                mcmc_seed=1,
                alat=0.30,
                num_mcmc_per_measurement=16,
                mpc=True,
                mpc_cutoff=cutoff,
            )
    _assert_states_first_shell(excinfo, cutoff, first_shell_ha)


@pytest.mark.light
@pytest.mark.with_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("job_type", ["mcmc", "lrdmc-bra", "lrdmc-tau"])
def test_cli_rejects_mpc_cutoff_below_first_reciprocal_shell(
    h2_pbc_hamiltonian, h2_pbc_hamiltonian_h5, tmp_path, monkeypatch, job_type
):
    """A ``[coulomb] mpc = true`` TOML with a sub-first-shell cutoff fails and writes no restart checkpoint."""
    first_shell_ha = _reference_first_shell_cutoff_ha(h2_pbc_hamiltonian)
    cutoff = _SUB_FIRST_SHELL_FRACTIONS["just_below"] * first_shell_ha
    restart_chk = tmp_path / "restart.h5"
    input_file = tmp_path / "input.toml"
    input_file.write_text(toml.dumps(_cli_payload(h2_pbc_hamiltonian_h5, restart_chk, job_type, cutoff)), encoding="utf-8")
    with pytest.raises(ValueError, match=_FIRST_SHELL_REJECTION) as excinfo:
        _run_cli(input_file, monkeypatch)
    _assert_states_first_shell(excinfo, cutoff, first_shell_ha)
    assert not restart_chk.exists(), "a rejected mpc_cutoff must not leave a restart checkpoint"


@pytest.mark.light
@pytest.mark.with_chdir
@pytest.mark.gdd_electron_configuration(
    mode="not-required", reason="a short CLI MCMC run; the walkers are initialised by the driver itself"
)
def test_cli_accepts_mpc_cutoff_just_above_first_reciprocal_shell(
    h2_pbc_hamiltonian, h2_pbc_hamiltonian_h5, tmp_path, monkeypatch, capsys
):
    """A ``[coulomb] mpc = true`` MCMC run with a cutoff just above the first shell completes and writes its checkpoint.

    Its ``jqmc_output.jsonl`` holds the values of every line of its log, the MPC setup and the MPC estimates
    included.
    """
    cutoff = _ABOVE_FIRST_SHELL_FRACTION * _reference_first_shell_cutoff_ha(h2_pbc_hamiltonian)
    restart_chk = tmp_path / "restart.h5"
    input_file = tmp_path / "input.toml"
    input_file.write_text(toml.dumps(_cli_payload(h2_pbc_hamiltonian_h5, restart_chk, "mcmc", cutoff)), encoding="utf-8")
    captures = capture_printed(monkeypatch)
    _run_cli(input_file, monkeypatch)
    assert restart_chk.exists(), "an accepted mpc_cutoff must complete the run and write its restart checkpoint"
    (records,) = _output_json.read_runs(_output_json.OUTPUT_FILENAME)
    run = assert_run_output(captures[-1], records, "MPC MCMC run")
    assert run["mpc_setup"]["steps"] and None not in (run["dE_mpc"], run["energy_mpc"])


def _reference_first_two_shells_ha(cell):
    """First and second distinct ``0.5 * |G|^2`` of the reciprocal lattice of ``cell``, and a first-shell ``n``.

    Independent of production's LLL search and FFT grid. ``G = n @ B`` with
    ``B = 2 pi inv(cell).T``, and ``n_k = G . a_k / (2 pi)``, so every vector
    no longer than ``g_ub`` -- the shortest row of ``B``, an upper bound on the
    first shell -- has ``|n_k| <= g_ub |a_k| / (2 pi)``. The box is doubled so
    the second shell, which may exceed ``g_ub``, is found as well whenever it
    lies below ``2 g_ub``, which is asserted.
    """
    cell = np.asarray(cell, dtype=np.float64)
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    g_ub = float(np.min(np.linalg.norm(reciprocal, axis=1)))
    half = [int(np.ceil(2.0 * g_ub * np.linalg.norm(cell[k]) / (2.0 * np.pi))) for k in range(3)]
    n = np.array(list(itertools.product(*[range(-h, h + 1) for h in half])), dtype=np.float64)
    n = n[np.any(n != 0.0, axis=1)]
    half_g2 = 0.5 * np.sum((n @ reciprocal) ** 2, axis=1)
    order = np.argsort(half_g2)
    first = float(half_g2[order[0]])
    second = float(np.min(half_g2[half_g2 > first * (1.0 + _JUST_ABOVE_SHELL_OFFSET)]))
    assert second < 0.5 * (2.0 * g_ub) ** 2, "the enumeration box only proves shells below (2 g_ub)^2 / 2"
    return first, second, n[order[0]].astype(int)


def _reference_at_shell_first_shell_ha(cell_kind):
    """The first-shell reference: closed form for the orthorhombic cell, enumeration for the skewed one."""
    cell = _AT_SHELL_CELLS[cell_kind]
    first, second, _ = _reference_first_two_shells_ha(cell)
    if cell_kind == "orthorhombic":
        closed_form = 0.5 * (2.0 * np.pi / float(np.max(np.linalg.norm(cell, axis=1)))) ** 2
        np.testing.assert_allclose(first, closed_form, rtol=RTOL_PYTHON_FP64_LOOSE, atol=ATOL_BIT_EXACT)
        first = closed_form
    assert first * (1.0 + _JUST_ABOVE_SHELL_OFFSET) < second
    return first


def _at_shell_hamiltonian(cell_kind):
    """Two H centres in the cell and a plane-wave SD whose density has a first-shell Fourier component."""
    cell = _AT_SHELL_CELLS[cell_kind]
    structure = build_structure(cell, np.array([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]))
    _, _, n_min = _reference_first_two_shells_ha(cell)
    assert not np.array_equal(np.abs(n_min), _AT_SHELL_EXTRA_PW_MODE)
    modes = np.stack([np.zeros(3, dtype=int), n_min, _AT_SHELL_EXTRA_PW_MODE])
    g_cart = modes @ (2.0 * np.pi * np.linalg.inv(cell).T)
    aos = AOs_plane_wave_complex_data.build(structure, g_cart, k_point=(0.0, 0.0, 0.0))
    mos = MOs_data.build(aos_data=aos, mo_coefficients=_AT_SHELL_MO_COEFFICIENTS)
    sd = SD_data.build(num_electron_up=1, num_electron_dn=1, mos_up=mos)
    return SimpleNamespace(structure_data=structure, wavefunction_data=SimpleNamespace(geminal_data=sd))


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(
    mode="not-required", reason="the MPC tables are built from the trial density on a grid; no electron configuration"
)
@pytest.mark.parametrize("grid_kind", ["auto", "explicit"])
@pytest.mark.parametrize("cell_kind", list(_AT_SHELL_CELLS))
@pytest.mark.parametrize("cutoff_case", list(_AT_SHELL_CUTOFF_CASES))
def test_build_mpc_data_keeps_first_reciprocal_shell_at_cutoff_equal_to_it(cutoff_case, cell_kind, grid_kind):
    """A cutoff equal to the first shell (or to the minimum the rejection states) keeps that shell.

    The table must equal the one built just above the first shell and below the
    second, where the retained set is the same; a G = 0-only table is constant
    and differs from it.
    """
    hamiltonian = _at_shell_hamiltonian(cell_kind)
    first_shell_ha = _reference_at_shell_first_shell_ha(cell_kind)
    grid = "auto" if grid_kind == "auto" else _AT_SHELL_EXPLICIT_GRID
    if cutoff_case == "at_shell":
        cutoff = first_shell_ha
    else:
        below = _SUB_FIRST_SHELL_FRACTIONS["just_below"] * first_shell_ha
        with pytest.raises(ValueError, match=_FIRST_SHELL_REJECTION) as excinfo:
            build_mpc_data(hamiltonian, cutoff_ha=below, grid=grid)
        _assert_states_first_shell(excinfo, below, first_shell_ha)
        cutoff = float(re.search(r"Use mpc_cutoff >= ([0-9.eE+-]+) Ha", str(excinfo.value)).group(1))
    at_shell = build_mpc_data(hamiltonian, cutoff_ha=cutoff, grid=grid)
    above = build_mpc_data(hamiltonian, cutoff_ha=first_shell_ha * (1.0 + _JUST_ABOVE_SHELL_OFFSET), grid=grid)
    assert at_shell.cutoff_ha == cutoff
    assert at_shell.grid_shape == above.grid_shape
    assert np.ptp(np.asarray(above.v_lr_grid)) > 0.0, "the comparison table must carry the first shell"
    np.testing.assert_allclose(
        np.asarray(at_shell.v_lr_grid), np.asarray(above.v_lr_grid), rtol=RTOL_BIT_EXACT, atol=ATOL_BIT_EXACT
    )
    np.testing.assert_allclose(float(at_shell.v_const), float(above.v_const), rtol=RTOL_BIT_EXACT, atol=ATOL_BIT_EXACT)


#: Malformed explicit grids: an odd entry (the N/2N/4N extrapolation of g_G is
#: only consistent for even N), a fractional, a zero and a negative entry, and a
#: grid with two entries.
_MALFORMED_GRIDS = {
    "odd": (12, 13, 12),
    "fractional": (12.9, 12, 12),
    "zero": (12, 0, 12),
    "negative": (12, 12, -12),
    "two_entries": (12, 12),
}
#: Cutoff of the grid-coverage cases; no sphere vector of the three cells lies
#: within ``_SPHERE_EDGE_REL_GAP`` of it (asserted), so the retained set is
#: decided away from round-off.
_GRID_COVERAGE_CUTOFF_HA = 2.0
_SPHERE_EDGE_REL_GAP = 1.0e-6


def _grid_coverage_hamiltonian(cell_kind, h2_pbc_hamiltonian):
    """The cubic H2 fixture, or the at-shell plane-wave fixture on the orthorhombic or skewed cell."""
    return h2_pbc_hamiltonian if cell_kind == "cubic" else _at_shell_hamiltonian(cell_kind)


def _reference_sphere_reach(cell, cutoff_ha):
    """Largest ``|n_k|`` per axis over all integer ``n`` with ``0.5 |n @ B|^2 <= cutoff_ha``, ``B = 2 pi inv(cell).T``.

    Independent of production: one box enumeration (``|n_k| <= |G|_max |a_k| / (2 pi)``,
    widened by one) with itertools.
    """
    cell = np.asarray(cell, dtype=np.float64)
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    half = [int(np.ceil(np.sqrt(2.0 * cutoff_ha) * np.linalg.norm(cell[k]) / (2.0 * np.pi))) + 1 for k in range(3)]
    n = np.array(list(itertools.product(*[range(-h, h + 1) for h in half])), dtype=np.float64)
    half_g2 = 0.5 * np.sum((n @ reciprocal) ** 2, axis=1)
    assert np.min(np.abs(half_g2 / cutoff_ha - 1.0)) > _SPHERE_EDGE_REL_GAP, "a sphere vector sits on the cutoff"
    inside = n[half_g2 <= cutoff_ha]
    reach = np.max(np.abs(inside), axis=0).astype(int)
    assert np.all(reach < np.asarray(half)), "the enumeration box does not enclose the sphere"
    return tuple(int(r) for r in reach)


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(mode="not-required", reason=_NO_ELECTRONS)
@pytest.mark.parametrize("grid_case", list(_MALFORMED_GRIDS))
def test_build_mpc_data_rejects_a_malformed_explicit_grid(h2_pbc_hamiltonian, grid_case):
    """An explicit grid must be three positive even integers; anything else is refused, naming the grid."""
    grid = _MALFORMED_GRIDS[grid_case]
    with pytest.raises(ValueError, match=r"positive even integer") as excinfo:
        build_mpc_data(h2_pbc_hamiltonian, cutoff_ha=_GRID_COVERAGE_CUTOFF_HA, grid=grid)
    assert repr(grid) in str(excinfo.value), f"the error must name the rejected grid {grid!r}: {excinfo.value}"


@pytest.mark.light
@pytest.mark.without_chdir
@pytest.mark.gdd_electron_configuration(
    mode="not-required", reason="the MPC tables are built from the trial density on a grid; no electron configuration"
)
@pytest.mark.parametrize("cell_kind", ["cubic", *_AT_SHELL_CELLS])
def test_build_mpc_data_refuses_an_explicit_grid_that_cannot_hold_the_cutoff_sphere(h2_pbc_hamiltonian, cell_kind):
    """The smallest even grid that holds every vector of the cutoff sphere is accepted; one step coarser on any axis is refused.

    An even grid ``N_k`` holds the integer frequencies ``-N_k / 2 ... N_k / 2 - 1``,
    so with the independent reach ``r_k`` the smallest such grid is ``2 r_k + 2``
    per axis; on each axis two points fewer drop the sphere vectors at ``|n_k| = r_k``.
    """
    hamiltonian = _grid_coverage_hamiltonian(cell_kind, h2_pbc_hamiltonian)
    reach = _reference_sphere_reach(hamiltonian.structure_data.cell, _GRID_COVERAGE_CUTOFF_HA)
    smallest = tuple(2 * r + 2 for r in reach)
    for axis in range(3):
        coarse = tuple(n - 2 if k == axis else n for k, n in enumerate(smallest))
        with pytest.raises(ValueError, match=r"cannot hold the mpc_cutoff") as excinfo:
            build_mpc_data(hamiltonian, cutoff_ha=_GRID_COVERAGE_CUTOFF_HA, grid=coarse)
        message = str(excinfo.value)
        assert f"along axis {axis + 1} " in message and f"N{axis + 1} >= {smallest[axis]}" in message, message
    mpc = build_mpc_data(hamiltonian, cutoff_ha=_GRID_COVERAGE_CUTOFF_HA, grid=smallest)
    assert mpc.grid_shape == smallest and mpc.cutoff_ha == _GRID_COVERAGE_CUTOFF_HA
