"""Determinant orbitals selected from mean-field occupations (``orbital_selection``).

The ``occupation`` rule is checked on smeared metallic inputs built from the
committed QE and TREXIO fixtures by replacing their occupations: Fermi-Dirac
like values in (0, 1) and Methfessel-Paxton like values above 1 and below 0.
The determinant it builds is compared with the one the ``integer`` route
builds from the same fixture whose occupations mark exactly the rows the rule
chooses (computed here independently of the converter).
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

import logging
import re
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from jqmc._setting import RTOL_PYTHON_FP64_LOOSE
from jqmc.hamiltonians import Hamiltonian_data
from jqmc.jqmc_tool import _cli
from jqmc.orbital_selection import (
    ORBITAL_SELECTION_GROUP,
    ORBITAL_SELECTIONS,
    OrbitalSelectionRecord,
    TwistOrbitalSelection,
    check_orbital_selection,
    clip_occupations,
    load_orbital_selection,
    select_by_occupation,
    write_orbital_selection,
)
from jqmc.qe_to_jqmc import qe_spin_populations
from jqmc.trexio_wrapper import _determinant_rows, read_trexio_file
from jqmc_workflow.qe_workflow import QE_Workflow
from jqmc_workflow.wf_workflow import WF_Workflow
from tests._test_data_cache import qe_example_files_root

pytestmark = [pytest.mark.without_chdir]

_TREXIO = Path(__file__).parents[1] / "trexio_example_files"
_QE = {
    "Li_gamma": "Li_gamma/out/li.save",
    "Li_k_twist": "Li_k_twist/out/li_twist.save",
    "Li_tiling_sectors": "Li_tiling_sectors/out/li_tiling.save",
    "O-lsda_gamma": "O-lsda_gamma/out/o.save",
    "O-lsda_k025": "O-lsda_k025/out/o_k025.save",
    "O_tiling_sectors": "O_tiling_sectors/out/o_tiling.save",
    "O_tiling_sectors_general": "O_tiling_sectors/out/o_tiling.save",
}
_GENERAL_SUPERTWIST = "0.22 0.13 0.09"


# ---------------------------------------------------------------------------
# Independent reference of the rule and input builders
# ---------------------------------------------------------------------------
def _rule(blocks, count, upper=1.0):
    """Rows chosen by the rule, per block: Python's stable sort keeps the (k, band) order of ties."""
    items = [(min(max(float(f), 0.0), upper), k, b) for k, block in enumerate(blocks) for b, f in enumerate(block)]
    chosen = sorted(items, key=lambda item: -item[0])[:count]
    return [sorted(b for _, kk, b in chosen if kk == k) for k in range(len(blocks))]


def _pad(values, size):
    out = np.zeros(size)
    out[: len(values)] = values
    return out


def _indicator(size, rows, value=1.0):
    out = np.zeros(size)
    out[list(rows)] = value
    return out


def _qe_occupations(name):
    text = (qe_example_files_root() / _QE[name] / "data-file-schema.xml").read_text()
    return [
        np.array(m.group(2).split(), dtype=float)
        for m in re.finditer(r'<occupations size="\d+">(\s*)(.*?)</occupations>', text, re.S)
    ]


def _qe_copy(tmp_path, name, occupations=None, *, tag, drop_magnetization=False):
    """A save directory that shares the fixture's wavefunctions, with replaced XML occupations."""
    source = qe_example_files_root() / _QE[name]
    target = tmp_path / tag / source.name
    target.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name != "data-file-schema.xml":
            (target / entry.name).symlink_to(entry.resolve())
    text = (source / "data-file-schema.xml").read_text()
    if occupations is not None:
        blocks = iter(occupations)

        def substitute(match):
            values = np.asarray(next(blocks), dtype=float)
            assert values.size == int(match.group(2))
            return match.group(1) + " ".join(repr(float(v)) for v in values) + match.group(3)

        text, count = re.subn(r'(<occupations size="(\d+)">)(?:.*?)(</occupations>)', substitute, text, flags=re.S)
        assert count == len(occupations)
    if drop_magnetization:
        text, count = re.subn(r"\s*<tot_magnetization>[^<]*</tot_magnetization>", "", text)
        assert count == 1
    (target / "data-file-schema.xml").write_text(text)
    return target


def _trexio_copy(tmp_path, name, occupation=None, *, tag):
    target = tmp_path / f"{tag}-{name}"
    shutil.copy(_TREXIO / name, target)
    if occupation is not None:
        with h5py.File(target, "r+") as f:
            f["mo/mo_occupation"][...] = np.asarray(occupation, dtype=float)
    return str(target)


def _trexio_layout(name):
    with h5py.File(_TREXIO / name, "r") as f:
        occupation = np.asarray(f["mo/mo_occupation"][()], dtype=float)
        spin = np.asarray(f["mo/mo_spin"][()])
        k = np.asarray(f["mo/mo_k_point"][()]) if "mo_k_point" in f["mo"] else np.zeros(occupation.size, int)
    return occupation, spin, k


def _source_ao_norms(path):
    """Norm of every source AO of a TREXIO file, in file AO order, from the basis data alone.

    A TREXIO AO is ``ao_normalization * shell_factor * sum_k prim_factor_k c_k P(r) exp(-a_k r^2)``.
    For a spherical file ``P`` is ``r^l`` times the Racah-normalized real harmonic
    ``C_lm = sqrt(4 pi / (2l+1)) Y_lm``; for a Cartesian file ``P`` is the monomial of the
    TREXIO alphabetical component order.
    """
    from scipy.special import gamma

    with h5py.File(path, "r") as f:
        cartesian = bool(f["ao"].attrs["ao_cartesian"])
        ao_shell = np.asarray(f["ao/ao_shell"][()])
        ao_norm = np.asarray(f["ao/ao_normalization"][()])
        ang = np.asarray(f["basis/basis_shell_ang_mom"][()])
        shell_factor = np.asarray(f["basis/basis_shell_factor"][()])
        prim_shell = np.asarray(f["basis/basis_shell_index"][()])
        exponent = np.asarray(f["basis/basis_exponent"][()])
        weight = np.asarray(f["basis/basis_prim_factor"][()]) * np.asarray(f["basis/basis_coefficient"][()])
    norms = np.empty(ao_shell.size)
    for shell in np.unique(ao_shell):
        aos = np.flatnonzero(ao_shell == shell)
        prims = np.flatnonzero(prim_shell == shell)
        l = int(ang[shell])
        pair = exponent[prims][:, None] + exponent[prims][None, :]
        dd = weight[prims][:, None] * weight[prims][None, :]
        if cartesian:
            powers = [(l - i, i - j, j) for i in range(l + 1) for j in range(i + 1)]  # xx, xy, xz, yy, yz, zz
            assert len(powers) == aos.size
            for ao, power in zip(aos, powers, strict=True):
                integral = np.prod([gamma(n + 0.5) / pair ** (n + 0.5) for n in power], axis=0)
                norms[ao] = abs(shell_factor[shell] * ao_norm[ao]) * np.sqrt(np.sum(dd * integral))
        else:
            assert aos.size == 2 * l + 1
            radial = np.sum(dd * gamma(l + 1.5) / (2.0 * pair ** (l + 1.5)))
            # A Racah harmonic C_lm = sqrt(4 pi / (2l+1)) Y_lm has squared sphere norm 4 pi / (2l+1).
            norms[aos] = np.abs(shell_factor[shell] * ao_norm[aos]) * np.sqrt(4.0 * np.pi / (2 * l + 1) * radial)
    return norms


def _assert_same_row_span(actual, source_rows):
    """The rows of ``actual`` span the same space as ``source_rows`` (row phases and mixing are free)."""
    actual, source_rows = np.asarray(actual), np.asarray(source_rows)
    assert actual.shape == source_rows.shape
    if actual.shape[0] == 0:
        return
    basis, _ = np.linalg.qr(source_rows.T)
    outside = actual.T - basis @ (basis.conj().T @ actual.T)
    assert np.linalg.norm(outside) <= RTOL_PYTHON_FP64_LOOSE * np.linalg.norm(actual), np.linalg.norm(outside) / np.linalg.norm(
        actual
    )


def _convert(arguments):
    result = CliRunner().invoke(_cli, [str(a) for a in arguments])
    return result


def _payload(path):
    """Every dataset and attribute of a converted file except the orbital-selection record."""
    out = {}
    with h5py.File(path, "r") as f:
        for key, value in f.attrs.items():
            out[f"@{key}"] = value

        def visit(name, node):
            if name.split("/")[0] == ORBITAL_SELECTION_GROUP:
                return
            if isinstance(node, h5py.Dataset):
                out[name] = node[()]
            for key, value in node.attrs.items():
                out[f"{name}@{key}"] = value

        f.visititems(visit)
    return out


def _assert_same_payload(actual, expected):
    a, b = _payload(actual), _payload(expected)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def selection_warnings():
    handler = _Warnings()
    logger = logging.getLogger("jqmc")
    logger.addHandler(handler)
    yield handler.messages
    logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# The rule and its warnings
# ---------------------------------------------------------------------------
# Per case: key blocks, per-spin occupation blocks (None: the keys' raw values), count,
# expected rows per block, expected (a, b, c).
_RULE_CASES = {
    "integer": ([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], None, 3, [[0, 1], [0]], (False, False, False)),
    "fermi_dirac": ([[1.0, 0.97, 0.6, 0.02], [0.99, 0.4, 0.0]], None, 3, [[0, 1], [0]], (True, False, False)),
    "methfessel_paxton_full_coset": (
        [[1.03, 1.0, 0.45, -0.02], [1.01, 0.3, -0.01]],
        None,
        3,
        [[0, 1], [0]],
        (False, False, False),
    ),
    "methfessel_paxton_tie": ([[1.03, 1.0, 0.45, -0.02], [1.01, 0.3, -0.01]], None, 2, [[0, 1], []], (False, True, True)),
    "fractional_tie": ([[0.5, 0.5, -0.03]], None, 1, [[0]], (True, False, True)),
    "nonmonotonic_band_order": ([[0.9, 0.1, 0.95, 1.02, 0.5, -0.01]], None, 4, [[0, 2, 3, 4]], (True, False, False)),
    "restricted_key_counts_both_spins": ([[2.0, 1.0, 0.0]], [[1.0, 1.0, 0.0]], 1, [[0]], (False, True, False)),
}


@pytest.mark.light
@pytest.mark.parametrize("case", list(_RULE_CASES))
def test_occupation_rule_order_and_warnings(case):
    """Clip, stable sort largest first, take the first N; warnings (a)(b)(c) apply exactly when their condition holds."""
    raw_keys, occupations, count, expected, flags = _RULE_CASES[case]
    upper = 2.0 if occupations is not None else 1.0
    keys = [clip_occupations(block, upper=upper) for block in raw_keys]
    occupations = raw_keys if occupations is None else occupations
    source_k = [3 + 2 * i for i in range(len(keys))]
    result = select_by_occupation(keys, occupations, count, source_k_indices=source_k, twist="twist 7", spin="down")
    assert [list(b) for b in result.band_indices] == expected == _rule(raw_keys, count, upper)
    assert (result.fractional_selected, result.full_unselected, result.ambiguous_boundary) == flags
    assert len(result.messages) == sum(flags)
    for message in result.messages:
        assert message.startswith("orbital_selection='occupation': twist 7, spin down: ")
        assert re.search(r"k (3|5) band \d+ \(occupation ", message)
    with pytest.raises(ValueError, match="orbitals are required but the source has"):
        select_by_occupation(keys, occupations, sum(len(b) for b in keys) + 1, source_k_indices=source_k, twist="t", spin="up")


@pytest.mark.light
@pytest.mark.parametrize(
    "case",
    [
        "restricted",
        "lsda",
        "tiled_odd_per_cell",
        "restricted_odd",
        "lsda_free",
        "lsda_fractional_m",
        "fractional_nelec",
        "tiled_fractional_m",
        "tiled_fractional_nelec",
    ],
)
def test_spin_populations_come_from_metadata_and_refuse_non_integers(case):
    """N_up / N_dn come from nelec and tot_magnetization; non-integer spin populations are refused, never rounded."""
    accepted = {
        "restricted": ((8.0, None, False, 1), (4, 4)),
        "lsda": ((6.0, 2.0, True, 1), (4, 2)),
        "tiled_odd_per_cell": ((11.0, None, False, 2), (11, 11)),
    }
    refused = {
        "restricted_odd": ((11.0, None, False, 1), "puts N/2 = 5.5 electrons"),
        "lsda_free": ((6.0, None, True, 1), "no fixed tot_magnetization"),
        "lsda_fractional_m": ((6.0, 1.3, True, 1), "tot_magnetization = 1.3 is not an integer"),
        "fractional_nelec": ((7.5, None, False, 1), "nelec = 7.5 per cell is not an integer"),
        # Fractional per-cell metadata whose product with the cell count is an even integer.
        "tiled_fractional_m": ((2.0, 0.5, True, 8), "tot_magnetization = 0.5 is not an integer"),
        "tiled_fractional_nelec": ((2.5, None, False, 4), "nelec = 2.5 per cell is not an integer"),
    }
    if case in accepted:
        (nelec, magnetization, lsda, cells), expected = accepted[case]
        assert qe_spin_populations(nelec, magnetization, lsda=lsda, n_cells=cells) == expected
    else:
        (nelec, magnetization, lsda, cells), message = refused[case]
        with pytest.raises(ValueError, match=re.escape(message)):
            qe_spin_populations(nelec, magnetization, lsda=lsda, n_cells=cells)


@pytest.mark.light
def test_orbital_selection_record_hdf5_round_trip(tmp_path):
    """The record (value, populations, ragged per-block bands, warning flags) survives HDF5; an existing Hamiltonian still loads."""
    path = tmp_path / "hamiltonian_data.h5"
    read = _convert(["trexio", "convert-to", _TREXIO / "lithium_k025.h5", "-o", path])
    assert read.exit_code == 0, read.output
    with h5py.File(path, "r+") as f:
        del f[ORBITAL_SELECTION_GROUP]
    record = OrbitalSelectionRecord(
        selection="occupation",
        num_electron_up=3,
        num_electron_dn=2,
        twists=(
            TwistOrbitalSelection((0, 1), ((0, 1, 4), ()), ((0,), (2,)), fractional_selected=True, ambiguous_boundary=True),
            TwistOrbitalSelection((2, 3), ((0,), (0, 1)), ((), (0, 1)), full_unselected=True),
        ),
    )
    write_orbital_selection(path, record)
    assert load_orbital_selection(path) == record
    assert load_orbital_selection(path).warning_applied
    Hamiltonian_data.load_from_hdf5(path)
    with pytest.raises(ValueError, match="already exists"):
        write_orbital_selection(path, record)
    with h5py.File(path, "r+") as f:
        f[ORBITAL_SELECTION_GROUP].attrs["warning_applied"] = False
    with pytest.raises(ValueError, match="warning_applied disagrees"):
        load_orbital_selection(path)
    with pytest.raises(ValueError, match="selects \\(1, 1\\) orbitals"):
        OrbitalSelectionRecord("integer", 1, 2, (TwistOrbitalSelection((0,), ((0,),), ((0,),)),))


@pytest.mark.light
def test_orbital_selection_option_reaches_cli_and_workflows(tmp_path):
    """One enumerated option: integer (default) and occupation; others are refused; workflows pass it through."""
    assert ORBITAL_SELECTIONS == ("integer", "occupation")
    for value in ORBITAL_SELECTIONS:
        assert check_orbital_selection(value) == value
    with pytest.raises(ValueError, match="orbital_selection must be one of"):
        check_orbital_selection("energy")
    for command in (["qe", str(tmp_path)], ["trexio", "convert-to", str(_TREXIO / "lithium_k025.h5")]):
        result = _convert([*command, "--orbital-selection", "energy", "-o", tmp_path / "x.h5"])
        assert result.exit_code != 0
        assert "'energy' is not one of 'integer', 'occupation'" in result.output + str(result.exception)
    for workflow in (
        QE_Workflow(str(tmp_path), orbital_selection="occupation"),
        WF_Workflow("t.h5", orbital_selection="occupation"),
    ):
        command = workflow._build_command()
        assert command[command.index("--orbital-selection") + 1] == "occupation"
        assert workflow.configure()["orbital_selection"] == "occupation"
    for workflow in (QE_Workflow(str(tmp_path)), WF_Workflow("t.h5")):
        assert "--orbital-selection" not in workflow._build_command()
        assert workflow.configure()["orbital_selection"] == "integer"
    with pytest.raises(ValueError, match="orbital_selection must be one of"):
        QE_Workflow(str(tmp_path), orbital_selection="energy")


# ---------------------------------------------------------------------------
# Converted determinants
# ---------------------------------------------------------------------------
def _qe_route(name):
    """Smeared occupations of a QE fixture, the CLI options, and the twists ((k indices), N_up, N_dn, lsda)."""
    original = _qe_occupations(name)
    nb = original[0].size
    if name == "Li_gamma":
        # Fermi-Dirac like tie at the boundary; a Methfessel-Paxton like negative tail.
        return [_pad([0.55, 0.55, -0.02], nb)], ["-k", "pw"], [((0,), 1, 1, False)]
    if name == "O-lsda_k025":
        # Non-monotonic and above-1 / below-0 values: the rule picks non-lowest up bands.
        up = [0.9, 0.1, 0.95, 1.02, 0.5, -0.01]
        dn = [1.0, 0.3, 0.45, 0.2, 0.0, -0.03]
        return [np.array(up + dn)], ["-k", "pw"], [((0,), 4, 2, True)]
    if name == "Li_k_twist":
        blocks = [_pad([0.7, 0.3], nb) for _ in original]
        blocks[3] = _pad([0.2, 0.8, 0.05], nb)
        return blocks, ["-k", "pw", "--twist-average"], [((k,), 1, 1, False) for k in range(len(blocks))]
    if name == "Li_tiling_sectors":
        # One supercell twist (k 2, 3): both selected bands sit at k 2, so the k 3 block is empty.
        blocks = [o.copy() for o in original]
        blocks[2] = _pad([1.0, 0.8, 0.3], nb)
        blocks[3] = _pad([0.6, 0.1], nb)
        options = ["-k", "pw", "--tiling", "2 1 1", "--supertwist", _GENERAL_SUPERTWIST]
        return blocks, options, [((2, 3), 2, 2, False)]
    if name == "O_tiling_sectors":
        # Both supercell twists; the counts differ between the k blocks of a twist.
        up = {0: [1, 1, 1, 1, 0.9, 0.2], 1: [1, 1, 0.95, 0.6, 0.1, 0], 2: [1, 1, 1, 1, 0.5, 0], 3: [1, 1, 1, 1, 0.5, 0]}
        dn = {0: [1, 1, 0.7, 0, 0, 0], 1: [1, 0.65, 0.3, 0, 0, 0], 2: [1, 0.8, 0.5, 0, 0, 0], 3: [1, 0.8, 0.5, 0, 0, 0]}
        blocks = [np.array(up[k] + dn[k], dtype=float) for k in range(4)]
        options = ["-k", "pw", "--tiling", "2 1 1", "--twist-average"]
        return blocks, options, [((0, 1), 8, 4, True), ((2, 3), 8, 4, True)]
    if name == "O_tiling_sectors_general":
        # One supercell twist (k 2, 3). The first source k, outside the twist,
        # holds no occupation in either spin; it must decide neither the
        # selected spins nor the exponent fit.
        up = {1: [1, 1, 1, 0.6, 0, 0], 2: [1, 1, 1, 1, 1, 0.3], 3: [1, 1, 1, 0.6, 0.2, 0]}
        dn = {1: [1, 0.6, 0, 0, 0, 0], 2: [1, 0.8, 0.5, 0, 0, 0], 3: [1, 0.8, 0.5, 0, 0, 0]}
        blocks = [o.copy() for o in original]
        blocks[0] = np.zeros(12)
        for k in (1, 2, 3):
            blocks[k] = np.array(up[k] + dn[k], dtype=float)
        options = ["-k", "pw", "--tiling", "2 1 1", "--supertwist", _GENERAL_SUPERTWIST]
        return blocks, options, [((2, 3), 8, 4, True)]
    raise KeyError(name)


def _qe_expected(blocks, twists, original):
    """Per twist: the rule's (up, dn) rows per k block, and the indicator occupations of every k.

    A k point outside every twist keeps the fixture's (integer) occupations.
    """
    indicator = [o.copy() for o in original]
    expected = []
    for ks, n_up, n_dn, lsda in twists:
        if lsda:
            half = blocks[ks[0]].size // 2
            up = _rule([blocks[k][:half] for k in ks], n_up)
            dn = _rule([blocks[k][half:] for k in ks], n_dn)
            for k, u, d in zip(ks, up, dn):
                indicator[k] = np.concatenate([_indicator(half, u), _indicator(half, d)])
        else:
            up = _rule([blocks[k] for k in ks], n_up)
            dn = _rule([blocks[k] for k in ks], n_dn)
            for k, u in zip(ks, up):
                indicator[k] = _indicator(blocks[k].size, u)
        expected.append((ks, up, dn))
    return expected, indicator


def _trexio_route(name):
    """Smeared TREXIO occupations, CLI options and twists ((k indices), N_up, N_dn, restricted)."""
    occupation, spin, k_of_row = _trexio_layout(name)
    smeared = occupation.copy()

    def put(k, s, values):
        rows = np.flatnonzero((k_of_row == k) & (spin == s))
        smeared[rows] = _pad(values, rows.size)

    if name == "Li_pbc_ae_ccpvdz_cart.h5":
        put(0, 0, [2.0, 1.98, 1.4, 0.62])
        return smeared, [], [((0,), 3, 3, True)]
    if name == "lithium_k025.h5":
        put(0, 0, [1.3, 0.5, 0.2, -0.01, 0.01])
        return smeared, [], [((0,), 1, 1, True)]
    if name == "oxygen_tiling_sectors_sphe.h5":
        put(0, 0, [1, 1, 1, 0.6, 0.4])
        put(0, 1, [1, 0.5, 0.5])
        put(2, 0, [1.02, 1, 0.98, 0.7, 0.3])
        return smeared, ["--twist-average"], [((k,), 4, 2, False) for k in range(4)]
    if name == "lithium_tiling_sectors.h5":
        # k 2 carries both selected orbitals of the supercell twist; the k 3 block is empty.
        put(2, 0, [1.2, 0.8])
        put(3, 0, [0.5, 0.5, 0.5, 0.5])
        return smeared, ["--tiling", "2 1 1", "--supertwist", _GENERAL_SUPERTWIST, "-j3", "ao-small"], [((2, 3), 2, 2, True)]
    if name == "oxygen_tiling_sectors_cart.h5":
        # Metallic charge transfer between the two k points of the Gamma supercell twist.
        put(0, 0, [1, 1, 1, 1, 0.9, 0.1])
        put(1, 0, [1, 1, 0.6, 0.25, 0.15])
        put(0, 1, [1, 0.9, 0.6])
        put(1, 1, [1, 0.5])
        return smeared, ["--tiling", "2 1 1", "--supertwist", "0 0 0", "-j3", "ao-small"], [((0, 1), 8, 4, False)]
    raise KeyError(name)


def _trexio_expected(name, smeared, twists):
    occupation, spin, k_of_row = _trexio_layout(name)
    indicator = smeared.copy()
    for ks, *_ in twists:
        indicator[np.isin(k_of_row, ks)] = 0.0
    expected = []
    for ks, n_up, n_dn, restricted in twists:
        rows = {(k, s): np.flatnonzero((k_of_row == k) & (spin == s)) for k in ks for s in (0, 1)}
        if restricted:
            up = _rule([smeared[rows[(k, 0)]] for k in ks], n_up, upper=2.0)
            dn = _rule([smeared[rows[(k, 0)]] for k in ks], n_dn, upper=2.0)
            for k, u, d in zip(ks, up, dn):
                indicator[rows[(k, 0)][u]] = 1.0
                indicator[rows[(k, 0)][d]] = 2.0
        else:
            up = _rule([smeared[rows[(k, 0)]] for k in ks], n_up)
            dn = _rule([smeared[rows[(k, 1)]] for k in ks], n_dn)
            for k, u, d in zip(ks, up, dn):
                indicator[rows[(k, 0)][u]] = 1.0
                indicator[rows[(k, 1)][d]] = 1.0
        expected.append((ks, up, dn, rows))
    return expected, indicator


def _assert_record(path, selection, expected):
    record = load_orbital_selection(path)
    assert record.selection == selection
    assert len(record.twists) == len(expected)
    for twist, (ks, up, dn, *_) in zip(record.twists, expected, strict=True):
        assert twist.source_k_indices == tuple(ks)
        assert [list(b) for b in twist.up_band_indices] == up
        assert [list(b) for b in twist.dn_band_indices] == dn
    return record


_QE_ROUTES = [
    ("Li_gamma", "pw"),
    ("O-lsda_k025", "pw"),
    ("Li_k_twist", "pw"),
    ("Li_tiling_sectors", "pw"),
    ("Li_tiling_sectors", "bspline"),
    ("Li_tiling_sectors", "pgto"),
    ("Li_tiling_sectors", "pgto+pw"),
    ("O_tiling_sectors", "pw"),
    ("O_tiling_sectors_general", "pw"),
]
_TREXIO_ROUTES = [
    "Li_pbc_ae_ccpvdz_cart.h5",
    "lithium_k025.h5",
    "oxygen_tiling_sectors_sphe.h5",
    "lithium_tiling_sectors.h5",
    "oxygen_tiling_sectors_cart.h5",
]


@pytest.mark.heavy
@pytest.mark.parametrize("name,kind", _QE_ROUTES)
def test_qe_occupation_determinant_equals_rule_rows(tmp_path, name, kind, selection_warnings):
    """Smeared QE: the occupation route equals the integer route of the rule's rows (Gamma/non-Gamma, restricted/LSDA, twist average, tiled)."""
    blocks, options, twists = _qe_route(name)
    options = [kind if option == "pw" else option for option in options]
    expected, indicator = _qe_expected(blocks, twists, _qe_occupations(name))
    smeared = _qe_copy(tmp_path, name, blocks, tag="smeared")
    direct = _qe_copy(tmp_path, name, indicator, tag="direct")
    out, ref = tmp_path / "occupation.h5", tmp_path / "direct.h5"
    result = _convert(["qe", smeared, *options, "--orbital-selection", "occupation", "-o", out])
    assert result.exit_code == 0, (result.output, result.exception)
    assert any(m.startswith("orbital_selection='occupation'") for m in selection_warnings)
    assert len(selection_warnings) == len(set(selection_warnings)), "each twist's warnings are logged once"
    result = _convert(["qe", direct, *options, "-o", ref])
    assert result.exit_code == 0, (result.output, result.exception)
    _assert_same_payload(out, ref)
    record = _assert_record(out, "occupation", expected)
    assert record.warning_applied and not load_orbital_selection(ref).warning_applied
    assert (record.num_electron_up, record.num_electron_dn) == twists[0][1:3]
    if len(twists[0][0]) > 1:
        assert any(len({len(b) for b in twist.up_band_indices}) > 1 for twist in record.twists)


@pytest.mark.heavy
@pytest.mark.parametrize("ecutwfc", ["30", "auto"])
def test_tiled_exponent_fit_uses_the_coset(tmp_path, ecutwfc, selection_warnings):
    """Tiled LSDA pgto+pw, fixed and automatic cutoff: the first source k, outside the twist, holds no occupation."""
    name = "O_tiling_sectors_general"
    blocks, options, twists = _qe_route(name)
    options = ["pgto+pw" if option == "pw" else option for option in options] + ["--ecutwfc", ecutwfc]
    expected, _ = _qe_expected(blocks, twists, _qe_occupations(name))
    out = tmp_path / "occupation.h5"
    smeared = _qe_copy(tmp_path, name, blocks, tag="smeared")
    result = _convert(["qe", smeared, *options, "--orbital-selection", "occupation", "-o", out])
    assert result.exit_code == 0, (result.output, result.exception)
    _assert_record(out, "occupation", expected)


@pytest.mark.heavy
@pytest.mark.parametrize("name", _TREXIO_ROUTES)
def test_trexio_occupation_determinant_equals_rule_rows(tmp_path, name, selection_warnings):
    """Smeared periodic TREXIO: the selected determinant rows are the rule's source rows (untiled, twist average, tiled)."""
    smeared, options, twists = _trexio_route(name)
    expected, indicator = _trexio_expected(name, smeared, twists)
    out = tmp_path / "occupation.h5"
    source = _trexio_copy(tmp_path, name, smeared, tag="smeared")
    result = _convert(["trexio", "convert-to", source, *options, "--orbital-selection", "occupation", "-o", out])
    assert result.exit_code == 0, (result.output, result.exception)
    assert any(m.startswith("orbital_selection='occupation'") for m in selection_warnings)
    assert len(selection_warnings) == len(set(selection_warnings)), "each twist's warnings are logged once"
    record = _assert_record(out, "occupation", expected)
    assert record.warning_applied
    if "--tiling" not in options:
        ref = tmp_path / "direct.h5"
        direct = _trexio_copy(tmp_path, name, indicator, tag="direct")
        result = _convert(["trexio", "convert-to", direct, *options, "-o", ref])
        assert result.exit_code == 0, (result.output, result.exception)
        _assert_same_payload(out, ref)
        return
    # A tiled twist whose k blocks hold different numbers of orbitals has no
    # integer-route equivalent: compare each block with the rows the reader
    # loads (gauge-fixed +k coefficients) at the source positions the rule chose.
    (ks, up, dn, rows), (_, n_up, n_dn, restricted) = expected[0], twists[0]
    sd = Hamiltonian_data.load_from_hdf5(out).wavefunction_data.geminal_data
    assert (sd.num_electron_up, sd.num_electron_dn) == (n_up, n_dn)
    assert sd.time_reversal is restricted
    assert sorted(len(b) for b in up) != [n_up // 2] * 2
    with h5py.File(source, "r") as f:
        raw_rows = np.asarray(f["mo/mo_coefficient"][()]) + 1j * np.asarray(f["mo/mo_coefficient_im"][()])
    source_norms = _source_ao_norms(source)
    for provider, chosen, spin in ((sd.orb_data_up_spin, up, 0), (sd.orb_data_dn_spin, dn, 0 if restricted else 1)):
        reference = {}
        for k, bands, up_k, dn_k in zip(ks, chosen, up, dn, strict=True):
            # The reader orthonormalizes exactly the rows it is asked for: read the rule's
            # rows of this k block, which it lists in determinant order.
            selected = (up_k, dn_k)
            _, _, mos_up, mos_dn, _, _ = read_trexio_file(source, store_tuple=True, twist_ik=k, _selected_rows=selected)
            loaded = np.asarray(mos_up.mo_coefficients) if spin == 0 else np.conj(np.asarray(mos_dn.mo_coefficients))
            order = _determinant_rows(*selected, restricted=restricted)[spin]
            reference[tuple(int(r) for r in rows[(k, spin)][bands])] = loaded[[order.index(int(b)) for b in bands]]
        stored = {block.source_band_indices: np.asarray(block.coefficients) for block in provider.blocks}
        assert stored.keys() == reference.keys()
        for ids, coefficients in stored.items():
            # Both spins store +k source rows; the down block conjugates after contraction.
            np.testing.assert_array_equal(coefficients, reference[ids])
            # Independently of the reader: the block spans the raw TREXIO rows of those global
            # IDs, each AO column carrying its source norm (chi_source = n chi_jQMC).
            _assert_same_row_span(coefficients, raw_rows[list(ids)] * source_norms[None, :])


_INTEGER_CASES = {
    "qe_restricted_gamma": ("qe", "Li_gamma", ["-k", "pw"]),
    "qe_lsda_non_gamma": ("qe", "O-lsda_k025", ["-k", "pw"]),
    "qe_twist_average": ("qe", "Li_k_twist", ["-k", "pw", "--twist-average"]),
    "qe_tiled_lsda_twist_average": ("qe", "O_tiling_sectors", ["-k", "pw", "--tiling", "2 1 1", "--twist-average"]),
    "trexio_restricted_non_gamma": ("trexio", "lithium_k025.h5", []),
    "trexio_lsda_twist_average": ("trexio", "oxygen_tiling_sectors_sphe.h5", ["--twist-average"]),
    "trexio_tiled_twist_average": (
        "trexio",
        "lithium_tiling_sectors.h5",
        ["--tiling", "2 1 1", "--twist-average", "-j3", "ao-small"],
    ),
}


@pytest.mark.heavy
@pytest.mark.parametrize("case", list(_INTEGER_CASES))
def test_occupation_equals_integer_for_integer_occupations(tmp_path, case, selection_warnings):
    """With integer occupations, occupation and integer convert to the same Hamiltonian and record, without warnings."""
    kind, name, options = _INTEGER_CASES[case]
    path = qe_example_files_root() / _QE[name] if kind == "qe" else _TREXIO / name
    command = ["qe", path] if kind == "qe" else ["trexio", "convert-to", path]
    records = []
    for selection in ORBITAL_SELECTIONS:
        out = tmp_path / f"{selection}.h5"
        result = _convert([*command, *options, "--orbital-selection", selection, "-o", out])
        assert result.exit_code == 0, (result.output, result.exception)
        records.append(load_orbital_selection(out))
    _assert_same_payload(tmp_path / "occupation.h5", tmp_path / "integer.h5")
    assert records[0].twists == records[1].twists
    assert (records[0].num_electron_up, records[0].num_electron_dn) == (records[1].num_electron_up, records[1].num_electron_dn)
    assert not records[1].warning_applied
    assert not [m for m in selection_warnings if m.startswith("orbital_selection=")]


@pytest.mark.light
@pytest.mark.parametrize(
    "case",
    ["qe_integer_smeared", "qe_lsda_free_magnetization", "trexio_integer_smeared", "trexio_spin_flow", "trexio_molecular"],
)
def test_fractional_and_non_integer_population_inputs_are_refused(tmp_path, case):
    """The default refuses fractional occupations; occupation refuses non-integer spin populations and molecular TREXIO."""
    if case.startswith("qe"):
        name = "Li_gamma" if case == "qe_integer_smeared" else "O-lsda_gamma"
        blocks = [_pad([0.55, 0.45], _qe_occupations(name)[0].size)] if name == "Li_gamma" else _qe_occupations(name)
        save = _qe_copy(tmp_path, name, blocks, tag=case, drop_magnetization=name != "Li_gamma")
        selection = "integer" if case == "qe_integer_smeared" else "occupation"
        command, message = (
            ["qe", save, "-k", "pw"],
            ("neither 0 nor 1" if selection == "integer" else "no fixed tot_magnetization"),
        )
    else:
        name = {"trexio_integer_smeared": "lithium_k025.h5", "trexio_spin_flow": "oxygen_tiling_sectors_sphe.h5"}.get(
            case, "H2_ae_ccpvdz_cart.h5"
        )
        occupation, spin, _ = _trexio_layout(name)
        if case == "trexio_integer_smeared":
            occupation[:3] = [1.4, 0.4, 0.2]
        elif case == "trexio_spin_flow":
            # Every k point holds 4.3 up and 1.7 down electrons: the spin populations are not 4 and 2.
            for k in range(4):
                up = np.flatnonzero(spin == 0)[k * 14 : k * 14 + 5]
                dn = np.flatnonzero(spin == 1)[k * 14 : k * 14 + 2]
                occupation[up] = [1, 1, 1, 1, 0.3]
                occupation[dn] = [1, 0.7]
        selection = "integer" if case == "trexio_integer_smeared" else "occupation"
        message = {
            "trexio_integer_smeared": "occupations must be integers",
            "trexio_spin_flow": "k-weighted up occupation is 4.3",
            "trexio_molecular": "applies to periodic TREXIO sources",
        }[case]
        command = ["trexio", "convert-to", _trexio_copy(tmp_path, name, occupation, tag=case)]
        if case == "trexio_spin_flow":
            command.append("--twist-average")
    result = _convert([*command, "--orbital-selection", selection, "-o", tmp_path / "refused.h5"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError) and message in str(result.exception)
    assert not (tmp_path / "refused.h5").exists()


def _metallic_tiled_conversion(tmp_path):
    """A smeared tiled QE conversion whose second k block is empty, and one well-conditioned configuration."""
    from tests.test_rs_kernel._rs_fixtures import draw_well_conditioned_cfg

    blocks, options, _ = _qe_route("Li_tiling_sectors")
    save = _qe_copy(tmp_path, "Li_tiling_sectors", blocks, tag="smeared")
    out = tmp_path / "metallic.h5"
    result = _convert(["qe", save, *options, "-j2", "0.7", "--orbital-selection", "occupation", "-o", out])
    assert result.exit_code == 0, (result.output, result.exception)
    ham = Hamiltonian_data.load_from_hdf5(out)
    sd = ham.wavefunction_data.geminal_data
    for provider in (sd.orb_data_up_spin, sd.orb_data_dn_spin):
        assert sorted(block.num_orbitals for block in provider.blocks) == [0, 2]
    up, dn = draw_well_conditioned_cfg(ham, seed=29, scale=0.6)
    return ham, up, dn


@pytest.mark.heavy
def test_metallic_tiled_conversion_energy_matches_explicit_supercell(tmp_path):
    """A smeared tiled QE conversion with an empty k block: the XLA energy equals the explicit supercell SD.

    Native Rust parity of the same conversion lives in
    ``tests/test_rs_kernel/test_orbital_selection_native.py``.
    """
    from jqmc._precision import get_tolerance_min
    from tests.test_jqmc_kernel.test_orbital_tiling_source_routes import _energy_components, _reference

    ham, up, dn = _metallic_tiled_conversion(tmp_path)
    actual = _energy_components(ham, up, dn)
    wanted = _energy_components(_reference(ham, "pw"), up, dn)
    atol, rtol = get_tolerance_min(
        (
            "tiling_eval",
            "tiling_grad",
            "tiling_lap",
            "ao_eval",
            "ao_grad_lap",
            "det_grad_lap",
            "jastrow_grad_lap",
            "coulomb",
            "local_energy",
        ),
        "medium",
    )
    np.testing.assert_allclose(actual, wanted, atol=atol, rtol=rtol)
