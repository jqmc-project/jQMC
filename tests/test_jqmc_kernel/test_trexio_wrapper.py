"""Unit tests for jqmc.trexio_wrapper element-vs-label handling.

TREXIO stores a nucleus' element identity (``nucleus_charge``, plus the
per-nucleus ``ecp_z_core`` when pseudised) separately from its free-form
``nucleus_label``. jQMC therefore reconstructs the atomic number from the
charge and keeps the raw label as ``atomic_labels`` -- so a QE-origin file
that tags magnetically inequivalent sites ('O' vs 'O1') round-trips without
ever parsing the label string for its element.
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

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from jax import numpy as jnp

pytestmark = [pytest.mark.with_chdir]
from jqmc._precision import get_tolerance
from jqmc.coulomb_potential import (
    Coulomb_potential_data,
    compute_ecp_coulomb_potential,
    compute_ecp_local_parts_all_pairs,
)
from jqmc.jastrow_factor import Jastrow_data
from jqmc.trexio_wrapper import read_trexio_file
from jqmc.wavefunction import Wavefunction_data

# water_ccecp: O (ccECP, z_core=2) + 2 H. nucleus_charge stores the *valence*
# charge (O -> 6.0), so the full Z = 6 + z_core(2) = 8 exercises the
# charge+z_core reconstruction, not a trivial round(charge).
_WATER = Path(__file__).resolve().parents[1] / "trexio_example_files" / "water_ccecp_ccpvqz.h5"
requires_water = pytest.mark.skipif(not _WATER.is_file(), reason="water_ccecp_ccpvqz.h5 fixture not present")
_RUST_FP64_ONLY = pytest.mark.skip_mixed_precision(
    reason="the Rust route computes in fp64 only; mixed precision on it is refused",
    alternative_guarantee_ref="IMPL-DRVH-RUST-ROUTE-MIXED-REFUSAL-001",
)


class TestTrexioElementVsLabel:
    @pytest.mark.light
    @requires_water
    def test_untagged_fixture_element_equals_label(self):
        """Baseline: an untagged file yields element_symbols == atomic_labels."""
        sd = read_trexio_file(str(_WATER), store_tuple=True)[0]
        assert tuple(sd.atomic_labels) == ("O", "H", "H")
        assert tuple(sd.element_symbols) == ("O", "H", "H")
        assert tuple(sd.atomic_numbers) == (8, 1, 1)

    @pytest.mark.light
    @requires_water
    def test_tagged_label_splits_from_element(self, tmp_path):
        """An AFM-style 'O1' tag must keep element='O' (from charge+z_core)
        while preserving the raw 'O1' as the atomic_label.
        """
        tagged = tmp_path / "water_tagged.h5"
        shutil.copy(_WATER, tagged)
        with h5py.File(tagged, "r+") as h:
            ds = h["nucleus/nucleus_label"]
            vals = [v for v in ds[()]]
            vals[0] = b"O1"  # relabel the oxygen site
            ds[...] = np.array(vals, dtype=ds.dtype)

        sd = read_trexio_file(str(tagged), store_tuple=True)[0]
        # Raw label preserved verbatim ...
        assert tuple(sd.atomic_labels) == ("O1", "H", "H")
        # ... but the element is recovered from the charge (6.0) + ecp_z_core (2),
        # never by parsing the 'O1' string (which would be unmappable).
        assert tuple(sd.element_symbols) == ("O", "H", "H")
        assert tuple(sd.atomic_numbers) == (8, 1, 1)


_TREXIO_DIR = Path(__file__).resolve().parents[1] / "trexio_example_files"
_ECP_TERM_KEYS = ("ecp_ang_mom", "ecp_nucleus_index", "ecp_exponent", "ecp_coefficient", "ecp_power")


def _read_ecp_terms(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with h5py.File(path, "r") as h:
        g = h["ecp"]
        return g["ecp_max_ang_mom_plus_1"][()], g["ecp_z_core"][()], {k: g[k][()] for k in _ECP_TERM_KEYS}


def _write_ecp_terms(path: Path, terms: dict[str, np.ndarray]) -> None:
    with h5py.File(path, "r+") as h:
        g = h["ecp"]
        for k in _ECP_TERM_KEYS:
            dtype = g[k].dtype
            del g[k]
            g.create_dataset(k, data=np.asarray(terms[k], dtype=dtype))
        g.attrs["ecp_num"] = np.int64(len(terms["ecp_ang_mom"]))


def _drop_local_channel(path: Path) -> None:
    """Cl2 ccECP without its local terms: the layout PySCF writes for a zero local part (Cu ECP10MDF)."""
    lmax_p1, _, terms = _read_ecp_terms(path)
    keep = terms["ecp_ang_mom"] != lmax_p1[terms["ecp_nucleus_index"]]
    _write_ecp_terms(path, {k: v[keep] for k, v in terms.items()})


def _vanishing_ecp_on_second_atom(path: Path) -> None:
    """H2 with H ccECP on atom 0 and PySCF's vanishing ECP (one ang_mom 0 zero term) on atom 1."""
    lmax_p1, z_core, terms = _read_ecp_terms(path)
    assert lmax_p1[1] == 1 and z_core[1] == 0
    keep = terms["ecp_nucleus_index"] == 0
    vanishing = {"ecp_ang_mom": 0, "ecp_nucleus_index": 1, "ecp_exponent": 1.0, "ecp_coefficient": 0.0, "ecp_power": 0}
    _write_ecp_terms(path, {k: np.append(v[keep], vanishing[k]) for k, v in terms.items()})


def _without_placeholder_atoms(lmax_p1: np.ndarray, z_core: np.ndarray, terms: dict[str, np.ndarray]):
    """Drop the rows of every atom with z_core 0 and only zero coefficients (an all-electron atom)."""
    nuc, coef = terms["ecp_nucleus_index"], terms["ecp_coefficient"]
    placeholder = [a for a in range(len(lmax_p1)) if z_core[a] == 0 and np.all(coef[nuc == a] == 0.0)]
    keep = ~np.isin(nuc, placeholder)
    lmax_p1 = np.array(lmax_p1, copy=True)
    lmax_p1[placeholder] = 0
    return lmax_p1, {k: np.asarray(v)[keep] for k, v in terms.items()}


_ABSENT_LOCAL_CHANNEL_CASES = {
    "local-channel-dropped": ("Cl2_ecp_ccpvtz_cart.h5", _drop_local_channel),
    "pyscf-vanishing-ecp": ("H2_ecp_ccpvdz_cart.h5", _vanishing_ecp_on_second_atom),
}


@pytest.mark.light
@pytest.mark.gdd_electron_configuration(
    mode="required", position_source="seeded-random", reason="ECP energies are evaluated at fixed electron positions."
)
@pytest.mark.parametrize("case", ["local-channel-dropped", "pyscf-vanishing-ecp"])
def test_absent_ecp_local_channel_reads_as_explicit_zero_local_term(tmp_path, case):
    """An ECP atom with no term tagged max_ang_mom_plus_1 has V_loc = 0.

    The reader output passes the strict sanity check, and its ECP local part and
    total ECP energy equal those of the same terms plus an explicit zero local
    term (ang_mom = max_ang_mom_plus_1, coefficient 0, exponent 1, power 0)
    appended after all terms, built here from the raw HDF5 arrays. An atom
    whose terms are all zero and whose core is empty (PySCF's vanishing ECP)
    is all-electron, so the reference carries no rows for it.
    """
    fixture, edit = _ABSENT_LOCAL_CHANNEL_CASES[case]
    path = tmp_path / fixture
    shutil.copy(_TREXIO_DIR / fixture, path)
    edit(path)

    structure_data, _, _, _, geminal_data, coulomb_read = read_trexio_file(str(path), store_tuple=True)
    coulomb_read.sanity_check()

    lmax_p1, z_core, terms = _read_ecp_terms(path)
    ang, nuc = terms["ecp_ang_mom"], terms["ecp_nucleus_index"]
    absent = [a for a in range(len(lmax_p1)) if np.any(nuc == a) and not np.any((nuc == a) & (ang == lmax_p1[a]))]
    assert absent, "the edited fixture must lack a local channel"
    zero_local = {
        "ecp_ang_mom": lmax_p1[absent],
        "ecp_nucleus_index": absent,
        "ecp_exponent": [1.0] * len(absent),
        "ecp_coefficient": [0.0] * len(absent),
        "ecp_power": [0] * len(absent),
    }
    ref = {k: np.append(v, zero_local[k]) for k, v in terms.items()}
    lmax_p1, ref = _without_placeholder_atoms(lmax_p1, z_core, ref)
    coulomb_ref = Coulomb_potential_data(
        structure_data=structure_data,
        ecp_flag=True,
        z_cores=tuple(z_core),
        max_ang_mom_plus_1=tuple(lmax_p1),
        num_ecps=len(ref["ecp_ang_mom"]),
        ang_moms=tuple(ref["ecp_ang_mom"]),
        nucleus_index=tuple(ref["ecp_nucleus_index"]),
        exponents=tuple(ref["ecp_exponent"]),
        coefficients=tuple(ref["ecp_coefficient"]),
        powers=tuple(ref["ecp_power"] + 2),
    )
    coulomb_ref.sanity_check()

    wavefunction_data = Wavefunction_data(
        geminal_data=geminal_data,
        jastrow_data=Jastrow_data(jastrow_one_body_data=None, jastrow_two_body_data=None, jastrow_three_body_data=None),
    )
    rng = np.random.default_rng(0)
    atoms = np.asarray(structure_data.positions, dtype=np.float64)
    n_up, n_dn = geminal_data.num_electron_up, geminal_data.num_electron_dn
    r_up_carts = jnp.array(atoms[rng.integers(len(atoms), size=n_up)] + rng.normal(scale=0.5, size=(n_up, 3)))
    r_dn_carts = jnp.array(atoms[rng.integers(len(atoms), size=n_dn)] + rng.normal(scale=0.5, size=(n_dn, 3)))

    def ecp_energies(coulomb_potential_data):
        local = compute_ecp_local_parts_all_pairs(coulomb_potential_data, r_up_carts, r_dn_carts)
        total = compute_ecp_coulomb_potential(
            coulomb_potential_data=coulomb_potential_data,
            wavefunction_data=wavefunction_data,
            r_up_carts=r_up_carts,
            r_dn_carts=r_dn_carts,
            RT=jnp.eye(3),
        )
        return np.asarray(local), np.asarray(total)

    local_read, total_read = ecp_energies(coulomb_read)
    local_ref, total_ref = ecp_energies(coulomb_ref)
    assert np.all(np.isfinite([local_read, total_read, local_ref, total_ref]))
    atol, rtol = get_tolerance("coulomb", "strict")
    np.testing.assert_allclose(local_read, local_ref, atol=atol, rtol=rtol)
    np.testing.assert_allclose(total_read, total_ref, atol=atol, rtol=rtol)


def _vanishing_ecp_on_hydrogens(path: Path) -> list[int]:
    """Water with the O ccECP kept and each H written as PySCF's vanishing ECP (one zero ang_mom 0 term)."""
    lmax_p1, z_core, terms = _read_ecp_terms(path)
    hydrogens = [a for a in range(len(z_core)) if a != 0]
    assert z_core[0] > 0 and all(lmax_p1[a] == 1 and z_core[a] == 0 for a in hydrogens)
    keep = terms["ecp_nucleus_index"] == 0
    n = len(hydrogens)
    vanishing = {
        "ecp_ang_mom": [0] * n,
        "ecp_nucleus_index": hydrogens,
        "ecp_exponent": [1.0] * n,
        "ecp_coefficient": [0.0] * n,
        "ecp_power": [0] * n,
    }
    _write_ecp_terms(path, {k: np.append(v[keep], vanishing[k]) for k, v in terms.items()})
    return hydrogens


def _pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector(tmp_path, backend):
    """A PySCF vanishing-ECP atom is all-electron and projects nothing.

    Water with the O ccECP and each H written as PySCF's vanishing ECP (z_core
    0, one zero ang_mom 0 term), i.e. all-electron hydrogens next to an ECP
    atom. Every electron is nearer an H than the O, so with the
    nearest-neighbour projector (NN=1) each electron must still project onto
    the O, the only centre with an ECP. Reference: the projector summed over
    every nucleus (NN = number of nuclei) on the raw HDF5 terms plus an
    explicit zero local term per H, where the H zero terms contribute nothing;
    the reader output at NN=1 must equal it on the XLA and the native backend,
    judged at the strict tolerance of the zones on the path (Coulomb, AO and
    determinant evaluation) in the active precision mode. The native backend
    computes in fp64 only, so its case runs in full precision only.
    """
    from jqmc._precision import get_tolerance_min
    from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors, octahedron_sym_mesh_Nv6

    path = tmp_path / _WATER.name
    shutil.copy(_WATER, path)
    hydrogens = _vanishing_ecp_on_hydrogens(path)

    structure_data, _, _, _, geminal_data, coulomb_read = read_trexio_file(str(path), store_tuple=True)
    coulomb_read.sanity_check()

    lmax_p1, z_core, terms = _read_ecp_terms(path)
    n = len(hydrogens)
    zero_local = {
        "ecp_ang_mom": lmax_p1[hydrogens],
        "ecp_nucleus_index": hydrogens,
        "ecp_exponent": [1.0] * n,
        "ecp_coefficient": [0.0] * n,
        "ecp_power": [0] * n,
    }
    raw = {k: np.append(v, zero_local[k]) for k, v in terms.items()}
    coulomb_all_centres = Coulomb_potential_data(
        structure_data=structure_data,
        ecp_flag=True,
        z_cores=tuple(z_core),
        max_ang_mom_plus_1=tuple(lmax_p1),
        num_ecps=len(raw["ecp_ang_mom"]),
        ang_moms=tuple(raw["ecp_ang_mom"]),
        nucleus_index=tuple(raw["ecp_nucleus_index"]),
        exponents=tuple(raw["ecp_exponent"]),
        coefficients=tuple(raw["ecp_coefficient"]),
        powers=tuple(raw["ecp_power"] + 2),
    )
    coulomb_all_centres.sanity_check()

    wavefunction_data = Wavefunction_data(geminal_data=geminal_data, jastrow_data=Jastrow_data())
    atoms = np.asarray(structure_data.positions, dtype=np.float64)
    n_up, n_dn = geminal_data.num_electron_up, geminal_data.num_electron_dn
    # Just past each O-H bond midpoint (inside the O projector's range), displaced perpendicular to the bond.
    # Every electron has its own bond fraction, offset and golden-angle direction: the Slater matrix stays well
    # conditioned (cond ~6e2). A symmetric layout makes it nearly singular (cond ~7e7), and the fp32 AO rounding
    # of mixed precision then dominates a quadrature sum that cancels 600-fold.
    electrons = []
    for i in range(n_up + n_dn):
        bond = atoms[hydrogens[i % n]] - atoms[0]
        perp = np.linalg.qr(np.column_stack([bond, [0.3, 0.5, 0.8], [0.9, -0.1, 0.2]]))[0][:, 1:]
        angle = 2.0 * np.pi * 0.618 * i
        side = (0.05 + 0.05 * i) * (np.cos(angle) * perp[:, 0] + np.sin(angle) * perp[:, 1])
        electrons.append(atoms[0] + (0.51 + 0.005 * i) * bond + side)
    electrons = np.asarray(electrons)
    for r in electrons:
        d = np.linalg.norm(atoms - r, axis=1)
        assert d[0] > d[hydrogens].min()
    r_up, r_dn = electrons[:n_up], electrons[n_up:]
    RT = np.eye(3)

    reference = float(
        compute_ecp_non_local_parts_nearest_neighbors(
            coulomb_all_centres, wavefunction_data, jnp.array(r_up), jnp.array(r_dn), jnp.array(RT), NN=len(atoms), Nv=6
        )[-1]
    )
    if backend == "xla":
        value = float(
            compute_ecp_non_local_parts_nearest_neighbors(
                coulomb_read, wavefunction_data, jnp.array(r_up), jnp.array(r_dn), jnp.array(RT), NN=1, Nv=6
            )[-1]
        )
    else:
        import jqmc_rs

        w = np.array(octahedron_sym_mesh_Nv6.weights, dtype=np.float64)
        gp = np.array(octahedron_sym_mesh_Nv6.grid_points, dtype=np.float64) @ RT
        value = float(
            jqmc_rs.compute_ecp_nonlocal_parts_all_pairs(
                geminal_data, wavefunction_data.jastrow_data, coulomb_read, r_up, r_dn, w, gp, False, 1
            )
        )
    assert np.isfinite(reference) and abs(reference) > 0.0
    atol, rtol = get_tolerance_min(("coulomb", "ao_eval", "det_eval", "det_ratio"), "strict")
    np.testing.assert_allclose(value, reference, atol=atol, rtol=rtol)


@pytest.mark.light
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="every electron sits on an O-H bond nearer the all-electron H than the ECP O.",
)
def test_pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector(tmp_path):
    """XLA route of ``_pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector``."""
    _pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector(tmp_path, backend="xla")


@_RUST_FP64_ONLY
@pytest.mark.light
@pytest.mark.gdd_electron_configuration(
    mode="required",
    position_source="explicit",
    reason="every electron sits on an O-H bond nearer the all-electron H than the ECP O.",
)
def test_pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector_rust(tmp_path):
    """Rust route of ``_pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector``; the Rust route computes in fp64 only."""
    _pyscf_vanishing_ecp_atom_does_not_displace_the_nonlocal_projector(tmp_path, backend="rust")
