"""Native complex-twist ECP mesh kernels on a twist fixture with a J3 (issue #757).

Several native complex-twist kernels used to form the ECP / discretized-hop Jastrow
ratio ``exp(J(R') - J(R))`` from two whole ``jastrow_value_complex`` values (issue
#757). The Rust route computes in fp64 only, so these tests check the native routes
in full precision:

* the mesh-force / mesh-strain fallbacks of ``gfmc_forces``
  (``gfmc_ecp_nonlocal_force_complex`` incl. its grouped ``MeshJasC`` path, which
  only a Cartesian determinant selects, and ``gfmc_ecp_nonlocal_strain_complex``),
  taken whenever the wavefunction carries a J3 (the one-electron Jastrow mesh covers J1/J2/DTN only). Production reaches
  them through the MCMC force / stress batch entries
  (``NativeObsCtx.grad_e_L_pbc_complex_batch`` / ``grad_e_L_eps_pbc_complex_batch``)
  and the GFMC force / stress fold;
* the free ``complex_stress`` ECP non-local force / strain kernels
  (``grad_V_ecp_nonlocal_wrt_R_withJ_complex`` /
  ``grad_V_ecp_nonlocal_wrt_strain_withJ_complex``);
* the production complex ECP energy entry ``compute_ecp_nonlocal_withJ_complex``,
  the reference branch of ``compute_ecp_nonlocal_mesh_complex`` and the reference
  discretized-kinetic hops of the complex LRDMC e_L
  (``_gfmc_lrdmc_ecp_complex(..., fast=False)``, the injected-rotation chain).

Fixture: ``twist_sphepgto_j123`` (lithium_k025.h5, bcc Li ccECP,
k = (1/4, 1/4, 1/4), complex sphe-pGTO single determinant, exp J1/J2 and a
complex Bloch pGTO J3), the three ``_walker_batch(seed=0)`` walkers and the three
production per-walker rotations of ``test_batch_mesh_per_walker`` on the default
Nv mesh.

* ``test_twist_ecp_mesh_kernels_are_live_and_match_xla``: every route's outputs are
  finite and live; the native MCMC force / stress equal XLA at the strict float64
  budget; the grouped route counter shows which mesh-force reduction ran.
* ``test_twist_ecp_reference_routes_match_full_precision_rebuild``: the native production
  non-local ECP energy equals XLA's holomorphic ECP sum at the
  strict float64 budget; it and the reference LRDMC ``b_L`` are finite and live.
  The XLA mixed-against-full check of the same fixture is in
  ``tests/test_jqmc_kernel/test_complex_ecp_mesh_jastrow_ratio_zone_xla.py``.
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

import jqmc_rs
from jqmc._precision import get_tolerance_min
from jqmc._setting import Nv_default
from jqmc.coulomb_potential import compute_ecp_non_local_parts_nearest_neighbors_holomorphic
from jqmc.derivatives import assemble
from tests.test_rs_kernel import test_batch_mesh_per_walker as per_walker
from tests.test_rs_kernel._native_precision_fidelity import full_source_hamiltonian_factory
from tests.test_rs_kernel._rs_fixtures import rs_ham
from tests.test_rs_kernel.test_mcmc_observables import _geminal_inv, _is_complex, _walker_batch

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.with_chdir]

_PATTERN = "twist_sphepgto_j123"
# Index of ``jqmc_rs.gfmc_route_counters()`` (append-only list in gfmc.rs): grouped complex
# mesh-force candidates served by the fallback ``MeshJasC::ratio``.
_CPLX_ECPF_GROUPED_JAS_RATIOS = 70
_ALAT = 0.3
_NN = 1
# Zones float64 in BOTH modes that these outputs cross; their strict budget is the
# float64 strict budget in a full and in a mixed run alike.
_ZONES_F64 = (
    "ao_bloch_eval",
    "mo_eval",
    "mo_grad",
    "det_eval",
    "det_grad_lap",
    "det_ratio",
    "jastrow_ratio",
    "coulomb",
    "ewald",
)
# Every zone of the reference ECP energy / LRDMC b_L at a twist (float64 in both modes).
_ZONES_REFERENCE = ("ao_bloch_eval", "mo_eval", "det_eval", "det_ratio", "jastrow_ratio", "coulomb")


def _cartesian_determinant_ham():
    """``twist_sphepgto_j123`` with ONLY the determinant converted to Cartesian AOs.

    The production ``geminal_data.to_cartesian()`` conversion; the active complex
    spherical J3, walkers and rotations are unchanged. A Cartesian determinant passes
    the ``mesh_vgs::supported`` gate, so the complex mesh force runs the GROUPED
    reduction (``ecp_nl_force_complex_grouped``), whose J3 fallback ratio is
    ``MeshJasC::ratio``; the spherical fixture never reaches it.
    """
    ham = rs_ham(_PATTERN)
    wf = ham.wavefunction_data
    return ham.replace(wavefunction_data=wf.replace(geminal_data=wf.geminal_data.to_cartesian()))


_BUILDERS = {
    "mcmc_force_stress": lambda: rs_ham(_PATTERN),
    "mcmc_force_stress_cart_grouped": _cartesian_determinant_ham,
    "gfmc_force_stress": lambda: rs_ham(_PATTERN),
    "free_force_strain": lambda: rs_ham(_PATTERN),
    "reference_energy": lambda: rs_ham(_PATTERN),
}
_MCMC_ROUTES = ("mcmc_force_stress", "mcmc_force_stress_cart_grouped")


def _case(ham):
    """Walkers, per-walker rotations and swept-style inverses of the fixture."""
    assert _is_complex(ham) and bool(ham.coulomb_potential_data.ecp_flag)
    jas = ham.wavefunction_data.jastrow_data
    assert jas.jastrow_three_body_data is not None, "the J3 leaf is what selects the mesh fallbacks"
    nw = per_walker._NW
    r_up, r_dn = _walker_batch(ham, nw=nw, seed=0)
    r_up, r_dn = np.ascontiguousarray(r_up), np.ascontiguousarray(r_dn)
    rts = per_walker._distinct_rotations(nw)
    ginv = np.stack([_geminal_inv(ham, r_up[w], r_dn[w]) for w in range(nw)]).astype(np.complex128)
    return r_up, r_dn, rts, ginv


def _native_route(ham, route):
    """Native outputs of one route."""
    wf, cp = ham.wavefunction_data, ham.coulomb_potential_data
    gd, jd = wf.geminal_data, wf.jastrow_data
    r_up, r_dn, rts, ginv = _case(ham)
    nw = per_walker._NW
    out = {"r_up": r_up, "r_dn": r_dn}
    if route in _MCMC_ROUTES:
        jqmc_rs.gfmc_route_counters_reset()
        ctx = jqmc_rs.build_obs_ctx(gd, jd, cp, True, True, True, want_force=True, want_gfmc=False, want_param_deriv=False)
        gp_all = per_walker._GP @ rts
        g_r, g_up, g_dn = (
            np.asarray(x, float) for x in ctx.grad_e_L_pbc_complex_batch(r_up, r_dn, per_walker._W, gp_all, ginv)
        )
        out["force_R"], out["force_r"] = g_r, np.concatenate([g_up, g_dn], axis=1)
        out["stress"] = np.asarray(ctx.grad_e_L_eps_pbc_complex_batch(r_up, r_dn, per_walker._W, gp_all, ginv), float)
        grouped_ratios = int(jqmc_rs.gfmc_route_counters()[_CPLX_ECPF_GROUPED_JAS_RATIOS])
        if route == "mcmc_force_stress_cart_grouped":
            assert grouped_ratios > 0, "the Cartesian-determinant case must reach the grouped MeshJasC::ratio"
        else:
            assert grouped_ratios == 0, "the spherical fixture takes the per-candidate mesh-force path"
        return out
    rows = {}
    for w in range(nw):
        gp = per_walker._GP @ rts[w]
        if route == "gfmc_force_stress":
            f = jqmc_rs._gfmc_grad_e_L_ecp_pbc_complex(
                gd, jd, cp, r_up[w], r_dn[w], _ALAT, rts[w], per_walker._W, per_walker._GP, _NN
            )
            rows.setdefault("force", []).append(np.concatenate([np.ravel(np.asarray(x, float)) for x in f]))
            s = jqmc_rs._gfmc_stress_ecp_pbc_complex(
                gd, jd, cp, r_up[w], r_dn[w], _ALAT, rts[w], per_walker._W, per_walker._GP, _NN
            )
            rows.setdefault("stress", []).append(np.asarray(s, float))
        elif route == "free_force_strain":
            f = jqmc_rs.grad_V_ecp_nonlocal_wrt_R_withJ_complex(gd, jd, cp, r_up[w], r_dn[w], per_walker._W, gp)
            rows.setdefault("force", []).append(np.asarray(f, float))
            s = jqmc_rs.grad_V_ecp_nonlocal_wrt_strain_withJ_complex(gd, jd, cp, r_up[w], r_dn[w], per_walker._W, gp)
            rows.setdefault("strain", []).append(np.asarray(s, float))
        elif route == "reference_energy":
            rows.setdefault("vnl", []).append(
                complex(*jqmc_rs.compute_ecp_nonlocal_withJ_complex(gd, jd, cp, r_up[w], r_dn[w], per_walker._W, gp))
            )
            e_re, e_im, b_re, b_im, _ = jqmc_rs._gfmc_lrdmc_ecp_complex(
                gd, jd, cp, r_up[w], r_dn[w], _ALAT, rts[w], per_walker._W, per_walker._GP, _NN, False, False
            )
            rows.setdefault("lrdmc_e_L", []).append(complex(e_re, e_im))
            rows.setdefault("lrdmc_b_L", []).append(complex(b_re, b_im))
        else:
            raise AssertionError(route)
    out.update({k: np.stack(v) if np.ndim(v[0]) else np.asarray(v) for k, v in rows.items()})
    return out


def _xla_mcmc_force_stress(ham):
    """XLA dE_L/d(R, r, eps) of the same walkers and rotations (full-precision reference)."""
    r_up, r_dn, rts, ginv = _case(ham)
    f_r, f_e, s = [], [], []
    for w in range(per_walker._NW):
        args = (ham, jnp.asarray(r_up[w]), jnp.asarray(r_dn[w]), rts[w])
        gi = jnp.asarray(ginv[w])
        f_r.append(np.real(np.asarray(assemble.compute_grad_e_L(*args, wrt="R", geminal_inv=gi))))
        g_up, g_dn = assemble.compute_grad_e_L(*args, wrt="r", geminal_inv=gi)
        f_e.append(np.concatenate([np.real(np.asarray(g_up)), np.real(np.asarray(g_dn))]))
        s.append(np.real(np.asarray(assemble.compute_grad_e_L(*args, wrt="eps", geminal_inv=gi))))
    return {"force_R": np.stack(f_r), "force_r": np.stack(f_e), "stress": np.stack(s)}


_ROUTES = [
    pytest.param("mcmc_force_stress", marks=pytest.mark.light, id="mcmc_force_stress"),
    pytest.param("mcmc_force_stress_cart_grouped", marks=pytest.mark.light, id="mcmc_force_stress_cart_grouped"),
    pytest.param("gfmc_force_stress", marks=pytest.mark.heavy, id="gfmc_force_stress"),
    pytest.param("free_force_strain", marks=pytest.mark.heavy, id="free_force_strain"),
    pytest.param("reference_energy", marks=pytest.mark.heavy, id="reference_energy"),
]


@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
@pytest.mark.parametrize("route", _ROUTES)
def test_twist_ecp_mesh_kernels_are_live_and_match_xla(route):
    """Native twist ECP mesh outputs are finite and live; the MCMC force / stress equal XLA.

    ``twist_sphepgto_j123``, ``_walker_batch(seed=0)`` walkers, the production
    per-walker rotations, default Nv mesh, NN = 1, ``alat = 0.3``, on a Hamiltonian
    loaded from the serialized full input. Every output must be finite and live. The
    native MCMC force / stress must equal XLA on the same Hamiltonian at the strict
    float64 budget. ``mcmc_force_stress_cart_grouped`` is the same input with only the
    determinant converted to Cartesian AOs, which selects the grouped mesh-force
    reduction; a native route counter must show that its fallback ratio
    ``MeshJasC::ratio`` ran (and that the spherical case does not reach it).
    """
    factory = full_source_hamiltonian_factory(_BUILDERS[route])
    reference_ham = factory()
    reference = _native_route(reference_ham, route)
    xla = _xla_mcmc_force_stress(reference_ham) if route in _MCMC_ROUTES else None
    atol, rtol = get_tolerance_min(_ZONES_F64, "strict")
    for key in sorted(set(reference) - {"r_up", "r_dn"}):
        ref = np.asarray(reference[key])
        assert ref.shape[0] == per_walker._NW, (key, ref.shape)
        assert np.all(np.isfinite(ref)), f"{route} {key}: non-finite"
        assert np.max(np.abs(ref)) > 1.0, f"{route} {key}: inactive output"
        if xla is not None:
            # Independent implementation of the same full-precision quantity.
            np.testing.assert_allclose(ref, xla[key], atol=atol, rtol=rtol, err_msg=f"{route} {key}: native full vs XLA full")


def _reference_energies(ham):
    """Native production ECP energy / reference LRDMC b_L and XLA's holomorphic ECP sum."""
    nw = per_walker._NW
    native = _native_route(ham, "reference_energy")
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
    return {**native, "xla_vnl": np.asarray(xla)}


@pytest.mark.light
@pytest.mark.gdd_electron_configuration(mode="required", position_source="seeded-random")
@pytest.mark.parametrize("backend", ["native"])
def test_twist_ecp_reference_routes_match_full_precision_rebuild(backend):
    """The native twist production ECP energy equals XLA's; the reference LRDMC b_L is finite and live.

    Same fixture, walkers and rotations as above, on a Hamiltonian loaded from the
    serialized full input. Native: the ECP non-local energy of
    ``compute_ecp_nonlocal_withJ_complex`` (the production rank-1 route) must equal
    XLA's holomorphic nearest-neighbour ECP sum at the strict float64 budget of its
    zones, and ``b_L`` of the reference LRDMC branch ``_gfmc_lrdmc_ecp_complex(...,
    fast=False)`` (reference discretized hops) must be finite and live, as must the
    energy. The XLA mixed-against-full check of this fixture is
    ``tests/test_jqmc_kernel/test_complex_ecp_mesh_jastrow_ratio_zone_xla.py``.
    """
    full = _reference_energies(full_source_hamiltonian_factory(lambda: rs_ham(_PATTERN))())
    atol, rtol = get_tolerance_min(_ZONES_REFERENCE, "strict")
    np.testing.assert_allclose(full["vnl"], full["xla_vnl"], atol=atol, rtol=rtol, err_msg="native full vs XLA full ECP energy")
    for key in ("vnl", "lrdmc_b_L"):
        ref = np.asarray(full[key])
        assert ref.shape == (per_walker._NW,)
        assert np.all(np.isfinite(ref)), f"{key}: non-finite"
        assert np.max(np.abs(ref)) > 1.0, f"{key}: inactive"
