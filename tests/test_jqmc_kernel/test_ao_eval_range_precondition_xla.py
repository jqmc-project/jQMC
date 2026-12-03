"""XLA rows moved from ``tests/test_rs_kernel/test_ao_eval_range_precondition.py``: the Rust route computes in fp64 only, these rows run in both precision modes."""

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

from __future__ import annotations


from jqmc.atomic_orbital import AOs_sphe_gto_data
from jqmc.atomic_orbital import AOs_sphe_pgto_data
from jqmc.structure import Structure_data
from jqmc.atomic_orbital import build_AOs_sphe_pgto_complex_data
from jqmc.atomic_orbital import compute_AOs
from jqmc._precision import get_dtype_np
from jqmc._precision import get_tolerance
from jqmc._precision import get_tolerance_min
from math import sqrt
from tests.test_rs_kernel.test_ao_eval_range_precondition import (
    _BOUNDARY_FAMILIES,
    _COEFFICIENT_FAMILIES,
    _COEFFICIENT_GRID,
    _COEFFICIENT_REJECT_CASES,
    _PARTNER_COEFFICIENT,
    _PARTNER_EXPONENT,
    _PBC_SPHE_CELL,
    _PBC_SPHE_FAMILIES,
    _PBC_SPHE_TWIST,
    _POLYNOMIAL_DROP,
    _SCAN_EXPONENT_RATIO,
    _cart_kwargs,
    _cart_value,
    _contracted_values,
    _contraction_violations,
    _range_limits,
    _shell_points,
    _sphe_kwargs,
    _sphe_m0_value,
    _structure,
)

from jqmc.atomic_orbital import AOEvalRangeError
from jqmc.atomic_orbital import AOs_cart_gto_data
from jqmc.atomic_orbital import check_ao_eval_value_range
from jqmc.hamiltonians import _load_dataclass_from_hdf5
from jqmc.jastrow_factor import Jastrow_data
from jqmc.jastrow_factor import Jastrow_three_body_data
from jqmc.jqmc_mcmc import MCMC
from jqmc.molecular_orbital import MOs_data
from jqmc.trexio_wrapper import read_trexio_file
from math import exp
from math import lgamma
from math import log
from math import pi
import h5py
import numpy as np
import os
import pytest
from tests.test_rs_kernel.test_ao_eval_range_precondition import (
    _FIXTURES,
    _FIXTURE_DIR,
    _ILL_CONDITIONED_A,
    _ILL_CONDITIONED_CASES,
    _REJECT_CASES,
    _ao_eval_is_narrow,
    _build_leaf,
    _build_orbitals,
    _cancelling_pair,
    _contracted_leaf,
    _exact_unit_norm,
    _reference_violations,
    _stored,
    _x82_hamiltonian,
)

pytestmark = pytest.mark.with_chdir


@pytest.mark.light
@pytest.mark.parametrize("case", list(_REJECT_CASES))
def test_ao_eval_range_precondition_rejects_unrepresentable_mixed_basis(case):
    """Mixed precision rejects an AO basis whose float32 factors leave the range; full builds it.

    The independent analytic reference must find at least one float32-range violation for every
    case in mixed precision. In mixed precision configuring the AO leaf into an orbital set
    (``MOs_data.build``) and ``check_ao_eval_value_range`` must raise ``AOEvalRangeError`` naming the atom, l, component and
    exponent of an offending primitive and suggesting full precision; before the precondition
    it returned a leaf whose AO values were silently wrong (Inf, NaN, 0 or rescaled). In full
    precision the same leaf builds and validates and ``check_ao_eval_value_range`` is a no-op.
    """
    kind, comps, a, periodic = _REJECT_CASES[case]
    if _ao_eval_is_narrow():
        refs = (
            [_reference_violations("cart", n, _stored(a)) for n in comps]
            if kind == "cart"
            else [_reference_violations("sphe", comps, _stored(a))]
        )
        assert any(refs), f"{case}: the analytic reference finds the primitive representable"
        aos = _build_leaf(kind, comps, a, periodic)
        with pytest.raises(AOEvalRangeError):
            check_ao_eval_value_range(aos)
        with pytest.raises(AOEvalRangeError) as excinfo:
            _build_orbitals(aos)
        message = str(excinfo.value)
        l_tot = sum(comps[0]) if kind == "cart" else comps
        assert "atom N1" in message
        assert f"l={l_tot}," in message
        assert f"exponent={_stored(a):.6g}" in message
        assert "full" in message
        assert isinstance(excinfo.value, ValueError)
    else:
        aos = _build_leaf(kind, comps, a, periodic)
        check_ao_eval_value_range(aos)
        _build_orbitals(aos)


@pytest.mark.light
def test_ao_eval_range_precondition_guards_driver_and_j3_setup():
    """The x^82 example is rejected at MCMC construction and as a J3 basis in mixed precision.

    In mixed precision the MCMC constructor (which validates the Hamiltonian after the precision
    mode is configured, and serves the XLA and Rust backends alike) must raise
    ``AOEvalRangeError`` instead of producing the silently wrong local energies of the x^82
    driver probe, and a J3 factor on the same basis must fail its ``sanity_check``. In full
    precision both validate.
    """
    hamiltonian = _x82_hamiltonian()
    aos = hamiltonian.wavefunction_data.geminal_data.orb_data_up_spin.aos_data
    j3 = Jastrow_three_body_data.init_jastrow_three_body_data(orb_data=aos)
    if _ao_eval_is_narrow():
        with pytest.raises(AOEvalRangeError):
            MCMC(hamiltonian_data=hamiltonian, num_walkers=2, mcmc_seed=34, Dt=0.3, epsilon_AS=0.0)
        with pytest.raises(AOEvalRangeError):
            j3.sanity_check()
        with pytest.raises(AOEvalRangeError):
            hamiltonian.sanity_check()
    else:
        hamiltonian.sanity_check()
        j3.sanity_check()
        MCMC(hamiltonian_data=hamiltonian, num_walkers=2, mcmc_seed=34, Dt=0.3, epsilon_AS=0.0)


@pytest.mark.light
@pytest.mark.parametrize("fixture", _FIXTURES)
def test_ao_eval_range_precondition_accepts_committed_fixtures(fixture):
    """Every committed TREXIO / Jastrow basis fixture loads and validates in full and mixed.

    The realistic bases (all-electron up to Ar with s exponents ~1.5e5, ECP bases up to g
    functions, periodic Gamma / twisted / multi-k, Cartesian and spherical) must not trip the
    precondition: the TREXIO reader (which validates its AO leaf), the MO / geminal
    ``sanity_check`` and an explicit ``check_ao_eval_value_range`` all succeed, and the
    independent analytic reference finds every primitive representable.
    """
    path = os.path.join(_FIXTURE_DIR, fixture)
    if fixture.startswith("jastrow_data_"):
        with h5py.File(path, "r") as f:
            jastrow = _load_dataclass_from_hdf5(Jastrow_data, f["jastrow_data"])
        jastrow.sanity_check()
        orb = jastrow.jastrow_three_body_data.orb_data
        aos = orb.aos_data if isinstance(orb, MOs_data) else orb
    else:
        _, aos, mos_up, mos_dn, geminal, _ = read_trexio_file(trexio_file=path, store_tuple=True)
        mos_up.sanity_check()
        mos_dn.sanity_check()
        geminal.sanity_check()
    check_ao_eval_value_range(aos)
    is_cart = isinstance(aos, AOs_cart_gto_data)
    ao_of_prim = np.asarray(aos.orbital_indices)
    seen = set()
    for p, a in enumerate(np.asarray(aos.exponents)):
        ao = int(ao_of_prim[p])
        if is_cart:
            key = ("cart", (aos.polynominal_order_x[ao], aos.polynominal_order_y[ao], aos.polynominal_order_z[ao]))
        else:
            key = ("sphe", int(aos.angular_momentums[ao]))
        key = key + (_stored(a),)
        if key in seen:
            continue
        seen.add(key)
        assert _reference_violations(*key) == [], f"{fixture}: reference finds {key} out of range"


@pytest.mark.light
@pytest.mark.parametrize("condition", list(_ILL_CONDITIONED_CASES))
def test_ao_eval_range_precondition_rejects_ill_conditioned_contraction_overflow(condition):
    """An ill-conditioned contraction whose unit-norm |N u| overflows float32 is rejected in mixed (no values claimed).

    A near-cancelling pair (coefficients (1, -1), exponents a and a (1 + eps)) of a
    spherical l = 4 primitive that is representable at unit coefficient reaches
    |u| ~ 4e6 .. 9e6. The exact u (80-digit decimals) places ln |N u| per primitive, or
    its log-sum over the AO's two primitives, a margin of at least 0.3 beyond ln max and at
    least ten times the fp64 error of u, so the decision does not depend on that error. In mixed
    precision ``check_ao_eval_value_range`` must raise ``AOEvalRangeError`` naming the
    condition (and, for the contracted sum, not the per-primitive radial product). fp64
    evaluates these inputs only to ~1e-2, so no AO value is compared; in full precision the
    precondition returns without raising, by design.
    """
    target, message = _ILL_CONDITIONED_CASES[condition]
    l_tot = 4
    # The witness is defined by the float32 ao_eval range of mixed precision (in both modes).
    ln_max = log(float(np.finfo(np.float32).max))

    def float32_exponent(x):
        return float(np.float32(x))

    ln_n = 0.5 * (log(2.0) + (l_tot + 1.5) * log(2.0 * float32_exponent(_ILL_CONDITIONED_A)) - lgamma(l_tot + 1.5)) + 0.5 * log(
        (2 * l_tot + 1) / (4.0 * pi)
    )
    exponents, coefficients = _cancelling_pair(l_tot, _ILL_CONDITIONED_A, exp(ln_max + target - ln_n))
    unit = _exact_unit_norm(l_tot, exponents, coefficients)
    assert _reference_violations("sphe", l_tot, _stored(_ILL_CONDITIONED_A)) == []
    ln_nu = [
        0.5 * (log(2.0) + (l_tot + 1.5) * log(2.0 * float32_exponent(x)) - lgamma(l_tot + 1.5))
        + 0.5 * log((2 * l_tot + 1) / (4.0 * pi))
        + log(abs(u))
        for x, u in zip(exponents, unit, strict=True)
    ]
    ln_sum = max(ln_nu) + log(sum(exp(v - max(ln_nu)) for v in ln_nu))
    aos = _contracted_leaf("sphe", l_tot, exponents, coefficients)
    fp64_error = abs(float(np.asarray(aos.coefficients, dtype=np.float64)[0]) / unit[0] - 1.0)
    if condition == "radial_product":
        assert min(ln_nu) - ln_max >= 0.3, ln_nu
        assert min(ln_nu) - ln_max >= 10.0 * fp64_error
    else:
        assert ln_max - max(ln_nu) >= 0.3 and ln_sum - ln_max >= 0.3, (ln_nu, ln_sum)
        assert min(ln_max - max(ln_nu), ln_sum - ln_max) >= 10.0 * fp64_error
    if not _ao_eval_is_narrow():
        check_ao_eval_value_range(aos)
        return
    with pytest.raises(AOEvalRangeError) as excinfo:
        check_ao_eval_value_range(aos)
    assert message in str(excinfo.value)
    if condition == "contracted_radial_sum":
        assert "radial product N c exp(-a r^2) overflows" not in str(excinfo.value)


@pytest.mark.light
@pytest.mark.parametrize("family", list(_BOUNDARY_FAMILIES))
def test_ao_eval_range_precondition_accepted_basis_is_evaluated_within_tolerance(family):
    """A basis is either rejected loudly (mixed only) or evaluated within the ao_eval tolerance.

    For each exponent of the grid (straddling the mixed-precision bound), configuring the leaf
    into an orbital set (``MOs_data.build``) must raise
    ``AOEvalRangeError`` exactly when the independent analytic reference finds a float32-range
    violation (never in full precision). Every accepted basis is evaluated with XLA
    ``compute_AOs`` at points across the significant shell
    and out to a r^2 = 2 t_out, on the peak ray, near-axis and generic directions, and must be finite
    and equal the closed form within the strict ao_eval tolerance of the active mode.
    """
    kind, comps, grid = _BOUNDARY_FAMILIES[family]
    narrow = _ao_eval_is_narrow()
    ln_min, ln_max, ln_depth, _ = _range_limits()
    atol, rtol = get_tolerance("ao_eval", "strict")
    structure = _structure()
    accepted = 0
    for a in grid:
        if kind == "cart":
            refs = [_reference_violations("cart", n, _stored(a)) for n in comps]
            l_tot = sum(comps[0])
        else:
            refs = [_reference_violations("sphe", comps, _stored(a))]
            l_tot = comps
        expect_reject = narrow and any(refs)
        if kind == "cart":
            aos = AOs_cart_gto_data.build(**_cart_kwargs(comps, a, structure))
        else:
            aos = AOs_sphe_gto_data.build(**_sphe_kwargs(comps, a, structure, ms=(0,)))
        try:
            _build_orbitals(aos)
        except AOEvalRangeError:
            assert expect_reject, f"{family} a={a:.3g}: rejected but the reference finds it representable"
            continue
        assert not expect_reject, f"{family} a={a:.3g}: accepted but the reference finds {refs}"
        accepted += 1
        if kind == "cart":
            peak_dirs = [tuple(sqrt(k) for k in n) for n in comps if sum(n) > 0][:1] or [(1.0, 0.0, 0.0)]
            dirs = peak_dirs + [(1.0, 0.2, 0.1), (1.0, 1e-2, 1e-2), (1e-2, 1.0, 0.3)]
            pts = _shell_points(l_tot, a, dirs, ln_depth)
            expected = np.array([[_cart_value(n, a, p) for p in pts] for n in comps])
        else:
            dirs = [(0.0, 0.0, 1.0), (0.3, 0.2, 1.0), (1.0, 1e-2, 1e-2)]
            pts = _shell_points(l_tot, a, dirs, ln_depth)
            expected = np.array([[_sphe_m0_value(comps, a, p) for p in pts]])
        assert np.all(np.isfinite(expected))
        for what, actual in (("XLA compute_AOs", compute_AOs(aos, pts)),):
            actual = np.asarray(actual, dtype=np.float64)
            assert actual.shape == expected.shape, what
            assert np.all(np.isfinite(actual)), f"{family} a={a:.3g}: {what} non-finite"
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=f"{family} a={a:.3g}: {what}")
    # The boundary grids always contain representable exponents.
    assert accepted > 0


@pytest.mark.light
@pytest.mark.parametrize("leaf", ["periodic", "complex"])
@pytest.mark.parametrize("family", list(_PBC_SPHE_FAMILIES))
def test_ao_eval_range_precondition_periodic_spherical_basis_rejected_or_correct(family, leaf):
    """A periodic or complex-Bloch spherical basis is either rejected loudly (mixed only) or evaluated within tolerance.

    Same contract as the molecular boundary test, on one m = 0 primitive of an
    ``AOs_sphe_pgto_data`` leaf or a complex-Bloch leaf (``build_AOs_sphe_pgto_complex_data``,
    twist (1/4, 0, 0), complex MO coefficients). Configuring it into an orbital set
    (``MOs_data.build``) must raise ``AOEvalRangeError`` exactly when the independent analytic
    reference finds a range violation in the leaf's value zone (never in full precision).
    Complex Bloch pGTO values use ao_bloch_eval, which remains float64 in mixed;
    real periodic pGTO values use ao_eval. Every accepted basis
    is evaluated with XLA ``compute_AOs`` across the
    significant shell and at a r^2 = 2 t_out on three directions, and must be finite and equal
    the closed form within the strict ao_eval tolerance of the active mode (the complex value
    with a vanishing imaginary part: only the home image contributes). The normalization N_n of a periodic leaf is assembled in
    float64, so an accepted periodic leaf never returns inf in mixed.
    """
    l_tot, grid = _PBC_SPHE_FAMILIES[family]
    # Select the expected zone independently of the production range checker.
    zone = "ao_bloch_eval" if leaf == "complex" else "ao_eval"
    narrow = _ao_eval_is_narrow(zone)
    # Retain the original shell sample points and AO comparison tolerance.
    _, _, ln_depth, _ = _range_limits()
    atol, rtol = get_tolerance("ao_eval", "strict")
    cell = _PBC_SPHE_CELL
    structure = Structure_data.build(
        positions=np.zeros((1, 3)),
        pbc_flag=True,
        atomic_numbers=(7,),
        element_symbols=("N",),
        atomic_labels=("N1",),
        vec_a=(cell, 0.0, 0.0),
        vec_b=(0.0, cell, 0.0),
        vec_c=(0.0, 0.0, cell),
    )
    mo_dtype = np.complex128 if leaf == "complex" else np.float64
    accepted = 0
    for a in grid:
        expect_reject = narrow and bool(_reference_violations("sphe", l_tot, _stored(a, zone), zone))
        kwargs = _sphe_kwargs(l_tot, a, structure, ms=(0,))
        if leaf == "periodic":
            aos = AOs_sphe_pgto_data.build(**kwargs)
        else:
            kwargs.pop("structure_data")
            aos = build_AOs_sphe_pgto_complex_data(structure, k_point=_PBC_SPHE_TWIST, **kwargs)
        try:
            MOs_data.build(aos_data=aos, mo_coefficients=np.ones((1, aos.num_ao), dtype=mo_dtype))
        except AOEvalRangeError:
            assert expect_reject, f"{leaf} {family} a={a:.3g}: rejected but the reference finds it representable"
            continue
        assert not expect_reject, f"{leaf} {family} a={a:.3g}: accepted but the reference finds a violation"
        accepted += 1
        pts = _shell_points(l_tot, a, [(0.0, 0.0, 1.0), (0.3, 0.2, 1.0), (1.0, 1e-2, 1e-2)], ln_depth)
        expected = np.array([[_sphe_m0_value(l_tot, a, p) for p in pts]])
        assert np.all(np.isfinite(expected))
        for what, actual in (("XLA compute_AOs", compute_AOs(aos, pts)),):
            actual = np.asarray(actual)
            assert actual.shape == expected.shape, what
            if what == "XLA compute_AOs":
                # The native real-value export promotes its result to float64;
                # its return dtype does not describe its arithmetic precision.
                expected_dtype = np.complex128 if leaf == "complex" else get_dtype_np(zone)
                assert actual.dtype == np.dtype(expected_dtype), f"{leaf} {family}: {what} value-zone dtype"
            assert np.all(np.isfinite(actual)), f"{leaf} {family} a={a:.3g}: {what} non-finite"
            if leaf == "complex":
                np.testing.assert_allclose(
                    actual.imag, 0.0, atol=atol, rtol=rtol, err_msg=f"{leaf} {family} a={a:.3g}: {what} imag"
                )
                actual = actual.real
            np.testing.assert_allclose(
                np.asarray(actual, dtype=np.float64),
                expected,
                atol=atol,
                rtol=rtol,
                err_msg=f"{leaf} {family} a={a:.3g}: {what}",
            )
    # The boundary grids always contain representable exponents.
    assert accepted > 0


@pytest.mark.light
@pytest.mark.parametrize("case", list(_COEFFICIENT_REJECT_CASES))
def test_ao_eval_range_precondition_rejects_large_unit_norm_coefficient(case):
    """A contraction whose unit-norm coefficient makes |N u| reach the polynomial-drop bound is rejected.

    Every primitive is representable at unit coefficient; only the unit-norm coefficient
    |u| ~ 30 of the near-cancelling pair makes an underflowing polynomial factor drop u phi
    above the negligible bound. In mixed precision the independent reference (exact u,
    lgamma normalization) must flag it, and both ``check_ao_eval_value_range`` and
    ``MOs_data.build`` must raise ``AOEvalRangeError`` naming that condition. In full
    precision the same orbital set builds and the XLA AO values equal
    sum_p u_p phi_p of the closed form across the significant shell, and compute_MOs
    (MO coefficient 1 / |u|) equals them divided by |u|.
    """
    from jqmc.molecular_orbital import compute_MOs

    kind, comps, a, u_target, partner, periodic = _COEFFICIENT_REJECT_CASES[case]
    l_tot = sum(comps[0]) if kind == "cart" else comps
    comp = comps[0] if kind == "cart" else comps
    exponents, coefficients = _cancelling_pair(l_tot, a, u_target)
    if partner:
        exponents, coefficients = exponents + [_PARTNER_EXPONENT], coefficients + [_PARTNER_COEFFICIENT]
    unit = _exact_unit_norm(l_tot, exponents, coefficients)
    assert 0.9 * u_target < abs(unit[0]) < 1.1 * u_target
    assert all(_reference_violations(kind, comp, _stored(x)) == [] for x in exponents)
    aos = _contracted_leaf(kind, comps, exponents, coefficients, periodic)
    mo_coefficients = np.full((1, aos.num_ao), 1.0 / abs(unit[0]))
    violations = _contraction_violations(kind, comp, exponents, unit)
    if _ao_eval_is_narrow():
        assert any("dropped c phi (polynomial underflow)" in v for v in violations), f"{case}: {violations}"
        with pytest.raises(AOEvalRangeError) as excinfo:
            check_ao_eval_value_range(aos)
        assert f"l={l_tot}," in str(excinfo.value)
        assert _POLYNOMIAL_DROP in str(excinfo.value)
        with pytest.raises(AOEvalRangeError):
            MOs_data.build(aos_data=aos, mo_coefficients=mo_coefficients)
        return
    check_ao_eval_value_range(aos)
    mos = MOs_data.build(aos_data=aos, mo_coefficients=mo_coefficients)
    _, _, ln_depth, _ = _range_limits()
    dirs = [(1.0, 0.0, 0.0), (1.0, 0.2, 0.1)] if kind == "cart" else [(0.0, 0.0, 1.0), (0.3, 0.2, 1.0)]
    pts = _shell_points(l_tot, a, dirs, ln_depth)
    expected_ao = _contracted_values(kind, comps, exponents, unit, pts)
    atol, rtol = get_tolerance("ao_eval", "strict")
    for what, actual in (("XLA compute_AOs", compute_AOs(aos, pts)),):
        actual = np.asarray(actual, dtype=np.float64)
        assert np.all(np.isfinite(actual)), f"{case}: {what} non-finite"
        np.testing.assert_allclose(actual, expected_ao, atol=atol, rtol=rtol, err_msg=f"{case}: {what}")
    mo_atol, mo_rtol = get_tolerance_min(["ao_eval", "mo_eval"], "strict")
    mo = np.asarray(compute_MOs(mos, pts), dtype=np.float64)
    assert np.all(np.isfinite(mo)), f"{case}: compute_MOs non-finite"
    np.testing.assert_allclose(mo, expected_ao / abs(unit[0]), atol=mo_atol, rtol=mo_rtol, err_msg=f"{case}: compute_MOs")


@pytest.mark.light
@pytest.mark.parametrize("family", list(_COEFFICIENT_FAMILIES))
def test_ao_eval_range_precondition_coefficient_scan_rejected_or_correct(family):
    """Over a contraction-coefficient scan a basis is either rejected loudly (mixed only) or evaluated correctly.

    For each c of the scan (1e-40 ... 1e40, plus a negative and a near-tiny value) of the
    contraction (a, 1) + (0.7 a, c), configuring the leaf into an orbital set
    (``MOs_data.build``, identity MO coefficients) must raise ``AOEvalRangeError`` exactly
    when the independent coefficient-aware reference at the exact unit-norm coefficients u
    finds a float32-range violation (never in full precision). Every accepted basis is
    evaluated with XLA ``compute_AOs`` across the
    significant shell and at a r^2 = 2 t_out on several directions, and must be finite and
    equal sum_p u_p phi_p of the closed form within the strict ao_eval tolerance, as must
    ``compute_MOs`` within the ao_eval / mo_eval tolerance. In mixed precision both ends of
    the scan (c = 1e-40 and c = 1e40) must be rejected.
    """
    from jqmc.molecular_orbital import compute_MOs

    kind, comps, a, periodic = _COEFFICIENT_FAMILIES[family]
    narrow = _ao_eval_is_narrow()
    _, _, ln_depth, _ = _range_limits()
    atol, rtol = get_tolerance("ao_eval", "strict")
    mo_atol, mo_rtol = get_tolerance_min(["ao_eval", "mo_eval"], "strict")
    exponents = [a, _SCAN_EXPONENT_RATIO * a]
    if kind == "cart":
        l_tot = sum(comps[0])
        components = comps
        peak_dirs = [tuple(sqrt(k) for k in n) for n in comps if sum(n) > 0][:1] or [(1.0, 0.0, 0.0)]
        dirs = peak_dirs + [(1.0, 0.2, 0.1), (1e-2, 1.0, 0.3)]
    else:
        l_tot = comps
        components = [comps]
        dirs = [(0.0, 0.0, 1.0), (0.3, 0.2, 1.0), (1.0, 1e-2, 1e-2)]
    pts = _shell_points(l_tot, a, dirs, ln_depth)
    assert not any(_reference_violations(kind, n, _stored(x)) for n in components for x in exponents)
    accepted, rejected = 0, set()
    for c in _COEFFICIENT_GRID:
        unit = _exact_unit_norm(l_tot, exponents, [1.0, c])
        refs = [v for n in components for v in _contraction_violations(kind, n, exponents, unit)]
        expect_reject = narrow and any(refs)
        aos = _contracted_leaf(kind, comps, exponents, [1.0, c], periodic)
        try:
            mos = MOs_data.build(aos_data=aos, mo_coefficients=np.eye(aos.num_ao))
        except AOEvalRangeError:
            assert expect_reject, f"{family} c={c:.3g}: rejected but the reference finds it representable"
            rejected.add(c)
            continue
        assert not expect_reject, f"{family} c={c:.3g}: accepted but the reference finds {refs}"
        accepted += 1
        expected = _contracted_values(kind, comps, exponents, unit, pts)
        assert np.all(np.isfinite(expected))
        for what, actual in (("XLA compute_AOs", compute_AOs(aos, pts)),):
            actual = np.asarray(actual, dtype=np.float64)
            assert actual.shape == expected.shape, what
            assert np.all(np.isfinite(actual)), f"{family} c={c:.3g}: {what} non-finite"
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=f"{family} c={c:.3g}: {what}")
        mo = np.asarray(compute_MOs(mos, pts), dtype=np.float64)
        assert np.all(np.isfinite(mo)), f"{family} c={c:.3g}: compute_MOs non-finite"
        np.testing.assert_allclose(mo, expected, atol=mo_atol, rtol=mo_rtol, err_msg=f"{family} c={c:.3g}: compute_MOs")
    assert accepted > 0
    if narrow:
        assert {1.0e-40, 1.0e40} <= rejected, f"{family}: a scan end was accepted ({sorted(rejected)})"
    else:
        assert not rejected
