"""The jqmc marks, the wrapper type and the settings type, on toy modules."""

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

from __future__ import annotations

import inspect
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jqmc import _marks
from jqmc._marks import Jit, Jvp, Vjp, Vmap, api, debug, production, support
from jqmc._settings_type import Setting
from tests.test_gdd_simplification.structure_toys import marks_ok, marks_ok_user

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def _module_function(name: str, body: str = "return x"):
    """A fresh function whose qualified name is its name, as for a module-level def."""
    namespace: dict = {"__name__": "toy_fresh"}
    exec(f"def {name}(x):\n    {body}\n", namespace)
    return namespace[name]


def test_api_calls_the_production_of_the_named_backend():
    assert marks_ok.toy_pair(3, backend="xla") == ("xla", 6)
    assert marks_ok.toy_pair(3, scale=5, backend="rust") == ("rust", 15)
    assert marks_ok_user.toy_user(1, backend="xla") == ("xla", 2)


def test_api_refuses_a_backend_it_does_not_name():
    with pytest.raises(ValueError, match="names the backends"):
        marks_ok_user.toy_user(1, backend="rust")  # an xla-only api
    with pytest.raises(ValueError, match="names the backends"):
        marks_ok.toy_pair(1, backend="gpu")
    with pytest.raises(TypeError):
        marks_ok.toy_pair(1)  # backend is required, by keyword


def test_api_has_the_signature_of_its_productions_plus_backend():
    api_signature = inspect.signature(marks_ok.toy_pair)
    assert api_signature == inspect.signature(marks_ok.toy_pair.python_function)
    backend = api_signature.parameters["backend"]
    assert (backend.kind, backend.default) == (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty)
    without_backend = api_signature.replace(parameters=[p for p in api_signature.parameters.values() if p.name != "backend"])
    assert without_backend == inspect.signature(marks_ok._toy_pair_xla) == inspect.signature(marks_ok._toy_pair_rust)
    assert inspect.signature(marks_ok._toy_power_xla) == inspect.signature(marks_ok._toy_power_xla.python_function)


@pytest.mark.gdd_runs_science
def test_rust_production_under_jit_raises():
    # The Rust toy calls NumPy on its input (the stand-in for a jqmc_rs call): traced, it raises.
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda x: marks_ok.toy_pair(x, backend="rust"))(jnp.ones(2))


def test_marks_are_recorded_and_rules_carry_the_owner_mark():
    mark, fn = _marks.mark_of(marks_ok._toy_square_xla)
    assert fn is marks_ok._toy_square_xla.python_function
    assert (mark.role, mark.quantity, mark.backend, mark.zones, mark.owner) == (
        "production",
        "toy_square",
        "xla",
        ("ao_eval",),
        None,
    )
    assert marks_ok._toy_square_xla.rules == (marks_ok._toy_square_fwd, marks_ok._toy_square_bwd)
    for rule in marks_ok._toy_square_xla.rules:
        assert _marks.mark_of(rule) == (replace(mark, owner="_toy_square_xla"), rule)
    assert _marks.mark_of(marks_ok._toy_cube_jvp)[0].owner == "_toy_cube"
    # Without an option the mark returns the function itself.
    assert type(marks_ok._toy_pair_xla) is type(_module_function("f"))
    assert _marks.mark_of(marks_ok._toy_pair_xla)[0].role == "production"
    assert _marks.mark_of(_module_function("unmarked")) is None


@pytest.mark.gdd_runs_science
def test_jit_mark_compiles_the_program_of_jax_jit():
    x = jnp.linspace(0.0, 1.0, 16)
    bare = jax.jit(marks_ok._toy_power_xla.python_function, static_argnums=(1,))
    marked = marks_ok._toy_power_xla
    jaxprs = {str(jax.make_jaxpr(f, static_argnums=(1,))(x, 3)) for f in (bare, marked)}
    lowered = {f.lower(x, 3).as_text() for f in (bare, marked.func)}
    outputs = {np.asarray(f(x, 3)).tobytes() for f in (bare, marked)}
    assert (len(jaxprs), len(lowered), len(outputs)) == (1, 1, 1)


@pytest.mark.gdd_runs_science
def test_vmap_jit_mark_compiles_the_program_of_jax_jit_of_jax_vmap():
    x, w = jnp.linspace(0.0, 1.0, 12).reshape(4, 3), jnp.asarray([0.5, -1.0, 2.0])
    bare = jax.jit(jax.vmap(marks_ok._toy_batched_xla.python_function, in_axes=(0, None)))
    marked = marks_ok._toy_batched_xla
    jaxprs = {str(jax.make_jaxpr(f)(x, w)) for f in (bare, marked)}
    lowered = [f.lower(x, w) for f in (bare, marked.func)]
    outputs = {np.asarray(f(x, w)).tobytes() for f in (bare, marked)}
    assert len(jaxprs) == 1 and len(outputs) == 1
    assert lowered[0].as_text() == lowered[1].as_text()
    assert lowered[0].compile().as_text() == lowered[1].compile().as_text()


@pytest.mark.gdd_runs_science
def test_custom_derivative_marks_apply_their_rules():
    x = jnp.asarray([0.5, -1.25, 3.0])
    # The hand-written rules, not JAX's derivative of the body, give these exact values.
    assert np.array_equal(np.asarray(jax.grad(lambda v: marks_ok.toy_square(v, backend="xla"))(x)), 2.0 * np.asarray(x))
    assert np.array_equal(np.asarray(jax.jvp(marks_ok._toy_cube, (x,), (jnp.ones(3),))[1]), 3.0 * np.asarray(x) ** 2)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: production(quantity="q", backend="xla", zones=("ao_eval",), static=True), id="unknown-argument"),
        pytest.param(lambda: production(quantity="q", backend="cuda", zones=("ao_eval",)), id="unknown-backend"),
        pytest.param(lambda: production(quantity="Q-1", backend="xla", zones=("ao_eval",)), id="quantity-form"),
        pytest.param(lambda: production(quantity="q", backend="xla", zones=("no_such_zone",)), id="unknown-zone"),
        pytest.param(lambda: production(quantity="q", backend="xla", zones=["ao_eval"]), id="zones-list"),
        pytest.param(lambda: production(quantity="q", backend="xla", zones=()), id="production-without-zone"),
        pytest.param(lambda: debug(quantity="q", backend="xla", zones=("ao_eval",)), id="debug-with-backend"),
        pytest.param(lambda: api(quantity="q", backends=("rust",)), id="api-backends"),
        pytest.param(lambda: api(quantity="q", backends=["xla"]), id="api-backends-list"),
        pytest.param(lambda: Jit(static_argnums=1), id="jit-int"),
        pytest.param(lambda: Vmap(in_axes=[0, None]), id="vmap-axes-list"),
        pytest.param(lambda: Vmap(axis_name="i"), id="vmap-unknown-option"),
        pytest.param(lambda: support(quantity="q", vmap={"in_axes": 0}), id="vmap-dict"),
        pytest.param(lambda: support(quantity="q", jit={"static_argnums": (1,)}), id="jit-dict"),
        pytest.param(
            lambda: support(
                quantity="q", vjp=Vjp(_module_function("f"), _module_function("b")), jvp=Jvp(_module_function("j"))
            ),
            id="vjp-and-jvp",
        ),
        pytest.param(
            lambda: support(quantity="q", vjp=Vjp(lambda x: x, _module_function("b")))(_module_function("f")), id="rule-lambda"
        ),
        pytest.param(lambda: support(quantity="q")(lambda x: x), id="lambda"),
        pytest.param(lambda: support(quantity="q")(type("K", (), {})), id="class"),
        pytest.param(lambda: support(quantity="q")(jax.jit(_module_function("f"))), id="over-jax-jit"),
        pytest.param(lambda: support(quantity="q")(support(quantity="q")(_module_function("twice"))), id="two-marks"),
        pytest.param(
            lambda: support(quantity="q", vjp=Vjp(marks_ok._toy_square_fwd, _module_function("b")))(_module_function("f")),
            id="rule-already-marked",
        ),
        pytest.param(
            lambda: support(quantity="q", jvp=Jvp(_module_function("j")))(_module_function("f")),
            id="rule-of-another-module",
        ),
    ],
)
def test_mark_arguments_outside_the_defined_forms_fail(make):
    with pytest.raises((TypeError, ValueError)):
        make()


def test_method_and_nested_functions_carry_no_mark():
    class Holder:
        def method(self, x):
            return x

    def nested(x):
        return x

    for fn in (Holder.method, nested):
        with pytest.raises(TypeError, match="module-level def"):
            support(quantity="q")(fn)


def test_wrapper_and_setting_are_closed():
    with pytest.raises(TypeError):
        _marks.JqmcFunction(len)
    with pytest.raises(AttributeError):
        marks_ok.toy_pair.extra = 1
    with pytest.raises(TypeError):
        type("Sub", (_marks.JqmcFunction,), {})
    setting = Setting("toy", ("a", "b"), lambda request: request)
    with pytest.raises(RuntimeError):
        setting.value  # noqa: B018  (not resolved yet)
    assert setting.resolve("b") == "b" and setting.value == "b"
    with pytest.raises(ValueError):
        setting.resolve("c")
    assert setting.value == "b"
    with pytest.raises(AttributeError):
        setting._value = "a"
