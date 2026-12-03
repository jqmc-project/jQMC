"""Declared electron configurations, canonical seeds, conditioning and bound sites are checked exactly."""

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

import pytest

from gdd.engine.canonical_consumers import seeded_generator_errors
from gdd.engine.case_binding_inventory import _electron_declaration
from gdd.engine.condition_checks import condition_iteration_errors
from scripts.check_gdd_bound_comparisons import node_errors

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def test_electron_declarations_follow_the_table():
    """Undeclared stays undeclared; mode and position source come from the vocabulary; not-required needs a reason."""
    assert _electron_declaration([], "n", "pytest.mark") is None
    declared = _electron_declaration(
        [{"mode": "required", "position_source": "production-driver-generated"}], "n", "pytest.mark"
    )
    assert declared["position_source"] == "production-driver-generated"
    for bad in (
        [{"mode": "maybe"}],
        [{"mode": "required", "position_source": "guessed"}],
        [{"mode": "not-required"}],
        [{"mode": "required"}, {"mode": "required"}],
    ):
        with pytest.raises(ValueError):
            _electron_declaration(bad, "n", "pytest.mark")


def test_canonical_seed_is_an_exact_default_rng_call(tmp_path):
    """The manifest seed must be the literal of numpy.random.default_rng in the test or a helper it calls."""
    (tmp_path / "test_seed.py").write_text(
        "import numpy as np\n"
        "def _positions():\n"
        "    return np.random.default_rng(864).normal(size=3)\n"
        "def test_direct():\n"
        "    np.random.default_rng(864)\n"
        "def test_helper():\n"
        "    _positions()\n"
        "def test_other_seed():\n"
        "    np.random.default_rng(865)\n"
    )
    assert seeded_generator_errors("test_seed.py::test_direct", 864, tmp_path) == []
    assert seeded_generator_errors("test_seed.py::test_helper", 864, tmp_path) == []
    assert seeded_generator_errors("test_seed.py::test_other_seed", 864, tmp_path)


def test_condition_check_names_one_site_with_the_declared_expression():
    """The declared conditioning assertion must exist once with exactly the declared expression."""
    observations = [{"id": "t#assert-1", "expression": "abs(x) <= atol + rtol", "required_execution": True}]
    declaration = {"t#assert-1": {"comparison": "c", "expression": "abs(x) <= atol"}}
    errors = condition_iteration_errors(declaration, {"c": {}}, observations)
    assert len(errors) == 1 and "declared expression" in errors[0]


def test_a_bound_site_is_an_assert_or_call_statement_expected_to_pass():
    """A declared check binds to an assert or call statement; a nested call or an expected rejection is refused."""
    check = {
        "site": "s",
        "comparator": "numpy.testing.assert_allclose",
        "actual": {"expression": "a"},
        "reference": {"expression": "b"},
    }

    def observations(**extra):
        site = {"site": "s", "comparator": {"name": "numpy.testing.assert_allclose"}}
        return [
            {
                "statement": "expression",
                "actual": "a",
                "reference": "b",
                "tolerance_provenance": {"comparisons": [site]},
                **extra,
            }
        ]

    assert node_errors("n", {"c": check}, observations()) == []
    assert node_errors("n", {"c": check}, observations(statement="nested-call"))
    assert node_errors("n", {"c": check}, observations(expected_rejection="n#call-1"))
