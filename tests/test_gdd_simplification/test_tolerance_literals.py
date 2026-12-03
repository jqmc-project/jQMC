"""Tolerance literals are found by exact table match at comparator tolerance places."""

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

import ast

import pytest

from scripts.check_no_inline_tolerances import tolerance_literal_findings

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

SOURCE = """
assert_allclose(a, b, atol=1e-12, rtol=RTOL)
assert a == pytest.approx(b, rel=-1e-6)
assert np.isclose(a, b, RTOL, 1e-9)
solve(a, atol=1e-8)
"""


def test_a_literal_in_a_tolerance_keyword_or_slot_is_a_finding():
    """A numeric literal in a tolerance keyword or a comparator tolerance slot is reported; a name is not."""
    assert tolerance_literal_findings(ast.parse(SOURCE)) == [
        (2, "tolerance-keyword:atol=1e-12"),
        (3, "tolerance-keyword:rel=-1e-06"),
        (4, "tolerance-slot:isclose[3]=1e-09"),
        (5, "tolerance-keyword:atol=1e-08"),
    ]


def test_a_production_scan_checks_only_the_listed_comparators():
    """Outside the listed comparators a keyword named like a tolerance is an algorithm parameter."""
    lines = [line for line, _detail in tolerance_literal_findings(ast.parse(SOURCE), comparators_only=True)]
    assert lines == [2, 3, 4]
