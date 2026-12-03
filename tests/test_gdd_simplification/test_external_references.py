"""External reference values are read as literals; code of a test module is never run."""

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

from scripts.check_gdd_external_references import turborvb_errors

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def test_a_computed_reference_is_reported_and_its_code_is_not_run(tmp_path):
    """A literal equal to the record passes; an expression with the same value is reported and not executed."""
    marker = tmp_path / "executed"
    report = {"cases": {"test_case": {"quantities": {"kinetic": {"historical": 1.5}}}}}
    literal = "def test_case():\n    kinc_ref_turborvb = 1.5\n"
    computed = f"def test_case():\n    kinc_ref_turborvb = open({str(marker)!r}, 'w').close() or 1.5\n"
    assert turborvb_errors(report, {"tests/test_module.py": literal}) == []
    assert turborvb_errors(report, {"tests/test_module.py": computed}) == [
        "TurboRVB reference for test_case/kinetic is not written as a literal in its test"
    ]
    assert not marker.exists()


@pytest.mark.parametrize(
    "write",
    [
        "kinc_ref_turborvb[0] = 1.25",
        "kinc_ref_turborvb += 0.0",
        "kinc_ref_turborvb.append(1.25)",
        "del kinc_ref_turborvb[0]",
        "for kinc_ref_turborvb in ([1.5],):\n        pass",
        "if True:\n        kinc_ref_turborvb = [1.5]",
        "check(kinc_ref_turborvb)\n    kinc_ref_turborvb = [1.5]",
    ],
)
def test_a_reference_written_after_its_literal_is_reported(write):
    """Only a plain top-level assignment before the first read may write a recorded reference."""
    report = {"cases": {"test_case": {"quantities": {"kinetic": {"historical": [1.5]}}}}}
    source = f"def test_case():\n    kinc_ref_turborvb = [1.5]\n    {write}\n    check(kinc_ref_turborvb)\n"
    errors = turborvb_errors(report, {"tests/test_module.py": source})
    assert len(errors) == 1 and errors[0].startswith("TurboRVB reference of test_case: kinc_ref_turborvb "), errors


def test_plain_assignments_before_the_first_read_and_other_names_pass():
    """Two plain assignments before use (the last one counts) and writes to unrecorded names are accepted."""
    report = {"cases": {"test_case": {"quantities": {"kinetic": {"historical": [1.5]}}}}}
    source = (
        "def test_case():\n"
        "    kinc_ref_turborvb = [1.0]\n"
        "    kinc_ref_turborvb = [1.5]\n"
        "    r_up_carts = [[0.0, 0.0, 0.0]]\n"
        "    r_up_carts[0] = [0.1, 0.0, 0.0]\n"
        "    check(kinc_ref_turborvb, r_up_carts)\n"
    )
    assert turborvb_errors(report, {"tests/test_module.py": source}) == []
