"""The by-name structure checks (a) to (e), on toy modules and on the migrated list."""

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

import importlib.util
import sys
from pathlib import Path

import pytest

from scripts.structure import check_python

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

TOYS = "tests.test_gdd_simplification.structure_toys."
ROOT = Path(__file__).resolve().parents[2]


def _found(modules: list[str]) -> list[tuple[str, str]]:
    # Check (c) runs against the pure-Python stand-in of the extension; no native wheel is needed.
    findings = check_python.check_modules([TOYS + m for m in modules], rust_extension=TOYS + "toy_rs")
    return [(f.check, f.where) for f in findings]


def test_modules_that_follow_the_rules_have_no_finding():
    assert _found(["marks_ok", "marks_ok_user"]) == []


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        ("bad_a", [("a", "_toy_bad_a_xla")]),
        ("bad_b", [("b", "_toy_bad_b_xla")]),
        # _toy_bad_c_xla names the module and its kernel: one finding per object.
        ("bad_c", [("c", "_toy_bad_c_debug"), ("c", "_toy_bad_c_xla"), ("c", "_toy_bad_c_xla")]),
        (
            "bad_d",
            [
                ("d", "_toy_bad_d_pair_xla"),  # signature differs from the api's
                ("d", "_toy_bad_d_rust"),  # a backend the api does not name
                ("d", "_toy_unmarked"),  # no mark
                ("d", "toy_bad_d"),  # the api's body is not empty
                ("d", "toy_bad_d_default"),  # backend has a default
                ("d", "toy_bad_d_nokw"),  # no backend parameter
                ("d", "toy_bad_d_orphan"),  # a quantity with no api
                ("d", "toy_bad_d_pair"),  # no production for a backend the api names
                ("d", "toy_bad_d_positional"),  # backend is positional
            ],
        ),
        ("bad_e", [("e", "_toy_bad_e_jitted"), ("e", "_toy_bad_e_partial"), ("e", "_toy_bad_e_vmapped")]),
    ],
)
def test_each_check_finds_its_violations(module, expected):
    assert _found([module]) == expected


def test_checker_runs_green_on_the_migrated_list(capsys):
    assert check_python.read_migrated(ROOT / "ledger" / "migrated.toml") == []
    assert check_python.main(["--migrated", str(ROOT / "ledger" / "migrated.toml")]) == 0
    assert "0 finding(s)" in capsys.readouterr().out


def test_migrated_list_accepts_only_its_form(tmp_path):
    path = tmp_path / "migrated.toml"
    path.write_text('schema = "jqmc-migrated/1"\npython = []\nrust = []\n', encoding="utf-8")
    with pytest.raises(ValueError):
        check_python.read_migrated(path)


def test_checker_runs_only_on_the_pinned_python():
    assert check_python.python_refusal(sys.version_info, importlib.util.MAGIC_NUMBER) is None
    assert check_python.python_refusal((3, 11, 9), (3495).to_bytes(2, "little") + b"\r\n") is not None
    assert check_python.python_refusal((3, 13, 0), (3571).to_bytes(2, "little") + b"\r\n") is not None
