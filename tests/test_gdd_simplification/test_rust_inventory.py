"""The Python-visible exports of the Rust sources equal the reviewed set."""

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

from scripts import check_gdd_rust_inventory as checker

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]


def test_export_set_must_equal_the_reviewed_set(tmp_path):
    """An export outside the reviewed set, or a reviewed export that is gone, is reported."""
    source = tmp_path / "jqmc/rs/src/lib.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        "#[pyfunction]\nfn kept() {}\n#[pyfunction]\nfn added() {}\n"
        "fn register(m: &M) { m.add_function(wrap_pyfunction!(kept, m)); m.add_function(wrap_pyfunction!(added, m)); }\n",
        encoding="utf-8",
    )
    statuses = frozenset({"tested"})
    assert checker.export_inventory_errors(tmp_path, {"kept": "tested", "added": "tested"}, statuses) == []
    assert checker.export_inventory_errors(tmp_path, {"kept": "tested", "gone": "tested"}, statuses) == [
        "Python-visible Rust export added is not in the reviewed Rust inventory",
        "Python-visible Rust export gone is in the reviewed inventory but no longer exists",
    ]
