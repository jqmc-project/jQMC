"""The cell-metric classifier names each reviewed metric family and refuses a singular cell."""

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

import math
from pathlib import Path

import pytest
import yaml

from gdd.engine.wavefunction_fixtures import classify_cell_metric

pytestmark = [pytest.mark.light, pytest.mark.without_chdir]

CONTRACT = Path(__file__).resolve().parents[2] / "gdd/ssot/fixtures/wavefunctions.yaml"


def test_classifier_names_each_reviewed_metric_family_and_refuses_a_singular_cell():
    """One sample cell per family of the reviewed precedence list is classified as that family."""
    root_three_over_two = math.sqrt(3.0) / 2.0
    samples = {
        "cubic": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "tetragonal": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
        "orthorhombic": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        "hexagonal": [[1.0, 0.0, 0.0], [-0.5, root_three_over_two, 0.0], [0.0, 0.0, 2.0]],
        "rhombohedral": [
            [1.0, 0.0, 0.0],
            [0.5, root_three_over_two, 0.0],
            [0.5, 1.0 / (2.0 * math.sqrt(3.0)), math.sqrt(2.0 / 3.0)],
        ],
        "monoclinic": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.0, 3.0]],
        "triclinic": [[1.0, 0.0, 0.0], [0.2, 1.0, 0.0], [0.3, 0.4, 1.0]],
    }
    reviewed = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["cell_metric_classifier"]["precedence"]
    assert sorted(samples) == sorted(reviewed)
    for expected, cell in samples.items():
        assert classify_cell_metric(cell) == expected
    with pytest.raises(ValueError, match="linearly independent"):
        classify_cell_metric([[0.0, 0.0, 0.0]] * 3)
