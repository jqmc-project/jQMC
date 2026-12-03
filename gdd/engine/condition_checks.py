"""Bind a declared conditioning assertion to one authored comparison.

A ``condition_check_iterations`` entry names an assertion site of the test,
its exact source expression and the executable comparison whose iteration
labels it shares. The checks here are exact matches against that declaration.
That the assertion runs at every label is asserted by the test itself.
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

import keyword
from typing import Any


def condition_iteration_errors(declaration: Any, checks: Any, observations: Any) -> list[str]:
    """Check each declared conditioning assertion against the node's source sites.

    The declared site must exist once among the node's observations with
    exactly the declared expression, and the linked executable comparison must
    be an ``assert_allclose`` comparison with finite, distinct iteration labels.
    """
    if declaration is None:
        return []
    if not isinstance(declaration, dict) or not declaration:
        return ["condition_check_iterations must be a nonempty mapping"]
    errors = []
    for identity, link in declaration.items():
        try:
            if not isinstance(identity, str) or not isinstance(link, dict) or set(link) != {"comparison", "expression"}:
                raise ValueError("conditioning iteration requires an assertion identity, comparison and expression")
            if not isinstance(checks, dict) or not isinstance(link["comparison"], str) or link["comparison"] not in checks:
                raise ValueError("conditioning iteration references an unknown executable comparison")
            sites = [row for row in observations if row.get("id") == identity]
            if len(sites) != 1 or sites[0].get("expression") != link["expression"]:
                raise ValueError("conditioning iteration assertion is not the declared expression at exactly one site")
            check = checks[link["comparison"]]
            iterations = check.get("iterations")
            if not isinstance(iterations, dict) or set(iterations) != {"variable", "required_values"}:
                raise ValueError("conditioning iteration requires the linked comparison's finite iterations")
            variable, values = iterations["variable"], iterations["required_values"]
            if (
                not isinstance(variable, str)
                or not variable.isidentifier()
                or keyword.iskeyword(variable)
                or not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError("conditioning iteration requires distinct nonempty string labels")
            if check.get("comparator") != "numpy.testing.assert_allclose":
                raise ValueError("conditioning iteration requires an explicit atol/rtol allclose comparison")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{identity}: {exc}")
    return errors
