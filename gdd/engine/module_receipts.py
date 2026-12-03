"""Module evidence contracts of ordinary GDD evidence.

The module ledger is authoritative for the expected case.  This module loads
one contract per registered (guarantee, pytest node) edge and binds a
collected pytest item to its case.  Completion of the required cases uses
``gdd.engine.execution_records``.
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

import hashlib
import importlib
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from gdd.engine.ledger import load_ledger
from gdd.engine.condition_checks import condition_iteration_errors
from gdd.engine.canonical_contract import canonical_precision_coverage_errors, canonical_requirement_errors


ROOT = Path(__file__).resolve().parents[2]
GUARANTEE_DIR = ROOT / "gdd/ssot/guarantees"


@cache
def contract_snapshot() -> str:
    """Digest the exact machine-readable contract universe used by a run."""
    digest = hashlib.sha256()
    contract_roots = (ROOT / "gdd/ssot",)
    for path in sorted(
        item
        for contract_root in contract_roots
        for item in contract_root.rglob("*")
        if item.is_file() and item.suffix.lower() != ".md"
    ):
        relative = path.relative_to(ROOT).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def canonical_value(value: Any) -> Any:
    """Lossless-enough JSON form for pytest parameter and fixture identity."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if np.isfinite(value):
            return value
        return {"float": repr(value)}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return [canonical_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((canonical_value(item) for item in value), key=lambda item: repr(item))
    if isinstance(value, dict):
        return {str(key): canonical_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    try:
        array = np.asarray(value)
    except Exception:
        array = None
    if array is not None and array.dtype != object:
        contiguous = np.ascontiguousarray(array)
        return {
            "array": {
                "shape": list(contiguous.shape),
                "dtype": str(contiguous.dtype),
                "sha256": f"sha256:{hashlib.sha256(contiguous.view(np.uint8)).hexdigest()}",
            }
        }
    if hasattr(value, "__dict__"):
        public = {
            name: canonical_value(item)
            for name, item in vars(value).items()
            if not name.startswith("_") and isinstance(item, (str, int, float, bool, type(None)))
        }
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}", "public_fields": public}
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}", "repr": repr(value)}


def _resolved_selector(selector: dict[str, Any], namespace: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve source-bound selector leaves against the collected test module."""
    scope = dict(namespace or {})
    for module_name in ("jqmc", "numpy", "os"):
        if module_name not in scope:
            try:
                scope[module_name] = importlib.import_module(module_name)
            except ImportError:
                pass

    def resolve(value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"source_expression"}:
            expression = value["source_expression"]
            # The expression is repository-owned test syntax; the test module
            # has already executed it during pytest collection.
            realized = eval(expression, {"__builtins__": {}}, scope)
            return canonical_value(realized)
        if isinstance(value, dict):
            return {key: resolve(child) for key, child in value.items()}
        if isinstance(value, list):
            return [resolve(child) for child in value]
        return value

    return resolve(selector)


def split_nodeid(nodeid: str) -> tuple[str, str | None]:
    """Split a pytest node ID at its FIRST ``[``: the parameter ID may contain ``::`` and ``[``.

    A file path, class name or function name never contains ``[``, while a
    parameter ID may be arbitrary text such as ``fn bad() { rayon::join(a, b); }``
    or ``#[cfg(test)] ...``.  Anchoring the base at the last ``::`` once split such IDs inside the parameter, found no contract for
    the bogus base, and silently emitted no receipt for 58 governed cases.
    """
    match = re.match(r"^([^\[]*::[^\[]+)(?:\[(.*)\])?$", nodeid, flags=re.DOTALL)
    if match is None:
        return nodeid, None
    return match.group(1), match.group(2)


@dataclass(frozen=True)
class EvidenceNodeContract:
    guarantee_id: str
    ledger: str
    pytest_node: str
    claim_refs: tuple[str, ...]
    case_binding: dict[str, Any]
    executable_checks: dict[str, Any] | None = None
    canonical_fixture: dict[str, Any] | None = None
    condition_check_iterations: dict[str, Any] | None = None

    @property
    def cases(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.case_binding["fixture"]["concrete_cases"])

    @property
    def binding_digest(self) -> str:
        return canonical_digest(self.case_binding)

    def case_for(
        self,
        parameter_id: str | None,
        selector: dict[str, Any],
        namespace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if parameter_id is not None:
            matches = [case for case in self.cases if case.get("parameter_id") == parameter_id]
            if len(matches) == 1:
                declared = _resolved_selector(matches[0].get("selector", {}), namespace)
                if declared == selector:
                    return matches[0]
                raise AssertionError(
                    f"{self.pytest_node}: runtime selector differs from the declared case "
                    f"for parameter_id={parameter_id!r}: declared={declared!r}, runtime={selector!r}"
                )
            raise AssertionError(
                f"{self.pytest_node}: collected pytest parameter_id={parameter_id!r} is absent from the SSoT; "
                "a selector-only fallback is forbidden because it would hide collection-ID drift"
            )
        matches = [case for case in self.cases if _resolved_selector(case.get("selector", {}), namespace) == selector]
        if len(matches) == 1:
            return matches[0]
        if len(self.cases) == 1 and selector == self.cases[0].get("selector", {}):
            return self.cases[0]
        raise AssertionError(
            f"{self.pytest_node}: runtime parameter case did not match exactly: "
            f"parameter_id={parameter_id!r}, selector={selector!r}"
        )


def _receipt_precision_modes(contract: Any, case: dict[str, Any]) -> tuple[str, ...]:
    """Return test modes that have an executable comparison in this contract.

    The case binding describes every precision in which pytest executes the
    scientific test.  A single test can, however, provide different evidence
    to different guarantees in those runs.  When a contract authors numerical
    checks for only one precision, only that precision produces receipt
    obligations for the contract; the test still executes in every mode from
    its case binding.
    """
    execution = contract.case_binding["execution"]
    test_modes = tuple(case.get("precision_modes", execution["precision_modes"]))
    checks = getattr(contract, "executable_checks", None)
    if checks is None:
        return test_modes
    if not isinstance(checks, dict) or not checks:
        raise ValueError("executable checks must be a nonempty mapping")
    comparison_modes = [set(check.get("precision", ())) if isinstance(check, dict) else set() for check in checks.values()]
    if not comparison_modes[0] or any(modes != comparison_modes[0] for modes in comparison_modes[1:]):
        raise ValueError("executable checks must share one explicit precision scope")
    receipt_modes = tuple(mode for mode in test_modes if mode in comparison_modes[0])
    if not receipt_modes:
        raise ValueError("executable-check precision scope does not overlap test execution modes")
    return receipt_modes


@cache
def load_node_contracts() -> dict[str, tuple[EvidenceNodeContract, ...]]:
    """Return every module contract of each pytest node, one per guarantee.

    The test/guarantee relation is many-to-many (``gdd/README.md``): a test
    registered under several guarantees has one contract for each of them,
    each with its own guarantee id, case binding and obligations.  Only the
    same node registered twice under one guarantee is a malformed duplicate.
    """
    from gdd.engine.comparison_requirements import case_zone_coverage_errors
    from gdd.engine.parameter_requirements import parameter_case_errors

    contracts: dict[str, list[EvidenceNodeContract]] = {}

    def harvest(value: Any, guarantee_id: str, ledger: str) -> None:
        if isinstance(value, dict):
            node = value.get("pytest_node")
            binding = value.get("case_binding")
            if isinstance(node, str) and isinstance(binding, dict):
                owners = contracts.setdefault(node, [])
                if any(contract.guarantee_id == guarantee_id for contract in owners):
                    raise ValueError(f"pytest node is registered more than once under {guarantee_id}: {node}")
                contract = EvidenceNodeContract(
                    guarantee_id=guarantee_id,
                    ledger=ledger,
                    pytest_node=node,
                    claim_refs=tuple(binding.get("claim_refs", ())),
                    case_binding=binding,
                    executable_checks=value.get("executable_checks"),
                    canonical_fixture=value.get("canonical_fixture"),
                    condition_check_iterations=value.get("condition_check_iterations"),
                )
                owners.append(contract)
                requirement_errors = canonical_requirement_errors(
                    value.get("canonical_fixture"),
                    contract.cases,
                    value.get("executable_checks"),
                    execution=binding.get("execution"),
                )
                requirement_errors.extend(parameter_case_errors(value, contract.cases, execution=binding.get("execution")))
                requirement_errors.extend(case_zone_coverage_errors(value.get("executable_checks"), contract.cases))
                requirement_errors.extend(
                    condition_iteration_errors(
                        value.get("condition_check_iterations"),
                        value.get("executable_checks"),
                        binding.get("comparison", {}).get("typed_observations", ()),
                    )
                )
                if requirement_errors:
                    raise ValueError(f"{node}: {'; '.join(requirement_errors)}")
            for child in value.values():
                harvest(child, guarantee_id, ledger)
        elif isinstance(value, list):
            for child in value:
                harvest(child, guarantee_id, ledger)

    # These generated ledgers are large and every xdist worker loads them.
    # ``CSafeLoader`` has the same safe schema as ``SafeLoader`` but avoids
    # making contract collection dominate each scientific pytest process.
    for path in sorted(GUARANTEE_DIR.glob("*.yaml")):
        document = load_ledger(path)
        guarantees = document.get("module_evidence", ()) if path.name == "derivatives.yaml" else document.get("guarantees", ())
        for guarantee in guarantees:
            harvest(guarantee.get("required_evidence", ()), guarantee["id"], path.name)
    canonical_nodes = [
        {
            "pytest_node": contract.pytest_node,
            "canonical_fixture": contract.canonical_fixture,
            "executable_checks": contract.executable_checks,
            "case_binding": contract.case_binding,
        }
        for owners in contracts.values()
        for contract in owners
        if contract.canonical_fixture is not None
    ]
    coverage_errors = canonical_precision_coverage_errors(canonical_nodes)
    if coverage_errors:
        raise ValueError("; ".join(coverage_errors))
    return {node: tuple(owners) for node, owners in contracts.items()}


def runtime_selector(item: Any) -> dict[str, Any]:
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return {}
    return {name: canonical_value(value) for name, value in callspec.params.items()}
