"""Finite, case-owned FD comparison contracts.

The default FD verdict remains unchanged for other guarantees. Only the reviewed
52-case fixture set can use the exact per-case bindings below. Loading contracts
and resolving central settings does not import scientific production modules.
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

import ast
import itertools
import json
from pathlib import Path

import yaml

from gdd.engine.comparison_requirements import resolve_requirement
from gdd.engine.guarantee_store import load_module

ROOT = Path(__file__).resolve().parents[2]
GUARANTEE = "NUM-DERIV-FD-AUTODIFF-001"
FIXTURE = "DERIV-FIX-FD-AUTODIFF-001"
METHOD = "VM-NUM-FD-ANCHOR-001"
CASE_AUTHORITY = {
    "guarantee": GUARANTEE,
    "fixture_set": FIXTURE,
    "node_field": "comparison_contract",
    "enforcement": "gdd.engine.fd_comparison_contract",
}
ZONE_POLICIES = {
    "CMP-ZONE-ALLCLOSE-STRICT-001": "strict",
    "CMP-ZONE-ALLCLOSE-MEDIUM-001": "medium",
}
FIXED_POLICY = "CMP-FD-AUTODIFF-FULL-001"
# Rule: a VM-NUM-FD-ANCHOR-001 comparison may use CENTRAL_PAIR_POLICY only at
# a site admitted by a reviewed row of the policy. Each admitted site must
# exist in its test with the admitted comparator; what the operands compute is
# judged by the test and by the review of the admission row.
CENTRAL_PAIR_POLICY = "CMP-SOURCE-CENTRAL-PAIR-001"
CENTRAL_PAIR_COMPARATOR = "numpy.testing.assert_allclose"
# The FD anchor method itself: field set and semantic fields, not a fingerprint.
METHOD_FIELDS = frozenset(
    {"id", "classes", "oracle", "comparison_policies", "case_comparison_contract", "observation_policies", "meaning", "limits"}
)
METHOD_SEMANTICS = {
    "classes": ["numerical"],
    "oracle": "independent-finite-difference",
    "observation_policies": ["OBS-FD-ROUTE-001"],
}
FD_OBSERVATIONS = (
    "perturbation-is-nonzero",
    "plus-and-minus-points-are-distinct",
    "autodiff-route-is-live",
    "finite-difference-result-is-finite",
    "stencil-declared",
)


def _yaml(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _require(condition, message):
    if not condition:
        raise AssertionError("FD comparison contract: " + message)


def _identity(evidence_id, parameters):
    return f"FD::{evidence_id}::" + ",".join(f"{name}={value}" for name, value in sorted(parameters.items()))


def _disposition(comparison):
    result = {"policy": comparison["policy"]}
    if comparison["policy"] in ZONE_POLICIES:
        result["zones"] = comparison["zones"]
    return result


def _require_central_pair_site(root, site, pytest_node):
    """An admitted comparison site exists once in its test function, with the admitted comparator."""
    from gdd.engine.tolerance_provenance import ToleranceSourceIndex

    path, *names = pytest_node.split("::")
    _require(len(names) == 1 and site.startswith(f"{pytest_node}#comparison-"), "FD central-pair site/node mismatch")
    tree = ast.parse((Path(root) / path).read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == names[0]]
    _require(len(functions) == 1, "FD central-pair test function is absent or duplicated")
    rows = [row for row in ToleranceSourceIndex(tree, path).comparisons() if row["site"] == site]
    _require(len(rows) == 1, "FD central-pair comparison site is absent")
    _require(rows[0]["comparator"].get("name") == CENTRAL_PAIR_COMPARATOR, "FD central-pair comparator is not assert_allclose")
    location = rows[0]["location"]
    calls = [
        node
        for node in ast.walk(functions[0])
        if isinstance(node, ast.Call) and (node.lineno, node.col_offset) == (location["line"], location["column"])
    ]
    _require(len(calls) == 1, "FD central-pair comparison is outside its test function")


def _require_method_permissions(method, registry, root):
    """The FD anchor method permissions follow one rule, re-derived for every admission.

    ``[FIXED_POLICY]`` is the protected default. ``[FIXED_POLICY, CENTRAL_PAIR_POLICY]``
    is accepted only when every central-pair admission of this method is a
    well-formed reviewed row whose site exists in its test with the admitted
    comparator, and a mixed-lane admission is the identical twin of a full-lane
    admission. No other policy can be added. The protected 52-case inner
    whitelist is not widened by this rule.
    """
    _require(set(method) == METHOD_FIELDS, "FD method fields changed")
    for field, value in METHOD_SEMANTICS.items():
        _require(method[field] == value, f"FD method {field} changed")
    permissions = method.get("comparison_policies")
    _require(permissions in ([FIXED_POLICY], [FIXED_POLICY, CENTRAL_PAIR_POLICY]), "default FD method permissions changed")
    if permissions == [FIXED_POLICY]:
        return
    policies = [row for row in registry["comparison_policies"] if row.get("id") == CENTRAL_PAIR_POLICY]
    _require(len(policies) == 1, "central-pair policy is missing or duplicated")
    policy = policies[0]
    _require(
        policy.get("method") == "allclose"
        and policy.get("tolerance-binding") == {"registry-kind": "symbol-pairs", "selector": "pair"},
        "central-pair policy semantics changed",
    )
    rows = [row for row in policy.get("allowed-comparison-bindings", ()) if row.get("verdict_method") == METHOD]
    _require(bool(rows), "FD method permits the central-pair policy without an admitted comparison")
    fields = {"site", "pytest_node", "verdict_method", "comparator", "precision", "pair"}
    lanes = {}
    for row in rows:
        _require(isinstance(row, dict) and set(row) == fields, "malformed FD central-pair admission")
        _require(row["comparator"] == CENTRAL_PAIR_COMPARATOR, "FD central-pair admission comparator is not assert_allclose")
        _require(row["precision"] in {"full", "mixed"}, "FD central-pair admission has an unknown lane")
        identity = (row["site"], row["pytest_node"])
        lane = lanes.setdefault(identity, {})
        _require(row["precision"] not in lane, "duplicate FD central-pair admission")
        lane[row["precision"]] = {key: value for key, value in row.items() if key != "precision"}
    for (site, pytest_node), lane in lanes.items():
        _require("full" in lane, "FD central-pair mixed-lane admission has no full-lane twin")
        _require(
            lane.get("mixed", lane["full"]) == lane["full"],
            "FD central-pair mixed-lane admission differs from its full-lane twin",
        )
        try:
            _require_central_pair_site(root, site, pytest_node)
        except (OSError, SyntaxError, ValueError, KeyError) as exc:
            raise AssertionError(f"FD comparison contract: {site}: cannot read the admitted site: {exc}") from exc


def load_fd_contract(*, root=ROOT):
    """Expand the authored fixture selectors into the required exact FD universe.

    Intentionally uncached: a changed contract must not reuse a prior approval.
    The shared central-definition resolver has its normal process-local cache.
    """
    root = Path(root)
    document = load_module(root / "gdd/ssot/guarantees/derivatives.yaml")
    registry = _yaml(root / "gdd/ssot/verdicts.yaml")
    methods = [row for row in registry["verdict_methods"] if row["id"] == METHOD]
    _require(
        len(methods) == 1 and methods[0].get("case_comparison_contract") == CASE_AUTHORITY, "missing scoped method authority"
    )
    _require_method_permissions(methods[0], registry, root)
    guarantees = [row for row in document["guarantees"] if row["id"] == GUARANTEE]
    _require(len(guarantees) == 1 and guarantees[0]["verdict_methods"] == [METHOD], "wrong FD guarantee method")
    comparison = guarantees[0]["required_evidence"]["comparison"]
    _require(comparison.get("migration_state") == "case-bindings-enforced", "per-case enforcement not enabled")
    fixtures = [row for row in document["fixture_sets"] if row["id"] == FIXTURE]
    _require(len(fixtures) == 1, "FD fixture set is missing or duplicated")
    reviewed = fixtures[0]["reviewed_evidence"]
    cases = {}
    nodes = set()
    groups = set()
    for node in reviewed["nodes"]:
        _require(node["id"] not in groups and node["pytest_node"] not in nodes, "duplicate FD node or evidence ID")
        groups.add(node["id"])
        nodes.add(node["pytest_node"])
        _require(node["precision"] == "full", "FD cases must retain full precision")
        keys = node["id_dimensions"]
        _require(bool(keys) and keys == sorted(set(keys)), "case dimensions must be nonempty, sorted and unique")
        dimensions = node["fixture"]["dimensions"]
        _require(set(keys) <= set(dimensions), "unknown case dimension")
        values = [dimensions[key] if isinstance(dimensions[key], list) else [dimensions[key]] for key in keys]
        contracts = node.get("comparison_contract")
        _require(isinstance(contracts, list) and bool(contracts), f"{node['id']}: missing comparison bindings")
        for contract in contracts:
            _require(
                isinstance(contract, dict)
                and set(contract) == {"policy", "zones", "level", "tolerance_source", "compared_array_count"},
                f"{node['id']}: malformed comparison binding",
            )
            policy = contract["policy"]
            _require(policy in {*ZONE_POLICIES, FIXED_POLICY}, "unsupported FD comparison policy")
            _require(
                type(contract["compared_array_count"]) is int and contract["compared_array_count"] > 0,
                "empty comparison binding",
            )
            if policy in ZONE_POLICIES:
                _require(contract["level"] == ZONE_POLICIES[policy], "policy/tier mismatch")
                _require(contract["tolerance_source"] == "TOL-ZONE-MIN-001", "wrong zone tolerance source")
            else:
                _require(contract["level"] is None and contract["zones"] == [], "fixed FD policy has resolver arguments")
                _require(contract["tolerance_source"] == "TOL-FD-AUTODIFF-FULL-001", "wrong fixed tolerance source")
            try:
                resolve_requirement(_disposition(contract), "full", root=root)
            except (KeyError, TypeError, ValueError) as exc:
                raise AssertionError(f"FD comparison contract: {node['id']}: invalid central binding: {exc}") from exc
        combinations = list(itertools.product(*values))
        _require(bool(combinations), "FD node has no required selector combinations")
        for values in combinations:
            parameters = dict(zip(keys, values, strict=True))
            identity = _identity(node["id"], parameters)
            _require(identity not in cases, "duplicate concrete FD case")
            cases[identity] = {
                "node": node["pytest_node"],
                "evidence_id": node["id"],
                "parameters": parameters,
                "comparisons": contracts,
            }
    _require(bool(cases), "FD requirement universe must not be empty")
    return cases


def _literal_provenance(value):
    if isinstance(value, list):
        return {"kind": "list", "items": [_literal_provenance(item) for item in value]}
    return {"kind": "literal", "type": type(value).__name__, "value": repr(value)}


def _central_source_matches(description, expected, index):
    if expected["policy"] == FIXED_POLICY:
        name = ("ATOL", "RTOL")[index] + "_FD_VS_ANALYTIC_TIGHT"
        return description == {"kind": "central-reference", "name": f"jqmc._setting.{name}"}
    for resolver, zones in (("get_tolerance_min", expected["zones"]), ("get_tolerance", None)):
        if zones is None:
            if len(expected["zones"]) != 1:
                continue
            zones = expected["zones"][0]
        call = {
            "kind": "central-resolver-call",
            "function": {"kind": "central-reference", "name": f"jqmc._precision.{resolver}"},
            "args": [_literal_provenance(zones), _literal_provenance(expected["level"])],
            "keywords": [],
        }
        if description == {"kind": "item", "value": call, "index": index}:
            return True
    return False


def fd_source_contract_errors(*, root=ROOT):
    """Check the reviewed adapter calls without importing pytest, JAX or jqmc.

    Unsupported source forms fail closed. The runtime check remains necessary:
    source provenance alone cannot attest the actual invocation's tolerances.
    """
    from gdd.engine.tolerance_provenance import ToleranceSourceIndex

    root = Path(root)
    errors = []
    try:
        cases = load_fd_contract(root=root)
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        return [f"FD comparison contract: {exc}"]
    nodes = {case["node"]: case for case in cases.values()}
    for node_id, case in nodes.items():
        try:
            path, *names = node_id.split("::")
            tree = ast.parse((root / path).read_text(encoding="utf-8"))
            scope = tree
            for name in names:
                matches = [
                    child for child in scope.body if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and child.name == name
                ]
                _require(len(matches) == 1, "source node is absent or duplicated")
                scope = matches[0]
            index = ToleranceSourceIndex(tree, path)
            calls = [
                call
                for call in ast.walk(scope)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "record_fd_case"
            ]
            _require(len(calls) == 1, "expected exactly one reviewed FD adapter call")
            call = calls[0]
            _require(
                index.expression(call.func)
                == {"kind": "imported-reference", "name": "tests.test_jqmc_kernel._gdd_fd_adapters.record_fd_case"},
                "FD adapter import is shadowed or unrecognized",
            )
            _require(
                len(call.args) == 1 and ast.literal_eval(call.args[0]) == case["evidence_id"], "wrong FD evidence ID in source"
            )
            kwargs = {keyword.arg: keyword.value for keyword in call.keywords}
            _require(None not in kwargs and len(kwargs) == len(call.keywords), "ambiguous FD keyword arguments")
            _require(ast.literal_eval(kwargs["pytest_node_id"]) == node_id, "wrong pytest node in source")
            primary = case["comparisons"][0]
            policy = (
                ast.literal_eval(kwargs["comparison_policy_id"])
                if "comparison_policy_id" in kwargs
                else f"CMP-ZONE-ALLCLOSE-{ast.literal_eval(kwargs['level']).upper()}-001"
            )
            _require(policy == primary["policy"], "source comparison policy differs")
            comparisons = [(kwargs["compared_pairs"], kwargs["atol"], kwargs["rtol"], kwargs["zones"], kwargs["level"])]
            if "additional_comparisons" in kwargs:
                extra = kwargs["additional_comparisons"]
                _require(isinstance(extra, (ast.Tuple, ast.List)), "unresolved additional comparisons")
                for row in extra.elts:
                    _require(isinstance(row, (ast.Tuple, ast.List)) and len(row.elts) == 5, "malformed additional comparison")
                    comparisons.append(tuple(row.elts))
            _require(len(comparisons) == len(case["comparisons"]), "source comparison count differs")
            for (pairs, atol, rtol, zones, level), expected in zip(comparisons, case["comparisons"], strict=True):
                _require(
                    isinstance(pairs, (ast.Tuple, ast.List)) and len(pairs.elts) == expected["compared_array_count"],
                    "source array-pair count differs",
                )
                _require(
                    all(isinstance(pair, (ast.Tuple, ast.List)) and len(pair.elts) == 2 for pair in pairs.elts),
                    "malformed array pair",
                )
                _require(
                    list(ast.literal_eval(zones)) == expected["zones"] and ast.literal_eval(level) == expected["level"],
                    "source zones/tier differ",
                )
                for part, value in enumerate((atol, rtol)):
                    _require(
                        _central_source_matches(index.expression(value), expected, part),
                        "source tolerance does not match the declared central binding",
                    )
        except (AssertionError, KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
            errors.append(f"{node_id}: FD comparison contract: {exc}")
    return errors


def validate_fd_call(evidence_id, pytest_node_id, fixture_parameters, precision_mode, comparisons, *, root=ROOT):
    """Reject wrong cases, methods, zones, tiers or actual numerical budgets."""
    _require(precision_mode == "full", "FD comparison executed outside full precision")
    cases = load_fd_contract(root=root)
    identity = _identity(evidence_id, fixture_parameters)
    _require(identity in cases, "unregistered FD case")
    case = cases[identity]
    _require(case["node"] == pytest_node_id, "wrong pytest node for FD case")
    _require(
        json.dumps(fixture_parameters, sort_keys=True) == json.dumps(case["parameters"], sort_keys=True),
        "FD selector values or types differ",
    )
    _require(len(comparisons) == len(case["comparisons"]), "missing or extra FD comparison")
    for actual, expected in zip(comparisons, case["comparisons"], strict=True):
        _require(type(actual["compared_array_count"]) is int, "invalid compared-array count")
        for key in ("policy", "zones", "level", "compared_array_count"):
            value = list(actual[key]) if key == "zones" else actual[key]
            _require(value == expected[key], f"FD comparison {key} differs from the case contract")
        budget = resolve_requirement(_disposition(expected), "full", root=Path(root))
        for name in ("atol", "rtol"):
            _require(
                type(actual[name]) in (int, float) and actual[name] == budget[name],
                f"FD actual {name} differs from its central binding",
            )
    return case


def validate_fd_receipt(receipt, *, root=ROOT):
    """Replay finite FD comparison requirements after transport, not merely IDs.

    Zone/tier arguments are checked on the live adapter call. The transported
    receipt stores policy, resolved budgets and counts; replay checks precisely
    those fields. The caller separately requires the xla-full transport lane.
    """
    from gdd.engine.evidence import ComparisonReceipt, ObservationReceipt

    _require(receipt.guarantee_id == GUARANTEE, "wrong FD guarantee")
    cases = load_fd_contract(root=root)
    _require(receipt.obligation_id in cases, "unregistered FD receipt")
    case = cases[receipt.obligation_id]
    _require(receipt.pytest_node_id == case["node"], "wrong pytest node in FD receipt")
    checks = (receipt.comparison, *receipt.additional_checks)
    expected_checks = case["comparisons"]
    _require(len(checks) == len(expected_checks) + 1, "missing or extra FD receipt comparison/witness")
    for index, expected in enumerate(expected_checks):
        actual = checks[index]
        _require(type(actual) is ComparisonReceipt, "FD receipt comparison has wrong type")
        actual.validate()
        suffix = "" if index == 0 else f"::additional-{index - 1}"
        _require(actual.binding_id == f"COMPARISON::{receipt.obligation_id}{suffix}", "wrong FD comparison identity/order")
        _require(actual.policy_id == expected["policy"], "wrong policy in FD receipt")
        _require(
            type(actual.compared_array_count) is int and actual.compared_array_count == expected["compared_array_count"],
            "wrong FD compared-array count",
        )
        budget = resolve_requirement(_disposition(expected), "full", root=Path(root))
        _require(
            actual.resolved_atol == budget["atol"] and actual.resolved_rtol == budget["rtol"],
            "wrong central tolerance in FD receipt",
        )
    witness = checks[-1]
    _require(type(witness) is ObservationReceipt and witness.policy_id == "OBS-FD-ROUTE-001", "missing FD route witness")
    _require(witness.binding_id == f"FD-WITNESS::{receipt.obligation_id}", "wrong FD witness identity")
    witness.validate()
    _require(witness.completed_observations == tuple(sorted(FD_OBSERVATIONS)), "FD route witness lost required observations")
