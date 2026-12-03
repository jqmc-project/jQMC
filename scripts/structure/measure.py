"""The measuring mode's entries: the measurement lines of every lane, merged into zone entries (T8).

Input: the JSON lines that the comparator writes in measuring mode
(:mod:`scripts.structure.comparator`), from any number of lanes (CPU, GPU, both
pinned JAX versions, full and mixed). Each line is one comparison: the entry it
measures (``fp64`` for production-vs-debug and debug-vs-debug, ``mixed`` for
mixed-vs-full), the zones it crosses, the module of its first function and
``e``, its normwise difference. Comparisons under a named bound and history
comparisons are never written. Zone-judged invariance comparisons are written
when their entry is unmeasured, but excluded from entry populations.

The population rules: a line counts for every zone it crosses, but only when
the layer of its module (the migrated list) owns the zone (the tolerance
table), so each zone is measured once, from the layer that owns it, and a
comparison of a later layer does not raise a lower zone. The host-fp64 zone is
owned by the first migrated layer whose comparisons cross it: while the table
leaves it unassigned, the lowest layer whose lines cross it is taken and
reported as the proposed owner.

Output, per zone and entry: the number of comparisons, the largest ``e`` (the
maximum over every lane given), where it was measured, the lanes seen, and the
entry, 10 x the maximum rounded up to a 1-2-5 step, or ``0.0`` (exact) when the
maximum is 0. ``by_lane`` reports the maximum for each precision, platform and
JAX version. Feeding the lines of every lane to one merge takes the maximum
over lanes. With ``--write``, the command atomically fills one layer's
unmeasured entries after proving the input commit and re-judging every line.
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

import argparse
import json
import math
import os
import stat
import sys
import tempfile
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.structure.ledger import ENTRIES, LAYER_ORDER, TABLE_PATH, LedgerError, Table, load_table, zone_entry

LINE_KEYS = frozenset({"lane", "entry", "zones", "module", "test", "kind", "a", "b", "backend", "e"})
LANE_KEYS = frozenset({"precision", "platform", "jax", "commit"})
MEASUREMENT_KINDS = {
    "production-vs-debug": "fp64",
    "debug-vs-debug": "fp64",
    "mixed-vs-full": "mixed",
    "invariance": "fp64",
}


def roundup_125(x: Decimal) -> Decimal:
    """The smallest ``m * 10**k`` (``m`` in 1, 2, 5; integer ``k``) not below the positive decimal ``x``."""
    if not x > 0:
        raise ValueError(f"roundup_125 takes a positive number, not {x}")
    k = x.adjusted()
    for m in (1, 2, 5, 10):
        candidate = Decimal(m).scaleb(k)
        if candidate >= x:
            return candidate.normalize()
    raise AssertionError("unreachable: 10 * 10**k exceeds every x of exponent k")


def entry_from_max(e: float) -> float:
    """The entry for the largest measured difference ``e``: 10 x ``e`` rounded up to a 1-2-5 step; 0 is exact."""
    if not (type(e) is float and math.isfinite(e) and e >= 0.0):
        raise ValueError(f"a measured difference is a finite float >= 0, not {e!r}")
    if e == 0.0:
        return 0.0
    return float(roundup_125(Decimal(repr(e)) * 10))


def read_lines(paths: Iterable[Path]) -> list[dict]:
    """Read the measurement lines of ``paths`` (files, or directories of ``*.jsonl``); raise on any other form."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(path.rglob("*.jsonl"))
            if not found:
                raise LedgerError([f"{path}: measurement directory contains no *.jsonl files"])
            files += found
        else:
            files.append(path)
    lines: list[dict] = []
    findings: list[str] = []
    for file in files:
        for number, text in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
            where = f"{file}:{number}"
            try:
                line = json.loads(text)
            except json.JSONDecodeError as error:
                findings.append(f"{where}: not JSON: {error}")
                continue
            if type(line) is not dict or set(line) != LINE_KEYS:
                findings.append(f"{where}: a measurement line has exactly the keys {sorted(LINE_KEYS)}")
                continue
            lane, zones, e = line["lane"], line["zones"], line["e"]
            if type(lane) is not dict or set(lane) != LANE_KEYS or any(type(v) is not str for v in lane.values()):
                findings.append(f"{where}: lane has exactly the string keys {sorted(LANE_KEYS)}")
            if line["entry"] not in ENTRIES:
                findings.append(f"{where}: entry is one of {ENTRIES}, not {line['entry']!r}")
            if type(line["kind"]) is not str or line["kind"] not in MEASUREMENT_KINDS:
                findings.append(f"{where}: kind is one of {sorted(MEASUREMENT_KINDS)}, not {line['kind']!r}")
            elif line["entry"] != MEASUREMENT_KINDS[line["kind"]]:
                findings.append(f"{where}: kind {line['kind']!r} writes entry {MEASUREMENT_KINDS[line['kind']]!r}")
            expected_precision = "mixed" if line["entry"] == "mixed" else "full"
            if line["entry"] in ENTRIES and type(lane) is dict and lane.get("precision") != expected_precision:
                findings.append(f"{where}: entry {line['entry']!r} runs in precision {expected_precision!r}")
            if type(zones) is not list or not zones or any(type(z) is not str for z in zones):
                findings.append(f"{where}: zones is a non-empty list of zone names")
            if type(line["module"]) is not str:
                findings.append(f"{where}: module is a module name")
            for key in ("test", "a", "b"):
                if type(line[key]) is not str or not line[key]:
                    findings.append(f"{where}: {key} is a non-empty string")
            if line["backend"] is not None and type(line["backend"]) is not str:
                findings.append(f"{where}: backend is null or a string")
            if not (type(e) is float and math.isfinite(e) and e >= 0.0):
                findings.append(f"{where}: e is a finite float >= 0, not {e!r}")
            lines.append(line)
    if findings:
        raise LedgerError(findings)
    return lines


def merge(lines: Iterable[Mapping], table: Table, layer_of: Mapping[str, str], layer: str | None = None) -> dict:
    """The entries of every zone that the lines measure (of the zones owned by ``layer`` only, when given).

    Args:
        lines: Measurement lines of any number of lanes (:func:`read_lines`).
        table: The tolerance table: the owning layer of each zone.
        layer_of: The layer of each migrated module (the migrated list).
        layer: Report only the zones this layer owns (or would own, for the unassigned host-fp64 zone).

    Returns:
        ``{zone: {entry: {"owner", "owner_assigned", "count", "max", "at", "lanes", "value"}}}``.
    """
    lines = list(lines)
    findings = [f"module {line['module']!r} is not on the migrated list" for line in lines if line["module"] not in layer_of]
    findings += [
        f"zone {zone!r} is not in the tolerance table" for line in lines for zone in line["zones"] if zone not in table.zones
    ]
    if layer is not None and layer not in LAYER_ORDER:
        findings.append(f"layer is one of {list(LAYER_ORDER)}, not {layer!r}")
    if findings:
        raise LedgerError(sorted(set(findings)))
    population_lines = [line for line in lines if line["kind"] != "invariance"]
    result: dict[str, object] = {}
    for zone in sorted({zone for line in lines for zone in line["zones"]}):
        all_crossing = [line for line in lines if zone in line["zones"]]
        crossing = [line for line in population_lines if zone in line["zones"]]
        owner = table.zones[zone].owner
        assigned = owner is not None
        if not assigned:
            owner = min((layer_of[line["module"]] for line in all_crossing), key=LAYER_ORDER.index)
        if layer is not None and owner != layer:
            continue
        for entry in ENTRIES:
            # A layer run calibrates only entries explicitly reset to unmeasured.
            # Measured entries still remain in ``lines`` for the final rejudgement.
            if layer is not None and getattr(table.zones[zone], entry) is not None:
                continue
            population = [line for line in crossing if line["entry"] == entry and layer_of[line["module"]] == owner]
            if not population:
                continue
            top = max(population, key=lambda line: line["e"])
            lanes = sorted({json.dumps(line["lane"], sort_keys=True) for line in population})
            lane_groups: dict[str, list[Mapping]] = {}
            for line in population:
                lane = {key: line["lane"][key] for key in ("precision", "platform", "jax")}
                lane_groups.setdefault(json.dumps(lane, sort_keys=True), []).append(line)
            result.setdefault(zone, {})[entry] = {
                "owner": owner,
                "owner_assigned": assigned,
                "count": len(population),
                "max": top["e"],
                "at": {key: top[key] for key in ("test", "kind", "a", "b", "backend", "lane")},
                "lanes": [json.loads(lane) for lane in lanes],
                "by_lane": [
                    {"lane": json.loads(lane), "max": max(item["e"] for item in population)}
                    for lane, population in sorted(lane_groups.items())
                ],
                "value": entry_from_max(top["e"]),
            }
    if layer is not None:
        proposed_host_owner = None
        host_crossing = [line for line in lines if "host_fp64" in line["zones"]]
        if host_crossing:
            proposed_host_owner = min((layer_of[line["module"]] for line in host_crossing), key=LAYER_ORDER.index)
        without_measurement = []
        for zone, configured in table.zones.items():
            owner = configured.owner if configured.owner is not None else proposed_host_owner
            if owner != layer:
                continue
            for entry in ENTRIES:
                if getattr(configured, entry) is None and entry not in result.get(zone, {}):
                    without_measurement.append({"zone": zone, "entry": entry})
        result["without_measurement"] = without_measurement
    return result


def write_table(path: Path, merged: Mapping, lines: Iterable[Mapping], layer: str, head: str) -> None:
    """Atomically fill only ``layer``'s unmeasured entries, then prove every input line against the result."""
    lines = list(lines)
    if layer not in LAYER_ORDER:
        raise LedgerError([f"layer is one of {list(LAYER_ORDER)}, not {layer!r}"])
    commits = {line["lane"]["commit"] for line in lines}
    if not head or commits != {head}:
        raise LedgerError(
            [f"every measurement line must have the nonempty branch HEAD commit {head!r}; got {sorted(commits)!r}"]
        )
    missing = merged.get("without_measurement", [])
    if missing:
        raise LedgerError([f"the owned entry {item['zone']}.{item['entry']} has no measurement line" for item in missing])

    original = load_table(path)
    import tomlkit

    document = tomlkit.parse(path.read_text(encoding="utf-8"))
    changed: dict[tuple[str, str], float] = {}
    for zone, entries in merged.items():
        if zone == "without_measurement":
            continue
        if zone not in original.zones:
            raise LedgerError([f"merged result names unknown zone {zone!r}"])
        configured = original.zones[zone]
        for entry, measurement in entries.items():
            if entry not in ENTRIES:
                raise LedgerError([f"merged result names unknown entry {zone}.{entry}"])
            proposed_owner = measurement["owner"]
            if proposed_owner != layer or (configured.owner is not None and configured.owner != layer):
                raise LedgerError([f"{zone}.{entry} is owned by {configured.owner or proposed_owner!r}, not {layer!r}"])
            if getattr(configured, entry) is not None:
                raise LedgerError([f"{zone}.{entry} is already measured"])
            value = measurement["value"]
            document["zone"][zone][entry] = value
            changed[(zone, entry)] = value
            if configured.owner is None:
                document["zone"][zone]["owner"] = layer

    if not changed:
        raise LedgerError([f"no unmeasured entries of layer {layer!r} were supplied"])

    proposed_text = tomlkit.dumps(document)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            handle.write(proposed_text)
            temporary_path = Path(handle.name)
        os.chmod(temporary_path, stat.S_IMODE(path.stat().st_mode))
        proposed = load_table(temporary_path)
        for name, before in original.zones.items():
            after = proposed.zones[name]
            expected_owner = layer if before.owner is None and any(zone == name for zone, _entry in changed) else before.owner
            if after.owner != expected_owner:
                raise LedgerError([f"writing entries changed owner of {name!r} unexpectedly"])
            for entry in ENTRIES:
                expected = changed.get((name, entry), getattr(before, entry))
                if getattr(after, entry) != expected:
                    raise LedgerError([f"writing entries changed {name}.{entry} unexpectedly"])
        if proposed.bounds != original.bounds:
            raise LedgerError(["writing entries changed the named bounds"])
        findings = []
        for line in lines:
            try:
                tolerance = zone_entry(proposed, line["zones"], line["entry"])
            except LedgerError as error:
                findings.extend(error.args[0] if error.args and isinstance(error.args[0], list) else [str(error)])
                continue
            if line["e"] > tolerance:
                findings.append(
                    f"{line['test']}: measured e={line['e']!r} exceeds {line['entry']} tolerance {tolerance!r} "
                    f"over zones {line['zones']!r}"
                )
        if findings:
            raise LedgerError(findings)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Print the merged entries of the measurement files or directories given."""
    from scripts.structure.check_python import MIGRATED_LIST, read_migrated_layers

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="measurement files or directories (every lane)")
    parser.add_argument("--layer", default=None, help="report only the zones this layer owns")
    parser.add_argument("--write", action="store_true", help="atomically write this layer's unmeasured entries")
    parser.add_argument("--migrated", type=Path, default=MIGRATED_LIST)
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    args = parser.parse_args(argv)
    try:
        lines = read_lines(args.paths)
        if args.write and args.layer is None:
            raise LedgerError(["--write requires --layer"])
        result = merge(lines, load_table(args.table), read_migrated_layers(args.migrated), args.layer)
        if args.write:
            import subprocess

            head = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=args.table.resolve().parent, check=True, capture_output=True, text=True
            ).stdout.strip()
            write_table(args.table, result, lines, args.layer, head)
    except (LedgerError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
