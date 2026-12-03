"""Checks that ``jqmc_output.jsonl`` holds the values of the lines a ``jqmc`` run printed (issue #1145).

:func:`capture_printed` records what the handler of each recording
:class:`~jqmc._output_json.Session` prints. Two checks use it:

* :func:`assert_printed_lines_match_records` (printed text): each line printed
  through a :class:`~jqmc._output_json.Line` is formatted again by its
  template from the values stored in the file, and gives exactly the printed
  text. Every value printed through a ``Line`` must be recorded, unless its
  template names it ``_name`` (printed, deliberately not recorded) or a target
  limits it to other job types (``Target.jobs``); such a value, and one whose
  record a later line replaces, comes from the printed record itself.
* :func:`uncovered_numeric_lines` (coverage): every printed line with a number
  is a ``Line`` whose printed values are all recorded, or one of
  :data:`NON_RESULT_LINES`.

:func:`assert_run_output` applies the first to one run. The jqmc-tool records have
:func:`capture_tool_printed`, :func:`assert_tool_record_matches_printed` and
:func:`uncovered_tool_numeric_lines` (with :data:`TOOL_NON_RESULT_LINES`).

Run as a module (``python -m tests.test_jqmc_kernel._printed_output DUMP
INPUT.toml``), it runs ``python -m jqmc.jqmc_cli INPUT.toml`` and writes the
records of the recording session to ``DUMP`` (JSON); :func:`load_capture`
reads them back for a subprocess run.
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

import copy
import json
import logging
import math
import re
import sys

from jqmc import _output_json, _output_json_tool
from jqmc._output_json import Line, Printed

# A number standing alone (not part of an identifier such as ``j3`` or ``opt_J1_param``).
NUMERIC_TOKEN = re.compile(r"(?<![\w.])[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?!\w)(?!\.\d)")

_NUM = r"[+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|nan|inf)"

#: The last line of the header (logo, authors and license); the lines up to it are not results.
HEADER_END = "All rights reserved."

#: Printed lines with numbers that are not results, by name; each pattern is matched at the start of the line.
NON_RESULT_LINES = {
    # Basis summary (headers and Gaussian exponents/coefficients): part of the input Hamiltonian file.
    "basis exponent and coefficient": re.compile(rf"^\s+{_NUM}\s+{_NUM}\s*$"),
    "basis header": re.compile(r"^\s+\*\*basis set for atom index \d+: \S+\*\*\s*$"),
    # Initial walker coordinates (numpy array print); their shape is a Line.
    "initial walker coordinates": re.compile(r"^\s*(?:initial r_(?:up|dn)_carts\s*=\s*)?\[*\s*\[\[?\s*[-+0-9.eE ]+\]+\s*$"),
    # Compilation time, also printed as "Pre-compilation time for ...".
    "compilation time": re.compile(r"^Elapsed Time = [\d.]+ sec\.\s*$"),
    # Headers of timing tables; the step count is the run's own.
    "timing table header": re.compile(r"^Elapsed times per .*, averaged over \d+ .*steps\.\s*$"),
    # Device lists: the global one is a Line (``jax_devices``), the local ones repeat it per rank.
    "device list": re.compile(r"^\[?'?(?:Rank \d+: )?\[?\w*Device\(id=\d+"),
    # Header of the top-coordinates table (verbosity = "high"); its count is the number of recorded rows.
    "top coordinates header": re.compile(r"^\s*Top \d+ coordinates by generalized-force signal-to-noise:"),
    # Unit line of the stress and pressure tables.
    "stress and pressure unit line": re.compile(r"^\s+Component\s+Value \(Ha/bohr\^3\)\s*$"),
    # Plane-wave basis summary (k-point, |G|_max, kinetic cutoff, cos/sin split, stored G triplets): part of the
    # input Hamiltonian file, as the Gaussian exponents are; the number of AOs is a Line.
    "plane-wave basis summary": re.compile(
        r"^\s+(?:k_point \(fractional\) = |\|G\|_max = |kinetic cutoff \(max \|G\|\^2(?: / 2)?\) = "
        r"|(?:cos|sin) basis functions = |Number of stored integer G triplets = "
        r"|max \|m_a\|, \|m_b\|, \|m_c\| over stored triplets = )"
    ),
}

#: Lines with numbers that jqmc-tool prints on standard output and that are not results, by name (with
#: :data:`NON_RESULT_LINES`, whose system summary jqmc-tool prints too); matched at the start of the line.
TOOL_NON_RESULT_LINES = {
    # Header of the extrapolation: the 2 is the exponent of a^2.
    "extrapolation header": re.compile(r"^Extrapolation of the energy with respect to a\^2\.$"),
    # Twist table of a twist-averaged input (hamiltonian show-info): the k-points and weights of the input file,
    # and the twist chosen with --twist.
    "twist table": re.compile(
        r"^(?:Twist-averaged input: \d+ twists \(sum of BZ weights = [\d.]+\)\.|Showing twist \d+:"
        r"|\s+\d+\s+(?:Gamma|\([-+\d., ]+\))\s+[\d.]+)$"
    ),
    # vmc analyze-output: its table shows values that jqmc_output.jsonl holds.
    "analyze-output table row": re.compile(
        r"^ *\d+  +(?:[-+]?[\w.]+\(\d+\)|-)  +(?:[-+]?[\w.]+\(\d+\)|-)  +(?:[-+]?[\d.]+|nan|inf|-)$"
    ),
    # vmc average-wf: its result is the averaged file; the number of inputs and the MO-row coherence describe it.
    "average-wf summary": re.compile(
        r"^(?:Averaged \d+ \S+ Hamiltonian file\(s\) with uniform weights\."
        r"|Smallest MO-row coherence \|sum_i c_ik\| / sum_i \|c_ik\| = [\d.]+\.)$"
    ),
}


# -- Capture --------------------------------------------------------------------


class _Capture(logging.Filter):
    """Keeps every record its handler prints, and the activation and end of its session; never blocks a record."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list = []

    def filter(self, record: logging.LogRecord) -> bool:
        self.events.append(record.msg if isinstance(record.msg, Printed) else record.getMessage())
        return True


def capture_printed(monkeypatch) -> list[list]:
    """From now on, the events of each recording session, one list per :meth:`Session.attach`, in order.

    An event is a :class:`Printed` line or the text of another record that the
    session's handler prints, ``("activate", job_type)`` or ``("finish",)``.
    """
    captures: list[list] = []
    attach, activate, finish = _output_json.Session.attach, _output_json.Session.activate, _output_json.Session._finish

    def capturing_attach(session, handler):
        attach(session, handler)
        capture = _Capture()
        handler.addFilter(capture)
        session._printed_capture = capture.events
        captures.append(capture.events)

    def capturing_activate(session, job_type, *, restart):
        activate(session, job_type, restart=restart)
        if hasattr(session, "_printed_capture") and session.job_type is not None:
            session._printed_capture.append(("activate", job_type))

    def capturing_finish(session, record):
        if hasattr(session, "_printed_capture") and not session._closed:
            session._printed_capture.append(("finish",))
        finish(session, record)

    monkeypatch.setattr(_output_json.Session, "attach", capturing_attach)
    monkeypatch.setattr(_output_json.Session, "activate", capturing_activate)
    monkeypatch.setattr(_output_json.Session, "_finish", capturing_finish)
    return captures


def _line_names() -> dict[str, Line]:
    """``name -> Line`` of every line of the writers (``STRESS_ROWS[sigma_xx]`` for a line in a dict)."""
    names: dict[str, Line] = {}
    for module in (_output_json, _output_json_tool):
        prefix = "tool." if module is _output_json_tool else ""
        for name, value in vars(module).items():
            if isinstance(value, Line):
                names.setdefault(prefix + name, value)
            elif isinstance(value, dict):
                for key, line in value.items():
                    if isinstance(line, Line):
                        names.setdefault(f"{prefix}{name}[{key}]", line)
    return names


def dump_capture(events: list, path: str) -> None:
    """Write ``events`` to ``path`` as JSON (see :func:`load_capture`)."""
    names = {id(line): name for name, line in _line_names().items()}
    out = []
    for event in events:
        if isinstance(event, Printed):
            out.append({"line": names[id(event.line)], "text": str(event), "values": event.values})
        elif isinstance(event, tuple):
            out.append({"event": list(event)})
        else:
            out.append({"text": event})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)


def load_capture(path: str) -> list:
    """The events that :func:`dump_capture` wrote to ``path``."""
    lines = _line_names()
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    events: list = []
    for entry in entries:
        if "event" in entry:
            events.append(tuple(entry["event"]))
        elif "line" in entry:
            events.append(Printed(entry["text"], lines[entry["line"]], entry["values"]))
        else:
            events.append(entry["text"])
    return events


# -- (a) Printed text -----------------------------------------------------------


class _Origin:
    """A recorded value in the replayed records: the value of field ``name`` of the ``index``-th printed line."""

    __slots__ = ("value", "index", "name")

    def __init__(self, value, index: int, name: str) -> None:
        self.value, self.index, self.name = value, index, name

    def __eq__(self, other) -> bool:
        return self.value == (other.value if isinstance(other, _Origin) else other)

    def __hash__(self) -> int:
        return hash(json.dumps(self.value, sort_keys=True))

    def __deepcopy__(self, memo) -> _Origin:
        return _Origin(copy.deepcopy(self.value, memo), self.index, self.name)


def _key_names(line: Line) -> set[str]:
    """The values of ``line`` that name where its other values go: ``"{name}"`` key parts and entry names."""
    names = set()
    for target in line.targets:
        names.update(k[1:-1] for k in target.key if isinstance(k, str) and k.startswith("{"))
        if target.mode in ("entry", "entry_first"):
            names.add("name")
    return names


def _with_origins(printed: Printed, index: int) -> Printed:
    """``printed`` with each value that is recorded as a value (not ``None``) replaced by its :class:`_Origin`."""
    keys = _key_names(printed.line)
    values = {
        name: value if name in keys or value is None else _Origin(value, index, name) for name, value in printed.values.items()
    }
    replayed = _IndexedPrinted(str(printed), printed.line, values)
    replayed.index = index
    return replayed


class _IndexedPrinted(Printed):
    """A replayed :class:`Printed` line that knows its position among the captured lines."""

    __slots__ = ("index",)


class _NoFile:
    def close(self) -> None:
        pass


def _routed_names(session: _output_json.Session, target, line: Line, printed: Printed) -> list[str]:
    """The fields of ``printed`` that ``target`` accounts for in the records of ``session`` (none when it drops them).

    The conditions are those of :meth:`Session._apply`: an open step for a
    step target and a container that exists. A target whose ``jobs`` exclude
    the run's job type declares its fields as not recorded for that job type
    (a sampler line that VMC prints but only an MCMC run records), so they
    are accounted for although nothing is stored.
    """
    if target.jobs is not None and session.job_type not in target.jobs:
        return list(line._recorded(target))
    root = session._step if target.scope == "step" else session._top
    if root is None:
        return []
    key = [str(printed.values[k[1:-1]]) if isinstance(k, str) and k.startswith("{") else k for k in target.key]
    mode = target.mode
    # The walk creates what ``_apply`` creates next with the same key, so it changes nothing that would not change.
    if _output_json._walk(root, key, create=mode != "update", last_is_list=mode.startswith("append")) is None:
        return []
    return list(line._recorded(target))


class _Routing:
    """Mixin of a session that notes, per printed line, the fields its targets put into the records."""

    def _apply(self, target, line, printed) -> None:
        index = getattr(printed, "index", None)
        if index is not None:
            self.routed.setdefault(index, set()).update(_routed_names(self, target, line, printed))
        super()._apply(target, line, printed)


class _Replay(_Routing, _output_json.Session):
    """The writer's routing of the captured lines, with :class:`_Origin` values; keeps its records in memory."""

    def __init__(self) -> None:
        super().__init__(writer=True)
        self._file = _NoFile()
        self.records: list[dict] = []
        self.routed: dict[int, set[str]] = {}

    def _write(self, record: dict) -> None:
        self.records.append(copy.deepcopy(record))


def _printed(events: list) -> list[Printed]:
    return [event for event in events if isinstance(event, Printed)]


def _replayed_run(events: list) -> tuple[dict, dict[int, set[str]]]:
    """The fields of the run the events printed, as :func:`merge_run` gives them, with :class:`_Origin` values.

    Also returns, per printed line, the fields that the writer's routing puts into the records.
    """
    replay = _Replay()
    index = 0
    for event in events:
        if isinstance(event, Printed):
            replay.record(_with_origins(event, index))
            index += 1
        elif event == ("finish",):
            replay._finish({"record": "end"})
        elif isinstance(event, tuple) and event[0] == "activate":
            replay.job_type = event[1]
    if not replay._closed:
        # A run killed before it ended: its records hold what was printed up to then.
        replay._finish({"record": "end"})
    return _output_json.merge_run(replay.records), replay.routed


def _same(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, float) and math.isnan(actual):
        return math.isnan(expected)
    return actual == expected


def _match(expected, actual, stored: dict, where: str) -> None:
    """``actual`` (the file) has the layout of ``expected`` (the replay); collect the stored value of each origin."""
    if isinstance(expected, _Origin):
        known = stored.setdefault(expected.index, {})
        if expected.name in known:
            assert _same(actual, known[expected.name]), f"{where}: {actual!r} != {known[expected.name]!r} stored elsewhere"
        known[expected.name] = actual
    elif isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: {actual!r} is not an object"
        assert set(actual) == set(expected), f"{where}: keys {sorted(set(actual) ^ set(expected))} differ"
        for key in expected:
            _match(expected[key], actual[key], stored, f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{where}: {actual!r} is not a list"
        assert len(actual) == len(expected), f"{where}: {len(actual)} != {len(expected)} entries"
        for index, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _match(e, a, stored, f"{where}[{index}]")
    else:
        assert _same(actual, expected), f"{where}: {actual!r} != {expected!r}"


def _unrecorded_fields(line: Printed, routed: set[str]) -> list[str]:
    """The values that ``line`` prints, or prints through another field, but that its targets do not account for.

    A field whose name starts with ``_`` is declared in the template as printed but not recorded, and one that
    a target limits to other job types (``Target.jobs``) is declared there.
    """
    return sorted(name for name in line.line._fields if not name.startswith("_") and name not in routed)


def _assert_recorded(printed: list[Printed], routed: dict[int, set[str]], context: str) -> None:
    """Every value printed through a :class:`Line` is recorded, unless its field is declared unrecorded (``_name``)."""
    for index, line in enumerate(printed):
        missing = _unrecorded_fields(line, routed.get(index, set()))
        assert not missing, f"{context}: the line\n  {str(line)!r}\nprints {missing}, which no record holds"


def _assert_reprinted(printed: list[Printed], stored: dict, context: str) -> None:
    for index, line in enumerate(printed):
        values = {**line.values, **stored.get(index, {})}
        if line.line is _output_json.JAX_ENVIRONMENT:
            # The block JAX formats is printed unchanged; its values are read from it (``jax_environment``).
            values["_text"] = str(line)
        text = str(line.line(**values))
        # A summary that nests another one indents its lines (``"  " + printed``): only whitespace may be added.
        start = str(line).find(text)
        padding = (str(line)[:start], str(line)[start + len(text) :]) if start >= 0 else ("x", "x")
        assert not "".join(padding).strip(), (
            f"{context}: from the stored values\n  {text!r}\nbut the run printed\n  {str(line)!r}"
        )


def assert_printed_lines_match_records(events: list, records: list[dict], context: str) -> None:
    """The records of one run in the file hold the values its printed lines print, at full precision.

    ``records`` are read from the file (:func:`~jqmc._output_json.read_runs`).
    The captured lines are routed again as the writer routes them; the file
    must have the same layout (keys, list lengths, and the same constants and
    texts), every value printed through a line must be one the routing puts
    into the records (a field named ``_name`` in the template is declared as
    printed but not recorded, and a target's ``jobs`` declares its fields as
    not recorded for the other job types), and each printed line, formatted by its
    template from the values the file stores for it, must give exactly the
    printed text. A recorded value that a later line of the run replaces (or,
    for a ``first`` target, an earlier one keeps) is taken from the printed
    line; the value the file holds in its place is checked with that line.
    """
    stored: dict = {}
    replayed, routed = _replayed_run(events)
    _assert_recorded(_printed(events), routed, context)
    _match(replayed, _output_json.merge_run(records), stored, f"{context}: JSON")
    _assert_reprinted(_printed(events), stored, context)


# -- (b) Coverage -----------------------------------------------------------------


def uncovered_numeric_lines(events: list, text: str | None = None) -> list[str]:
    """Printed lines with a number that are neither a :class:`Line` nor one of :data:`NON_RESULT_LINES`.

    The header, up to :data:`HEADER_END`, is skipped.

    A :class:`Printed` line covers its text only when every value it prints
    is recorded (see :func:`assert_printed_lines_match_records`). ``text``
    (the printed log, when the test has it) is checked line by line against
    the lines of those records; without it, every other captured record is
    checked.
    """
    printed = _printed(events)
    routed = _replayed_run(events)[1]
    recorded = [line for index, line in enumerate(printed) if not _unrecorded_fields(line, routed.get(index, set()))]
    if text is None:
        kept = {id(line) for line in recorded}
        lines = [line for event in events if isinstance(event, str) and id(event) not in kept for line in event.splitlines()]
    else:
        lines = text.splitlines()
    return _uncovered(lines, recorded)


def _uncovered(lines: list[str], recorded: list[Printed], non_result: tuple = ()) -> list[str]:
    """The ``lines`` with a number that are not a line of ``recorded`` nor one of :data:`NON_RESULT_LINES` (or ``non_result``)."""
    patterns = [*NON_RESULT_LINES.values(), *non_result]
    printed_lines = {text for line in recorded for text in str(line).splitlines()}
    for index, line in enumerate(lines):
        if line.strip() == HEADER_END:
            lines = lines[index + 1 :]
            break
    return [
        line.strip()
        for line in lines
        if NUMERIC_TOKEN.search(line) and line not in printed_lines and not any(pattern.match(line) for pattern in patterns)
    ]


def assert_run_output(events: list, records: list[dict], context: str) -> dict:
    """The printed-text check for one run; returns its fields (:func:`~jqmc._output_json.merge_run`)."""
    assert_printed_lines_match_records(events, records, context)
    return _output_json.merge_run(records)


def recorded_values(events: list) -> dict:
    """The values the printed lines of ``events`` give, routed as the writer routes them before a run starts (no file)."""
    session = _output_json.Session(writer=False)
    for event in _printed(events):
        session.record(event)
    return {**session._top, "system": _output_json._materialize_system(session._top.get("system", {}))}


def recorded_run(events: list, job_type: str) -> dict:
    """The fields that the printed lines of ``events`` give a run of ``job_type`` (:func:`merge_run`; no file)."""
    replay = _Replay()
    replay.job_type = job_type
    for event in _printed(events):
        replay.record(event)
    replay._finish({"record": "end"})
    return _output_json.merge_run(replay.records)


# -- jqmc-tool ----------------------------------------------------------------------


def capture_tool_printed(monkeypatch) -> list[list[Printed]]:
    """From now on, the lines each jqmc-tool command records, one list per invocation, in order."""
    captures: list[list[Printed]] = []
    init, record = _output_json_tool._Invocation.__init__, _output_json_tool._Invocation.record
    # Each capture keeps its own list on the invocation, so that captures can be nested.
    key = object()

    def capturing_init(invocation, command, arguments, banner):
        lines: list[Printed] = []
        invocation.__dict__.setdefault("_printed_captures", {})[key] = lines
        captures.append(lines)
        init(invocation, command, arguments, banner)

    def capturing_record(invocation, printed):
        invocation._printed_captures[key].append(printed)
        record(invocation, printed)

    monkeypatch.setattr(_output_json_tool._Invocation, "__init__", capturing_init)
    monkeypatch.setattr(_output_json_tool._Invocation, "record", capturing_record)
    return captures


def capture_tool_echo(monkeypatch) -> list[Printed]:
    """From now on, every :class:`Printed` line that ``jqmc_tool`` echoes, also outside a recorded command."""
    echoed: list[Printed] = []
    echo = _output_json_tool.echo

    def capturing_echo(text, *, err=False):
        if isinstance(text, Printed):
            echoed.append(text)
        echo(text, err=err)

    monkeypatch.setattr(_output_json_tool, "echo", capturing_echo)
    return echoed


def tool_recorded_values(command: str, printed: list[Printed]) -> dict:
    """The fields that the record of ``command`` holds for the lines ``printed`` (routed as the writer does, no file)."""
    invocation = _output_json_tool._Invocation(command, [], ())
    for line in printed:
        invocation.record(line)
    return invocation._record("result")


class _ToolJqmcLines(_Routing, _output_json_tool._JqmcLines):
    """The routing of the jqmc lines (build information, Hamiltonian summary) of a jqmc-tool command."""

    def __init__(self) -> None:
        super().__init__()
        self.routed: dict[int, set[str]] = {}


def _tool_replay(printed: list[Printed], command: str, arguments: list[str]):
    """The record of ``command`` routed again from ``printed``, with :class:`_Origin` values, and per line the fields
    its targets put into the record (the ``Error: ...`` line puts its message into the ``error`` record)."""
    # The invocation is never finished, so it writes nothing.
    replay = _output_json_tool._Invocation(command, arguments, ())
    replay._jqmc_lines = _ToolJqmcLines()
    routed = replay._jqmc_lines.routed
    for index, line in enumerate(printed):
        if line.line is _output_json_tool.ERROR:
            routed[index] = {"message"}
        for target in line.line.targets:
            if target.scope == _output_json_tool.SCOPE:
                routed.setdefault(index, set()).update(line.line._recorded(target))
        replay.record(_with_origins(line, index))
    return replay, routed


def uncovered_tool_numeric_lines(printed: list[Printed], text: str) -> list[str]:
    """The lines of ``text`` (the standard output of one jqmc-tool command) with a number that its record does not hold.

    As :func:`uncovered_numeric_lines`: a line is covered when it is a line of
    ``printed`` (the lines the command recorded, :func:`capture_tool_printed`)
    whose printed values are all recorded, or one of :data:`NON_RESULT_LINES`
    and :data:`TOOL_NON_RESULT_LINES`.
    """
    routed = _tool_replay(printed, "", [])[1]
    recorded = [line for index, line in enumerate(printed) if not _unrecorded_fields(line, routed.get(index, set()))]
    return _uncovered(text.splitlines(), recorded, tuple(TOOL_NON_RESULT_LINES.values()))


def assert_tool_record_matches_printed(printed: list[Printed], record: dict, context: str) -> None:
    """A jqmc-tool record holds the values of the lines its command printed, at full precision (as above).

    The ``Error: ...`` line of a failed command is recorded as the ``message`` of its ``error`` record.
    """
    for line in printed:
        if line.line is _output_json_tool.ERROR:
            assert (record["record"], record["message"]) == ("error", line.values["message"]), f"{context}: {str(line)!r}"
    replay, routed = _tool_replay(printed, record["command"], record["arguments"])
    _assert_recorded(printed, routed, context)
    expected = replay._record(record["record"])
    kept = {k: v for k, v in record.items() if k not in ("exception", "type", "message")}
    stored: dict = {}
    _match(expected, kept, stored, f"{context}: JSON")
    _assert_reprinted(printed, stored, context)


if __name__ == "__main__":
    import atexit
    import runpy

    class _Patch:
        def setattr(self, owner, name, value):
            setattr(owner, name, value)

    dump_path = sys.argv[1]
    sys.argv = ["jqmc", *sys.argv[2:]]
    captured = capture_printed(_Patch())
    atexit.register(lambda: captured and dump_capture(captured[-1], dump_path))
    runpy.run_module("jqmc.jqmc_cli", run_name="__main__", alter_sys=True)
