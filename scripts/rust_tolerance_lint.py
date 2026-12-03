"""Source check for tolerance literals passed to the named Rust test comparators.

``RUST_COMPARATOR_TOLERANCE_SLOTS`` names each comparator of the Rust tests
and the positions of its tolerance arguments. A call of a named comparator
whose tolerance argument is a numeric literal (optionally negated) other than
zero is a finding; the value comes from ``setting_consts`` instead. This is a
lexer and an exact name match, not a Rust compiler: strings, nested comments
and raw strings cannot create a call. Nothing is inferred from identifier
words, literal magnitudes or aliases; a bound written any other way is judged
by the test itself and by review.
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

import re
from dataclasses import dataclass

#: Comparator function name -> zero-based positions of its tolerance arguments.
RUST_COMPARATOR_TOLERANCE_SLOTS: dict[str, tuple[int, ...]] = {
    "assert_close": (3,),
    "close_scaled": (3, 4),
}


@dataclass(frozen=True)
class Token:
    value: str
    line: int


_NUMBER = re.compile(
    r"(?:0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.(?!\.)[\d_]*)?(?:[eE][+-]?[\d_]+)?)(?:_?(?:f32|f64|u\d+|i\d+|usize|isize))?"
)
_IDENT = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
_RAW = re.compile(r'(?:br|cr|r)(#*)"')
_CHAR = re.compile(r"(?:b)?'(?:\\(?:u\{[\da-fA-F_]+\}|x[\da-fA-F]{2}|.)|[^'\\\n])'")


def tokens(source: str) -> list[Token]:
    """Tokenize relevant Rust syntax while retaining physical line numbers."""
    result = []
    pos = 0
    line = 1
    while pos < len(source):
        start = pos
        if source[pos].isspace():
            pos += 1
        elif source.startswith("//", pos):
            end = source.find("\n", pos)
            pos = len(source) if end < 0 else end
        elif source.startswith("/*", pos):
            level = 1
            pos += 2
            while pos < len(source) and level:
                if source.startswith("/*", pos):
                    level += 1
                    pos += 2
                elif source.startswith("*/", pos):
                    level -= 1
                    pos += 2
                else:
                    pos += 1
            if level:
                raise ValueError(f"unterminated Rust block comment at line {line}")
        elif raw := _RAW.match(source, pos):
            terminator = '"' + raw[1]
            end = source.find(terminator, raw.end())
            if end < 0:
                raise ValueError(f"unterminated Rust raw string at line {line}")
            pos = end + len(terminator)
            result.append(Token("STRING", line))
        elif source[pos] == '"' or source.startswith(('b"', 'c"'), pos):
            pos += 1 if source[pos] == '"' else 2
            while pos < len(source) and source[pos] != '"':
                pos += 2 if source[pos] == "\\" else 1
            if pos >= len(source):
                raise ValueError(f"unterminated Rust string at line {line}")
            pos += 1
            result.append(Token("STRING", line))
        elif char := _CHAR.match(source, pos):
            pos = char.end()
            result.append(Token("CHAR", line))
        elif number := _NUMBER.match(source, pos):
            pos = number.end()
            result.append(Token(number[0], line))
        elif ident := _IDENT.match(source, pos):
            pos = ident.end()
            result.append(Token(ident[0], line))
        else:
            item = next(
                (op for op in ("<=", ">=", "==", "!=", "&&", "||", "::", "->", "=>", "..") if source.startswith(op, pos)),
                source[pos],
            )
            pos += len(item)
            result.append(Token(item, line))
        line += source[start:pos].count("\n")
    return result


def _pairs(items: list[Token]) -> dict[int, int]:
    stack = []
    result = {}
    for i, item in enumerate(items):
        if item.value in ("(", "[", "{"):
            stack.append(i)
        elif item.value in (")", "]", "}"):
            if not stack or items[stack[-1]].value != {")": "(", "]": "[", "}": "{"}[item.value]:
                raise ValueError(f"unbalanced Rust group at line {item.line}")
            opening = stack.pop()
            result[opening] = i
            result[i] = opening
    if stack:
        raise ValueError(f"unclosed Rust group at line {items[stack[-1]].line}")
    return result


def _split(items: list[Token], separator: str) -> list[list[Token]]:
    out = []
    start = 0
    depth = 0
    for i, item in enumerate(items):
        if item.value in ("(", "[", "{"):
            depth += 1
        elif item.value in (")", "]", "}"):
            depth -= 1
        elif not depth and item.value == separator:
            out.append(items[start:i])
            start = i + 1
    out.append(items[start:])
    return out


def _numeric(item: Token) -> float | None:
    text = re.sub(r"_?(?:f32|f64|u\d+|i\d+|usize|isize)$", "", item.value).replace("_", "")
    if not _NUMBER.fullmatch(item.value):
        return None
    try:
        return float(int(text, 0)) if text.lower().startswith(("0x", "0o", "0b")) else float(text)
    except ValueError:
        return None


def undefined_comparators(sources) -> list[str]:
    """Names of ``RUST_COMPARATOR_TOLERANCE_SLOTS`` that no ``fn`` item of the given Rust sources defines."""
    defined = set()
    for source in sources:
        items = tokens(source)
        defined.update(following.value for item, following in zip(items, items[1:]) if item.value == "fn")
    return sorted(set(RUST_COMPARATOR_TOLERANCE_SLOTS) - defined)


def scan_rust(source: str) -> list[tuple[int, str]]:
    """Return line/reason for every literal tolerance argument of a named comparator call."""
    items = tokens(source)
    pairs = _pairs(items)
    findings = set()
    for i, item in enumerate(items[:-1]):
        slots = RUST_COMPARATOR_TOLERANCE_SLOTS.get(item.value)
        if slots is None or items[i + 1].value != "(" or (i and items[i - 1].value == "fn"):
            continue
        arguments = _split(items[i + 2 : pairs[i + 1]], ",")
        for slot in slots:
            if slot >= len(arguments):
                continue
            argument = arguments[slot][1:] if arguments[slot][:1] and arguments[slot][0].value == "-" else arguments[slot]
            if len(argument) == 1 and _numeric(argument[0]) not in (None, 0.0):
                findings.add(
                    (argument[0].line, f"Rust comparator {item.value} tolerance argument must come from jqmc/_setting.py")
                )
    return sorted(findings)
