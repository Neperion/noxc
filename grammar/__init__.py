"""Language definition data for noxc.

Everything that describes the *surface* of Nox -- keywords, symbols, token
patterns, operator precedence, builtin types, C backend settings -- lives in
the JSON files of this directory. This module loads them once and exposes
them as ready-to-use Python values. To add a keyword, an operator or a
builtin type, edit the JSON; the code reads it from here. Then run
`python tools/gen_grammar.py`: it writes the same tables, as Nox constants,
into compiler/grammar.nox for the compiler written in Nox.
"""
from __future__ import annotations

import json
import os
import re

_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(name: str) -> dict:
    with open(os.path.join(_DIR, name), encoding='utf-8') as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith('$')}


LEXICON = _load('lexicon.json')
OPERATORS = _load('operators.json')
TYPES = _load('types.json')
BACKEND = _load('backend.json')

# ---------------------------------------------------------------- lexicon
KEYWORDS: frozenset[str] = frozenset(LEXICON['keywords'])
#: symbols sorted longest first, so the lexer can take the first match
SYMBOLS: tuple[str, ...] = tuple(sorted(LEXICON['symbols'], key=len, reverse=True))
LINE_COMMENT: str = LEXICON['line_comment']
#: (kind, compiled pattern) in matching order
TOKEN_PATTERNS: list[tuple[str, re.Pattern]] = [
    (t['kind'], re.compile(t['pattern'])) for t in LEXICON['tokens']]
ESCAPES: dict[str, int] = LEXICON['escapes']
HEX_ESCAPE = re.compile(LEXICON['hex_escape'])
UNICODE_ESCAPE = re.compile(LEXICON['unicode_escape'])
FORMAT_SPEC = re.compile(LEXICON['format_spec'])
HIGHLIGHT: dict[str, list[str]] = LEXICON['highlight']

# ---------------------------------------------------------------- operators
#: level name -> binding power (higher binds tighter)
PREC: dict[str, int] = {name: i + 1 for i, name in enumerate(OPERATORS['levels'])}
#: binary operator -> binding power
BINARY: dict[str, int] = {op: PREC[level] for op, level in OPERATORS['binary'].items()}
ASSIGN_OPS: frozenset[str] = frozenset(OPERATORS['assign'])
PREFIX_OPS: frozenset[str] = frozenset(OPERATORS['prefix'])
RANGE_OPS: frozenset[str] = frozenset(OPERATORS['range'])
OP_CLASSES: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in OPERATORS['classes'].items()}
C_OPERATOR: dict[str, str] = OPERATORS['c']
ARITH_MODES: dict[str, list[str]] = OPERATORS['modes']   # `i32.wrapping.add`, `u8.saturating.sub`

# ---------------------------------------------------------------- backend
C_KEYWORDS: frozenset[str] = frozenset(BACKEND['c_keywords'])
RESERVED_FIELDS: frozenset[str] = frozenset(BACKEND['reserved_fields'])
CALLCONV: dict[str, str] = BACKEND['callconv']
#: `struct.packed`, `union.tag(T)`, `proc.callconv(...)`: the words allowed after each
MODIFIERS: dict[str, list[str]] = LEXICON['modifiers']

#: C type name -> Nox type name (or a choice by target), for import("c")
C_TYPES: dict = BACKEND['c_types']

CC: dict = BACKEND['cc']
#: known targets (`--target`), used when no C compiler can describe them (bootstrap/noxc/target.py)
TARGETS: dict = BACKEND['targets']
#: build modes (Zig's Debug, ReleaseSafe, ReleaseFast, ReleaseSmall): debug, safe, fast, small
MODES: list[str] = list(BACKEND['cc']['mode_flags'])
PANIC_EXIT_CODE: int = BACKEND['panic_exit_code']
