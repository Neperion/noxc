"""Nox lexer.

No Nox token spans two lines, so every line is tokenized on its own: a line
is scanned with one combined regular expression built from
grammar/lexicon.json (`tokens` in order, then `symbols`). Format strings
are the only token with structure: their `{expr#spec}` parts are tokenized
recursively.

Token kinds: IDENT KEYWORD INT FLOAT STRING CHAR FSTRING LABEL SLABEL SYMBOL EOF
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..sema import floats
from .. import grammar as G
from ..errors import CompileError, Pos


@dataclass
class Token:
    kind: str
    value: object        # str | int | float | bytes | list (f-string parts)
    pos: Pos
    text: str = ''

    def is_(self, kind: str, value=None) -> bool:
        return self.kind == kind and (value is None or self.value == value)

    def __repr__(self):
        return f'{self.kind}({self.value!r})'


@dataclass
class FPart:
    """An interpolated `{expr#spec}` piece of an f-string."""
    tokens: list
    spec: str
    debug: str | None    # `{x = }` keeps the source text "x = "


def _master(skip_floats: bool) -> re.Pattern:
    alts = [f'(?P<t{i}>{p.pattern})' for i, (kind, p) in enumerate(G.TOKEN_PATTERNS)
            if not (skip_floats and kind == 'FLOAT')]
    alts.append('(?P<sym>' + '|'.join(re.escape(s) for s in G.SYMBOLS) + ')')
    return re.compile('|'.join(alts))


KINDS = {f't{i}': kind for i, (kind, _) in enumerate(G.TOKEN_PATTERNS)}
MASTER = _master(False)
MASTER_AFTER_DOT = _master(True)     # `t.0.1` is two tuple accesses, not `t.` `0.1`
SPACE = re.compile(r'[ \t\r]*')       # the only whitespace (no Unicode spaces)
QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')


class LineLexer:
    """Tokenizes one line. `col0` is the column of line[0] (for f-string parts)."""

    def __init__(self, line: str, filename: str, row: int, col0: int = 1):
        self.line = line
        self.filename = filename
        self.row = row
        self.col0 = col0

    def pos(self, i: int) -> Pos:
        return Pos(self.filename, self.row, self.col0 + i)

    def error(self, msg: str, i: int):
        raise CompileError(msg, self.pos(i))

    # ------------------------------------------------------------ escapes
    def unescape(self, body: str, i: int) -> bytes:
        """Decodes the escapes of a quoted literal body starting at column i."""
        out = bytearray()
        k = 0
        while k < len(body):
            c = body[k]
            if c != '\\':
                out += c.encode('utf-8')
                k += 1
                continue
            e = body[k + 1:k + 2]
            if e in G.ESCAPES:
                out.append(G.ESCAPES[e])
                k += 2
                continue
            m = G.HEX_ESCAPE.match(body, k + 1) or G.UNICODE_ESCAPE.match(body, k + 1)
            if not m:
                self.error(f'invalid escape sequence \\{e}', i + k)
            if m.re is G.HEX_ESCAPE:
                out.append(int(m.group(1), 16))
            else:
                cp = int(m.group(1), 16)
                if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:     # not a character
                    self.error(f'invalid escape sequence \\{e}', i + k)
                out += chr(cp).encode('utf-8')
            k = m.end()
        return bytes(out)

    # ------------------------------------------------------------ f-strings
    def fstring(self, i: int) -> tuple[list, int]:
        """Scans f"..." starting at the `f`. Returns (parts, end index).
        A lone `}` is a literal character; `\\{` is a literal `{`."""
        start, k = i, i + 2
        parts: list = []
        chunk_start = k
        line = self.line

        def flush(end):
            if end > chunk_start:
                parts.append(self.unescape(line[chunk_start:end], chunk_start))

        while True:
            if k >= len(line):
                self.error('unterminated format string', start)
            c = line[k]
            if c == '\\':
                k += 2
            elif c == '"':
                flush(k)
                return parts, k + 1
            elif c == '{':
                flush(k)
                k = self.fpart(k, parts)
                chunk_start = k
            else:
                k += 1

    def fpart(self, i: int, parts: list) -> int:
        """Scans `{expr#spec}` at line[i]; appends an FPart; returns the end."""
        line = self.line
        if line.startswith('{{', i):
            self.error("a literal '{' in a format string is written '\\{' ('{{' is Python's way)", i)
        k, depth = i + 1, 0
        hash_at = None
        while True:
            if k >= len(line):
                self.error('unterminated interpolation in format string', i)
            m = QUOTED.match(line, k)
            if m:
                k = m.end()
                continue
            c = line[k]
            if c in '([{':
                depth += 1
            elif c in ')]}':
                if depth == 0 and c == '}':
                    break
                depth -= 1
            elif c == '#' and depth == 0 and hash_at is None:
                hash_at = k
            k += 1
        expr_end = hash_at if hash_at is not None else k
        expr = line[i + 1:expr_end]
        spec = line[hash_at + 1:k].strip(' \t\r') if hash_at is not None else ''
        debug = None
        m = re.search(r'[ \t\r]*=[ \t\r]*$', expr)
        if m and not re.search(r'[=!<>]=[ \t\r]*$', expr):
            debug, expr = expr, expr[:m.start()]
        toks = LineLexer(expr, self.filename, self.row, self.col0 + i + 1).tokenize()
        if not toks:
            self.error('empty interpolation in format string', i)
        parts.append(FPart(toks, spec, debug))
        return k + 1

    # ------------------------------------------------------------ main loop
    def token(self, i: int, prev: Token | None) -> tuple[Token, int]:
        after_dot = prev is not None and prev.is_('SYMBOL', '.')
        m = (MASTER_AFTER_DOT if after_dot else MASTER).match(self.line, i)
        if m is None:
            c = self.line[i]
            if c in '"\'`':
                self.error('unterminated literal', i)
            if c == '@':
                self.error("expected a label name after '@'", i)
            self.error(f"invalid character '{c}'" if '!' <= c <= '~' else f"invalid character U+{ord(c):04X}", i)
        text, pos = m.group(0), self.pos(i)
        if m.lastgroup == 'sym':
            return Token('SYMBOL', text, pos, text), m.end()
        kind = KINDS[m.lastgroup]
        if kind == 'IDENT':
            # keywords are plain names after '.', e.g. `x.type` or `.align`
            kind = 'KEYWORD' if text in G.KEYWORDS and not after_dot else 'IDENT'
            return Token(kind, text, pos, text), m.end()
        if kind in ('INT', 'FLOAT'):
            if re.match(r'[A-Za-z0-9_]', self.line[m.end():m.end() + 1]):
                tail = re.match(r'[A-Za-z0-9_]*', self.line[m.end():]).group(0)
                self.error(f'invalid number literal {text}{tail}', i)
            clean = text.replace('_', '')
            if kind == 'INT':
                val = int(clean, 0) if clean[:2] in ('0x', '0b', '0o') else int(clean)
            else:
                val = floats.round_to(floats.parse(clean))     # exact, then f128 precision
            return Token(kind, val, pos, text), m.end()
        if kind == 'FSTRING':
            parts, end = self.fstring(i)
            return Token('FSTRING', parts, pos, self.line[i:end]), end
        if kind == 'RAW':
            return Token('STRING', text[1:-1].replace('``', '`').encode('utf-8'), pos, text), m.end()
        if kind in ('STRING', 'QIDENT', 'SLABEL'):
            q = text.index('"')
            val = self.unescape(text[q + 1:-1], i + q + 1)
            if kind == 'STRING':
                return Token('STRING', val, pos, text), m.end()
            return Token('IDENT' if kind == 'QIDENT' else 'SLABEL', val.decode('utf-8'), pos, text), m.end()
        if kind == 'CHAR':
            val = self.unescape(text[1:-1], i + 1)
            if len(val) == 1:
                return Token('CHAR', val[0], pos, text), m.end()
            try:
                chars = val.decode('utf-8')
            except UnicodeDecodeError:
                chars = ''
            if len(chars) != 1:
                self.error('character literal must contain exactly one character', i)
            return Token('CHAR', ord(chars), pos, text), m.end()
        if kind == 'LABEL':
            return Token('LABEL', text[1:], pos, text), m.end()
        raise AssertionError(kind)

    def tokenize(self) -> list[Token]:
        toks: list[Token] = []
        i = 0
        while True:
            j = SPACE.match(self.line, i).end()
            if j >= len(self.line) or self.line.startswith(G.LINE_COMMENT, j):
                return toks
            tok, end = self.token(j, toks[-1] if toks else None)
            toks.append(tok)
            i = end


def tokenize(src: str, filename: str = '<input>') -> list[Token]:
    """Tokenizes a whole source file, line by line."""
    toks: list[Token] = []
    lines = src.split('\n')
    for row, line in enumerate(lines, 1):
        toks += LineLexer(line, filename, row).tokenize()
    toks.append(Token('EOF', None, Pos(filename, len(lines), len(lines[-1]) + 1)))
    return toks
