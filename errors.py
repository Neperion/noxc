from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pos:
    file: str
    line: int
    col: int

    def __str__(self):
        return f'{self.file}:{self.line}:{self.col}'


class CompileError(Exception):
    severity = 'error'

    def __init__(self, msg: str, pos: Pos | None = None, notes: list[str] | None = None):
        super().__init__(msg)
        self.msg = msg
        self.pos = pos
        self.notes = notes or []

    def render(self, sources: dict[str, str] | None = None) -> str:
        """The error with a source excerpt and a caret under the column."""
        head = f'{self.pos}: {self.severity}: {self.msg}' if self.pos else f'{self.severity}: {self.msg}'
        lines = [head]
        if self.pos and sources and self.pos.file in sources:
            src_lines = sources[self.pos.file].splitlines()
            if 0 < self.pos.line <= len(src_lines):
                text = src_lines[self.pos.line - 1].replace('\t', '    ')
                lines.append('    ' + text)
                lines.append('    ' + ' ' * (self.pos.col - 1) + '^')
        for n in self.notes:
            lines.append(f'note: {n}')
        return '\n'.join(lines)


class Warning_(CompileError):
    """A warning: reported, but the program still compiles."""
    severity = 'warning'


class Cascade(CompileError):
    """An error that only follows from one already reported (a use of a
    name whose declaration failed): never shown."""


class CycleError(CompileError):
    """A declaration whose value depends on itself."""


def read_source(path: str) -> str:
    """A Nox source file. It must be UTF-8: anything else is an error at
    the first bad byte. CR LF line ends read as LF (a lone CR is a space)."""
    with open(path, 'rb') as f:
        data = f.read()
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as e:
        line = data.count(b'\n', 0, e.start) + 1
        start = data.rfind(b'\n', 0, e.start) + 1
        col = len(data[start:e.start].decode('utf-8', 'replace')) + 1
        raise CompileError('invalid UTF-8', Pos(path, line, col)) from None
    return text.replace('\r\n', '\n')
