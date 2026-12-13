"""Checks calls of C's printf and scanf families against their format
string, when the format is written at the call (`"%d\\x00"&[..].ptr`, or
either side of an `if`-`else`): the number of arguments, and that each one
is what its conversion reads (`-Wformat` in C compilers). A wrong argument
to a C variadic function isn't converted: C reads it as something else."""
from __future__ import annotations

import re

from ..sema import types as T
from ..syntax import ast as A

# C name -> (index of the format parameter, 'printf' or 'scanf')
FUNCTIONS = {
    'printf': (0, 'printf'), 'fprintf': (1, 'printf'), 'dprintf': (1, 'printf'),
    'sprintf': (1, 'printf'), 'snprintf': (2, 'printf'), '__mingw_printf': (0, 'printf'),
    '__mingw_fprintf': (1, 'printf'), '__mingw_sprintf': (1, 'printf'), '__mingw_snprintf': (2, 'printf'),
    'quadmath_snprintf': (2, 'printf'),
    'scanf': (0, 'scanf'), 'fscanf': (1, 'scanf'), 'sscanf': (1, 'scanf'),
}

SPEC = re.compile(r'%(?P<flags>[-+ #0\']*)(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d*))?'
                  r'(?P<len>hh|h|ll|l|j|z|t|L|q|Q)?(?P<conv>[diouxXeEfFgGaAcspn%]|\[\^?\]?[^\]]*\])')


def format_strings(node) -> list[bytes] | None:
    """The literal format strings an argument can be, or None if it isn't written at the call."""
    while isinstance(node, (A.Member, A.Index, A.AddrOf)):
        if isinstance(node, A.Member) and node.name != 'ptr':
            return None
        node = node.target
    if isinstance(node, A.StrLit):
        v = node.value
        return [v if isinstance(v, bytes) else v.encode()]
    if isinstance(node, A.IfExpr):
        a, b = format_strings(node.then), format_strings(node.else_)
        return a + b if a is not None and b is not None else None
    return None


def expected_args(fmt: bytes, family: str) -> list[tuple[str, str]] | str:
    """What each argument must be: a list of (kind, length modifier), kinds
    'int', 'float', 'ptr', 'str'; or an error message."""
    text = fmt.split(b'\x00')[0].decode('latin-1')
    out = []
    i = 0
    while True:
        j = text.find('%', i)
        if j < 0:
            return out
        m = SPEC.match(text, j)
        if m is None:
            return f'unknown conversion at "{text[j:j + 4]}"'
        i = m.end()
        conv, length = m.group('conv'), m.group('len') or ''
        if conv == '%':
            continue
        if family == 'scanf':
            if m.group('width') == '*' or m.group('flags') == '' and text[j + 1:j + 2] == '*':
                continue                     # `%*d`: read and dropped
            out.append(('ptr', length))
            continue
        if m.group('width') == '*':
            out.append(('int', 'star'))
        if m.group('prec') == '*':
            out.append(('int', 'star'))
        if conv in 'diouxXc':
            out.append(('int', length))
        elif conv in 'eEfFgGaA':
            out.append(('float', length))
        elif conv == 's':
            out.append(('str', length))
        elif conv in 'pn':
            out.append(('ptr', length))
        else:
            return f'unknown conversion "%{conv}"'


def mismatch(kind: str, length: str, t) -> str | None:
    """Why an argument of type `t` doesn't fit, or None."""
    if t is T.UNTYPED_INT:
        t_kind, bits = 'int', 32
    elif t is T.UNTYPED_FLOAT:
        t_kind, bits = 'float', 64
    elif isinstance(t, (T.IntT, T.BoolT)):
        t_kind, bits = 'int', getattr(t, 'bits', 8)
    elif isinstance(t, T.FloatT):
        t_kind, bits = 'float', t.bits
    elif isinstance(t, (T.PtrT, T.ManyPtrT, T.OptT)):
        t_kind, bits = 'ptr', 64
    else:
        return None
    want = 'ptr' if kind == 'str' else kind
    if want != t_kind:
        return {'int': 'an integer', 'float': 'a float', 'ptr': 'a pointer'}[want]
    if kind == 'int':
        if length in ('ll', 'j', 'q') and bits < 64:
            return 'a 64-bit integer'
        if length in ('', 'h', 'hh', 'star') and bits > 32:
            return f'an integer of at most 32 bits (`%l{"d"}` or `%ll{"d"}` for 64)'
    if kind == 'float':
        if length == 'Q' and bits != 128:
            return 'an f128'
        if length == 'L' and getattr(t, 'ctype', '') not in ('long double',) and bits <= 64:
            return 'a `c.longdouble`'
        if length == '' and bits > 64:
            return 'an f32 or f64 (`%L...` for `c.longdouble`, `%Q...` for f128)'
    return None


def check_call(err, name: str, arg_nodes: list, arg_types: list, pos):
    """`err(message, pos)` for a call of `name` whose format doesn't match its arguments.
    `arg_nodes`/`arg_types` are all the call's arguments (None for a type not known)."""
    spec = FUNCTIONS.get(name)
    if spec is None:
        return
    index, family = spec
    if index >= len(arg_nodes):
        return
    formats = format_strings(arg_nodes[index])
    if not formats:
        return
    rest = arg_types[index + 1:]
    for fmt in formats:
        exp = expected_args(fmt, family)
        shown = fmt.split(b'\x00')[0].decode('latin-1').encode('unicode_escape').decode('ascii')
        if isinstance(exp, str):
            err(f'{name}: {exp} in the format "{shown}"', arg_nodes[index].pos)
            return
        if len(exp) != len(rest):
            err(f'{name}: the format "{shown}" reads {len(exp)} argument{"s" if len(exp) != 1 else ""} '
                f'after it, and {len(rest)} {"is" if len(rest) == 1 else "are"} given', pos)
            return
        for k, ((kind, length), t) in enumerate(zip(exp, rest)):
            why = mismatch(kind, length, t)
            if why is not None:
                err(f"{name}: argument {index + 2 + k} is a '{t}', but the format \"{shown}\" "
                    f"reads {why} there", arg_nodes[index + 1 + k].pos)
                return
