"""`import("stdio.h")`: a C header as a Nox namespace.

The target's C compiler preprocesses the header (`cc -E -dD`, so the macros
come along), then this module translates the declarations it understands
into Nox source, which is compiled like any module:

    C                                   Nox
    int f(const char *s, ...);          extern f: proc(s: ?[*]u8, ..) -> c.int;
    extern FILE *stdin;                 extern stdin: ?[*mut]FILE;
    struct point { int x, y; };         struct_point := struct.ordered { x: c.int, y: c.int };
    typedef struct point Point;         Point := struct_point;
    union u { int i; float f; };        union_u := union.raw { i: c.int, f: f32 };
    enum color { RED, GREEN = 4 };      RED: c.int = 0;  GREEN: c.int = 4;  enum_color := c.int;
    #define SIZE (4 * 1024)             SIZE := 4096;
    #define NAME "nox"                  NAME := "nox";

`char` is `u8`, as in Zig. Pointers are optional many-item pointers (C's
pointers can be null and can point to arrays); `void *` is `?[*mut]u8`.
Struct, union and enum tags get a `struct_` / `union_` / `enum_` prefix,
since C keeps tags apart from other names (`struct stat` and `stat()`).

Bitfields become `using` fields of packed structs, placed as C places
them; a function-like macro whose body is an expression becomes a generic
procedure (`with T: type { S_ISDIR := proc(m: T) -> bool { ... }; }`).
What Nox can't express (`va_list`, `_Complex`, macros with casts, ...) is
translated into a constant that is a compile error when used, so the rest
of the header still works. `static` and `inline`
functions are left out: they have no symbol to link with.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile

from . import grammar as G

# ------------------------------------------------------------ C tokens
TOKEN = re.compile(r'''
    (?P<ws>\s+|//[^\n]*|/\*.*?\*/)
  | (?P<num>(?:0[xX][0-9a-fA-F.]+(?:[pP][-+]?\d+)?|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)[uUlLfF]*)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<str>"(?:[^"\\\n]|\\.)*")
  | (?P<chr>'(?:[^'\\\n]|\\.)+')
  | (?P<op>\.\.\.|<<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!<>=?:;,.(){}\[\]#])
''', re.X | re.S)

QUALIFIERS = {'const', 'volatile', 'restrict', '__restrict', '__restrict__', '__const', '_Atomic',
              '__volatile__', '_Nonnull', '_Nullable', '_Null_unspecified', '__ptr32', '__ptr64'}
STORAGE = {'typedef', 'extern', 'static', 'inline', '__inline', '__inline__', '_Noreturn', '__extension__',
           'register', '_Thread_local', '__thread', 'auto', '__forceinline', '__cdecl', '__stdcall'}
ATTRIBUTES = {'__attribute__', '__attribute', '__declspec', '__asm__', '__asm', 'asm', '_Alignas',
              '__alignof__', '_Static_assert', '__nonnull'}
BASE_WORDS = {'void', 'char', 'short', 'int', 'long', 'float', 'double', 'signed', 'unsigned', '_Bool',
              '__signed__', '__signed', '_Complex', '__int128', '_Float16', '_Float32', '_Float64',
              '_Float128', '__float128', '_Float32x', '_Float64x', '__builtin_va_list', '__int64'}

# (signedness, words) -> Nox type
_INTS = {
    ('char',): 'u8', ('signed', 'char'): 'i8', ('unsigned', 'char'): 'u8',
    ('short',): 'c.short', ('unsigned', 'short'): 'c.ushort',
    ('int',): 'c.int', ('unsigned', 'int'): 'c.uint',
    ('long',): 'c.long', ('unsigned', 'long'): 'c.ulong',
    ('long', 'long'): 'c.longlong', ('unsigned', 'long', 'long'): 'c.ulonglong',
    ('__int128',): 'i128', ('unsigned', '__int128'): 'u128', ('__int64',): 'i64', ('unsigned', '__int64'): 'u64',
}
_FLOATS = {'float': 'f32', 'double': 'f64', '_Float16': 'f16', '_Float32': 'f32', '_Float64': 'f64',
           '_Float32x': 'f64', '_Float128': 'f128', '__float128': 'f128'}

NOX_RESERVED = set(G.KEYWORDS) | {'type', 'Self', 'import', '_'}


class Unsupported(Exception):
    """Something in a declaration Nox can't express."""


def tokens(text: str) -> list[str]:
    out = []
    for m in TOKEN.finditer(text):
        if m.lastgroup != 'ws':
            out.append(m.group())
    return out


# ------------------------------------------------------------ types
# A C type is a tuple: ('nox', 'c.int') | ('void',) | ('ptr', T, const) |
# ('array', n or None, T) | ('func', ret, [(name, T)], variadic) |
# ('tag', 'struct'|'union'|'enum', name) | ('bad', reason)

def nox_type(t, ctx: 'Translator', position='value') -> str:
    """Nox spelling of a C type. `position` is 'value', 'param' (arrays decay)
    or 'return' (void allowed)."""
    k = t[0]
    if k == 'nox':
        return t[1]
    if k == 'bad':
        raise Unsupported(t[1])
    if k == 'void':
        if position == 'return':
            return '()'
        raise Unsupported('a value of type void')
    if k == 'named':
        return ctx.name_of_typedef(t[1])
    if k == 'tag':
        return ctx.tag_name(t[1], t[2])
    if k == 'array':
        if position == 'param' or t[1] is None:
            return nox_type(('ptr', t[2], False), ctx)
        return f'[{t[1]}]{nox_type(t[2], ctx)}'
    if k == 'ptr':
        target = ctx.resolve(t[1])           # through typedefs: `typedef void lock_t;`
        if target[0] not in ('void', 'func'):
            target = t[1]                    # keep the typedef's name
        if target[0] == 'func':
            return '?*' + nox_type(target, ctx)
        if target[0] == 'void':
            return '?[*]u8' if t[2] else '?[*mut]u8'
        inner = nox_type(target, ctx)
        return ('?[*]' if t[2] else '?[*mut]') + inner
    if k == 'func':
        ret, params, variadic = t[1], t[2], t[3]
        names = ctx.param_names(params)
        ps = [f'{n}: {nox_type(pt, ctx, "param")}' for n, (_, pt) in zip(names, params)]
        if variadic:
            ps.append('..')
        r = nox_type(ret, ctx, 'return')
        return f'proc({", ".join(ps)})' + ('' if r == '()' else f' -> {r}')
    raise Unsupported(f'type {t!r}')


# ------------------------------------------------------------ the parser
class Translator:
    def __init__(self, text: str, target):
        self.target = target
        self.toks: list[str] = []
        self.i = 0
        self.macros: dict[str, list[str]] = {}
        self.fn_macros: dict[str, tuple] = {}     # function-like: name -> (params, body tokens)
        self.typedefs: dict[str, tuple] = {}
        self.out: dict[str, str] = {}             # Nox name -> declaration
        self.symbols: dict[str, str] = {}         # Nox name -> C symbol (asm labels)
        self.enum_values: dict[str, int] = {}
        self.tag_defs: dict[tuple, bool] = {}     # (kind, tag) of the structs and unions defined
        self.tag_refs: set = set()                 # (kind, tag) of those used
        self.anon = 0
        code = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith('#'):
                m = re.match(r'#\s*define\s+([A-Za-z_]\w*)(\(?)(.*)', s)
                if m and not m.group(2):
                    self.macros[m.group(1)] = tokens(m.group(3))
                elif m:
                    self.macros.setdefault(m.group(1), None)       # function-like
                    fm = re.match(r'([^)]*)\)(.*)', m.group(3))
                    if fm:
                        params = [x.strip() for x in fm.group(1).split(',') if x.strip()]
                        self.fn_macros[m.group(1)] = (params, tokens(fm.group(2)))
                continue
            code.append(line)
        self.toks = tokens('\n'.join(code))

    # ---------------------------------------------------- token helpers
    def peek(self, n=0):
        j = self.i + n
        return self.toks[j] if j < len(self.toks) else ''

    def next(self):
        t = self.peek()
        self.i += 1
        return t

    def accept(self, t):
        if self.peek() == t:
            self.i += 1
            return True
        return False

    def expect(self, t):
        if not self.accept(t):
            raise Unsupported(f'expected {t!r}, found {self.peek()!r}')

    def skip_balanced(self):
        """Skips a ( ), [ ] or { } group starting at the current token."""
        open_, close = self.next(), {'(': ')', '[': ']', '{': '}'}
        depth = 1
        want = close[open_]
        while depth and self.i < len(self.toks):
            t = self.next()
            if t == open_:
                depth += 1
            elif t == want:
                depth -= 1

    def skip_attributes(self, keep_asm=False) -> str | None:
        """Skips `__attribute__((...))`, `__asm__("x")`, ...; returns an asm label
        if there was one (`keep_asm`: stops before it, for the caller to read)."""
        label = None
        while self.peek() in ATTRIBUTES:
            if keep_asm and self.peek() in ('__asm__', '__asm', 'asm'):
                break
            word = self.next()
            if self.peek() != '(':
                continue
            if word in ('__asm__', '__asm', 'asm'):
                start = self.i
                self.skip_balanced()
                label = ''.join(eval(s) for s in self.toks[start:self.i] if s.startswith('"')) or None  # noqa: S307
            else:
                self.skip_balanced()
        return label

    def skip_declaration(self):
        """Skips to the end of the current top-level declaration."""
        while self.i < len(self.toks):
            t = self.peek()
            if t == ';':
                self.i += 1
                return
            if t == '{':
                self.skip_balanced()
                if self.peek() != ';' and self.peek() not in ATTRIBUTES:
                    return                     # a function body
                continue
            if t in '([':
                self.skip_balanced()
                continue
            self.i += 1

    # ---------------------------------------------------- top level
    def run(self):
        while self.i < len(self.toks):
            start = self.i
            try:
                self.declaration()
            except (Unsupported, IndexError, ValueError, KeyError, SyntaxError):
                self.i = start
                self.skip_declaration()
            if self.i == start:
                self.i += 1
        self.translate_macros()

    def declaration(self):
        if self.accept(';'):
            return
        if self.peek() == '_Static_assert':
            self.skip_declaration()
            return
        storage, base, const = self.specifiers()
        if self.accept(';'):
            return                              # `struct x { ... };` alone
        while True:
            name, t, label = self.declarator(base, const)
            if self.peek() == '{':              # a function definition (static inline): no symbol
                self.skip_balanced()
                return
            if self.accept('='):                # an initializer: skip it
                while self.peek() not in (',', ';', ''):
                    if self.peek() in '({[':
                        self.skip_balanced()
                    else:
                        self.i += 1
            if name:
                self.declare(name, t, storage, label)
            if not self.accept(','):
                break
        self.expect(';')

    def declare(self, name, t, storage, label):
        if 'typedef' in storage:
            self.typedefs[name] = t
            self.emit(name, lambda: f'{self.nox_name(name)} := {nox_type(t, self, "return")};')   # void: ()
            return
        if 'static' in storage or 'inline' in storage or '__inline' in storage or '__inline__' in storage:
            return                              # no symbol to link with
        if t[0] == 'func':
            self.emit(name, lambda: f'extern {self.nox_name(name)}: {nox_type(t, self)};', label)
        else:
            self.emit(name, lambda: f'extern {self.nox_name(name)}: {nox_type(t, self)};', label)

    def emit(self, name, make, label=None):
        """Records a declaration (or, if it can't be expressed, a compile
        error for whoever uses it)."""
        if label and label != name:
            self.symbols[name] = label          # a later declaration's asm label applies too
        if name in self.out or name in NOX_RESERVED or name in _PRIMITIVES or name == 'c':
            return
        try:
            self.out[name] = make()
        except Unsupported as e:
            self.out[name] = (f'{self.nox_name(name)} := import("builtin").compile_error('
                              f'{quote(f"{name} (from a C header): {e} has no Nox equivalent")});')
            return

    # ---------------------------------------------------- specifiers
    def specifiers(self):
        """Returns (storage words, base type, whether the base type is const)."""
        storage, words = set(), []
        tag = None
        const = False
        while True:
            t = self.peek()
            if t in STORAGE:
                storage.add(self.next())
            elif t in QUALIFIERS:
                const = const or self.next() in ('const', '__const')
            elif t in ATTRIBUTES:
                self.skip_attributes()
            elif t in BASE_WORDS:
                words.append(self.next())
            elif t in ('struct', 'union', 'enum'):
                tag = self.tag_specifier()
            elif t == '__typeof__' or t == 'typeof' or t == '__typeof':
                raise Unsupported('typeof')
            elif re.fullmatch(r'[A-Za-z_]\w*', t) and not words and tag is None and t in self.typedefs:
                self.next()
                tag = ('named', t)
            else:
                break
        if tag is not None:
            return storage, tag, const
        return storage, self.base_type(words), const

    def base_type(self, words):
        if not words:
            return ('nox', 'c.int')             # implicit int
        if '__builtin_va_list' in words:
            return ('bad', 'va_list')
        if '_Complex' in words:
            return ('bad', '_Complex')
        if words == ['void']:
            return ('void',)
        if '_Bool' in words:
            return ('nox', 'bool')
        ws = ['signed' if w in ('__signed__', '__signed') else w for w in words]
        if any(w not in BASE_WORDS for w in ws):
            raise Unsupported(f'the type {" ".join(words)}')
        for f, n in _FLOATS.items():
            if f in ws:
                if f == 'double' and 'long' in ws:
                    return ('nox', 'c.longdouble')
                return ('nox', n)
        # C allows the words in any order: `long unsigned int` is `unsigned long`
        unsigned = 'unsigned' in ws
        signed_char = 'signed' in ws and 'char' in ws
        rest = [w for w in ws if w not in ('signed', 'unsigned')]
        for size in ('char', 'short', '__int128', '__int64'):
            if size in rest:
                core = (size,)
                break
        else:
            longs = rest.count('long')
            core = ('long', 'long') if longs >= 2 else ('long',) if longs == 1 else ('int',)
        key = (('unsigned',) if unsigned else ('signed',) if signed_char else ()) + core
        if key in _INTS:
            return ('nox', _INTS[key])
        raise Unsupported(f'the type {" ".join(words)}')

    def tag_specifier(self):
        kind = self.next()
        self.skip_attributes()
        name = None
        if re.fullmatch(r'[A-Za-z_]\w*', self.peek()):
            name = self.next()
        self.skip_attributes()
        if self.peek() == '{':
            if name is None:
                self.anon += 1
                name = f'anon{self.anon}'
            self.tag_body(kind, name)
        elif name is None:
            raise Unsupported(f'an unnamed {kind}')
        if kind == 'enum':
            return ('nox', 'c.int')
        return ('tag', kind, name)

    def tag_body(self, kind, name):
        if kind == 'enum':
            self.expect('{')
            value = 0
            while not self.accept('}'):
                ename = self.next()
                self.skip_attributes()
                if self.accept('='):
                    start = self.i
                    while self.peek() not in (',', '}'):
                        if self.peek() == '(':
                            self.skip_balanced()
                        else:
                            self.i += 1
                    value = self.const_eval(self.toks[start:self.i])
                self.enum_values[ename] = value
                self.emit(ename, lambda v=value: f'{self.nox_name(ename)}: c.int = {v};')
                value += 1
                self.accept(',')
            self.emit(f'enum_{name}', lambda: f'enum_{name} := c.int;')
            return
        self.expect('{')
        fields = []
        bad = None
        while not self.accept('}'):
            try:
                _, base, const = self.specifiers()
            except Unsupported as e:
                bad = bad or str(e)
                self.skip_field()
                continue
            if self.accept(';'):
                if base[0] == 'tag':           # C11 anonymous struct/union member
                    self.anon += 1
                    fields.append((f'anon{self.anon}', base, True, None))
                continue
            while True:
                fname, ft, _ = self.declarator(base, const)
                width = None
                if self.accept(':'):           # a bitfield: `int flags : 3`
                    start = self.i
                    while self.peek() not in (',', ';'):
                        self.i += 1
                    width = self.const_eval(self.toks[start:self.i])
                fields.append((fname, ft, False, width))
                if not self.accept(','):
                    break
            self.expect(';')
        self.skip_attributes()
        key = (kind, name)

        def make():
            if bad:
                raise Unsupported(f'{kind} {name} has {bad}')
            mod = 'struct.ordered' if kind == 'struct' else 'union.raw'
            parts = []
            group = None                       # the bitfields being packed: [unit bytes, bits used, members, alignment]
            boundary = 1                       # after `T : 0`, the next unit starts on a T boundary
            # Microsoft's rules (MSVC, and MinGW's C compilers by default): a bitfield
            # unit is a whole value of the declared type, and a bitfield of another
            # size starts a new one; elsewhere (System V) a unit takes the bytes its
            # bits use, and bitfields of any type share it while they fit
            ms = self.target.os == 'windows'
            after_bitfield = False

            def close():
                nonlocal group
                if group is not None:
                    size, used, members, align = group
                    pad = size * 8 - used if ms else -used % 8
                    if pad:
                        members.append(f'_pad{len(parts)}: u{pad}')
                    # a C bitfield unit: aligned as its declared type (or a `T : 0` before it),
                    # as many bytes as its bits use (Microsoft: the whole type)
                    parts.append(f'using _bits{len(parts)}: align({align}) struct.packed {{ {", ".join(members)} }}')
                    group = None
            for fname, ft, using, width in fields:
                if width is None:
                    close()
                    after_bitfield = False
                    n = self.field_name(fname)
                    parts.append(f'{"using " if using else ""}{n}: {nox_type(ft, self)}')
                    continue
                size, signed = self.bitfield_unit(ft, kind)
                if width == 0 or group is not None and (group[0] < size or group[1] + width > group[0] * 8
                                                        or ms and group[0] != size):
                    close()                    # `: 0`, or no room left (or, Microsoft, another size): the next unit
                if width == 0:
                    if after_bitfield or not ms:   # Microsoft: only right after a bitfield
                        boundary = max(boundary, size)
                    after_bitfield = False
                    continue
                after_bitfield = True
                if group is None:
                    unit = size if ms else max(size, boundary)
                    group = [unit, 0, [], max(size, boundary)]
                    boundary = 1
                member = self.field_name(fname) if fname else f'_unnamed{len(parts)}_{group[1]}'
                group[2].append(f'{member}: {"i" if signed else "u"}{width}')
                group[1] += width
            close()
            return f'{self.tag_name(kind, name)} := {mod} {{ {", ".join(parts)} }};'
        self.tag_defs[key] = True
        self.emit(self.tag_name(kind, name), make)

    def bitfield_unit(self, t, kind):
        """(bytes, signed) of a bitfield's declared type."""
        t = self.resolve(t)
        sizes = {'u8': (1, False), 'i8': (1, True), 'bool': (1, False), 'c.short': ('short', True),
                 'c.ushort': ('short', False), 'c.int': ('int', True), 'c.uint': ('int', False),
                 'c.long': ('long', True), 'c.ulong': ('long', False), 'c.longlong': ('long long', True),
                 'c.ulonglong': ('long long', False)}
        if kind != 'struct' or t[0] != 'nox' or t[1] not in sizes or self.target.endian != 'little':
            raise Unsupported('a bitfield' + (' in a union' if kind != 'struct' else ''))
        size, signed = sizes[t[1]]
        return (size if isinstance(size, int) else self.target.sizes[size]), signed

    def skip_field(self):
        while self.peek() not in (';', '}', ''):
            if self.peek() in '({[':
                self.skip_balanced()
            else:
                self.i += 1
        self.accept(';')

    # ---------------------------------------------------- declarators
    def declarator(self, base, const=False):
        """Returns (name or None, type, asm label). `const`: the base type is const."""
        build, name = self.declarator_parts()
        label = self.skip_attributes()
        return name, build(base, const), label

    def declarator_parts(self):
        """Parses a (possibly abstract) declarator; returns (type builder, name)."""
        ptrs = []
        while self.peek() == '*' or self.peek() in QUALIFIERS or self.peek() in ATTRIBUTES:
            t = self.next()
            if t == '*':
                ptrs.append(False)
            elif t in QUALIFIERS and t in ('const', '__const') and ptrs:
                ptrs[-1] = True                    # `* const`: the pointer itself is const
            elif t in ATTRIBUTES:
                self.i -= 1
                self.skip_attributes()
        inner, name = (lambda t, c=False: t), None
        if self.peek() == '(' and self.is_nested_declarator():
            self.next()
            inner, name = self.declarator_parts()
            self.expect(')')
        elif re.fullmatch(r'[A-Za-z_]\w*', self.peek()) and self.peek() not in ATTRIBUTES:
            name = self.next()
        suffixes = []
        while True:
            self.skip_attributes(keep_asm=True)
            if self.accept('['):
                start = self.i
                while self.peek() != ']':
                    if self.peek() == '[':
                        self.skip_balanced()
                    else:
                        self.i += 1
                expr = [t for t in self.toks[start:self.i] if t not in QUALIFIERS and t != 'static']
                self.expect(']')
                suffixes.append(('array', self.const_eval(expr) if expr else None))
            elif self.peek() == '(':
                suffixes.append(('func',) + self.parameters())
            else:
                break

        def build(base, const=False):
            t = base
            pointee_const = const                  # `const char *`: a pointer to const
            for own_const in ptrs:                 # `char *const *`: the next level points to const
                t = ('ptr', t, pointee_const)
                pointee_const = own_const
            for s in reversed(suffixes):
                if s[0] == 'array':
                    t = ('array', s[1], t)
                else:
                    t = ('func', t, s[1], s[2])
            return inner(t, pointee_const and not ptrs and not suffixes)
        return build, name

    def is_nested_declarator(self):
        """`(` starts a nested declarator (`(*f)(int)`), not a parameter list."""
        t = self.peek(1)
        return t in ('*', '(', '^') or t in ATTRIBUTES or (
            re.fullmatch(r'[A-Za-z_]\w*', t) is not None and t not in self.typedefs
            and t not in BASE_WORDS and t not in QUALIFIERS and t not in ('struct', 'union', 'enum')
            and self.peek(2) in (')', '['))

    def parameters(self):
        self.expect('(')
        params, variadic = [], False
        if self.peek() == 'void' and self.peek(1) == ')':
            self.i += 2
            return [], False
        while not self.accept(')'):
            if self.accept('...'):
                variadic = True
                continue
            if self.accept(','):
                continue
            _, base, const = self.specifiers()
            name, t, _ = self.declarator(base, const)
            params.append((name, t))
        return params, variadic

    # ---------------------------------------------------- constants
    def const_eval(self, toks, depth=0):
        """Value of a constant expression (array lengths, enum values, macros)."""
        if depth > 20:
            raise Unsupported('a recursive macro')
        expanded = []
        for t in toks:
            if t in self.enum_values:
                expanded.append(str(self.enum_values[t]))
            elif t in self.macros and self.macros[t] is not None:
                expanded.append(str(self.const_eval(self.macros[t], depth + 1)))
            else:
                expanded.append(t)
        return CExpr(expanded, self).value()

    def translate_macros(self):
        for name, body in self.macros.items():
            if name.startswith('__') or name in self.out or not body or name in NOX_RESERVED or name in _PRIMITIVES:
                if body is None and not name.startswith('__') and name not in self.out and name != 'c' \
                        and name not in NOX_RESERVED and name not in _PRIMITIVES:
                    try:
                        self.out[name] = self.macro_procedure(name)
                    except (Unsupported, ValueError, IndexError, KeyError, RecursionError) as e:
                        self.out[name] = (f'{self.nox_name(name)} := import("builtin").compile_error('
                                          f'{quote(f"{name} (from a C header) is a function-like macro Nox cannot translate ({e}): write it as a Nox procedure")});')
                continue
            if len(body) == 1 and body[0].startswith('"'):
                self.out[name] = f'{self.nox_name(name)} := {body[0]};'
                continue
            if len(body) == 1 and body[0] in self.out and body[0] != name:
                self.out[name] = f'{self.nox_name(name)} := {self.nox_name(body[0])};'
                continue
            try:
                v = self.const_eval(body)
            except (Unsupported, ValueError, ZeroDivisionError, IndexError, KeyError, SyntaxError):
                continue
            self.out[name] = f'{self.nox_name(name)} := {fmt_number(v)};'

    def macro_procedure(self, name: str) -> str:
        """A function-like macro whose body is an expression, as a generic
        procedure: every argument has the same type `T`, the result is `T`
        (or `bool` for a comparison)."""
        params, body = self.fn_macros[name]
        if not params or '...' in params or any(not re.fullmatch(r'[A-Za-z_]\w*', p) for p in params):
            raise Unsupported('no parameters' if not params else 'variadic arguments')
        toks = self.expand(body, set(params), 0)
        expr, is_bool = MacroExpr(toks, params, self).translate()
        names = {p: self.nox_name(p if p not in NOX_RESERVED else p + '_') for p in params}
        for p, n in names.items():
            expr = re.sub(rf'(?<![\w"]){re.escape(p)}(?![\w"])', n, expr) if n != p else expr
        args = ', '.join(f'{names[p]}: T' for p in params)
        ret = 'bool' if is_bool else 'T'
        return f'with T: type {{ {self.nox_name(name)} := proc({args}) -> {ret} {{ return {expr}; }}; }}'

    def expand(self, toks, params, depth):
        """Expands the function-like macros a macro body calls."""
        if depth > 20:
            raise Unsupported('macros that expand too deeply')
        out, i = [], 0
        while i < len(toks):
            t = toks[i]
            if t in ('#', '##'):
                raise Unsupported('# or ##')
            if t in self.fn_macros and t not in params and i + 1 < len(toks) and toks[i + 1] == '(':
                mparams, mbody = self.fn_macros[t]
                j, depth_p, args, cur = i + 2, 1, [], []
                while j < len(toks):
                    x = toks[j]
                    if x == '(':
                        depth_p += 1
                    elif x == ')':
                        depth_p -= 1
                        if depth_p == 0:
                            break
                    if x == ',' and depth_p == 1:
                        args.append(cur)
                        cur = []
                    else:
                        cur.append(x)
                    j += 1
                args.append(cur)
                if len(args) != len(mparams):
                    raise Unsupported(f'a call to {t} with {len(args)} arguments')
                sub = {p: a for p, a in zip(mparams, args)}
                body = [y for b in mbody for y in (['('] + sub[b] + [')'] if b in sub else [b])]
                out += ['('] + self.expand(body, params, depth + 1) + [')']
                i = j + 1
                continue
            if t in self.macros and self.macros[t] and t not in params:
                out += ['('] + self.expand(self.macros[t], params, depth + 1) + [')']
                i += 1
                continue
            out.append(t)
            i += 1
        return out

    # ---------------------------------------------------- names
    def nox_name(self, name: str) -> str:
        return f'@"{name}"' if name in NOX_RESERVED or not re.fullmatch(r'[A-Za-z_]\w*', name) else name

    def field_name(self, name: str) -> str:
        if name == 'type':
            return 'type_'                     # `x.type` is always the type of x
        return self.nox_name(name)

    def tag_name(self, kind, name):
        self.tag_refs.add((kind, name))
        return f'{kind}_{name}'

    def resolve(self, t, depth=0):
        """A type with its typedef names followed."""
        while t[0] == 'named' and t[1] in self.typedefs and depth < 50:
            t = self.typedefs[t[1]]
            depth += 1
        return t

    def name_of_typedef(self, name):
        return self.nox_name(name)

    def param_names(self, params):
        names, seen = [], set()
        for i, (n, _) in enumerate(params):
            if not n or n in NOX_RESERVED or n in seen or n in _PRIMITIVES:
                n = f'p{i}'
            seen.add(n)
            names.append(self.nox_name(n))
        return names

    # ---------------------------------------------------- output
    def source(self) -> str:
        for kind, name in sorted(self.tag_refs):
            if (kind, name) not in self.tag_defs and f'{kind}_{name}' not in self.out:
                # declared but never defined: opaque, only used through pointers
                self.out[f'{kind}_{name}'] = f'{kind}_{name} := struct.ordered {{ }};'
        names = list(self.out)
        body = '\n'.join(self.out[n] for n in names)
        # names starting with `__` are the C library's internals: there, not exported
        # and the made-up names of anonymous structs are reached through their typedefs
        exports = ', '.join(self.nox_name(n) for n in names
                            if not n.startswith('__') and not re.fullmatch(r'(struct|union|enum)_anon\d+', n))
        return f'c := import("c");\n{body}\nexport {{ {exports} }}\n'


_PRIMITIVES = {t['name'] for t in G.TYPES['integers'] + G.TYPES['floats']} | {'bool', 'str', 'int',
                                                                                 'type', 'namespace'}


def quote(s: str) -> str:
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'


def fmt_number(v) -> str:
    if isinstance(v, float):
        r = repr(v)
        return r if ('.' in r or 'e' in r or 'inf' in r or 'nan' in r) else r + '.0'
    return str(v)


class CExpr:
    """A tiny evaluator for C constant expressions (integers and floats)."""

    def __init__(self, toks, tr: Translator):
        self.toks = [t for t in toks if t not in ('(void)',)]
        self.i = 0
        self.tr = tr

    def value(self):
        v = self.ternary()
        if self.i != len(self.toks):
            raise Unsupported('a constant expression')
        return v

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ''

    def ternary(self):
        c = self.binary(0)
        if self.peek() == '?':
            self.i += 1
            a = self.ternary()
            if self.peek() != ':':
                raise Unsupported('?:')
            self.i += 1
            b = self.ternary()
            return a if c else b
        return c

    LEVELS = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '>', '<=', '>='], ['<<', '>>'],
              ['+', '-'], ['*', '/', '%']]

    def binary(self, level):
        if level == len(self.LEVELS):
            return self.unary()
        a = self.binary(level + 1)
        while self.peek() in self.LEVELS[level]:
            op = self.toks[self.i]
            self.i += 1
            b = self.binary(level + 1)
            a = {'||': lambda: int(bool(a or b)), '&&': lambda: int(bool(a and b)), '|': lambda: a | b,
                 '^': lambda: a ^ b, '&': lambda: a & b, '==': lambda: int(a == b), '!=': lambda: int(a != b),
                 '<': lambda: int(a < b), '>': lambda: int(a > b), '<=': lambda: int(a <= b),
                 '>=': lambda: int(a >= b), '<<': lambda: a << b, '>>': lambda: a >> b, '+': lambda: a + b,
                 '-': lambda: a - b, '*': lambda: a * b,
                 '/': lambda: (int(a / b) if isinstance(a, int) and isinstance(b, int) else a / b),
                 '%': lambda: a % b}[op]()
        return a

    def unary(self):
        t = self.peek()
        if t in ('-', '+', '~', '!'):
            self.i += 1
            v = self.unary()
            return {'-': -v, '+': v, '~': ~v if isinstance(v, int) else None, '!': int(not v)}[t]
        if t == 'sizeof':
            self.i += 1
            return self.sizeof()
        if t == '(':
            # a cast `(int)x` or a parenthesized expression
            j = self.i + 1
            words = []
            while j < len(self.toks) and self.toks[j] != ')':
                words.append(self.toks[j])
                j += 1
            if words and all(w in BASE_WORDS or w in QUALIFIERS or w in self.tr.typedefs or w == '*' for w in words) \
                    and j + 1 < len(self.toks):
                self.i = j + 1
                v = self.unary()
                return int(v) if isinstance(v, float) and 'float' not in words and 'double' not in words else v
            self.i += 1
            v = self.ternary()
            if self.peek() != ')':
                raise Unsupported('parentheses')
            self.i += 1
            return v
        self.i += 1
        return number(t)

    def sizeof(self):
        if self.peek() != '(':
            raise Unsupported('sizeof')
        self.i += 1
        words = []
        while self.peek() != ')':
            words.append(self.toks[self.i])
            self.i += 1
        self.i += 1
        if words and words[-1] == '*':
            return self.tr.target.sizes['pointer']
        words = [w for w in words if w not in QUALIFIERS]
        if len(words) == 1 and words[0] in self.tr.typedefs:
            t = self.tr.resolve(('named', words[0]))
        else:
            t = self.tr.base_type(words)
        sizes = {'u8': 1, 'i8': 1, 'bool': 1, 'c.short': 'short', 'c.ushort': 'short', 'c.int': 'int',
                 'c.uint': 'int', 'c.long': 'long', 'c.ulong': 'long', 'c.longlong': 'long long',
                 'c.ulonglong': 'long long', 'f32': 4, 'f64': 8}
        s = sizes.get(t[1]) if t[0] == 'nox' else None
        if s is None:
            raise Unsupported('sizeof')
        return s if isinstance(s, int) else self.tr.target.sizes[s]


class MacroExpr:
    """A C expression from a macro body, written in Nox. Returns (text, is_bool)."""
    BINARY = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '>', '<=', '>='], ['<<', '>>'],
              ['+', '-'], ['*', '/', '%']]
    NOX_OP = {'||': 'or', '&&': 'and'}

    def __init__(self, toks, params, tr):
        self.toks, self.i, self.params, self.tr = toks, 0, set(params), tr

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ''

    def translate(self):
        text, is_bool = self.ternary()
        if self.i != len(self.toks):
            raise Unsupported(f'`{self.peek()}`')
        return text, is_bool

    def as_bool(self, part):
        text, is_bool = part
        return text if is_bool else f'({text}) != 0'

    def ternary(self):
        c = self.binary(0)
        if self.peek() != '?':
            return c
        self.i += 1
        a = self.ternary()
        if self.peek() != ':':
            raise Unsupported('?:')
        self.i += 1
        b = self.ternary()
        if a[1] != b[1]:
            raise Unsupported('?: mixing a comparison and a number')
        return f'({a[0]} if {self.as_bool(c)} else {b[0]})', a[1]

    def binary(self, level):
        if level == len(self.BINARY):
            return self.unary()
        a = self.binary(level + 1)
        while self.peek() in self.BINARY[level]:
            op = self.toks[self.i]
            self.i += 1
            b = self.binary(level + 1)
            if op in ('||', '&&'):
                a = (f'({self.as_bool(a)} {self.NOX_OP[op]} {self.as_bool(b)})', True)
            elif op in ('==', '!=', '<', '>', '<=', '>='):
                if a[1] or b[1]:
                    raise Unsupported('comparing comparisons')
                a = (f'({a[0]} {op} {b[0]})', True)
            else:
                if a[1] or b[1]:
                    raise Unsupported('arithmetic on a comparison')
                a = (f'({a[0]} {op} {b[0]})', False)
        return a

    def unary(self):
        t = self.peek()
        if t in ('-', '~', '+'):
            self.i += 1
            v = self.unary()
            if v[1]:
                raise Unsupported(f'{t} on a comparison')
            return (f'{t if t != "+" else ""}{v[0]}', False)
        if t == '!':
            self.i += 1
            v = self.unary()
            return (f'!({v[0]})', True) if v[1] else (f'({v[0]}) == 0', True)
        if t == '(':
            self.i += 1
            nxt = self.peek()
            if nxt in BASE_WORDS or nxt in QUALIFIERS or nxt in self.tr.typedefs or nxt in ('struct', 'union', 'enum'):
                raise Unsupported('a cast')
            v = self.ternary()
            if self.peek() != ')':
                raise Unsupported('parentheses')
            self.i += 1
            return v
        self.i += 1
        if t in self.params:
            return (t, False)
        if re.fullmatch(r'[A-Za-z_]\w*', t):
            if t not in self.tr.out or t.startswith('__'):
                raise Unsupported(f'`{t}`')
            if self.peek() == '(':                       # a call to a translated function
                self.i += 1
                args = []
                while self.peek() != ')':
                    args.append(self.ternary()[0])
                    if self.peek() == ',':
                        self.i += 1
                self.i += 1
                return (f'{self.tr.nox_name(t)}({", ".join(args)})', False)
            return (self.tr.nox_name(t), False)
        if t.startswith('"'):
            raise Unsupported('a string')
        return (fmt_number(number(t)), False)


def number(t: str):
    if t.startswith("'"):
        body = t[1:-1]
        if body.startswith('\\'):
            esc = {'n': 10, 't': 9, 'r': 13, '0': 0, '\\': 92, "'": 39, '"': 34, 'a': 7, 'b': 8, 'f': 12, 'v': 11}
            if body[1] in esc and len(body) == 2:
                return esc[body[1]]
            if body[1] == 'x':
                return int(body[2:], 16)
            return int(body[1:], 8)
        if len(body) != 1:
            raise Unsupported(f'the constant {t}')     # 'PSOC': its value is up to the compiler
        return ord(body)
    s = t.rstrip('uUlL')
    if re.fullmatch(r'0[xX][0-9a-fA-F]+', s):
        return int(s, 16)
    if re.fullmatch(r'0[0-7]*', s):
        return int(s, 8)
    if re.fullmatch(r'\d+', s):
        return int(s)
    s = t.rstrip('fFlL')
    if re.fullmatch(r'0[xX][0-9a-fA-F.]+[pP][-+]?\d+', s):
        return float.fromhex(s)
    if re.fullmatch(r'(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?', s):
        return float(s)
    raise Unsupported(f'the constant {t}')


# ------------------------------------------------------------ the C compiler
def preprocess(cc: list, include: str) -> str:
    """The header after the C preprocessor, macros included."""
    res = subprocess.run([*cc, '-E', '-dD', '-P', '-x', 'c', '-'], input=f'#include {include}\n',
                         capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr.strip() else 'the C preprocessor failed')
    return res.stdout


def translate(text: str, target) -> tuple[str, dict]:
    """Nox source for a preprocessed header, and the C symbols of names that
    have an asm label (`scanf` -> `__isoc99_scanf`)."""
    tr = Translator(text, target)
    tr.run()
    return tr.source(), tr.symbols


def import_header(cc: list, include: str, local: str | None, target) -> tuple[str, dict]:
    """`translate(preprocess(...))`, cached in the temp directory (editors
    check a file on every change): the key is the C compiler, the include,
    the local header's contents and this translator."""
    parts = [cc, include, os.path.getmtime(__file__), target.name]
    if local:
        with open(local, 'rb') as f:
            parts.append(hashlib.sha1(f.read()).hexdigest())
    key = hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()
    path = os.path.join(tempfile.gettempdir(), 'noxc-headers', key + '.json')
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        return data['source'], data['symbols']
    except (OSError, ValueError, KeyError):
        pass
    src, symbols = translate(preprocess(cc, include), target)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'source': src, 'symbols': symbols}, f)
    except OSError:
        pass
    return src, symbols

