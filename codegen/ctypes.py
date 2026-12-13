"""C representation of Nox types.

Maps every Nox type to a C type, emits struct/union/typedef definitions in
dependency order, generates per-type formatting (`fmt_*`) and equality
(`eq_*`) helpers, and computes sizes/alignments for `T.size`.
"""
from __future__ import annotations

import re
from .. import grammar as G
from ..errors import CompileError
from ..sema import types as T


def sanitize(name: str) -> str:
    """A valid C identifier for any Nox name (quoted names included)."""
    s = re.sub(r'[^A-Za-z0-9_]', '_', name)
    if not s or s[0].isdigit():
        s = '_' + s
    return s


class CTypesMixin:
    c_ident = staticmethod(sanitize)

    def init_ctypes(self):
        """State of the C type emitter."""
        self.type_forwards: list[str] = []
        self.type_defs: list[str] = []
        self.restrict_slices: set[str] = set()   # `<slice>_r` types declared (noalias.py)
        self.type_state: dict[int, str] = {}   # id -> 'declared' | 'defining' | 'done'
        self.helper_protos: list[str] = []
        self.helper_defs: list[str] = []
        self.fmt_helpers: dict[int, str] = {}
        self.format_procs: list[str] = []     # the formatting procedure of each runtime f-string
        self.eq_helpers: dict[int, str] = {}

    def tname(self, t: T.Type) -> str:
        """Short readable token for a type used inside generated identifiers."""
        if isinstance(t, (T.IntT, T.FloatT)):
            return sanitize(t.name)    # `c.int`: no dot in a C name
        if isinstance(t, T.StructT):
            return f'{sanitize(t.name)}{t.id}'
        if isinstance(t, T.UnionT):
            return f'{sanitize(t.name)}{t.id}'
        return f't{t.id}'

    def ctype(self, t: T.Type) -> str:
        """C type spelling for a Nox type (declares it if needed)."""
        if isinstance(t, T.FlexT):
            t = self.flex_default(t)
        if isinstance(t, T.IntT):
            if t.storage == 128 and not self.tgt.int128:
                self.err(f"'{t}' needs 128-bit integers, which C doesn't have on {self.tgt.name}")
            return t.ctype
        if isinstance(t, T.FloatT):
            if t.ctype is None:
                notes = [f"C's long double there is the {self.tgt.long_double}-bit format"] if t.bits in (80, 128) else []
                self.err(f"'{t}' doesn't exist on {self.tgt.name}: its C compiler has no such floating-point format",
                         None, notes)
            return t.ctype
        if t is T.BOOL:
            return 'bool'
        if t is T.FORMAT:
            return 'nox_format'
        if t is T.VOID or t is T.NORETURN:
            return 'void'
        if isinstance(t, T.VecT):
            return self.vec_ctype(t)
        if isinstance(t, T.PtrT):
            if t.is_slice:
                return self.declare_compound(T.slice_of(t.elem.elem, False))
            if T.is_zero_ptr(t):
                return 'nox_zptr'                # a pointer to nothing: no bits (empty struct)
            if isinstance(t.elem, T.ProcT):
                return self.ctype(t.elem)
            if isinstance(t.elem, T.PtrT) and isinstance(t.elem.elem, T.ProcT):
                return self.ctype(t.elem.elem) + '*'
            return self.ctype(t.elem) + '*'
        if isinstance(t, T.ManyPtrT):
            return self.ctype(t.elem) + '*'
        if isinstance(t, T.OptT):
            if t.is_ptr_like:
                return self.ctype(t.elem)
            return self.declare_compound(t)
        if isinstance(t, (T.ArrayT, T.TupleT, T.StructT, T.UnionT, T.ProcT)):
            return self.declare_compound(t)
        if isinstance(t, T.UnsizedT):
            raise CompileError(f"type '{t}' has no size; use a pointer '*{t}'")
        if t.is_comptime_only:
            raise CompileError(f"type '{t}' only exists at compile time")
        raise CompileError(f"cannot use type '{t}' at runtime")

    def compound_name(self, t: T.Type) -> str:
        """The C typedef name of a compound type."""
        if t.cname:
            return t.cname
        if isinstance(t, T.PtrT):
            if t.elem.elem is T.U8:
                name = 'nox_str'
            else:
                name = f'Slice_{self.tname(t.elem.elem)}_{t.id}'
        elif isinstance(t, T.OptT):
            name = f'Opt_{t.id}'
        elif isinstance(t, T.ArrayT):
            name = f'Array{t.length}_{t.id}'
        elif isinstance(t, T.TupleT):
            name = f'Tuple_{t.id}'
        elif isinstance(t, T.StructT):
            name = f'S_{sanitize(t.name)}_{t.id}'
        elif isinstance(t, T.UnionT):
            name = f'U_{sanitize(t.name)}_{t.id}'
        elif isinstance(t, T.ProcT):
            name = f'Proc_{t.id}'
        else:
            raise AssertionError(t)
        t.cname = name
        return name

    def declare_compound(self, t: T.Type) -> str:
        name = self.compound_name(t)
        if t.id not in self.type_state:
            self.type_state[t.id] = 'declared'
            if isinstance(t, T.ProcT):
                self.define_type(t)
            elif name != 'nox_str':
                kw = self.c_kw(t)
                self.type_forwards.append(f'typedef {kw} {name} {name};')
                self.pending_types.append(t)
            else:
                self.type_state[t.id] = 'done'
        return name

    def complete(self, t: T.Type):
        """Make sure a by-value use of `t` has a full C definition."""
        if isinstance(t, T.PtrT) and t.is_slice and t.mut:
            t = T.slice_of(t.elem.elem, False)
        if isinstance(t, (T.ArrayT, T.TupleT, T.StructT, T.UnionT, T.OptT)) or \
                (isinstance(t, T.PtrT) and t.is_slice):
            if isinstance(t, T.OptT) and t.is_ptr_like:
                return
            self.declare_compound(t)
            if self.type_state.get(t.id) == 'declared':
                self.define_type(t)
            elif self.type_state.get(t.id) == 'defining':
                raise CompileError(f"type '{t}' contains itself by value; use a pointer")

    def flush_types(self):
        while self.pending_types:
            t = self.pending_types.pop(0)
            if self.type_state.get(t.id) == 'declared':
                self.define_type(t)

    def define_type(self, t: T.Type):
        """Emits the full C definition of a compound type (its by-value members first)."""
        name = self.compound_name(t)
        self.type_state[t.id] = 'defining'
        lines = []
        if isinstance(t, T.ProcT):
            params = [self.ctype(p) for p in t.params] + (['...'] if t.variadic else [])
            params = params or ['void']
            cc = self.callconv_attr(t.callconv)
            lines.append(f'typedef {self.ctype(t.ret)} ({cc}*{name})({", ".join(params)});')
        elif isinstance(t, T.PtrT):   # slice
            elem = t.elem.elem
            lines.append(f'struct {name} {{ {self.ctype(elem)} *ptr; size_t len; }};')
        elif isinstance(t, T.OptT):
            self.complete(t.elem)
            n = self.niche_filled(t)
            if n is not None:          # null in the value's niche
                lines.append(f'union {name} {{ {self.ctype(t.elem)} v; {self.niche_struct(n)} }};')
            else:
                v = 'uint8_t' if t.elem is T.VOID else self.ctype(t.elem)   # `?()`: nothing to hold
                lines.append(f'struct {name} {{ {v} v; bool has; }};')
        elif isinstance(t, T.ArrayT):
            self.complete(t.elem)
            lines.append(f'struct {name} {{ {self.ctype(t.elem)} a[{t.length}]; }};')
        elif isinstance(t, T.TupleT):
            fields = []
            for i, e in enumerate(t.elems):
                if e is T.VOID:
                    continue
                self.complete(e)
                fields.append(f'{self.ctype(e)} f{i};')
            lines.append(f'struct {name} {{ {" ".join(fields)} }};')
        elif isinstance(t, T.StructT):
            fields = []
            for f in self.memory_order(t):
                if f.type is T.VOID:
                    continue
                self.complete(f.type)
                if t.packed and isinstance(f.type, T.IntT) and f.type.bits not in (8, 16, 32, 64, 128):
                    fields.append(f'{self.ctype(f.type)} {self.field_cname(f.name)} : {f.type.bits};')
                elif t.packed and f.type is T.BOOL:              # one bit, as in Zig
                    fields.append(f'bool {self.field_cname(f.name)} : 1;')
                else:
                    fields.append(f'{self.ctype(f.type)} {self.field_cname(f.name)}{self.align_attr(f.align)};')
            attr = ''
            if t.packed:
                # bit-fields packed as the System V ABI does, also where the C compiler
                # follows Microsoft's rules by default (MinGW): a unit per declared type
                tgt = self.target()
                ms = tgt.os == 'windows' and tgt.arch in ('x86', 'x86_64')
                attr = ' __attribute__((packed, gcc_struct))' if ms else ' __attribute__((packed))'
            lines.append(f'struct{attr} {name} {{')
            lines += [f'    {f}' for f in fields]
            lines.append('};')
        elif isinstance(t, T.UnionT):
            members = []
            for v in t.variants:
                if v.has_payload:
                    self.complete(v.type)
                    members.append(f'{self.ctype(v.type)} {self.field_cname(v.name)};')
            n = self.niche_filled(t)
            if n is not None:          # the other variants in the largest payload's niche
                lines.append(f'union {name} {{')
                lines += [f'    {m}' for m in self.union_members(t, n)]
                lines.append('};')
                checks = [f'offsetof(union {name}, x.n) == {n.niche.offset}']
                for k, var in enumerate(n.others):
                    if var.has_payload:
                        checks += [f'offsetof(union {name}, v{k}.n) == {n.niche.offset}',
                                   f'offsetof(union {name}, v{k}.val) == {n.place[var.name]}']
                lines.append(f'_Static_assert({" && ".join(checks)}, "noxc niche layout");')
            elif t.raw:
                lines.append(f'union {name} {{')
                lines += [f'    {m}' for m in members]           # none: an empty (GNU C) union, size 0
                lines.append('};')
            else:
                tagt = self.ctype(self.union_tag_type(t))
                lines.append(f'struct {name} {{')
                lines.append(f'    {tagt} tag;')
                if members:
                    lines.append('    union {')
                    lines += [f'        {m}' for m in members]
                    lines.append('    } u;')
                lines.append('};')
        if (isinstance(t, (T.StructT, T.UnionT)) or self.niche_filled(t)) and lines:
            # noxc's layout (T.size, T.align) must be C's: checked when the C compiles
            size, align = self.layout(t, None)
            kw = self.c_kw(t)
            what = self.c_escape_str(str(t))
            lines.append(f'_Static_assert(sizeof({kw} {name}) == {size} && _Alignof({kw} {name}) == {align}, '
                         f'"noxc layout of {what}");')
        self.type_defs.append('\n'.join(lines))
        self.type_state[t.id] = 'done'

    def c_kw(self, t: T.Type) -> str:
        """`union` for C unions and niche-filled types, else `struct`."""
        if isinstance(t, T.UnionT) and t.raw or self.niche_filled(t) is not None:
            return 'union'
        return 'struct'

    @staticmethod
    def field_cname(name: str) -> str:
        s = sanitize(name)
        if s in G.C_KEYWORDS or s in G.RESERVED_FIELDS:
            return s + '_'
        return s

    @staticmethod
    def callconv_attr(cc) -> str:
        """C attribute for a calling convention name (backend.json)."""
        return G.CALLCONV.get(cc, '') if cc else ''

    def make_opt(self, t: T.OptT, code: str) -> str:
        """C expression of optional type `t` holding the value `code`."""
        r = self.opt_repr(t)
        if r == 'ptr':
            return code
        self.complete(t)
        if r == 'plain':
            if t.elem is T.VOID:
                code = f'((void)({code}), 0)'
            return f'(({self.ctype(t)}){{ .v = {code}, .has = true }})'
        return f'(({self.ctype(t)}){{ .v = {code} }})'

    def make_union(self, u: T.UnionT, var: T.Variant, code: str | None = None) -> str:
        """C expression of tagged union `u` with variant `var` (and payload `code`)."""
        self.complete(u)
        n = self.niche_filled(u)
        if n is not None:
            return self.union_make(u, n, var, code)
        if code is None:
            return f'(({self.ctype(u)}){{ .tag = {var.tag} }})'
        return f'(({self.ctype(u)}){{ .tag = {var.tag}, .u.{self.field_cname(var.name)} = {code} }})'

    def zero(self, t: T.Type) -> str:
        """C zero value of a type."""
        if isinstance(t, (T.IntT, T.FloatT)):
            return '0'
        if t is T.BOOL:
            return 'false'
        if isinstance(t, (T.PtrT, T.ManyPtrT, T.OptT, T.ProcT)) and self.is_scalar_c(t):
            return 'NULL'
        self.complete(t)
        return f'(({self.ctype(t)}){{}})'

    def is_scalar_c(self, t: T.Type) -> bool:
        if isinstance(t, T.PtrT):
            return not t.is_slice
        if isinstance(t, T.OptT):
            return t.is_ptr_like
        return isinstance(t, (T.ManyPtrT, T.ProcT, T.IntT, T.FloatT, T.BoolT))

    # ------------------------------------------------------------ formatting
    # f-strings are written by lib/builtin/format.nox: `write(T, b, value,
    # spec)` for each value, into a `Buffer`. The C here only calls it.

    def fmt_decl(self, name: str):
        """A declaration of lib/builtin/format.nox (`write`, `Buffer`, `Spec`)."""
        mod = self.resolve_sym(self.builtin_module.scope.syms['format'], None).value
        return self.resolve_sym(mod.scope.syms[name], None).value

    def fmt_proc(self, name: str, ct_args=(), pos=None) -> str:
        """The C name of a procedure of lib/builtin/format.nox."""
        return self.callable_cname(self.instance(self.fmt_decl(name), tuple(ct_args), pos))   # by value

    def fmt_type(self, name: str) -> str:
        """The C type of `Buffer` or `Spec`."""
        t = self.fmt_decl(name)
        self.complete(t)
        return self.ctype(t)

    def fmt_spec(self, width=0, prec=None, style=None, align=None, zero=False, alt=False, plus=False,
                 group=False) -> str:
        """C pointer to a `Spec` (a compound literal, in the current block)."""
        fc = self.field_cname
        b = lambda x: 'true' if x else 'false'
        parts = [f'.{fc("width")} = {int(width or 0)}',
                 f'.{fc("style")} = {ord(style) if style else 0}', f'.{fc("alignment")} = {ord(align) if align else 0}',
                 f'.{fc("zero")} = {b(zero)}', f'.{fc("alt")} = {b(alt)}', f'.{fc("plus")} = {b(plus)}',
                 f'.{fc("group")} = {b(group)}']
        if prec is not None:
            parts.append(f'.{fc("precision")} = {{ .v = {int(prec)}, .has = true }}')
        return f'&({self.fmt_type("Spec")}){{ {", ".join(parts)} }}'

    def fmt_bytes(self, buf: str, data: bytes) -> str:
        """C statement writing constant text into a buffer."""
        return (f'{self.fmt_proc("write_bytes")}({buf}, ({self.ctype(T.slice_of(T.U8))})'
                f'{{ (uint8_t *){self.c_bytes_literal(data)}, {len(data)} }});')

    def fmt_stmt(self, buf: str, code: str, t: T.Type, sp_code: str | None = None, pos=None) -> str:
        """C statement appending the formatted value to buffer `buf` (a
        pointer to a `Buffer`)."""
        if isinstance(t, T.FlexT):
            t = self.flex_default(t)
        if t is T.FORMAT:
            return f'{{ nox_format f_ = {code}; {self.stack_call("nox_format")}f_.run(f_.env, {buf}); }}'
        if t.is_comptime_only:
            raise CompileError(f"cannot format a value of type '{t}' at run time")
        return f'{self.fmt_proc("write", [t], pos)}({buf}, {code}, {sp_code or self.fmt_spec()});'

    def eq_helper(self, t: T.Type) -> str:
        """Name of the generated `bool eq(T a, T b)` for a compound type."""
        if t.id in self.eq_helpers:
            return self.eq_helpers[t.id]
        name = f'nox_eq_{self.tname(t)}_{t.id}'
        self.eq_helpers[t.id] = name
        ct = self.ctype(t)
        self.complete(t)
        proto = f'static bool {name}({ct} a, {ct} b)'
        self.helper_protos.append(proto + ';')
        conds = []
        if isinstance(t, T.StructT):
            for f in t.fields:
                if f.type is T.VOID:
                    continue
                fn = self.field_cname(f.name)
                conds.append(self.eq_code(f'a.{fn}', f'b.{fn}', f.type))
            body = 'return ' + (' && '.join(conds) or 'true') + ';'
        elif isinstance(t, T.TupleT):
            for i, e in enumerate(t.elems):
                if e is not T.VOID:
                    conds.append(self.eq_code(f'a.f{i}', f'b.f{i}', e))
            body = 'return ' + (' && '.join(conds) or 'true') + ';'
        elif isinstance(t, T.ArrayT):
            body = (f'for (size_t i = 0; i < {t.length}; i++) if (!({self.eq_code("a.a[i]", "b.a[i]", t.elem)})) return false;\n'
                    '    return true;')
        elif isinstance(t, T.OptT):
            body = (f'if ({self.opt_has(t, "a")} != {self.opt_has(t, "b")}) return false;\n'
                    f'    return !{self.opt_has(t, "a")} || ({self.eq_code(self.opt_val(t, "a"), self.opt_val(t, "b"), t.elem)});')
        elif isinstance(t, T.UnionT):
            cases = []
            for v in t.variants:
                if v.has_payload:
                    pa, pb = self.union_payload(t, v, 'a'), self.union_payload(t, v, 'b')
                    cases.append(f'case {v.tag}: return {self.eq_code(pa, pb, v.type)};')
            ta, tb = self.union_tag(t, 'a'), self.union_tag(t, 'b')
            body = f'if ({ta} != {tb}) return false;\n    switch ({ta}) {{\n' + \
                '\n'.join('    ' + c for c in cases) + '\n    default: return true;\n    }'
        elif isinstance(t, T.PtrT) and t.is_slice:
            body = 'return a.ptr == b.ptr && a.len == b.len;'
        elif isinstance(t, T.VecT):           # every item (a struct field; `a == b` on vectors gives a mask)
            body = (f'for (int i = 0; i < {t.length}; i++) if (a[i] != b[i]) return false;\n'
                    '    return true;')
        else:
            raise CompileError(f"cannot compare values of type '{t}'")
        self.helper_defs.append(proto + ' {\n    ' + body + '\n}')
        return name

    def eq_code(self, a: str, b: str, t: T.Type) -> str:
        if isinstance(t, (T.IntT, T.FloatT, T.BoolT, T.ManyPtrT, T.ProcT)) or \
                (isinstance(t, T.PtrT) and not t.is_slice) or (isinstance(t, T.OptT) and t.is_ptr_like):
            return f'(({a}) == ({b}))'
        if isinstance(t, T.PtrT) and t.is_slice:
            t = T.slice_of(t.elem.elem, False)
        return f'{self.eq_helper(t)}({a}, {b})'

    @staticmethod
    def c_escape_str(s: str) -> str:
        return s.replace('\\', '\\\\').replace('"', '\\"')

    @staticmethod
    def c_bytes_literal(b: bytes) -> str:
        """C string literal (with octal escapes) for arbitrary bytes."""
        out = []
        prev_hex = False
        for c in b:
            ch = chr(c)
            if ch == '"' or ch == '\\':
                out.append('\\' + ch)
                prev_hex = False
            elif 32 <= c < 127 and not (prev_hex and ch in '0123456789abcdefABCDEF'):
                out.append(ch)
                prev_hex = False
            elif ch == '\n':
                out.append('\\n')
                prev_hex = False
            else:
                out.append(f'\\{c:03o}')
                prev_hex = False
        return '"' + ''.join(out) + '"'

    def sizeof(self, t: T.Type, pos) -> int:
        return self.layout(t, pos)[0]

    def alignof(self, t: T.Type, pos) -> int:
        return self.layout(t, pos)[1]

    def layout(self, t: T.Type, pos):
        """(size, alignment) of a type, following the C layout of the generated code."""
        t = self.settle_default(t)
        if isinstance(t, T.IntT):
            n = t.storage // 8
            return n, min(n, self.tgt.align8) if n == 8 else n
        if isinstance(t, T.FloatT):
            if t.bits == 80:                     # x87 extended: 10 bytes, padded
                return (12, 4) if self.tgt.pointer_bits == 32 else (16, 16)
            n = t.bits // 8
            return n, min(n, self.tgt.align8) if n == 8 else n
        if t is T.BOOL:
            return 1, 1
        if t is T.VOID:
            return 0, 1
        p = self.tgt.sizes['pointer']
        if T.is_zero_ptr(t):
            return 0, 1
        if isinstance(t, T.PtrT) and t.is_slice:
            return 2 * p, p
        if isinstance(t, (T.PtrT, T.ManyPtrT, T.ProcT)):
            return p, p
        if isinstance(t, T.OptT):
            if t.is_ptr_like:
                return p, p
            if self.niche_filled(t) is not None:
                return self.layout(t.elem, pos)
            return self.struct_layout([t.elem, T.BOOL], pos)
        if isinstance(t, T.ArrayT):
            s, a = self.layout(t.elem, pos)
            return s * t.length, a
        if isinstance(t, T.VecT):
            return self.vec_layout(t)
        if isinstance(t, T.TupleT):
            return self.struct_layout([e for e in t.elems if e is not T.VOID], pos)
        if isinstance(t, T.StructT):
            t.resolve()
            if t.packed:
                bits = sum(f.type.bits if isinstance(f.type, T.IntT) else 1 if f.type is T.BOOL
                           else self.sizeof(f.type, pos) * 8 for f in t.fields)
                return (bits + 7) // 8, 1
            return self.struct_layout([(f.type, f.align) for f in self.memory_order(t) if f.type is not T.VOID], pos)
        if isinstance(t, T.UnionT):
            t.resolve()
            sizes = [self.layout(v.type, pos) for v in t.variants if v.has_payload] or [(0, 1)]
            size = max(s for s, _ in sizes)
            align = max(a for _, a in sizes)
            if t.raw:
                return (size + align - 1) // align * align, align
            if self.niche_filled(t) is not None:
                return size, align
            tag = self.layout(self.union_tag_type(t), pos)
            al = max(align, tag[1])
            off = (tag[0] + align - 1) // align * align
            total = off + size
            return (total + al - 1) // al * al, al
        self.err(f"type '{t}' has no size", pos)

    def union_tag_type(self, t: T.UnionT) -> T.Type:
        """The type of a union's tag: `union.tag(T)`'s, else the smallest
        unsigned integer holding every variant's number (`u8` up to 256
        variants)."""
        t.resolve()
        if t.tag_type is not None:
            return t.tag_type
        top = max((v.tag for v in t.variants), default=0)
        return T.U8 if top <= 0xFF else T.U16 if top <= 0xFFFF else T.U32

    def memory_order(self, t: T.StructT) -> list:
        """The fields of a struct in the order they are laid out in memory.
        Like Rust and Zig, a plain struct has no guaranteed layout: its fields
        are sorted by alignment (largest first, otherwise in declaration
        order), which leaves the least padding. `struct.ordered` (C's layout, like
        `union.raw`) and `struct.packed` keep the declaration order. Everything else
        (literals, reflection, printing) uses the declaration order."""
        t.resolve()                                  # sets `packed` / `ordered` from the modifier
        if t.packed or t.ordered:
            return t.fields
        return sorted(t.fields, key=lambda f: -max(self.alignof(f.type, f.pos), f.align or 1))

    def struct_layout(self, ts, pos):
        """(size, alignment) of a C struct with the given member types."""
        off = 0
        al = 1
        for ft in ts:
            ft, align = ft if isinstance(ft, tuple) else (ft, None)
            s, a = self.layout(ft, pos)
            a = max(a, align or 1)
            off = (off + a - 1) // a * a + s
            al = max(al, a)
        return (off + al - 1) // al * al, al
