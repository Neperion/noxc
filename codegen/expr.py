"""Lowering of expressions to C.

`gen(node, scope, expected)` dispatches to `gen_<NodeType>` and returns a
`V`. Statements that need temporaries use GNU statement expressions
`({ ... })`. Calls live in calls.py, conversions in coerce.py.
"""
from __future__ import annotations

import math
from fractions import Fraction
from .coerce import is_untyped
from .infer import int_fits_float, is_integer
from .. import grammar as G
from ..errors import Cascade, CompileError
from ..sema import floats
from ..sema import types as T
from ..sema.values import Inferred, NULLV, StructVal, ArrayVal, GlobalAddr, VOIDV, EnumVal, NamespaceVal, NotComptime, ProcVal, Scope, Sym, UnionVal, V
from ..syntax import ast as A

ORDERING = G.OP_CLASSES['ordering']
BITWISE = G.OP_CLASSES['bitwise']
ARITHMETIC = G.OP_CLASSES['arithmetic']


class ExprMixin:
    def need_rt(self, pos, what='this expression'):
        if self.fn is None:
            raise NotComptime(f'{what} is not known at compile time', pos)

    @property
    def safe(self) -> bool:
        """Whether runtime safety checks are generated here: the build mode's
        choice, unless `builtin.set_runtime_safety` changed it for the block."""
        fn = self.fn
        return self.runtime_safety if fn is None or fn.safety is None else fn.safety

    def fail(self, msg: str, pos) -> str:
        """The C code for a failed safety check (`msg` is already escaped for
        C): a panic, or, where checks are off, a promise that it can't happen
        (undefined behavior, as in Zig's ReleaseFast: `-O fast`)."""
        if not self.safe:
            return '__builtin_unreachable()'
        return f'nox_panic("{msg}", {self.loc(pos)})'

    def check_index(self, i: str, n, loc: str) -> str:
        return f'nox_check_index({i}, {n}, {loc})' if self.safe else f'({i})'

    def loc(self, pos) -> str:
        if pos is None:
            return 'NULL'
        import os
        return '"' + self.c_escape_str(f'{os.path.basename(pos.file)}:{pos.line}:{pos.col}') + '"'

    def int_code(self, val: int, t: T.Type) -> str:
        """C literal for an integer constant of type `t`."""
        if isinstance(t, T.FloatT):
            return self.float_code(float(val), t)
        if isinstance(t, T.IntT) and t.bits > 64:
            if val < 0:
                if -val < (1 << 64):
                    return f'(-({t.ctype})({-val}ULL))'
                bits = val & ((1 << 128) - 1)      # C has no 128-bit literals: the two's complement bits
                return f'(({t.ctype})((((unsigned __int128){bits >> 64}ULL) << 64) | {bits & ((1 << 64) - 1)}ULL))'
            hi, lo = val >> 64, val & ((1 << 64) - 1)
            if hi:
                return f'(((({t.ctype}){hi}ULL) << 64) | ({t.ctype}){lo}ULL)'
            return f'(({t.ctype}){lo}ULL)'
        if val < 0:
            if val == -(1 << 63):
                return '(-9223372036854775807LL - 1)'
            return f'(({self.ctype(t) if isinstance(t, T.IntT) else "int64_t"})({val}LL))'
        if val > 0x7fffffff:
            return f'{val}ULL' if val > 0x7fffffffffffffff else f'{val}LL'
        if isinstance(t, T.IntT) and t.bits <= 32 and t is not T.UNTYPED_INT:
            return str(val)
        return str(val)

    def float_code(self, val, t=None) -> str:
        """The C literal of a compile-time float, rounded to its type."""
        t = t if isinstance(t, T.FloatT) else None
        return floats.to_c(floats.round_for(val, t), t)

    def hoist(self, t: T.Type, code: str | None, pos) -> str:
        """Materializes a temporary in the current function and returns its name."""
        self.need_rt(pos)
        if self.fn is self.init_fn:
            # in a global's value (`T: [2]*[]i32 = [[1]&, [2, 3]&]`): a static,
            # whose address outlives `nox_init_globals` and is a C constant
            name = self.unique_name('k_tmp')
            self.complete(t)
            if code is not None and self.is_c_constant(code):
                self.globals.append(f'static {self.ctype(t)} {name} = {code};')
            else:
                self.globals.append(f'static {self.ctype(t)} {name};')
                self.fn.emit(f'{name} = {code if code is not None else self.zero(t)};')
            return name
        name = self.fn.tmp('tmp')
        self.complete(t)
        if code is None:
            self.fn.emit(f'{self.ctype(t)} {name} = {self.zero(t)};')
        else:
            self.fn.emit(f'{self.ctype(t)} {name} = {code};')
        return name

    def capture(self):
        """Context helper: returns (start_lines, restore) to redirect emitted lines."""
        saved = self.fn.lines, self.fn.indent
        self.fn.lines = []
        self.fn.indent = 0
        return saved

    def release(self, saved) -> list[str]:
        lines = self.fn.lines
        self.fn.lines, self.fn.indent = saved
        return lines

    def stmt_expr(self, lines: list[str], result: str | None) -> str:
        body = ' '.join(l.strip() for l in lines if not l.startswith('#line '))   # (one line: no directives)
        if result is None:
            return f'({{ {body} }})'
        return f'({{ {body} {result}; }})'

    def string_lit(self, b: bytes) -> str:
        name = self.strings.get(b)
        if name is None:
            name = f'nox_s{len(self.strings)}'
            self.strings[b] = name
            t = T.array(len(b), T.U8)
            self.complete(t)
            self.string_defs.append(f'static {self.ctype(t)} {name} = {{{self.c_bytes_literal(b)}}};')
        return name

    def sym_value(self, sym: Sym, pos, scope) -> V:
        """The value of a symbol at a use site (constants, generics, variables)."""
        sym = self.resolve_sym(sym, pos)
        if sym.kind == 'const':
            return self.ct_to_v(sym.value, sym.type, pos)
        if sym.kind == 'generic':
            return V(None, T.COMPTIME, ct=sym.value)
        if sym.kind == 'var':
            if sym.func is not None and sym.func is not self.fn:
                if self.fn is None:
                    raise NotComptime(f"'{sym.name}' is a runtime variable", pos)
                code = self.captured_code(sym)
                if code is not None:            # a local of the procedure that made this closure
                    t = sym.type.resolved if isinstance(sym.type, T.FlexT) and sym.type.resolved else sym.type
                    return V(code, self.settle(t), lval=True, mut=sym.mut)
                self.err(f"cannot use local variable '{sym.name}' of an enclosing procedure "
                         '(procedures do not capture)', pos)
            if sym.func is None:
                self.need_rt(pos, f"global '{sym.name}'")
            if sym.type is None:
                self.err(f"'{sym.name}' is used before its type is known; give it a type", pos)
            sym.used = True
            fn = self.fn
            if fn is not None and sym in fn.stale and not fn.in_defer and not self.meta_read:
                msg, notes = fn.stale[sym]
                self.err(msg, pos, notes)
            if fn is not None and sym in fn.uninit and not fn.dead and not fn.in_defer and not self.meta_read:
                if sym in fn.undefined_at:
                    self.err(f"'{sym.name}' is used after it was made undefined", pos,
                             [f'it became undefined at {fn.undefined_at[sym]}; assign it again first'])
                self.err(f"'{sym.name}' is used before it is initialized", pos,
                         [f"'{sym.name}' is declared without a value at {sym.pos}; "
                          'assign it (or a field or element of it) first'])
            if isinstance(sym.type, T.FlexT) and sym.type.resolved is not None:
                return V(sym.cname, sym.type.resolved, lval=True, mut=sym.mut, extra=Inferred(sym))
            return V(sym.cname, self.settle(sym.type), lval=True, mut=sym.mut)
        if sym.kind == 'poison':
            raise Cascade(f"'{sym.name}' failed to compile", pos)
        raise AssertionError(sym.kind)

    def name_v(self, b: bytes) -> V:
        """A string the compiler makes (a type or field name, a source location):
        a `*str`, not a literal."""
        code = None
        if self.fn is not None:
            code = f'((nox_str){{ {self.string_lit(b)}.a, {len(b)} }})'
        return V(code, T.slice_of(T.U8), ct=b)

    def made_str(self, b: bytes) -> V:
        """A string the compiler makes (`T.name`, `f.name`, `caller_location()`):
        a `str` value like a literal; `T.name&` is a `*str`."""
        v = self.str_v(b)
        v.extra = 'made'
        return v

    def str_v(self, b: bytes) -> V:
        """A string literal: a compile-time `str` value. Its code (at run time)
        is the static `[N]u8` array holding the bytes; `"hi"&` is a `*str`."""
        code = self.string_lit(b) if self.fn is not None else None
        return V(code, T.STR, ct=b, lval=True, mut=False, lit='str')

    def gen(self, node, scope: Scope, expected: T.Type | None = None) -> V:
        """Lowers an expression. `expected` is the type the context wants, used to type literals."""
        meth = getattr(self, 'gen_' + type(node).__name__, None)
        if meth is None:
            self.err(f'{type(node).__name__} is not valid in an expression', node.pos)
        v = meth(node, scope, expected)
        v.node = node
        return v

    def gen_Name(self, node: A.Name, scope, expected):
        """An identifier: `Self`, a constant, a generic or a variable."""
        if node.name == 'Self':
            st = scope.get_self_type()
            if st is None:
                self.err("'Self' can only be used in methods and type definitions", node.pos)
            return V(None, T.TYPE, ct=st)
        if node.name == '_':
            self.err('`_` is never read: it is a sink you assign to', node.pos)
        sym = self.lookup(node.name, scope, node.pos)
        self.note_hover(node.pos, node.name, 'sym', sym)
        v = self.sym_value(sym, node.pos, scope)
        self.note_hover(node.pos, node.name, 'sym', sym, v)
        return v

    def gen_IntLit(self, node, scope, expected):
        return V(str(node.value) if node.value <= 0x7fffffff else self.int_code(node.value, T.UNTYPED_INT),
                 T.UNTYPED_INT, ct=node.value)

    def gen_CharLit(self, node, scope, expected):
        return V(str(node.value), T.UNTYPED_INT, ct=node.value)

    def gen_FloatLit(self, node, scope, expected):
        return V(self.float_code(node.value), T.UNTYPED_FLOAT, ct=node.value)

    def gen_BoolLit(self, node, scope, expected):
        return V('true' if node.value else 'false', T.BOOL, ct=node.value)

    def gen_NullLit(self, node, scope, expected):
        if self.fn is None:                          # at compile time: a value too
            return V(None, T.NULL, ct=NULLV, lit=None)
        return V('NULL', T.NULL, lit=None)

    def gen_Undefined(self, node, scope, expected):
        self.err('`undefined` is not a value: it is only assigned (`x = undefined;`, '
                 '`x: T = undefined;`, `this* = undefined;`)', node.pos)

    def gen_StrLit(self, node, scope, expected):
        return self.str_v(node.value)

    def gen_EnumLit(self, node, scope, expected):
        if isinstance(expected, T.UnionT) and not expected.raw:
            var = expected.variant(node.name)
            if var is not None and not var.has_payload:
                uv = UnionVal(expected, node.name)
                return V(None if self.fn is None else self.union_ct_code(uv), expected, ct=uv)
        return V(None, T.ENUMLIT, ct=EnumVal(node.name), lit=None)

    def gen_AnonLit(self, node: A.AnonLit, scope, expected):
        """`.{ ... }`: elements are lowered now, the literal is typed when it is converted."""
        target = expected
        if isinstance(target, T.OptT):
            target = target.elem
        items = []
        for it in node.items:
            et = None
            if isinstance(target, T.StructT) and it.name is not None:
                f = target.field(it.name)
                et = f.type if f else None
            elif isinstance(target, T.StructT) and it.name is None:
                idx = len(items)
                et = target.fields[idx].type if idx < len(target.fields) else None
            elif isinstance(target, T.UnionT) and it.name is not None:
                var = target.variant(it.name)
                et = var.type if var else None
            elif isinstance(target, T.UnionT):
                var = target.variant('ok')
                if var is not None and isinstance(var.type, T.StructT):
                    idx = len(items)
                    fl = var.type.fields
                    et = fl[idx].type if idx < len(fl) else None
            elif isinstance(target, T.ArrayT):
                et = target.elem
            elif isinstance(target, T.TupleT):
                idx = len(items)
                et = target.elems[idx] if idx < len(target.elems) else None
            items.append((it.name, self.gen(it.value, scope, et)))
        if self.fn is None:
            if isinstance(target, T.UnionT) and not target.raw and len(items) == 1 and items[0][0] is not None \
                    and items[0][1].is_ct:          # `.{ .invalid_character = i }` at compile time
                uv = self.ct_union_value(target, items[0][0], items[0][1].ct)
                if uv is not None:
                    return V(None, target, ct=uv)
            if isinstance(target, T.StructT) and all(v.is_ct for _, v in items):
                return V(None, target, ct=self.ct_struct_value(target, items, node.pos))
            raise NotComptime('literal used at compile time', node.pos)
        return V(None, T.ANONLIT, lit='anon', extra=items, node=node)

    def gen_TypedLit(self, node: A.TypedLit, scope, expected):
        """`T{ ... }`, and `U.variant{ ... }`: the payload of a union's variant."""
        if isinstance(node.type, A.Member):
            try:
                ut = self.eval_type(node.type.target, scope)
            except (CompileError, NotComptime):
                ut = None
            if isinstance(ut, T.UnionT) and not ut.raw and ut.variant(node.type.name) is not None:
                var = ut.variant(node.type.name)
                if not var.has_payload:
                    self.err(f"variant '{var.name}' of '{ut}' has no payload: write `{ut}.{var.name}`",
                             node.pos)
                # the same as `U{ .variant = .{ ... } }` (so compile time works too)
                payload = A.AnonLit(node.pos, node.items)
                return self.gen_TypedLit(A.TypedLit(node.pos, node.type.target,
                                                    [A.FieldInit(var.name, payload)]), scope, ut)
        t = self.eval_type(node.type, scope)
        v = self.gen_AnonLit(A.AnonLit(node.pos, node.items), scope, t)
        if v.is_ct:
            return v
        code = self.coerce(v, t, node.pos)
        return V(code, t)

    def gen_ArrayLit(self, node: A.ArrayLit, scope, expected):
        """`[a, b, c]`: typed later by conversion (element type from context when known)."""
        et = None
        target = expected.elem if isinstance(expected, T.OptT) else expected
        if isinstance(target, (T.ArrayT, T.VecT)):
            et = target.elem
        elif isinstance(target, T.PtrT) and isinstance(target.elem, (T.UnsizedT, T.ArrayT)):
            et = target.elem.elem
        elems = [self.gen(e, scope, et) for e in node.elems]
        if self.fn is None:
            if not elems or not all(e.is_ct for e in elems):
                raise NotComptime('array literal used at compile time', node.pos)
            if et is None:                       # no context: the elements' common type
                et = self.peer_type(elems, node.pos)
                if is_untyped(et) or et is T.ANONLIT:
                    et = self.default_type(elems[0], node.pos) if is_untyped(et) else None
            if et is None or et.is_comptime_only:
                raise NotComptime('array literal used at compile time', node.pos)
            items = []
            for e in elems:
                self.check_coercible(e, et, node.pos)
                val = e.ct
                if isinstance(val, (int, *floats.FLOATS)) and not isinstance(val, bool) and isinstance(et, (T.IntT, T.FloatT)):
                    val = self.ct_convert_number(val, et, node.pos)
                items.append(val)
            at = T.array(len(items), et)
            if isinstance(target, T.VecT) and target.elem is et:    # a compile-time vector
                if len(items) != target.length:
                    self.err(f'{len(items)} items for a vector of {target.length}', node.pos)
                at = target
            return V(None, at, ct=ArrayVal(at, items))
        return V(None, T.ANONLIT, lit='array', extra=elems, node=node)

    def gen_TupleLit(self, node: A.TupleLit, scope, expected):
        """`(a, b)`: a tuple value, or a tuple type when all elements are types; `()` is the unit value."""
        if not node.elems:
            return V(None, T.VOID, ct=VOIDV)
        ets = expected.elems if isinstance(expected, T.TupleT) and len(expected.elems) == len(node.elems) else None
        if ets is None and expected is T.TYPE:
            ets = [T.TYPE] * len(node.elems)
        elems = [self.gen(e, scope, ets[i] if ets else None) for i, e in enumerate(node.elems)]
        if all(e.is_ct and isinstance(e.ct, T.Type) for e in elems):
            return V(None, T.TYPE, ct=T.tuple_of(e.ct for e in elems))
        if self.fn is None:
            raise NotComptime('tuple used at compile time', node.pos)
        return V(None, T.ANONLIT, lit='tuple', extra=elems, node=node)

    def gen_FString(self, node: A.FString, scope, expected):
        """f"...": known entirely at compile time, a string value like a
        literal (`f"..."&` is a `*str`), which also converts to a `Format`
        as every f-string does. Otherwise a `Format`: a formatting
        procedure generated for this f-string, and the runtime values it
        formats, copied into a block of the current procedure's stack. A
        `Format` is only ever passed to a procedure (`println`,
        `w.print`, `f.allocate(a)`), never kept: see `no_kept_format`."""
        folded = self.fold_fstring(node, scope)
        if folded is not None:
            v = self.str_v(folded)
            v.extra = 'fstring'
            return v
        self.need_rt(node.pos, 'a format string')
        body, values = [], []        # C lines of the formatting procedure; (C code, type) of each value
        for p in node.parts:
            if isinstance(p, bytes):
                body.append(self.fmt_bytes('b', p))
                continue
            if p.debug is not None:
                d = p.debug.encode()
                body.append(self.fmt_bytes('b', d))
            v = self.gen(p.expr, scope)
            spec = self.parse_spec(p.spec, p.expr.pos)
            text = self.ct_format(v, p.spec) if v.is_ct else None
            if text is not None:                 # formatted now, by the compiler
                body.append(self.fmt_bytes('b', text))
                continue
            if v.code is None and v.is_ct or v.lit == 'str':
                txt = v.ct if v.lit == 'str' else (f'.{v.ct.name}'.encode() if isinstance(v.ct, EnumVal)
                                                   else self.ct_repr(v.ct).encode())
                st = self.ctype(T.slice_of(T.U8))
                body.append(f'{self.fmt_proc("write", [T.slice_of(T.U8)], p.expr.pos)}(b, ({st}){{(uint8_t *)'
                            f'{self.c_bytes_literal(txt)}, {len(txt)}}}, {spec});')
                continue
            if v.type is T.STR and v.code is not None:   # `{text*}`: the string, as `{text}` prints it
                v = V(v.code, T.slice_of(T.U8))
            t = self.default_type(v, p.expr.pos)
            if t is T.FORMAT and p.spec:
                self.err('a Format is written as it is: it takes no format specifier', p.expr.pos)
            code = self.coerce(v, t, p.expr.pos)
            try:
                body.append(self.fmt_stmt('b', f'e->a{len(values)}', t, spec, p.expr.pos))
            except CompileError as e:
                raise CompileError(e.msg, p.expr.pos)
            values.append((code, t))
        k = len(self.format_procs)
        run, env = f'nox_fs{k}', f'nox_fenv{k}'
        self.format_procs.append(run)
        if values:
            for _c, t in values:
                self.complete(t)
            self.type_defs.append(f'struct {env} {{ ' + ' '.join(f'{self.ctype(t)} a{i};' for i, (_c, t) in
                                                               enumerate(values)) + ' };')
        proto = f'static void {run}(const void *env_, void *b_)'
        self.helper_protos.append(proto + ';')
        bt = self.fmt_type('Buffer')
        head = [f'{bt} *b = ({bt} *)b_;']
        head += [f'const struct {env} *e = (const struct {env} *)env_;', '(void)e;'] if values else ['(void)env_;']
        self.helper_defs.append(proto + ' {\n' + '\n'.join('    ' + l for l in head + body) + '\n}')
        self.stack_taken(run, 'nox_format', 'an f-string', node.pos)
        if not values:
            return V(f'((nox_format){{ {run}, NULL }})', T.FORMAT)
        tmp = self.fn.tmp('fenv')
        self.fn.emit(f'struct {env} {tmp} = {{ ' + ', '.join(c for c, _t in values) + ' };')
        return V(f'((nox_format){{ {run}, &{tmp} }})', T.FORMAT)

    def fold_fstring(self, node: A.FString, scope) -> bytes | None:
        """The text of an f-string whose values are all known at compile time
        (numbers, bools, strings, `.variants`, types), or None."""
        out = b''
        for p in node.parts:
            if isinstance(p, bytes):
                out += p
                continue
            saved = self.capture() if self.fn is not None else None
            try:
                v = self.gen(p.expr, scope)
            except (CompileError, NotComptime):
                return None
            finally:
                if saved is not None:
                    self.release(saved)
            if not v.is_ct:
                return None
            text = self.ct_format(v, p.spec)
            if text is None:
                return None
            if p.debug is not None:
                out += p.debug.encode()
            out += text
        return out

    def ct_format(self, v: V, spec: str) -> bytes | None:
        """A compile-time value as `{value#spec}` would print it, when simple."""
        val = v.ct
        if isinstance(val, T.Type):
            return None if spec else str(val).encode()
        if isinstance(val, bytes):
            text = val.decode('utf-8', 'replace')
            if spec == '?':
                return ('"' + text.replace('\\', '\\\\').replace('"', '\\"') + '"').encode()
        elif isinstance(val, bool):
            text = 'true' if val else 'false'
        elif isinstance(val, int):
            m = G.FORMAT_SPEC.fullmatch(spec) if spec else None
            if spec and not m:
                return None
            align, plus, zero, width, group, prec, typ, alt = m.groups() if m else (None,) * 8
            if prec or typ not in (None, 'd', 'x', 'X', 'b', 'o'):
                return None
            base = {'x': 'x', 'X': 'X', 'b': 'b', 'o': 'o'}.get(typ, 'd')
            sign = '-' if val < 0 else '+' if plus else ''
            digits = format(abs(val), base)
            if group:
                n = 3 if base == 'd' else 4
                groups = []
                while len(digits) > n:
                    groups.insert(0, digits[-n:])
                    digits = digits[:-n]
                digits = '_'.join([digits] + groups)
            if alt and base != 'd':
                digits = '0' + base.lower() + digits
            text = sign + digits
            w = int(width or 0)
            if len(text) < w:
                if zero or (base != 'd' and not align):
                    text = sign + '0' * (w - len(text)) + text[len(sign):]
                elif (align or '>') == '<':
                    text = text.ljust(w)
                elif align == '^':
                    pad = w - len(text)
                    text = ' ' * (pad // 2) + text + ' ' * (pad - pad // 2)
                else:
                    text = text.rjust(w)
            return text.encode()
        elif isinstance(val, UnionVal) and val.payload is not None:
            return None                     # with a payload: formatted at run time
        elif isinstance(val, UnionVal) or isinstance(val, EnumVal):
            text = '.' + (val.variant if isinstance(val, UnionVal) else val.name)
        else:
            return None
        if not spec:
            return text.encode()
        m = G.FORMAT_SPEC.fullmatch(spec)
        if not m or m.group(7) not in (None, 's'):
            return None
        align, w = m.group(1), int(m.group(4) or 0)
        if len(text) < w:
            pad = w - len(text)
            text = text + ' ' * pad if (align or '<') == '<' else ' ' * pad + text if align == '>' \
                else ' ' * (pad // 2) + text + ' ' * (pad - pad // 2)
        return text.encode()

    def parse_spec(self, spec: str, pos) -> str:
        """C pointer to the `Spec` (lib/builtin/format.nox) of a `#spec`
        format specifier."""
        if not spec:
            return self.fmt_spec()
        m = G.FORMAT_SPEC.fullmatch(spec)
        if not m:
            self.err(f"invalid format specifier '#{spec}'", pos,
                     ['format: [<|^|>][+][0][width][_][.precision][d|x|X|b|o|c|e|f|g|a|A|s|?|p][#]'])
        align, plus, zero, width, group, prec, typ, alt = m.groups()
        return self.fmt_spec(width, prec, typ, align, zero, alt, plus, group)

    def gen_PtrType(self, node, scope, expected):
        elem, align = self.pointee(node, scope)          # `*align(16) []T`: its items are aligned
        return V(None, T.TYPE, ct=T.ptr(elem, node.mut, align, node.volatile))

    def gen_ManyPtrType(self, node, scope, expected):
        elem, align = self.pointee(node, scope)
        return V(None, T.TYPE, ct=T.manyptr(elem, node.mut, align, node.volatile))

    def pointee(self, node, scope):
        """The element type of a pointer type and its alignment, from
        `*align(16) T` (0 when it is the type's own)."""
        tnode, align = self.split_align(node.elem, scope)
        elem = self.eval_type(tnode, scope)
        if align:
            item = elem.elem if isinstance(elem, T.UnsizedT) else elem    # a slice: its first item
            self.check_align(align, item, node.pos)
            if align == self.alignof(item, node.pos):
                align = 0                   # `*align(4) u32` is `*u32`
        return elem, align or 0

    def ptr_align(self, t) -> int:
        """The alignment a pointer (or a slice's `.ptr`) guarantees."""
        item = t.elem.elem if isinstance(t.elem, T.UnsizedT) else t.elem
        return t.align or self.alignof(item, None)

    def known_align(self, t) -> int:
        """`ptr_align`, or 1 where the pointee has no known alignment
        (an opaque or unsized C type, a procedure)."""
        if isinstance(t, (T.PtrT, T.ManyPtrT)) and isinstance(t.elem, T.ProcT):
            return 1
        try:
            return self.ptr_align(t)
        except CompileError:
            return 1

    def gen_SliceType(self, node, scope, expected):
        return V(None, T.TYPE, ct=T.unsized(self.eval_type(node.elem, scope)))

    def gen_ArrayType(self, node: A.ArrayType, scope, expected):
        """`[N]T` (N evaluated at compile time) or `[.]T` (length taken from the initializer)."""
        elem = self.eval_type(node.elem, scope)
        if node.length is None:
            return V(None, T.TYPE, ct=('infer_array', elem), extra='infer')
        n = self.ct(node.length, scope, T.USIZE)
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            self.err('array length must be a non-negative compile-time integer', node.length.pos)
        return V(None, T.TYPE, ct=T.array(n, elem))

    def gen_OptType(self, node, scope, expected):
        return V(None, T.TYPE, ct=T.opt(self.eval_type(node.elem, scope)))

    def gen_ComplType(self, node, scope, expected):
        if node.elem is None:
            return V(None, T.TYPE, ct=T.COMPTIME)
        t = self.eval_type(node.elem, scope)
        if isinstance(t, T.FloatT) and t.name == "f128":
            return V(None, T.TYPE, ct=T.UNTYPED_FLOAT)    # a compile-time float: f128's precision, exact
        return V(None, T.TYPE, ct=t)

    def gen_AlignType(self, node, scope, expected):
        self.err('`align(N)` goes on the type of a variable or a struct field: `x: align(16) [4]f32;`',
                 node.pos, ['aligned pointer types (`*align(16) T`) are not implemented yet'])

    def split_align(self, type_node, scope):
        """`align(N) T` in a declaration: (T's node, N), or (node, None)."""
        if not isinstance(type_node, A.AlignType):
            return type_node, None
        n = self.ct(type_node.align, scope)
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n & (n - 1):
            self.err(f'an alignment must be a power of two, not {n!r}', type_node.align.pos)
        return type_node.elem, n

    def check_align(self, n, t, pos):
        """`align(N)` can only raise a type's natural alignment."""
        if n is not None and n < self.alignof(t, pos):
            self.err(f"align({n}) is less than the alignment of '{t}' ({self.alignof(t, pos)})", pos,
                     ['`align(N)` raises the alignment; to lower it, use `struct.packed`'])

    @staticmethod
    def align_attr(n) -> str:
        return f' __attribute__((aligned({n})))' if n else ''

    def gen_StructType(self, node: A.StructType, scope, expected):
        """`struct { ... }`: a new nominal type whose fields are evaluated lazily (so they can refer to Self)."""
        st = T.StructT('struct')
        st.node = node
        if node.modifier not in (None, 'packed', 'ordered'):
            self.err(f"unknown struct modifier '{node.modifier}'", node.pos)

        def resolver(s, node=node, scope=scope):
            """Evaluates the members on first use."""
            sc = Scope(scope, 'namespace')
            sc.self_type = s
            fields = []
            seen = set()
            for f in node.fields:
                if f.name in seen:
                    self.err(f"duplicate field '{f.name}'", f.pos)
                seen.add(f.name)
                tnode, align = self.split_align(f.type, sc)
                ft = self.eval_type(tnode, sc)
                if ft.is_comptime_only and ft is not T.COMPTIME:
                    self.err(f"field '{f.name}' cannot have type '{ft}'", f.pos)
                self.no_kept_format(ft, f.pos, f"field '{f.name}'")
                if align is not None and node.modifier == 'packed':
                    self.err('a packed struct has no alignment between its fields', f.pos)
                if align is not None:
                    self.check_align(align, ft, f.pos)
                fields.append(T.Field(f.name, ft, (f.default, sc) if f.default is not None else None, f.using,
                                      f.pos, align))
            s._fields = fields
        # known from the syntax: set now, so reading them never depends on resolving first
        st.packed = node.modifier == 'packed'
        st.ordered = node.modifier == 'ordered'
        st._resolver = resolver
        st._resolved = False
        return V(None, T.TYPE, ct=st)

    def gen_UnionType(self, node: A.UnionType, scope, expected):
        """`union { ... }`: a new tagged (or `.raw`) union type, evaluated lazily.
        A union without variants has no values: it is the type of what never
        produces one (`builtin.Never`: `panic`, `return`, `break`), which
        converts to every type."""
        if not node.variants and node.modifier is None:
            return V(None, T.TYPE, ct=T.NORETURN)
        ut = T.UnionT('union')
        if node.modifier not in (None, 'raw', 'tag'):
            self.err(f"unknown union modifier '{node.modifier}'", node.pos)
        ut.raw = node.modifier == 'raw'          # known from the syntax: set before resolving

        def resolver(u, node=node, scope=scope):
            """Evaluates the members on first use."""
            sc = Scope(scope, 'namespace')
            sc.self_type = u
            if node.modifier == 'tag':
                if len(node.modifier_args) != 1:
                    self.err('union.tag(T) takes one integer type', node.pos)
                u.tag_type = self.eval_type(node.modifier_args[0], sc)
            vs = []
            next_tag = 0
            seen = set()
            for var in node.variants:
                if var.name in seen:
                    self.err(f"duplicate variant '{var.name}'", var.pos)
                seen.add(var.name)
                vt = self.eval_type(var.type, sc) if var.type is not None else T.VOID
                tag = next_tag
                if var.value is not None:
                    tag = self.ct(var.value, sc)
                    if not isinstance(tag, int):
                        self.err('union tag values must be integers', var.value.pos)
                vs.append(T.Variant(var.name, vt, tag, var.pos))
                next_tag = tag + 1
            u._variants = vs
        ut._resolver = resolver
        ut._resolved = False
        return V(None, T.TYPE, ct=ut)

    def gen_NamespaceLit(self, node: A.NamespaceLit, scope, expected):
        """`namespace { ... }`: a new scope of lazily evaluated declarations."""
        sc = Scope(scope, 'namespace')
        sc.self_type = scope.get_self_type()
        self.register(node.body, sc)
        return V(None, T.NAMESPACE, ct=NamespaceVal(sc, 'namespace'))

    def gen_ProcLit(self, node: A.ProcLit, scope, expected):
        """A procedure literal (a compile-time value) or, without a body, a procedure type."""
        pv = ProcVal(node, scope, 'proc', scope.get_self_type())
        if node.inline and node.noinline:
            self.err('a procedure is `proc.inline` or `proc.noinline`, not both', node.pos)
        if node.body is None:
            # procedure type
            if any(p.type is None for p in node.params):
                self.err('procedure types need parameter types', node.pos)
            for p in node.params:
                if p.noalias:
                    self.err('`noalias` belongs on a procedure, not in a procedure type', p.pos,
                             ["it isn't part of the type: a procedure with `noalias` parameters "
                              "converts to the type without it"])
            params = [self.eval_type(p.type, scope) for p in node.params]
            ret = self.eval_type(node.ret, scope) if node.ret is not None else T.VOID
            cc = None
            if node.callconv is not None:
                ccv = self.ct(node.callconv, scope)
                cc = ccv.name if isinstance(ccv, EnumVal) else str(ccv)
            return V(None, T.TYPE, ct=T.proc(params, ret, cc, node.variadic))
        if node.variadic:
            self.err('Nox procedures are not variadic: only C functions declared with `extern` take `..`',
                     node.pos, ['pass a slice or a tuple, or format with an f-string'])
        fn = self.fn if self.fn is not None else (self.outer_fn if self.folding else None)
        if fn is not None:
            saved, self.fn = self.fn, fn
            try:
                pv.closure = self.make_closure(node, scope)
            finally:
                self.fn = saved
            if pv.closure is not None:
                # the body is compiled later, when a declaration further down may
                # have taken the name: it sees the locals as they are here
                pv.scope = Scope(scope, 'block')
                for sym in pv.closure.syms:
                    pv.scope.syms[sym.name] = sym
        if any(p.type is None for p in node.params) or node.ret_inferred:
            if isinstance(expected, T.ProcT):        # `f: proc(i32) -> i32 = proc(x:) -> { ... }`
                return V(None, T.COMPTIME, ct=self.type_proc_lit(pv, expected, node.pos))
            return V(None, T.COMPTIME, ct=pv, lit='proc')
        return V(None, T.COMPTIME, ct=pv)

    def make_closure(self, node: A.ProcLit, scope):
        """The locals of this procedure (or of the ones it is inside) that a
        literal uses, with their addresses gathered into a struct here; None
        when it uses none."""
        syms, seen = [], set()
        for name in free_names(node.body):
            sym = scope.find(name)
            if sym is not None and sym.kind == 'var' and sym.func is not None and id(sym) not in seen:
                seen.add(id(sym))
                syms.append(sym)
        if not syms:
            return None
        key = (id(node), tuple(id(s) for s in syms))
        if key in self.fn.closure_made:                 # the same literal evaluated again here
            return self.fn.closure_made[key]
        from .context import Closure
        c = Closure(f'nox_env_{len(self.closures)}', syms)
        self.closures.append(c)
        fields, inits = [], []
        for i, sym in enumerate(syms):
            if sym.type is None:
                self.err(f"'{sym.name}' is used before its type is known; give it a type", node.pos)
            t = self.settle(sym.type.resolved if isinstance(sym.type, T.FlexT) and sym.type.resolved else sym.type)
            self.complete(t)
            fields.append(f'{self.ctype(t)} *c{i};')
            inits.append(f'&{self.captured_code(sym)}')
            sym.used = True
        self.helper_protos.append(f'struct {c.cname} {{ {" ".join(fields)} }};')
        env = self.fn.tmp('env')
        self.fn.emit(f'struct {c.cname} {env} = {{ {", ".join(inits)} }};')
        self.fn.closure_envs[id(c)] = f'&{env}'
        self.fn.closure_made[key] = c
        return c

    def captured_code(self, sym: Sym) -> str | None:
        """The C lvalue of a local here: its own, or reached through the
        environment of the closure being compiled."""
        if sym.func is self.fn:
            return f'({sym.cname})'
        inst = self.fn.inst if self.fn is not None else None
        c = inst.procval.closure if inst is not None else None
        if c is not None and id(sym) in c.index:
            return f'(*((struct {c.cname} *)nox_self)->c{c.index[id(sym)]})'
        return None

    def gen_Unary(self, node: A.Unary, scope, expected):
        """`-x`, `~x`, `!x`, folded when the operand is known."""
        v = self.gen(node.operand, scope, expected)
        op = node.op
        t = self.settle(v.type)
        if isinstance(t, T.VecT):
            return self.vec_unary(op, v, node.pos)
        if op == '!':
            if t is not T.BOOL:
                self.err(f"'!' expects a bool, found '{t}'", node.pos)
            if v.is_ct:
                return V('false' if v.ct else 'true', T.BOOL, ct=not v.ct)
            return V(f'(!{v.code})', T.BOOL)
        if op == '-':
            if not t.is_numeric:
                self.err(f"'-' expects a number, found '{t}'", node.pos)
            if isinstance(t, T.IntT) and not t.signed:
                self.err(f"cannot negate an unsigned integer of type '{t}'", node.pos)
            if v.is_ct and isinstance(v.ct, (int, *floats.FLOATS)):
                if isinstance(t, T.IntT) and not t.min <= -v.ct <= t.max:
                    self.err(f"integer overflow: -({v.ct}) does not fit in '{t}'", node.pos)
                return self.ct_to_v(-v.ct, t, node.pos)
            ct_t = self.flex_default(t) if isinstance(t, T.FlexT) else t
            if isinstance(ct_t, T.IntT):
                return V(self.int_negate(ct_t, v.code, node.pos), t)
            return V(f'(-{v.code})', t)
        if op == '~':
            if not is_integer(t):
                self.err(f"'~' expects an integer, found '{t}'", node.pos)
            if v.is_ct and isinstance(t, T.IntT):
                val = ~v.ct & ((1 << t.bits) - 1)
                if t.signed and val > t.max:
                    val -= 1 << t.bits
                return self.ct_to_v(val, t, node.pos)
            if v.is_ct:
                return self.ct_to_v(~v.ct, t, node.pos)
            ct_t = self.flex_default(t) if isinstance(t, T.FlexT) else t
            return V(self.int_wrap(ct_t, f'(({self.ctype(ct_t)})~{v.code})') if isinstance(ct_t, T.IntT)
                     else f'(({self.ctype(t)})~{v.code})', t)
        raise AssertionError(op)

    def gen_Binary(self, node: A.Binary, scope, expected):
        """Arithmetic, bitwise, comparison and logical operators, plus pointer arithmetic."""
        op = node.op
        if op in ('and', 'or'):
            l = self.gen(node.left, scope, T.BOOL)
            if isinstance(self.settle(l.type), T.VecT):      # masks, item by item (simd.py)
                return self.vec_binary(op, l, self.gen(node.right, scope, l.type), node.pos)
            if l.is_ct and l.type is T.BOOL and l.ct is (op == 'or'):
                # known to decide: the right side isn't compiled (`T.kind == .int and T.signed`)
                return V('true' if l.ct else 'false', T.BOOL, ct=l.ct)
            r_saved = self.capture() if self.fn else None
            r = self.gen(node.right, scope, T.BOOL)
            pre = self.release(r_saved) if r_saved else []
            for v in (l, r):
                if v.type is not T.BOOL:
                    self.err(f"'{op}' expects bool operands, found '{v.type}'", v.node.pos)
            if l.is_ct and r.is_ct:
                val = (l.ct and r.ct) if op == 'and' else (l.ct or r.ct)
                return V('true' if val else 'false', T.BOOL, ct=val)
            if l.is_ct:
                if (op == 'and' and not l.ct) or (op == 'or' and l.ct):
                    return V('true' if l.ct else 'false', T.BOOL, ct=l.ct)
            rc = self.stmt_expr(pre, r.code) if pre else r.code
            return V(f'({l.code} {G.C_OPERATOR[op]} {rc})', T.BOOL)
        if op in ('==', '!='):
            return self.gen_equality(node, scope)
        l = self.gen(node.left, scope)
        r = self.gen(node.right, scope, l.type if not is_untyped(l.type) and l.type.is_numeric else None)
        lt, rt = self.settle(l.type), self.settle(r.type)
        if isinstance(lt, T.VecT) or isinstance(rt, T.VecT):
            return self.vec_binary(op, l, r, node.pos)         # item by item (simd.py)
        # pointer arithmetic
        if isinstance(lt, T.ManyPtrT) and op in ('+', '-') and \
                (isinstance(rt, (T.IntT, T.FlexT)) or rt is T.UNTYPED_INT):
            off = f'((intptr_t)({r.code}))' if isinstance(self.settle(rt), T.IntT) else self.coerce(r, T.ISIZE, node.pos)
            self.audit('many-item pointer', node.pos, f"arithmetic on '{lt}'")
            # an offset keeps the element's alignment, not more (unless it is known to be a multiple)
            res = lt
            if lt.align:
                k = r.ct if r.is_ct and isinstance(r.ct, int) else None
                keep = k is not None and (k * self.sizeof(lt.elem, node.pos)) % lt.align == 0
                res = lt if keep else T.manyptr(lt.elem, lt.mut, volatile=lt.volatile)
            return V(f'({l.code} {op} {off})', res)
        if isinstance(lt, T.ManyPtrT) and isinstance(rt, T.ManyPtrT) and op == '-':
            if lt.elem is not rt.elem:
                self.err(f"cannot subtract pointers to different types: '{lt}' and '{rt}'", node.pos)
            return V(f'((intptr_t)({l.code} - {r.code}))', T.ISIZE)
        if not (lt.is_numeric and rt.is_numeric):
            if op in ORDERING and isinstance(lt, T.ManyPtrT) and isinstance(rt, T.ManyPtrT) and lt.elem is rt.elem:
                return V(f'({l.code} {op} {r.code})', T.BOOL)
            notes = None
            if isinstance(lt, T.PtrT) and not lt.is_slice and (op in ORDERING or op in ('+', '-')):
                notes = ['arithmetic and ordering work on many-item pointers only: '
                         'get one with `x[&]` (or `s.ptr` for a slice)']
            self.err(f"invalid operands to '{op}': '{lt}' and '{rt}'", node.pos, notes)
        if op in ('<<', '>>'):
            lt, rt = self.settle_default(lt), self.settle_default(rt)
            if not (isinstance(lt, T.IntT) or lt is T.UNTYPED_INT) or not (isinstance(rt, T.IntT) or rt is T.UNTYPED_INT):
                self.err(f"'{op}' expects integers", node.pos)
            if l.is_ct and r.is_ct:
                return self.fold(op, l, r, lt, node)
            t = lt if lt is not T.UNTYPED_INT else (expected if isinstance(expected, T.IntT) else T.INT)
            lc = self.coerce(l, t, node.pos)
            rc = r.code if rt is not T.UNTYPED_INT else self.coerce(r, T.INT, node.pos)
            if r.is_ct:
                self.check_shift_amount(r.ct, t, node.pos)
            return V(self.int_arith(op, t, lc, rc, node.pos, r.ct if r.is_ct else None), t)
        t = self.binary_type(l, r, op, node)
        if l.is_ct and r.is_ct and isinstance(l.ct, (int, *floats.FLOATS)) and isinstance(r.ct, (int, *floats.FLOATS)):
            return self.fold(op, l, r, t, node)
        if op in BITWISE and not is_integer(t):
            self.err(f"'{op}' expects integers, found '{t}'", node.pos)
        conv_t = t if not is_untyped(t) else (T.INT if t is T.UNTYPED_INT else T.F64)
        lc = self.coerce(l, conv_t, node.pos)
        rc = self.coerce(r, conv_t, node.pos)
        # C spelling only: an unbound placeholder is generated as its default
        ct_t = self.flex_default(conv_t) if isinstance(conv_t, T.FlexT) else conv_t
        if op in ORDERING:
            return V(f'({lc} {op} {rc})', T.BOOL)
        if op == '%' and isinstance(ct_t, T.FloatT):
            return V(f'(({ct_t.ctype})fmodl({lc}, {rc}))', t)
        if isinstance(ct_t, T.IntT) and op in ARITHMETIC:
            if op in ('/', '%') and r.is_ct and r.ct == 0:
                self.err('division by zero', node.pos)
            return V(self.int_arith(op, ct_t, lc, rc, node.pos, r.ct if r.is_ct else None), t)
        if isinstance(ct_t, T.IntT) and ct_t.bits < 32:
            return V(f'(({ct_t.ctype})({lc} {op} {rc}))', t)
        return V(f'({lc} {op} {rc})', t)

    def binary_type(self, l: V, r: V, op, node) -> T.Type:
        """Result type of an arithmetic operator (untyped operands adapt, integers widen)."""
        lt, rt = self.settle(l.type), self.settle(r.type)
        if isinstance(lt, T.FlexT) or isinstance(rt, T.FlexT):
            return self.flex_binary_type(lt, rt, op, node)
        if is_untyped(lt) and is_untyped(rt):
            return T.UNTYPED_FLOAT if T.UNTYPED_FLOAT in (lt, rt) else T.UNTYPED_INT
        if is_untyped(lt):
            if lt is T.UNTYPED_FLOAT and isinstance(rt, T.IntT) and not self.integral(l):
                self.err(f"cannot mix a float with a fraction and '{rt}'", node.pos)
            return rt
        if is_untyped(rt):
            if rt is T.UNTYPED_FLOAT and isinstance(lt, T.IntT) and not self.integral(r):
                self.err(f"cannot mix '{lt}' and a float with a fraction", node.pos)
            return lt
        if lt is rt:
            return lt
        self.same_inferred(l, rt, node.pos)
        self.same_inferred(r, lt, node.pos)
        if isinstance(lt, T.IntT) and isinstance(rt, T.IntT):
            peer = self.int_peer(l, r, lt, rt)
            if peer is not None:
                return peer
        elif isinstance(lt, T.FloatT) and isinstance(rt, T.FloatT):
            return lt if lt.bits >= rt.bits else rt
        elif isinstance(lt, T.IntT) and isinstance(rt, T.FloatT) and int_fits_float(lt, rt):
            return rt                                # Zig: `u8 + f32` is an f32
        elif isinstance(lt, T.FloatT) and isinstance(rt, T.IntT) and int_fits_float(rt, lt):
            return lt
        self.err(f"mismatched operand types '{lt}' and '{rt}' for '{op}'; convert one side with T.from(x)", node.pos)

    @staticmethod
    def integral(v: V) -> bool:
        """A compile-time float without a fraction (`2.0`), which converts to an integer."""
        return v.is_ct and isinstance(v.ct, (int, Fraction))and Fraction(v.ct).denominator == 1

    def flex_binary_type(self, lt, rt, op, node) -> T.Type:
        """Operand type when an inferred local meets another operand: the
        placeholder is bound to the other side's type (or linked to it)."""
        flex, other = (lt, rt) if isinstance(lt, T.FlexT) else (rt, lt)
        if is_untyped(other):
            if other is T.UNTYPED_FLOAT and flex.family == 'int':
                self.err(f"cannot mix an integer variable and a float literal in '{op}'", node.pos)
            return flex
        if not self.bind_flex(flex, other):
            self.err(f"mismatched operand types '{lt}' and '{rt}' for '{op}'", node.pos)
        return self.settle(flex)

    def fold(self, op, l: V, r: V, t, node):
        """Constant folding of a binary operator."""
        a, b = l.ct, r.ct
        if op in ORDERING:
            val = {'<': a < b, '>': a > b, '<=': a <= b, '>=': a >= b}[op]
            return V('true' if val else 'false', T.BOOL, ct=val)
        if op in ('/', '%') and b == 0:
            self.err('division by zero', node.pos)
        if op in ('<<', '>>') and isinstance(t, T.IntT):
            self.check_shift_amount(b, t, node.pos)
        if isinstance(a, int) and isinstance(b, int) and not isinstance(t, T.FloatT) and t is not T.UNTYPED_FLOAT:
            if op == '/':
                val = abs(a) // abs(b) * (1 if (a >= 0) == (b >= 0) else -1)
            elif op == '%':
                val = abs(a) % abs(b) * (1 if a >= 0 else -1)
            else:
                val = self.ct_binop(op, a, b, node.pos)
            if isinstance(t, T.IntT) and not t.min <= val <= t.max:
                if op != '<<':
                    self.err(f"integer overflow: {a} {op} {b} = {val} does not fit in '{t}' ({t.min}..{t.max})", node.pos)
                val = self.wrap_int(val, t)       # bits shifted out are lost
            return self.ct_to_v(val, t, node.pos)
        if isinstance(a, int):
            a = Fraction(a)
        if isinstance(b, int):
            b = Fraction(b)
        val = {'+': lambda: a + b, '-': lambda: a - b, '*': lambda: a * b,
               '/': lambda: a / b, '%': lambda: a - b * math.trunc(a / b)}.get(op)   # % like C's fmod
        if val is None:
            self.err(f"'{op}' is not valid for floats", node.pos)
        try:
            res = val()
        except (ValueError, OverflowError):              # inf or nan operands
            res = {'+': lambda: float(a) + float(b), '-': lambda: float(a) - float(b),
                   '*': lambda: float(a) * float(b), '/': lambda: float(a) / float(b),
                   '%': lambda: math.fmod(float(a), float(b))}[op]()
        # rounded to the operands' type, as at run time (untyped: f128 precision)
        return self.ct_to_v(floats.round_for(res, t if isinstance(t, T.FloatT) else None), t, node.pos)

    def gen_equality(self, node: A.Binary, scope):
        """`==` / `!=` on numbers, types, null, union tags and compound values."""
        op = node.op
        l = self.gen(node.left, scope)
        r = self.gen(node.right, scope, l.type if not l.type.is_comptime_only else None)
        if isinstance(self.settle(l.type), T.VecT) or isinstance(self.settle(r.type), T.VecT):
            return self.vec_binary(op, l, r, node.pos)         # a mask, item by item (simd.py)
        if l.type is T.ENUMLIT and isinstance(r.type, T.UnionT):
            l, r = r, l
        neg = op == '!='
        # compile-time comparisons
        if l.is_ct and r.is_ct and (l.code is None or r.code is None or
                                    (isinstance(l.ct, (int, bool, *floats.FLOATS)) and isinstance(r.ct, (int, bool, *floats.FLOATS)))):
            a, b = l.ct, r.ct
            if isinstance(a, T.Type) or isinstance(b, T.Type):
                # `()` is both the unit value and the unit type
                a, b = (T.VOID if x is VOIDV else x for x in (a, b))
                eq = a is b
            elif isinstance(l.type, T.FloatT) != isinstance(r.type, T.FloatT) and floats.is_float(a) \
                    and floats.is_float(b):         # `x == 0.12` with x an f32: 0.12 as an f32, as at run time
                ft = l.type if isinstance(l.type, T.FloatT) else r.type
                eq = floats.round_for(a, ft) == floats.round_for(b, ft)
            elif isinstance(a, UnionVal) and isinstance(b, EnumVal):     # `r == .err`: the variant
                eq = a.variant == b.name
            elif (a is NULLV) != (b is NULLV) and (isinstance(l.type, T.OptT) or isinstance(r.type, T.OptT)):
                eq = False                       # `x == null` with x a value
            else:
                eq = a == b
            res = eq != neg
            return V('true' if res else 'false', T.BOOL, ct=res)
        if T.is_zero_ptr(l.type) and T.is_zero_ptr(r.type):
            # pointers with no bits are all the same pointer
            return V(f'((void)({l.code}), (void)({r.code}), {"false" if neg else "true"})', T.BOOL)
        # null
        if r.type is T.NULL or l.type is T.NULL:
            v = l if r.type is T.NULL else r
            if not isinstance(v.type, T.OptT):
                self.err(f"cannot compare '{v.type}' with null", node.pos)
            return V(f'({"" if neg else "!"}{self.opt_has(v.type, v.code)})', T.BOOL)
        # union tag vs enum literal
        if isinstance(l.type, T.UnionT) and (r.type is T.ENUMLIT or isinstance(r.ct, UnionVal)):
            name = r.ct.name if isinstance(r.ct, EnumVal) else r.ct.variant
            var = l.type.variant(name)
            if var is None:
                self.err(f"'{l.type}' has no variant '{name}'", node.pos)
            if not (isinstance(r.ct, UnionVal) and var.has_payload):
                return V(f'({self.union_tag(l.type, l.code)} {"!=" if neg else "=="} {var.tag})', T.BOOL)
        if isinstance(l.type, T.OptT) and r.type is l.type.elem:
            self.complete(l.type)
            rc = self.coerce(r, l.type, node.pos)
            return V(f'({"!" if neg else ""}{self.eq_code(l.code, rc, l.type)})', T.BOOL)
        if l.type.is_numeric and r.type.is_numeric:
            t = self.binary_type(l, r, op, node)
            if l.is_ct and r.is_ct:
                res = (l.ct == r.ct) != neg
                return V('true' if res else 'false', T.BOOL, ct=res)
            if is_untyped(t):
                t = T.INT if t is T.UNTYPED_INT else T.F64
            return V(f'({self.coerce(l, t, node.pos)} {op} {self.coerce(r, t, node.pos)})', T.BOOL)
        t = l.type if not l.lit else r.type
        if t.is_comptime_only or l.lit and r.lit:
            t = self.default_type(l, node.pos)
        t = self.deep_settle(t)
        if self.has_flex(t) and self.flex_vars:
            # an inferred array met an untyped literal (`a == [1, 2, 3]`): this
            # pass only gathers types, and comparing decides none of them
            return V('false', T.BOOL)
        if self.has_slice(t):
            self.err(f"'{op}' can't compare slices ('{t}'): compare the contents with std.mem.eql, "
                     'or the pointers with `.ptr`', node.pos)
        lc = self.coerce(l, t, node.pos)
        rc = self.coerce(r, t, node.pos)
        try:
            eq = self.eq_code(lc, rc, t)
        except CompileError as e:
            raise CompileError(e.msg, node.pos)
        return V(f'({"!" if neg else ""}{eq})', T.BOOL)

    def has_slice(self, t, depth=0) -> bool:
        """Does a value of type t contain a slice (which `==` can't compare)?"""
        if depth > 20:
            return False
        if isinstance(t, T.PtrT):
            return t.is_slice
        if isinstance(t, (T.ArrayT, T.OptT)):
            return self.has_slice(t.elem, depth + 1)
        if isinstance(t, T.TupleT):
            return any(self.has_slice(e, depth + 1) for e in t.elems)
        if isinstance(t, T.StructT):
            return any(self.has_slice(f.type, depth + 1) for f in t.fields)
        if isinstance(t, T.UnionT) and not t.raw:
            return any(v.has_payload and self.has_slice(v.type, depth + 1) for v in t.variants)
        return False

    def gen_Range(self, node, scope, expected):
        self.err('ranges can only be used in `for`, slicing and `switch`', node.pos)

    def gen_Decl(self, node, scope, expected):
        self.err('declaration is not valid here', node.pos)

    def gen_Assign(self, node, scope, expected):
        self.err('assignment is a statement, not an expression', node.pos)

    def gen_IfExpr(self, node: A.IfExpr, scope, expected):
        """`a if cond else b`."""
        c = self.gen(node.cond, scope, T.BOOL)
        if c.type is not T.BOOL:
            self.err(f"condition must be bool, found '{c.type}'", node.cond.pos)
        if c.is_ct:
            return self.gen(node.then if c.ct else node.else_, scope, expected)
        a = self.gen(node.then, scope, expected)
        b = self.gen(node.else_, scope, expected)
        t = expected if expected is not None and not expected.is_comptime_only else self.peer_type([a, b], node.pos)
        if isinstance(t, T.UnsizedT):
            self.err(f"a value of type '{t}' has no size at run time: choose between pointers to it",
                     node.pos, ['`"a"& if c else "bc"&` gives a `*str`'])
        return V(f'({c.code} ? {self.coerce(a, t, node.pos)} : {self.coerce(b, t, node.pos)})', t)

    def gen_Return(self, node, scope, expected):
        """`return` in expression position (`x orelse return y`)."""
        self.need_rt(node.pos)
        saved = self.capture()
        self.stmt_Return(node, scope)
        return V(self.stmt_expr(self.release(saved), None), T.NORETURN)

    def gen_Break(self, node, scope, expected):
        """`break` in expression position."""
        self.need_rt(node.pos)
        saved = self.capture()
        self.stmt_Break(node, scope)
        return V(self.stmt_expr(self.release(saved), None), T.NORETURN)

    def gen_Continue(self, node, scope, expected):
        """`continue` in expression position."""
        self.need_rt(node.pos)
        saved = self.capture()
        self.stmt_Continue(node, scope)
        return V(self.stmt_expr(self.release(saved), None), T.NORETURN)


def free_names(node, out=None) -> list:
    """The names a piece of syntax uses (`A.Name`), nested procedures included."""
    import dataclasses
    if out is None:
        out = []
    if isinstance(node, A.Name):
        out.append(node.name)
    elif isinstance(node, list):
        for x in node:
            free_names(x, out)
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            if f.name != 'pos':
                free_names(getattr(node, f.name), out)
    return out
