"""Access expressions: members (`x.y`), indexing and slicing, pointers
(`x*`, `x&`), optionals (`x?`, `orelse`, `=>` bindings) and `try`.

Optionals, union variants, bounds-checked indexing and Results share one
*fallible* protocol (`fallible`): setup code, a success condition and the
payload. `?`, `orelse`, `=>` and `try` are built on it.
"""
from __future__ import annotations

from .. import grammar as G
from ..errors import CompileError
from ..sema import types as T
from ..sema.values import (NULLV, StructVal, ArrayVal, GlobalAddr, VOIDV, ArithOp, EnumVal, GenericVal, Intrinsic, MemberGet, MemberInfo, NamespaceVal, NotComptime,
                           ProcVal, TypeMember, UnionVal, V)
from .context import ModuleVal
from ..syntax import ast as A
from .context import CTReturn
from .infer import is_integer


class AccessMixin:
    def gen_Member(self, node: A.Member, scope, expected):
        meta = node.name in ('len', 'type') and not node.quoted and isinstance(node.target, A.Name)
        saved, self.meta_read = self.meta_read, self.meta_read or meta   # `buf.len` doesn't read `buf`
        try:
            target = self.gen(node.target, scope)
        finally:
            self.meta_read = saved
        self.found = None
        v = self.member(target, node.name, node, scope)
        if self.hover is not None and node.pos is not None and self.found is not None:
            kind, what = self.found
            p = node.pos                         # the name comes right after the `.`
            self.note_hover(type(p)(p.file, p.line, p.col + 1), node.name, kind, what, v)
        return v

    def member(self, target: V, name, node, scope, quoted=None) -> V:
        """`target.name`: namespace members, type members, struct fields, tuple elements, union payloads, `.len`.
        `quoted`: the name is a member's, never the builtin `x.type` (`x.@"type"`, `f.get(x)`)."""
        pos = node.pos
        if quoted is None:
            quoted = getattr(node, 'quoted', False)
        meta_type = name == 'type' and not quoted
        if meta_type and target.type is T.NAMESPACE:
            return V(None, T.TYPE, ct=T.NAMESPACE)
        if meta_type and not (target.is_ct and isinstance(target.ct, T.Type)):
            if target.is_ct and isinstance(target.ct, Intrinsic):
                return V(None, T.TYPE, ct=self.builtin_proc_type(target.ct.name, pos))
            if target.is_ct and isinstance(target.ct, ArithOp):
                return V(None, T.TYPE, ct=self.arith_op_type(target.ct))
            if target.is_ct and isinstance(target.ct, ProcVal) and target.code is None:
                pv = target.ct                   # a procedure: its procedure type
                inst = pv.instances[()] if pv.extern_type is not None else self.instance(pv, (), pos)
                return V(None, T.TYPE, ct=inst.ptype)
            if target.type is T.COMPTIME:
                self.err(f'{self.describe_value(target.ct)} has no runtime type', pos)
            t = target.type
            if t is T.UNTYPED_INT or t is T.UNTYPED_FLOAT:
                pass                             # compile-time numbers: `int`, `compl f128` (a variable has its own type)
            elif target.lit:
                t = self.default_type(target, pos)
            return V(None, T.TYPE, ct=t)
        if target.is_ct and target.code is None:
            val = target.ct
            if isinstance(val, NamespaceVal) and name == 'has' and self.ns_lookup(val, name) is None:
                # `m.has.decl("x")` on a module (std's `import("root").has.decl("options")`)
                return V(None, T.COMPTIME, ct=TypeMember('has', val, scope, None))
            if isinstance(val, NamespaceVal) or (isinstance(val, T.Type) and target.type is T.NAMESPACE):
                sym = self.ns_lookup(val, name)
                if sym is None:
                    if isinstance(val, ModuleVal) and name in val.scope.syms:
                        self.err(f"'{name}' is not exported by {self.describe_value(val)}", pos,
                                 [f"a file shares only what its `export {{ ... }}` lists"])
                    self.err(f"'{name}' is not declared in {self.describe_value(val)}", pos)
                v = self.sym_value(sym, pos, scope)
                self.found = ('sym', sym)
                return v
            if isinstance(val, T.Type):
                start = None
                if T.is_primitive(val) and isinstance(getattr(node, 'target', None), A.Member):
                    start = self.ns_member_sym(node.target, scope)    # `m.i32.halve`: m's `i32`
                return self.type_member(val, name, pos, scope, start, quoted)
            if isinstance(val, tuple):           # a compile-time list (T.fields, T.variants, ...)
                if name == 'len':
                    return self.ct_to_v(len(val), T.UNTYPED_INT, pos)
                self.err(f"a compile-time list has no member '{name}' (only `len` and indexing)", pos)
            if isinstance(val, MemberInfo):
                return self.member_info(val, name, pos)
            if isinstance(val, TypeMember) and val.name == 'has':
                if name not in ('field', 'decl', 'method'):
                    self.err(f"'{val.type}.has' has no member '{name}' (it has field, decl and method)", pos)
                self.found = ('property', val.type)
                return V(None, T.COMPTIME, ct=TypeMember('has.' + name, val.type, val.scope, val.start))
            if isinstance(val, ArrayVal) and name == 'len':
                return self.ct_to_v(len(val.items), T.UNTYPED_INT, pos)
            if not isinstance(val, (UnionVal, StructVal, ArrayVal)) and target.lit is None:
                self.err(f"{self.describe_value(val)} has no member '{name}'", pos)
        if target.lit == 'str':
            if name == 'len':
                return self.ct_to_v(len(target.ct), T.UNTYPED_INT, pos)
            target = V(self.coerce(target, target.type, pos), target.type, lval=True)
        t = target.type
        base = target
        # members are reached on values: a pointer is dereferenced explicitly (`p*.x`)
        if isinstance(t, T.PtrT) and not t.is_slice and isinstance(t.elem, (T.StructT, T.UnionT, T.TupleT, T.ArrayT, T.PtrT)):
            self.err(f"'{name}' is reached through a pointer ('{t}'): dereference it first, `p*.{name}`", pos)
        if isinstance(t, T.StructT):
            f = t.field(name)
            if f is not None and isinstance(base.ct, StructVal):        # known at compile time
                self.found = ('field', f)
                if base.ct.fields[name] is None:
                    self.err(f"field '{name}' is not initialized at compile time", pos)
                return self.ct_item_v(base.ct.fields[name], f.type, pos)
            if f is not None:
                self.found = ('field', f)
                if f.type is T.VOID:              # a `()` field has no storage: its one value
                    return V('((void)0)', T.VOID, lval=base.lval, mut=base.mut)
                return V(f'{base.code}.{self.field_cname(name)}', f.type, lval=base.lval, mut=base.mut)
            for uf in t.fields:
                if uf.using:
                    inner = self.member(V(f'{base.code}.{self.field_cname(uf.name)}', uf.type, lval=base.lval, mut=base.mut),
                                        name, node, scope) if self.has_member(uf.type, name) else None
                    if inner is not None:
                        return inner
            self.err(f"'{t}' has no field '{name}'", pos)
        if isinstance(t, T.TupleT):
            if isinstance(name, int):
                if name >= len(t.elems):
                    self.err(f"tuple '{t}' has no element {name}", pos)
                return V(f'{base.code}.f{name}', t.elems[name], lval=base.lval, mut=base.mut)
            if name == 'len':
                return self.ct_to_v(len(t.elems), T.UNTYPED_INT, pos)
        if isinstance(t, T.UnionT):
            var = t.variant(name)
            if var is None and name == 'tag' and not t.raw:
                if isinstance(base.ct, UnionVal):      # known at compile time
                    return self.ct_to_v(t.variant(base.ct.variant).tag, self.union_tag_type(t), pos)
                return V(self.union_tag(t, base.code), self.union_tag_type(t))
            if var is None:
                self.err(f"'{t}' has no variant '{name}'", pos)
            self.found = ('variant', var)
            if t.raw:
                if node is not getattr(self, 'assigned_member', None):   # writing it is fine
                    self.audit('union.raw', pos, f"'.{name}' of '{t}': its bytes read as '{var.type}'")
                return V(f'{base.code}.{self.field_cname(name)}', var.type, lval=base.lval, mut=base.mut)
            if isinstance(base.ct, UnionVal):          # known at compile time
                if not var.has_payload:
                    return self.ct_to_v(base.ct.variant == name, T.BOOL, pos)
                if base.ct.variant != name:
                    self.err(f"access of inactive union variant '{name}' (it is .{base.ct.variant}, "
                             'known at compile time)', pos)
                return self.ct_to_v(base.ct.payload, var.type, pos)
            self.need_rt(pos)
            if not var.has_payload:
                return V(f'({self.union_tag(t, base.code)} == {var.tag})', T.BOOL)
            tmp = self.fn.tmp('u')
            if base.lval:
                code = (f'(*({{ __typeof__({base.code}) *{tmp} = &({base.code}); if ({self.union_tag(t, f"(*{tmp})")} != {var.tag}) '
                        f'{self.fail(f"access of inactive union variant \'{name}\'", pos)}; '
                        f'&{self.union_payload(t, var, f"(*{tmp})")}; }}))')
                return V(code, var.type, lval=True, mut=base.mut)
            code = (f'({{ __typeof__({base.code}) {tmp} = {base.code}; if ({self.union_tag(t, tmp)} != {var.tag}) '
                    f'{self.fail(f"access of inactive union variant \'{name}\'", pos)}; '
                    f'{self.union_payload(t, var, tmp)}; }})')
            return V(code, var.type)
        if isinstance(t, T.VecT) and name == 'len':
            return self.ct_to_v(t.length, T.UNTYPED_INT, pos)
        if isinstance(t, T.ArrayT):
            if name == 'len':
                return self.ct_to_v(t.length, T.UNTYPED_INT, pos)
            if name == 'ptr':
                return V(f'({base.code}).a', T.manyptr(t.elem, base.mut))
        if isinstance(t, T.PtrT) and t.is_slice:
            if name == 'len':
                return V(f'({target.code}).len', T.USIZE, lval=target.lval, mut=target.mut)
            if name == 'ptr':
                return V(f'({target.code}).ptr', T.manyptr(t.elem.elem, t.mut, t.align, t.volatile),
                         lval=target.lval, mut=target.mut)
        if isinstance(t, T.UnsizedT):
            if name == 'len':
                return V(f'({target.code}).len', T.USIZE)
            if name == 'ptr':
                return V(f'({target.code}).ptr', T.manyptr(t.elem, target.mut))
        if isinstance(t, T.OptT) and name == 'has':
            return V(self.opt_has(t, target.code), T.BOOL)
        if self.find_method(t, name, pos, scope) is not None:
            self.err(f"'{name}' is a procedure; call it with `{name}(...)`", pos)
        self.err(f"'{t}' has no member '{name}'", pos, self.why_no_method(t, name, pos))

    def has_member(self, t, name) -> bool:
        if isinstance(t, T.PtrT):
            t = t.elem
        if isinstance(t, T.StructT):
            return t.field(name) is not None or any(f.using and self.has_member(f.type, name) for f in t.fields)
        return False

    def type_member(self, t: T.Type, name, pos, scope=None, start=None, quoted=False) -> V:
        """Static members of a type: attached declarations, generic methods, variants and builtin properties.
        `T.type` is always the property; `T.@"type"` never is."""
        if name == 'type' and not quoted:
            self.found = ('property', t)
            return V(None, T.TYPE, ct=T.TYPE)
        self.resolve_pending()
        sym = self.attached_from(start, name) if start is not None else self.attached(t, name, scope)
        if sym is not None:
            v = self.sym_value(sym, pos, None)
            self.found = ('sym', sym)
            return v
        found = self.find_generic_method(t, name, pos)
        if found is not None:
            self.found = ('generic', self.last_generic)
            val, vt = found
            if isinstance(val, GenericVal):
                return V(None, T.COMPTIME, ct=[val], extra=vt)
            return self.ct_to_v(val, vt, pos)
        if isinstance(t, T.UnionT):
            var = t.variant(name)
            if var is not None:
                self.found = ('variant', var)
                if not var.has_payload:
                    return V(None if self.fn is None else self.union_ct_code(UnionVal(t, name)), t, ct=UnionVal(t, name))
                return V(None, T.ENUMLIT, ct=EnumVal(name))
        self.found = ('property', t)
        if name in ('size', 'align'):
            n = self.sizeof(t, pos) if name == 'size' else self.alignof(t, pos)
            return self.ct_to_v(n, T.UNTYPED_INT, pos)
        if name == 'len' and isinstance(t, (T.ArrayT, T.VecT)):
            return self.ct_to_v(t.length, T.UNTYPED_INT, pos)
        if name == 'len' and isinstance(t, T.TupleT):
            return self.ct_to_v(len(t.elems), T.UNTYPED_INT, pos)
        if name == 'child' and isinstance(t, (T.OptT, T.PtrT, T.ManyPtrT, T.ArrayT, T.UnsizedT, T.VecT)):
            return V(None, T.TYPE, ct=t.elem)
        if name == 'name':
            return self.made_str(str(t).encode())
        if name in ('min', 'max') and isinstance(t, T.IntT):
            return self.ct_to_v(t.min if name == 'min' else t.max, t, pos)
        if name in ('inf', 'nan') and isinstance(t, T.FloatT):
            return self.ct_to_v(float(name), t, pos)
        if name == 'tag_of' and isinstance(t, T.UnionT) and not t.raw:
            return V(None, T.COMPTIME, ct=TypeMember(name, t, scope, start))
        if name in ('from', 'bitcast') or name == 'truncate' and isinstance(t, T.IntT) or \
                name == 'unconst' and isinstance(t.elem if isinstance(t, T.OptT) else t, (T.PtrT, T.ManyPtrT)) or \
                name == 'splat' and isinstance(t, T.VecT):
            return V(None, T.COMPTIME, ct=TypeMember(name, t, scope, start))
        if name in G.ARITH_MODES and isinstance(t, T.IntT):
            return V(None, T.NAMESPACE, ct=self.arith_namespace(t, name))   # `i32.wrapping`
        if name == 'kind':
            return self.builtin_variant('TypeKind', self.type_kind(t), pos)
        if name == 'bits' and isinstance(t, (T.IntT, T.FloatT)):
            return self.ct_to_v(t.bits, T.UNTYPED_INT, pos)
        if name == 'signed' and isinstance(t, (T.IntT, T.FloatT)):
            return self.ct_to_v(isinstance(t, T.FloatT) or t.signed, T.BOOL, pos)
        if name == 'mutable' and isinstance(t, (T.PtrT, T.ManyPtrT)):
            return self.ct_to_v(t.mut, T.BOOL, pos)
        if name == 'volatile' and isinstance(t, (T.PtrT, T.ManyPtrT)):
            return self.ct_to_v(t.volatile, T.BOOL, pos)
        if name == 'fields' and isinstance(t, (T.StructT, T.TupleT)):
            return self.ct_to_v(self.type_fields(t, pos), None, pos)
        if name == 'variants' and t is T.NORETURN:      # `Never` is the union without variants
            return self.ct_to_v((), None, pos)
        if name == 'variants' and isinstance(t, T.UnionT):
            return self.ct_to_v(tuple(
                MemberInfo('variant', v.name, v.type if v.has_payload else T.VOID, i, t, tag=v.tag)
                for i, v in enumerate(t.variants)), None, pos)
        if name == 'tag_type' and isinstance(t, T.UnionT):     # `()` for a C union: it has none
            return V(None, T.TYPE, ct=T.VOID if t.raw else self.union_tag_type(t))
        if name == 'decls':
            self.resolve_pending()
            names = self.attached_names(t, scope, start)
            # and the generic methods that exist for t (`i32.add`, from builtin.nox)
            # (not what lib/builtin.nox gives every type, like `T.is`: those are properties)
            names += [n for n in self.generic_methods if n not in names and not self.every_type_decl(n)
                      and self.find_generic_method(t, n, pos)]
            return self.ct_to_v(tuple(MemberInfo('decl', n, None, i, t, lookup=(scope, start))
                                      for i, n in enumerate(names)), None, pos)
        if name in ('has', 'supports'):
            return V(None, T.COMPTIME, ct=TypeMember(name, t, scope, start))
        if name == 'params' and isinstance(t, T.ProcT):
            return self.ct_to_v(tuple(t.params), None, pos)
        if name == 'return_type' and isinstance(t, T.ProcT):
            return V(None, T.TYPE, ct=t.ret)
        self.err(f"type '{t}' has no member '{name}'", pos, self.why_no_method(t, name, pos))

    def every_type_decl(self, name) -> bool:
        """A declaration lib/builtin.nox attaches to every type, unconditionally
        (`with T: type { T.is := ... }`)."""
        return any(gv.scope.module == self.builtin_path and self.is_bare_param(gv) and not gv.constraints
                   for gv in self.generic_methods.get(name, []))

    # ------------------------------------------------------------ introspection
    def type_fields(self, t, pos) -> tuple:
        """`T.fields`: the fields of a struct (or the elements of a tuple)."""
        if isinstance(t, T.TupleT):
            return tuple(MemberInfo('field', str(i), e, i, t) for i, e in enumerate(t.elems))
        return tuple(MemberInfo('field', f.name, f.type, i, t, has_default=f.default is not None)
                     for i, f in enumerate(t.fields))

    def member_info(self, info: MemberInfo, name, pos) -> V:
        """`.name`, `.value_type`, `.index`, `.has_default` / `.tag`, `.get` of a
        builtin.Field or builtin.Variant (its own `.type` is handled by `member`)."""
        if name == 'name':
            return self.made_str(info.name.encode())
        if name == 'value_type':
            if info.kind == 'decl':          # its type, found when asked (a method's procedure type)
                scope, start = info.lookup
                at = A.Name(pos, info.name)
                value = self.type_member(info.owner, info.name, pos, scope, start)
                return self.member(value, 'type', A.Member(pos, at, 'type'), scope)
            return V(None, T.TYPE, ct=info.type)
        if name == 'index':
            return self.ct_to_v(info.index, T.UNTYPED_INT, pos)
        if name == 'has_default' and info.kind == 'field':
            return self.ct_to_v(info.has_default, T.BOOL, pos)
        if name == 'default' and info.kind == 'field' and info.has_default:
            f = next(f for f in info.owner.fields if f.name == info.name)
            dnode, dscope = f.default
            dv = self.gen(dnode, dscope, f.type)
            return dv if self.fn is None else V(self.coerce(dv, f.type, pos), f.type)
        if name == 'tag' and info.kind == 'variant':
            return self.ct_to_v(info.tag, T.UNTYPED_INT, pos)
        if name == 'active' and info.kind == 'variant':
            return V(None, T.COMPTIME, ct=MemberGet(info, name))
        if name in ('get', 'set') and info.kind != 'decl':
            return V(None, T.COMPTIME, ct=MemberGet(info, name))
        rest = {'field': 'has_default, default, get and set', 'variant': 'tag, get and set',
                'decl': 'index'}[info.kind]
        self.err(f"'{self.ct_type_of(info)}' has no member '{name}' (it has name, value_type, {rest})", pos)

    def member_set(self, info: MemberInfo, node: A.Call, scope) -> V:
        """`info.set(p, v)`: sets the field of `p*` (or makes the variant the
        active one, holding `v`), `p` a `*mut` pointer."""
        if len(node.args) != 2:
            self.err("'set' takes a pointer to the value and the new member value: `f.set(x mut&, v)`", node.pos)
        p = self.gen(node.args[0], scope)
        if not (isinstance(p.type, T.PtrT) and not p.type.is_slice):
            self.err(f"'set' changes the value through a pointer: `f.set(x mut&, v)`, not '{p.type}'",
                     node.args[0].pos)
        if not p.type.mut:
            self.err(f"'set' needs a writable pointer ('*mut {p.type.elem}')", node.args[0].pos)
        if p.type.elem is not info.owner:
            self.err(f"this {info.kind} belongs to '{info.owner}', not '{p.type.elem}'", node.args[0].pos)
        name = info.index if isinstance(info.owner, T.TupleT) else info.name
        target = A.Member(node.pos, A.Deref(node.pos, node.args[0]), name, True)
        self.stmt_Assign(A.Assign(node.pos, '=', target, node.args[1]), scope)
        return V(None, T.VOID, ct=VOIDV)

    def member_get(self, info: MemberInfo, node: A.Call, scope) -> V:
        """`info.get(x)`: the field (or variant payload) of `x` that `info` describes."""
        if len(node.args) != 1:
            self.err("'get' takes the value to read the member of", node.pos)
        v = self.gen(node.args[0], scope)
        t = v.type.elem if isinstance(v.type, T.PtrT) and not v.type.is_slice else v.type
        if t is not info.owner:
            self.err(f"this {info.kind} belongs to '{info.owner}', not '{t}'", node.args[0].pos)
        name = info.index if isinstance(info.owner, T.TupleT) else info.name
        return self.member(v, name, node, scope, quoted=True)
    @staticmethod
    def type_kind(t: T.Type) -> str:
        """`T.kind`: the kind of a type as an enum literal name."""
        if isinstance(t, T.PtrT):
            return 'slice' if t.is_slice else 'pointer'
        return {'int': 'int', 'float': 'float', 'bool': 'bool', 'void': 'void', 'noreturn': 'union',
                'manyptr': 'many_pointer', 'array': 'array', 'opt': 'optional', 'struct': 'struct',
                'union': 'union', 'tuple': 'tuple', 'proc': 'proc', 'unsized': 'unsized',
                'vector': 'vector'}.get(t.kind, 'comptime')

    def type_supports(self, t: T.Type) -> set[str]:
        """`T.supports(.name)`: the operations (grammar/operators.json
        "supports") that values of type `t` accept. Nox has no operator
        overloading, so they follow from the kind of type."""
        if isinstance(t, T.IntT):
            ops = {'add', 'sub', 'mul', 'div', 'rem', 'bit_and', 'bit_or', 'bit_xor', 'bit_not',
                   'shl', 'shr', 'eq', 'order'}
            return ops | {'neg'} if t.signed else ops
        if isinstance(t, T.FloatT):
            return {'add', 'sub', 'mul', 'div', 'rem', 'neg', 'eq', 'order'}
        if t is T.BOOL:
            return {'and', 'or', 'not', 'eq'}
        if isinstance(t, T.ManyPtrT):
            return {'add', 'sub', 'eq', 'order'}     # pointer arithmetic
        if isinstance(t, T.PtrT) and not t.is_slice:
            return {'eq'}                            # arithmetic and ordering: many-item pointers only
        if isinstance(t, (T.OptT, T.StructT, T.UnionT, T.ArrayT, T.TupleT, T.ProcT)):
            return set() if self.has_slice(t) else {'eq'}
        return set()

    def type_has_field(self, t: T.Type, name: str) -> bool:
        """`T.has_field("x")`: a struct field, tuple element or union variant."""
        if isinstance(t, T.StructT):
            return t.field(name) is not None
        if isinstance(t, T.UnionT):
            return t.variant(name) is not None
        return False

    def type_has_decl(self, t: T.Type, name: str, scope=None, start=None) -> bool:
        """`T.has_decl("len")`: a declaration attached to the type (a method,
        constant or nested type), generic methods included."""
        found = self.attached_from(start, name) if start is not None else self.attached(t, name, scope)
        if found is not None:
            return True
        for gv in self.generic_methods.get(name, []):
            b = {}
            if self.unify(gv.owner, t, {n for n, _ in gv.params}, b, gv.scope):
                if not self.is_bare_param(gv) or self.constraints_hold(gv, b, None):
                    return True
        return False

    def find_method(self, t: T.Type, name, pos, scope=None):
        """Finds a method for receiver type t (or what it points to)."""
        cands = [t]
        if isinstance(t, T.PtrT) and not t.is_slice:
            cands.append(t.elem)
            if isinstance(t.elem, T.PtrT) and not t.elem.is_slice:
                cands.append(t.elem.elem)
        self.resolve_pending()
        for c in cands:
            sym = self.attached(c, name, scope)
            if sym is not None:
                v = self.sym_value(sym, pos, None)
                self.found = ('sym', sym)
                return v
            found = self.find_generic_method(c, name, pos)
            if found is not None:
                self.found = ('generic', self.last_generic)
                val, vt = found
                if isinstance(val, GenericVal):
                    return V(None, T.COMPTIME, ct=[val], extra=vt)
                return self.ct_to_v(val, vt, pos)
        return None

    def gen_Index(self, node: A.Index, scope, expected):
        """`x[i]`: array elements are values, slice/pointer elements are pointers. Bounds are checked."""
        if isinstance(node.index, A.Range):
            self.mark_written(node.target, scope, partial=True)   # slicing an array hands out its memory
        target = self.gen(node.target, scope)
        if target.is_ct and isinstance(target.ct, tuple) and target.code is None:
            # a compile-time list: T.fields[0], T.params[i] with i known at compile time
            try:
                i = self.gen_ct_value(node.index, scope, T.USIZE).ct
            except NotComptime:
                self.err('the index of a compile-time list must be known at compile time', node.index.pos,
                         ['a `for` over the list itself is unrolled: `for v: in T.variants { }`'])
            if not isinstance(i, int) or not 0 <= i < len(target.ct):
                self.err(f'index {i} out of bounds for a compile-time list of length {len(target.ct)}', node.pos)
            item = target.ct[i]
            return self.ct_to_v(item, self.ct_type_of(item), node.pos)
        if isinstance(node.index, A.Range):
            if isinstance(target.type, T.ArrayT) and target.lit is None:
                return self.sub_array(target, node.index, scope, node)
            return self.gen_slice(target, node.index, scope, node)
        if target.is_ct and isinstance(target.ct, T.Type) and target.code is None:
            self.err('cannot index a type', node.pos)
        idx = self.gen(node.index, scope, T.USIZE)
        if not is_integer(idx.type):
            self.err(f"index must be an integer, found '{idx.type}'", node.index.pos)
        if target.is_ct and isinstance(target.ct, ArrayVal) and idx.is_ct:
            # an element of an array known at compile time: known too
            items = target.ct.items
            if not 0 <= idx.ct < len(items):
                self.err(f'index {idx.ct} out of bounds for array of length {len(items)}', node.pos)
            if items[idx.ct] is None:
                self.err('value is not initialized at compile time', node.pos)
            return self.ct_item_v(items[idx.ct], target.ct.type.elem, node.pos)
        if target.is_ct and isinstance(target.ct, ArrayVal) and self.fn is None:
            raise NotComptime('index not known at compile time', node.index.pos)
        if target.lit == 'str' and idx.is_ct:
            b = target.ct
            if not 0 <= idx.ct < len(b):
                self.err(f'index {idx.ct} out of bounds for string of length {len(b)}', node.pos)
            return self.ct_to_v(b[idx.ct], T.U8, node.pos)
        if target.lit == 'str':           # a string constant, indexed at run time: its array
            at = T.array(len(target.ct), T.U8)
            target = V(self.coerce(target, at, node.pos), at, lval=True)
        self.need_rt(node.pos)
        t = target.type
        ic = self.coerce(idx, T.USIZE, node.pos)
        loc = self.loc(node.pos)
        if isinstance(t, T.VecT):
            return self.vec_index(target, idx, ic, node)
        if isinstance(t, T.ArrayT):
            if idx.is_ct and not 0 <= idx.ct < t.length:
                self.err(f'index {idx.ct} out of bounds for array of length {t.length}', node.pos)
            i = ic if idx.is_ct else self.check_index(ic, t.length, loc)
            if target.lit:
                code = self.coerce(target, self.default_type(target, node.pos), node.pos)
                return V(f'({code}).a[{i}]', t.elem)
            return V(f'({target.code}).a[{i}]', t.elem, lval=target.lval, mut=target.mut)
        if isinstance(t, T.UnsizedT):
            tmp = self.fn.tmp('s')
            return V(f'(*({{ __typeof__({target.code}) {tmp} = {target.code}; &{tmp}.ptr[{self.check_index(ic, tmp + '.len', loc)}]; }}))',
                     t.elem, lval=True, mut=target.mut)
        if isinstance(t, T.PtrT) and t.is_slice:
            tmp = self.fn.tmp('s')
            return V(f'({{ __typeof__({target.code}) {tmp} = {target.code}; &{tmp}.ptr[{self.check_index(ic, tmp + '.len', loc)}]; }})',
                     T.ptr(t.elem.elem, t.mut, volatile=t.volatile))
        if isinstance(t, T.PtrT) and isinstance(t.elem, T.ArrayT):
            n = t.elem.length
            i = ic if idx.is_ct and idx.ct < n else self.check_index(ic, n, loc)
            return V(f'(&(*{target.code}).a[{i}])', T.ptr(t.elem.elem, t.mut, volatile=t.volatile))
        if isinstance(t, T.ManyPtrT):
            self.audit('many-item pointer', node.pos, f"index into '{t}' (no length to check)")
            return V(f'(&({target.code})[{ic}])', T.ptr(t.elem, t.mut, volatile=t.volatile))
        if isinstance(t, T.TupleT) and idx.is_ct:
            return self.member(target, idx.ct, node, scope)
        self.err(f"cannot index a value of type '{t}'", node.pos)

    def slice_parts(self, target: V, pos):
        """Returns (ptr_code, len_code|None, elem, mut) for sliceable values."""
        t = target.type
        if target.lit == 'str':
            name = self.coerce(target, t, pos)
            return f'{name}.a', str(len(target.ct)), T.U8, False
        if isinstance(t, T.ArrayT):
            if not target.lval:
                self.err('cannot slice a temporary array; store it in a variable first', pos)
            return f'({target.code}).a', str(t.length), t.elem, target.mut
        if isinstance(t, T.PtrT) and t.is_slice:
            return None, None, t.elem.elem, t.mut
        if isinstance(t, T.UnsizedT) and target.lit == 'str':
            return f'({target.code}).a', str(len(target.ct)), T.U8, False
        if isinstance(t, T.UnsizedT):
            return None, None, t.elem, target.mut
        if isinstance(t, T.PtrT) and isinstance(t.elem, T.ArrayT):
            return f'(*{target.code}).a', str(t.elem.length), t.elem.elem, t.mut
        if isinstance(t, T.ManyPtrT):
            return target.code, None, t.elem, t.mut
        self.err(f"cannot slice a value of type '{t}'", pos)

    def sub_array(self, target: V, rng: A.Range, scope, node) -> V:
        """`arr[a..b]` on an array value: that part of the array itself (an
        lvalue). As a value it is a copy; `arr[a..b]&` points into the array.
        With bounds known at compile time it is a `[b - a]T`, otherwise a `[]T`,
        which only exists behind its address."""
        t = target.type
        lo = self.gen(rng.lo, scope, T.USIZE) if rng.lo is not None else self.ct_to_v(0, T.USIZE, node.pos)
        hi = self.gen(rng.hi, scope, T.USIZE) if rng.hi is not None else self.ct_to_v(t.length, T.USIZE, node.pos)
        if lo.is_ct and hi.is_ct:
            a, b = lo.ct, hi.ct + (1 if rng.inclusive else 0)
            if not 0 <= a <= b <= t.length:
                self.err(f'range {a}..{b} out of bounds for an array of length {t.length}', node.pos)
            if not target.lval:
                self.err('cannot take part of a temporary array; store it in a variable first', node.pos)
            self.need_rt(node.pos)
            sub = T.array(b - a, t.elem)
            self.complete(sub)
            return V(f'(*({self.ctype(sub)} *)&({target.code}).a[{a}])', sub, lval=True, mut=target.mut,
                     extra='subarray')
        s = self.gen_slice(target, rng, scope, node)
        return V(s.code, T.unsized(t.elem), lval=True, mut=target.mut, extra='subarray')

    def gen_slice(self, target: V, rng: A.Range, scope, node) -> V:
        """`x[a..b]`: a bounds-checked slice."""
        self.need_rt(node.pos)
        ptr, length, elem, mut = self.slice_parts(target, node.pos)
        if isinstance(target.type, T.ManyPtrT):
            self.audit('many-item pointer', node.pos, f"slice of '{target.type}' (its length is trusted)")
        st = T.slice_of(elem, mut)
        self.complete(st)
        tmp = self.fn.tmp('sl')
        lo = self.coerce(self.gen(rng.lo, scope, T.USIZE), T.USIZE, rng.lo.pos) if rng.lo else '0'
        lines = []
        if ptr is None:
            lines.append(f'__typeof__({target.code}) {tmp} = {target.code};')
            ptr, length = f'{tmp}.ptr', f'{tmp}.len'
        if rng.hi is not None:
            hi = self.coerce(self.gen(rng.hi, scope, T.USIZE), T.USIZE, rng.hi.pos)
            if rng.inclusive:
                hi = f'({hi} + 1)'
        else:
            if length is None:
                self.err('slicing a many-item pointer needs an end index', node.pos)
            hi = length
        lines.append(f'size_t {tmp}_lo = {lo}, {tmp}_hi = {hi};')
        if length is not None and self.safe:
            lines.append(f'nox_check_slice({tmp}_lo, {tmp}_hi, {length}, {self.loc(node.pos)});')
        elif self.safe:
            lines.append(f'if ({tmp}_lo > {tmp}_hi) {self.fail("slice start is after its end", node.pos)};')
        return V(self.stmt_expr(lines, f'({self.ctype(st)}){{ {ptr} + {tmp}_lo, {tmp}_hi - {tmp}_lo }}'), st)

    def gen_ManyPtrOf(self, node: A.ManyPtrOf, scope, expected):
        """`x[&]` / `x[mut&]`: many-item pointer to the data of an array or slice."""
        target = self.gen(node.target, scope)
        self.need_rt(node.pos)
        ptr, length, elem, mut = self.slice_parts(target, node.pos)
        if node.mut and not mut:
            self.err('cannot take a mutable pointer to immutable data', node.pos)
        if ptr is None:
            ptr = f'({target.code}).ptr'
        return V(f'({ptr})', T.manyptr(elem, node.mut))

    def gen_Choice(self, node: A.Choice, scope, expected):
        """`x*(...)` / `x*-y`: a dereference when `x` is a pointer, else a multiplication."""
        probe = node.probe
        v = self.gen(probe.inner, scope)
        saved = getattr(probe, 'v', None)
        probe.v = v
        try:
            form = node.deref if isinstance(v.type, T.PtrT) else node.mul
            return self.gen(form, scope, expected)
        finally:
            probe.v = saved

    def gen_Probe(self, node: A.Probe, scope, expected):
        v = getattr(node, 'v', None)
        return v if v is not None else self.gen(node.inner, scope, expected)

    def gen_Deref(self, node: A.Deref, scope, expected):
        """`p*`: the pointed-to value (a slice gives its unsized array)."""
        v = self.gen(node.target, scope)
        t = v.type
        if (self.fn is None and isinstance(node.target, A.Index) and v.is_ct and t is T.U8
                and not isinstance(node.target.index, A.Range)):
            # `text[i]*` run by the compiler: `*str` and `str` are both the
            # string's bytes at compile time, so `text[i]` is already the byte
            return v
        if isinstance(t, T.PtrT):
            if t.is_slice and t.elem.elem is T.U8 and v.is_ct and isinstance(v.ct, bytes) and not t.mut:
                return self.str_v(v.ct)          # a string known at compile time (`T.name*`)
            self.need_rt(node.pos)
            if t.is_slice:
                return V(v.code, t.elem, lval=True, mut=t.mut)
            if isinstance(t.elem, T.ProcT):
                return V(v.code, t.elem)
            if t.volatile:                      # every read and write through it happens
                return V(f'(*(volatile {self.ctype(t.elem)} *)({v.code}))', t.elem, lval=True, mut=t.mut)
            if t.elem is T.VOID:                # `*()`: nothing to read
                if v.code:
                    self.fn.emit(f'(void)({v.code});')
                return V('((void)0)', T.VOID, lval=True, mut=t.mut)
            if T.is_zero_ptr(t):                 # nothing to read: any address will do
                if v.code:
                    self.fn.emit(f'(void)({v.code});')
                return V(f'(*({self.ctype(t.elem)} *)(void *)nox_zst)', t.elem, lval=True, mut=t.mut)
            return V(f'(*{v.code})', t.elem, lval=True, mut=t.mut)
        if isinstance(t, T.OptT):
            self.err(f"cannot dereference an optional '{t}'; unwrap it with `?` first", node.pos)
        if isinstance(t, T.ManyPtrT):
            self.err('cannot dereference a many-item pointer; index it first', node.pos)
        self.err(f"cannot dereference a value of type '{t}'", node.pos)

    def gen_AddrOf(self, node: A.AddrOf, scope, expected):
        """`x&` / `x mut&`: address of a value (temporaries and literals are materialized first)."""
        target_node = node.target
        exp_elem = None
        if isinstance(expected, T.PtrT):
            exp_elem = expected.elem
        elif isinstance(expected, T.OptT) and isinstance(expected.elem, T.PtrT):
            exp_elem = expected.elem.elem
        if isinstance(target_node, A.ArrayLit):
            et = exp_elem.elem if isinstance(exp_elem, (T.UnsizedT, T.ArrayT)) else None
            v = self.gen(target_node, scope, T.array(len(target_node.elems), et) if et else None)
            if isinstance(v.ct, ArrayVal) and self.fn is None:
                raise NotComptime("an array literal's address", node.pos)
            at = self.array_lit_type(v, et, node.pos)
            tmp = self.hoist(at, self.coerce(v, at, node.pos), node.pos)
            return V(f'(&{tmp})', T.ptr(at, node.mut))
        if node.mut:
            self.mark_written(target_node, scope, partial=True)   # `x mut&` hands out memory to fill
        if isinstance(target_node, A.Name):
            sym = self.find_sym(target_node.name, scope)
            if sym is not None and sym.kind == 'lazy':
                self.resolve_sym(sym, node.pos)
            if sym is not None and sym.kind == 'const' and isinstance(sym.value, bytes) and node.mut:
                self.err(f"cannot take a mutable pointer to '{target_node.name}': it is a string value, "
                         f"a constant like a literal", node.pos,
                         [f"for bytes to change, declare an array: `{target_node.name}: [{len(sym.value)}]u8 = ...;`"])
            if sym is not None and sym.kind == 'const' and isinstance(sym.value, (StructVal, ArrayVal)):
                # a constant struct (`table := VTable{ }`): its address is a global's
                if node.mut:
                    if self.fn is None and getattr(self, 'ct_probe', 0):
                        raise NotComptime("a local's mutable address", node.pos)   # runs at run time
                    self.err('cannot take a mutable pointer to a constant', node.pos)
                return self.constant_address(sym, node.pos)
        if self.fn is None and isinstance(target_node, A.Name):    # a global's address: a C constant
            if sym is not None and sym.kind == 'var' and sym.func is None:
                if node.mut and not sym.mut:
                    self.err('cannot take a mutable pointer to an immutable value', node.pos)
                pt = T.ptr(sym.type, node.mut)
                addr = self.global_addr(sym)
                return V(addr, pt, ct=GlobalAddr(addr, pt))
        v = self.gen(target_node, scope, exp_elem)
        if v.type is T.VOID and v.lval and v.code == '((void)0)':
            # the address of a `()` field: nothing is stored there, any valid address will do
            mut = node.mut
            if mut and not v.mut:
                self.err('cannot take a mutable address of an immutable value', node.pos)
            return V('((nox_zptr){ })', T.ptr(T.VOID, mut))
        if v.lit == 'proc':
            if not isinstance(exp_elem, T.ProcT):
                self.err('cannot infer the parameter types of this procedure', node.pos)
            v = V(None, T.COMPTIME, ct=self.type_proc_lit(v.ct, exp_elem, node.pos))
        if v.is_ct and isinstance(v.ct, ProcVal) and v.code is None:
            pv = v.ct
            if pv.extern_type is not None:
                inst = pv.instances[()]
            else:
                inst = self.instance(pv, (), node.pos)
            if inst.envs:
                self.err(f"'{pv.name}' uses local variables of a procedure, so it has no address: "
                         'it can only be called, or passed to a procedure parameter', node.pos,
                         ["a closure doesn't outlive the call it is passed to, and a pointer could"])
            cname = inst.cname if inst.extern else self.callable_cname(inst)   # a thunk if it takes pointers
            self.stack_taken(cname, inst.ptype, pv.name if inst.extern else None)
            if self.fn is None:                  # a procedure's address: a C constant too
                pt = T.ptr(inst.ptype)
                return V(cname, pt, ct=GlobalAddr(cname, pt))
            return V(cname, T.ptr(inst.ptype))
        if v.is_ct and isinstance(v.ct, list) and v.ct and isinstance(v.ct[0], GenericVal):
            if not isinstance(exp_elem, T.ProcT):
                self.err('a generic procedure has no single address; give the pointer a type, '
                         '`f: *proc(i32) -> i32 = g&`', node.pos)
            return V(self.generic_proc_pointer(v.ct, exp_elem, node.pos), T.ptr(exp_elem))
        if v.lit == 'str':                   # `"hi"&`: a *str (`"hi" mut&`: to a writable copy)
            if self.fn is None and not node.mut:
                return self.name_v(v.ct)      # at compile time, the *str is its bytes
            self.need_rt(node.pos)
            n = len(v.ct)
            arr = self.string_lit(v.ct)
            if node.mut:
                arr = self.hoist(T.array(n, T.U8), arr, node.pos)
            st = T.slice_of(T.U8, node.mut)
            self.complete(st)
            return V(f'(({self.ctype(st)}){{ {arr}.a, {n} }})', st)
        self.need_rt(node.pos)
        if v.extra == 'subarray' and isinstance(v.type, T.ArrayT):    # `arr[a..b]&`: a slice
            if node.mut and not v.mut:
                self.err('cannot take a mutable pointer to an immutable value', node.pos)
            st = T.slice_of(v.type.elem, node.mut)
            self.complete(st)
            return V(f'(({self.ctype(st)}){{ ({v.code}).a, {v.type.length} }})', st)
        if isinstance(v.type, T.UnsizedT):
            if node.mut and not v.mut:
                self.err('cannot take a mutable pointer to immutable data', node.pos)
            return V(v.code, T.ptr(v.type, node.mut))
        if isinstance(v.type, (T.StructT, T.TupleT)) and not v.type.is_comptime_only \
                and T.is_zero_ptr(T.ptr(v.type, node.mut)):
            # a zero-sized value: its pointer has no bits either (Zig's rule), so
            # it never dangles (it may leave a procedure)
            if node.mut and v.lval and not v.mut:
                self.err('cannot take a mutable pointer to an immutable value', node.pos)
            pt = T.ptr(v.type, node.mut)
            code = '((nox_zptr){ })' if v.lval or v.code is None else f'((void)({v.code}), (nox_zptr){{ }})'
            return V(code, pt)
        if v.lit in ('anon', 'tuple', 'array') or v.type in (T.UNTYPED_INT, T.UNTYPED_FLOAT):
            t = exp_elem if exp_elem is not None and not isinstance(exp_elem, T.UnsizedT) else self.default_type(v, node.pos)
            tmp = self.hoist(t, self.coerce(v, t, node.pos), node.pos)
            return V(f'(&{tmp})', T.ptr(t, node.mut))
        if v.type.is_comptime_only:
            self.err(f'cannot take the address of {self.describe_v(v)}', node.pos)
        if not v.lval:
            tmp = self.hoist(v.type, v.code, node.pos)
            return V(f'(&{tmp})', T.ptr(v.type, node.mut))
        if node.mut and not v.mut:
            self.err('cannot take a mutable pointer to an immutable value', node.pos,
                     ['locals and parameters are mutable; globals need `static`, pointers need `*mut`'])
        align = self.declared_align(target_node, scope)
        if align and align <= self.alignof(v.type, node.pos):
            align = 0
        return V(f'(&{v.code})', T.ptr(v.type, node.mut, align or 0))

    def declared_align(self, node, scope) -> int | None:
        """`align(N)` of what `node` names: a variable, a static, or a field
        of one (`s.f`), so that its address is a `*align(N) T`."""
        if isinstance(node, A.Name):
            sym = scope.find(node.name)
            return sym.align if sym is not None else None
        if isinstance(node, A.Member) and isinstance(node.target, A.Name):
            sym = scope.find(node.target.name)
            st = getattr(sym, 'type', None)
            if isinstance(st, T.StructT):
                f = st.field(node.name)
                return f.align if f is not None else None
        return None

    def fallible(self, node, scope, by_ref=False):
        """Analyses a fallible expression used by `?`, `orelse`, `=>` and `try`.

        Returns (setup_lines, cond_code, value_code, value_type, kind)."""
        self.need_rt(node.pos)
        if isinstance(node, A.AddrOf) and node.mut:
            return self.fallible(node.target, scope, True)
        if isinstance(node, A.Unwrap):
            v = self.gen(node.target, scope)
            return self.fallible_value(v, node, by_ref, 'opt')
        if isinstance(node, A.Member) and not isinstance(node.name, int):
            v = self.gen(node.target, scope)
            t = v.type
            base = v
            if isinstance(t, T.PtrT) and isinstance(t.elem, T.UnionT):
                base = V(f'(*{v.code})', t.elem, lval=True, mut=t.mut)
                t = t.elem
            if isinstance(t, T.UnionT) and not t.raw and t.variant(node.name) is not None:
                var = t.variant(node.name)
                tmp = self.fn.tmp('u')
                fname = self.field_cname(var.name)
                if by_ref:
                    if not base.lval:
                        self.err('cannot take a pointer into a temporary union', node.pos)
                    if not base.mut:
                        self.err('cannot take a mutable pointer into an immutable union', node.pos)
                    setup = [f'__typeof__({base.code}) *{tmp} = &({base.code});']
                    val = f'(&{self.union_payload(t, var, f"(*{tmp})")})' if var.has_payload else ''
                    return setup, f'({self.union_tag(t, f"(*{tmp})")} == {var.tag})', val, T.ptr(var.type, True), 'union'
                setup = [f'__typeof__({base.code}) {tmp} = {base.code};']
                val = self.union_payload(t, var, tmp) if var.has_payload else ''
                return setup, f'({self.union_tag(t, tmp)} == {var.tag})', val, var.type, 'union'
            mv = self.member(v, node.name, node, scope)
            return self.fallible_value(mv, node, by_ref, 'value')
        if isinstance(node, A.Index) and not isinstance(node.index, A.Range):
            target = self.gen(node.target, scope)
            idx = self.gen(node.index, scope, T.USIZE)
            t = target.type
            tmp = self.fn.tmp('ix')
            ic = self.coerce(idx, T.USIZE, node.pos)
            if isinstance(t, T.PtrT) and t.is_slice:
                setup = [f'__typeof__({target.code}) {tmp} = {target.code};', f'size_t {tmp}_i = {ic};']
                return setup, f'({tmp}_i < {tmp}.len)', f'(&{tmp}.ptr[{tmp}_i])', T.ptr(t.elem.elem, t.mut), 'index'
            if isinstance(t, T.ArrayT):
                setup = [f'size_t {tmp}_i = {ic};']
                return setup, f'({tmp}_i < {t.length})', f'({target.code}).a[{tmp}_i]', t.elem, 'index'
        v = self.gen(node, scope)
        return self.fallible_value(v, node, by_ref, 'value')

    def fallible_value(self, v: V, node, by_ref, kind):
        """Fallible protocol for an optional or Result value: (setup, condition, value, type, kind)."""
        t = v.type
        tmp = self.fn.tmp('o')
        if isinstance(t, T.OptT):
            if by_ref:
                if not v.lval:
                    self.err('cannot take a pointer into a temporary optional', node.pos)
                if t.is_ptr_like:
                    setup = [f'__typeof__({v.code}) *{tmp} = &({v.code});']
                    return setup, f'(*{tmp} != NULL)', tmp, T.ptr(t.elem, v.mut), 'opt'
                setup = [f'__typeof__({v.code}) *{tmp} = &({v.code});']
                return setup, self.opt_has(t, f'(*{tmp})'), f'(&{self.opt_val(t, f"(*{tmp})")})', T.ptr(t.elem, v.mut), 'opt'
            setup = [f'__typeof__({v.code}) {tmp} = {v.code};']
            # 'bare': a whole optional, not `x?` (`orelse` wants the `?`)
            k = 'bare' if kind == 'value' else 'opt'
            if t.is_ptr_like:
                return setup, f'({tmp} != NULL)', tmp, t.elem, k
            return setup, self.opt_has(t, tmp), self.opt_val(t, tmp), t.elem, k
        if isinstance(t, T.UnionT) and t.variant('ok') is not None and kind != 'opt':
            var = t.variant('ok')
            setup = [f'__typeof__({v.code}) {tmp} = {v.code};']
            val = self.union_payload(t, var, tmp) if var.has_payload else ''
            return setup, f'({self.union_tag(t, tmp)} == {var.tag})', val, var.type, 'bare'
        if kind == 'opt':
            self.err(f"'?' expects an optional, found '{t}'", node.pos)
        self.err(f"expected an optional or a union variant, found '{t}'", node.pos)

    def ct_fallible(self, node, scope):
        """A fallible expression (`x?`, `u.variant`, `r.ok`) at compile time:
        (whether it gives a value, the value, its type). NotComptime when it
        isn't known."""
        if isinstance(node, A.Unwrap):
            v = self.gen_ct_value(node.target, scope)
            if v.ct is NULLV:
                return False, None, v.type.elem if isinstance(v.type, T.OptT) else v.type
            if not isinstance(v.type, T.OptT):
                self.err(f"'?' expects an optional, found '{v.type}'", node.pos)
            return True, v.ct, v.type.elem
        if isinstance(node, A.Member) and not isinstance(node.name, int):
            v = self.gen_ct_value(node.target, scope)
            if isinstance(v.ct, UnionVal) and v.ct.type.variant(node.name) is not None:
                var = v.ct.type.variant(node.name)
                if v.ct.variant != node.name:
                    return False, None, var.type
                return True, v.ct.payload if var.has_payload else VOIDV, var.type
        raise NotComptime('this expression is not known at compile time', node.pos)

    def gen_Unwrap(self, node: A.Unwrap, scope, expected):
        """`x?`: the payload of an optional; panics on null."""
        if self.fn is None:
            ok, val, vt = self.ct_fallible(node, scope)
            if not ok:
                self.err('attempt to unwrap null (at compile time)', node.pos)
            return self.ct_to_v(val, vt, node.pos)
        v = self.gen(node.target, scope)
        if not isinstance(v.type, T.OptT):
            self.err(f"'?' expects an optional, found '{v.type}'", node.pos)
        self.need_rt(node.pos)
        setup, cond, val, vt, _ = self.fallible_value(v, node, False, 'opt')
        lines = setup + [f'if (!{cond}) {self.fail("attempt to unwrap null", node.pos)};']
        return V(self.stmt_expr(lines, val), vt)

    def gen_OrElse(self, node: A.OrElse, scope, expected):
        """`x orelse y`: the payload of a fallible expression or `y` (which may be return/break/continue/panic)."""
        if self.fn is None:
            ok, val, vt = self.ct_fallible(node.value, scope)
            if ok:
                return self.ct_to_v(val, vt, node.pos)
            d = node.default
            if isinstance(d, (A.Return, A.Break, A.Continue)):
                self.ct_stmt(d, scope)          # unwinds the interpreted procedure or loop
            return self.gen_ct_value(d, scope, expected if expected is not None else vt)
        setup, cond, val, vt, kind = self.fallible(node.value, scope)
        if kind == 'bare':
            self.whole_fallible(node.value, scope, 'orelse')
        d = node.default
        if isinstance(d, (A.Return, A.Break, A.Continue)) or \
                (isinstance(d, A.Call) and self.is_noreturn_call(d, scope)):
            saved = self.capture()
            flow = self.flow_state()          # the fallback runs only sometimes: code after it is live
            self.stmt(d if not isinstance(d, A.Call) else A.ExprStmt(d.pos, d), scope)
            self.flow_set(flow)
            lines = self.release(saved)
            body = setup + [f'if (!{cond}) {{'] + lines + ['}']
            if vt is T.VOID:
                return V(self.stmt_expr(body, None), T.VOID)
            return V(self.stmt_expr(body, val), vt)
        rt = expected if expected is not None and not expected.is_comptime_only else vt
        dv = self.gen(d, scope, rt)
        if vt is T.VOID:
            self.err("'orelse' on a variant without payload has no value", node.pos)
        if expected is None and dv.type is T.NULL:
            rt = T.opt(vt)
        elif (expected is None or expected.is_comptime_only) and dv.lit is None \
                and self.settle(dv.type) not in (vt, T.NORETURN):
            rt = self.peer_type([V(val, vt), dv], d.pos)      # the common type, as `a if c else b`
        left = self.coerce(V(val, vt), rt, node.pos)
        right = self.coerce(dv, rt, d.pos)
        return V(self.stmt_expr(setup, f'{cond} ? {left} : {right}'), rt)

    def whole_fallible(self, node, scope, op: str):
        """The error for `orelse` or `=>` after a whole optional or Result:
        both apply to an expression that may fail to give a value (`x?`,
        `u.variant`, `r.ok`, `a[i]`), never to the optional or Result itself."""
        whole = self.gen(node, scope).type
        text = self.source_text(node).split(f' {op}')[0].strip()
        if text.endswith(' mut&'):
            text = text[:-5]
        if isinstance(whole, T.OptT):
            self.err(f"'{op}' needs an expression that may fail to give a value; "
                     "unwrap the optional with `?`", node.pos, [f"write `{text}? {op} ...`"])
        self.err(f"'{op}' needs an expression that may fail to give a value; "
                 "read the success value with `.ok`", node.pos, [f"write `{text}.ok {op} ...`"])

    def is_noreturn_call(self, node: A.Call, scope) -> bool:
        try:
            f = self.gen_ct_value(node.func, scope)
        except (NotComptime, CompileError):
            return False
        return isinstance(f.ct, Intrinsic) and f.ct.name in ('trap', 'unreachable')

    def gen_Try(self, node: A.Try, scope, expected):
        """`try x`: the `ok` payload, or return the failure from the current procedure (running defers)."""
        if self.fn is None and self.ct_rets:     # in a procedure run by the compiler
            v = self.gen_ct_value(node.value, scope)
            if not isinstance(v.ct, UnionVal) or v.ct.type.variant('ok') is None:
                self.err(f"'try' expects a Result (a union with an 'ok' variant), found '{v.type}'", node.pos)
            if v.ct.variant == 'ok':
                ok = v.ct.type.variant('ok')
                return self.ct_to_v(v.ct.payload if ok.has_payload else VOIDV, ok.type, node.pos)
            ret = self.ct_rets[-1]
            if isinstance(ret, T.UnionT):
                forwarded = self.ct_forward(v.ct, ret)
                if forwarded is None:
                    self.err(f"'try' cannot forward variant '{v.ct.variant}' of '{v.type}' into '{ret}'", node.pos)
                raise CTReturn(forwarded)
            raise CTReturn(v.ct)
        self.need_rt(node.pos, "'try'")
        self.try_operand = True             # its error goes on: the call keeps its trace
        try:
            v = self.gen(node.value, scope)
        finally:
            self.try_operand = False
        t = v.type
        fn = self.fn
        rt = fn.ret
        tmp = fn.tmp('tr')
        setup = [f'__typeof__({v.code}) {tmp} = {v.code};']
        saved = self.capture()
        if isinstance(t, T.OptT):
            # `try` passes errors on; an absent value isn't an error (Zig's rule)
            self.release(saved)
            self.err(f"'try' expects a Result, found the optional '{t}'", node.pos,
                     ['to pass the absence on, write `x? orelse return null`'])
        if not (isinstance(t, T.UnionT) and t.variant('ok') is not None):
            self.release(saved)
            self.err(f"'try' expects a Result (a union with an 'ok' variant), found '{t}'", node.pos)
        ok = t.variant('ok')
        if self.error_traces:
            self.fn.emit(f'nox_trace_push({self.loc(node.pos)});')
        if rt is t:
            self.emit_return_code(tmp, scope, node.pos)
        elif isinstance(rt, T.UnionT) and not rt.raw:
            self.complete(rt)
            self.fn.emit(f'switch ({self.union_tag(t, tmp)}) {{')
            for var in t.variants:
                if var.name == 'ok':
                    continue
                target = rt.variant(var.name)
                if target is None:
                    self.err(f"'try' cannot forward variant '{var.name}' of '{t}': '{rt}' has no such variant", node.pos)
                if var.has_payload:
                    payload = V(self.union_payload(t, var, tmp), var.type)
                    inner = self.convert_error(payload, target.type, node.pos)
                    code = self.make_union(rt, target, inner)
                else:
                    code = self.make_union(rt, target)
                self.fn.emit(f'case {var.tag}: {{')
                self.emit_return_code(code, scope, node.pos)
                self.fn.emit('}')
            self.fn.emit('default: break;')
            self.fn.emit('}')
        else:
            self.release(saved)
            self.err(f"'try' needs the procedure to return a Result, it returns '{rt}'", node.pos)
        lines = self.release(saved)
        val = self.union_payload(t, ok, tmp) if ok.has_payload else None
        body = setup + [f'if ({self.union_tag(t, tmp)} != {ok.tag}) {{'] + lines + ['}']
        if val is None:
            return V(self.stmt_expr(body, None), T.VOID)
        return V(self.stmt_expr(body, val), ok.type)

    def convert_error(self, v: V, t: T.Type, pos) -> str:
        """An error forwarded by `try` into the procedure's error type. Like
        Rust's `From`: an error union with a variant holding the source error
        wraps it (`AllocError` into `ParseError.alloc`)."""
        if isinstance(t, T.UnionT) and not t.raw and v.type is not t:
            wraps = [x for x in t.variants if x.has_payload and x.type is v.type]
            if len(wraps) == 1:
                return self.make_union(t, wraps[0], v.code)
            s = v.type
            if isinstance(s, T.UnionT) and not s.raw:
                # variant by variant, by name: `ReadAllocError { read, alloc }`
                # into `Error { ..., read, alloc, ... }`
                pairs = [(x, t.variant(x.name)) for x in s.variants]
                if all(y is not None and y.has_payload == x.has_payload and (not x.has_payload or y.type is x.type)
                       for x, y in pairs):
                    src, res = self.fn.tmp('ev'), self.fn.tmp('er')
                    lines = [f'{self.ctype(s)} {src} = {v.code};', f'{self.ctype(t)} {res};', f'switch ({self.union_tag(s, src)}) {{']
                    for x, y in pairs:
                        inner = self.union_payload(s, x, src) if x.has_payload else None
                        lines.append(f'case {x.tag}: {res} = {self.make_union(t, y, inner)}; break;')
                    lines += ['default: __builtin_unreachable();', '}']
                    return self.stmt_expr(lines, res)
            # deeper: into the one variant whose own union takes the error
            # (`ParseIntError` into `ConfigError.std`, as `Error.parse_int`)
            deep = [x for x in t.variants if x.has_payload and self.error_converts(v.type, x.type)]
            if len(deep) == 1:
                return self.make_union(t, deep[0], self.convert_error(v, deep[0].type, pos))
            if len(deep) > 1:
                self.err(f"'try' can't choose where '{v.type}' goes in '{t}': "
                         + ' and '.join(f"'.{x.name}'" for x in deep) + ' both take it', pos)
        return self.coerce(v, t, pos)

    def error_converts(self, s, t, depth: int = 0) -> bool:
        """Whether `try` can put an error of type `s` into the error union
        `t`, by the rules of `convert_error`."""
        if not isinstance(t, T.UnionT) or t.raw or depth > 8:
            return False
        if s is t or any(x.has_payload and x.type is s for x in t.variants):
            return True
        if isinstance(s, T.UnionT) and not s.raw:
            pairs = [(x, t.variant(x.name)) for x in s.variants]
            if all(y is not None and y.has_payload == x.has_payload and (not x.has_payload or y.type is x.type)
                   for x, y in pairs):
                return True
        return sum(1 for x in t.variants if x.has_payload and self.error_converts(s, x.type, depth + 1)) == 1

    def gen_Bind(self, node: A.Bind, scope, expected):
        """A bind outside a condition: evaluates to whether it matched."""
        self.need_rt(node.pos)
        setup, cond, val, vt, kind = self.fallible(node.value, scope)
        if kind == 'bare':
            self.whole_fallible(node.value, scope, '=>')
        cap = node.capture
        lines = list(setup)
        if isinstance(cap, A.Name) and cap.name != '_':
            sym = self.lookup(cap.name, scope, cap.pos)
            target = self.sym_value(sym, cap.pos, scope)
            if not target.mut:
                self.err(f"cannot assign to '{cap.name}'", cap.pos)
            lines.append(f'if ({cond}) {target.code} = {self.coerce(V(val, vt), target.type, cap.pos)};')
        elif isinstance(cap, A.Decl):
            self.err('a binding with `name:` is only valid in an `if`/`while` condition, '
                     'alone or as a term of an `and` chain', node.pos)
        return V(self.stmt_expr(lines, cond), T.BOOL)
