"""Compile-time evaluation and generics.

* evaluating expressions at compile time (`gen_ct_value`, `ct`, `eval_type`);
* interpreting calls to procedures that return types (`ct_call`, `ct_exec`);
* generic parameters: matching type patterns (`unify`) and instantiating
  `with T: type { ... }` declarations;
* monomorphized procedure instances (`instance`).
"""
from __future__ import annotations

import os

import math
from .context import CTJump, CTReturn, Inst, ModuleVal
from .ctypes import sanitize
from ..errors import CompileError
from ..sema import floats
from ..sema import types as T
from ..sema.values import (NULLV, StructVal, ArrayVal, GlobalAddr, VOIDV, EnumVal, GenericVal, MemberInfo, NamespaceVal, NotComptime, ProcVal, Scope, Sym,
                           UnionVal, V)
from ..syntax import ast as A


class ComptimeMixin:
    def gen_ct_value(self, node, scope, expected=None, name_hint=None) -> V:
        """Evaluates `node` at compile time, returning a V with .ct set."""
        saved, saved_folding, saved_outer = self.fn, self.folding, self.outer_fn
        if saved is not None:
            self.folding = True        # constant-folding inside runtime code (not "at compile time")
            self.outer_fn = saved      # where a procedure literal's closure is made
        self.fn = None
        self.ct_depth += 1
        if self.ct_depth > 200:
            self.err('compile-time evaluation is too deeply nested (infinite recursion?)', node.pos)
        try:
            v = self.gen(node, scope, expected)
        finally:
            self.fn, self.folding, self.outer_fn = saved, saved_folding, saved_outer
            self.ct_depth -= 1
        if not v.is_ct:
            raise NotComptime(pos=node.pos)
        return v

    def ct(self, node, scope, expected=None):
        try:
            return self.gen_ct_value(node, scope, expected).ct
        except NotComptime as e:
            if getattr(self, 'ct_probe', 0):       # trying a call at compile time: it runs at run time instead
                raise
            self.err(f'{e.msg}', e.pos or node.pos)

    def eval_type(self, node, scope) -> T.Type:
        """Evaluates a type expression at compile time."""
        if node is None:
            return T.VOID
        val = self.ct(node, scope, T.TYPE)
        t = self.as_type(val, node.pos)
        return t

    def as_type(self, val, pos) -> T.Type:
        """Interprets a compile-time value as a type (`()` and tuples of types included)."""
        if isinstance(val, T.Type):
            return val
        if val is VOIDV:
            return T.VOID
        if isinstance(val, tuple) and all(isinstance(x, T.Type) for x in val):
            return T.tuple_of(val)
        if isinstance(val, NamespaceVal):
            return val.type
        self.err(f'expected a type, found {self.describe_value(val)}', pos)

    def describe_value(self, val) -> str:
        """Human readable description of a compile-time value for error messages."""
        if isinstance(val, ProcVal):
            return f"procedure '{val.name}'"
        if isinstance(val, list) and val and isinstance(val[0], GenericVal):
            return f"generic '{val[0].name}'"
        if isinstance(val, ModuleVal):
            return f"module '{val.name}'"
        if isinstance(val, NamespaceVal):
            return f"namespace '{val.name}'" if val.name != 'namespace' else 'a namespace'
        if isinstance(val, bool):
            return f"'{str(val).lower()}'"
        if isinstance(val, int):
            return f"the number {val}"
        if floats.is_float(val):
            return f"the number {floats.show(val)}"
        return f"'{val}'"

    def ct_convert_number(self, val, t, pos):
        if isinstance(t, T.IntT):
            if floats.is_float(val):
                if isinstance(val, float) or val.denominator != 1:
                    self.err(f'{floats.show(val)} cannot be represented by {t} without loss', pos)
                val = int(val)
            if not t.min <= val <= t.max:
                self.err(f"value {val} does not fit in '{t}' ({t.min}..{t.max})", pos)
            return val
        if isinstance(t, T.FloatT):
            r = floats.round_for(val, t)
            if isinstance(r, float) and math.isinf(r) and not (isinstance(val, float) and math.isinf(val)):
                self.err(f"{floats.show(val) if floats.is_float(val) else val} is too large for '{t}' "
                         f"(its largest finite value is just below 2**{t.max_exp})", pos)
            return r
        return val

    def is_type_param(self, p: A.Param, scope: Scope) -> bool:
        if p.type is None:
            return False
        if isinstance(p.type, A.ComplType):
            return True
        try:
            t = self.ct(p.type, scope)
        except CompileError:
            return False
        # `type`, `int`, `str`, ...: values that only exist at compile time
        return isinstance(t, T.Type) and t.is_comptime_only

    def ct_call(self, pv: ProcVal, args: list, pos):
        """Interprets a call to a procedure at compile time (type functions)."""
        my_trail, self.arg_trail = self.arg_trail, None       # `require(ok)`: why `ok` is false
        parent = self.trail_parent if self.trail_on else None
        key = tuple(self.hashable(a) for a in args)
        if key in pv.ct_cache:
            cached = pv.ct_cache[key]
            if parent is None or cached is not False:
                return cached
            if key in pv.ct_trails:            # a false result's reasons, already known
                parent.append((self.call_text(pv, args), pv.ct_trails[key]))
                return cached
        sc = Scope(pv.scope, 'ct')
        sc.func = None
        sc.self_type = pv.self_type
        params = pv.node.params
        for i, p in enumerate(params):
            if i < len(args):
                val = args[i]
            elif p.default is not None:
                saved, self.call_site = self.call_site, pos
                try:
                    val = self.ct(p.default, sc)
                finally:
                    self.call_site = saved
            else:
                self.err(f"missing argument '{p.name}' in call to '{pv.name}'", pos)
            if p.name:
                sc.define(Sym('const', p.name, value=val, type=self.ct_type_of(val)))
        if len(args) > len(params):
            self.err(f"too many arguments to '{pv.name}' (expected {len(params)})", pos)
        result = VOIDV
        ret = None
        if pv.node.ret is not None and not getattr(pv.node, 'ret_inferred', False):
            try:
                ret = self.eval_type(pv.node.ret, sc)
            except (CompileError, NotComptime):
                ret = None
        self.ct_rets.append(ret)
        children = [] if parent is not None else None
        saved_trail = self.trail_parent, self.trail_on
        self.trail_parent, self.trail_on = children, False     # inside: only in `return`
        self.ct_depth += 1
        if self.ct_depth > 200:
            self.err('compile-time evaluation is too deeply nested (infinite recursion?)', pos)
        saved_folding, self.folding = self.folding, False     # really running at compile time
        try:
            self.ct_exec(pv.node.body.stmts, sc)
        except CTReturn as r:
            result = r.value
        except CompileError as e:
            # reported at the call, where the arguments that caused it are
            # (`Vec(bool)` whose guard fails), with where it happened inside
            if pos is None or e.pos is None or e.pos == pos:
                raise
            bound = ', '.join(f'{p.name} = {self.ct_repr(a)}' for p, a in zip(params, args) if p.name)
            level = getattr(e, 'guard', 0)
            if level == 1:
                # raised by `compile_error` in a guard (`std.require`): its message
                # is for the guard's caller, and the guard's inside isn't news. A
                # `require(ok)` without a message says what was false, and why.
                msg, notes = e.msg, []
                if my_trail is not None:
                    trail, text = my_trail
                    msg = msg or f'`{text}` is false'
                    notes = self.trail_notes(trail, text)
                moved = CompileError(msg, pos, notes + e.notes)
                moved.guard = 2
            elif level == 2 and pv.node.ret is None:
                # a bundle of guards (`Addable(T)`, a trait written by hand): its
                # message goes on to whoever required it
                inside_lib = any(os.path.abspath(e.pos.file).startswith(os.path.abspath(d) + os.sep)
                                 for d in self.lib_dirs)        # the guard library's own helpers
                note = [] if inside_lib else [f'required by {pv.name} at {e.pos}']
                moved = CompileError(e.msg, pos, e.notes + note)
                moved.guard = 2
            elif level == 2:
                # the procedure whose guard failed (`Vec(bool)`): say so, at its call
                moved = CompileError(f"'{pv.name}' can't be used with {bound}: {e.msg}", pos,
                                     e.notes + [f'required at {e.pos}'])
                moved.guard = 3
            else:
                moved = CompileError(e.msg, pos, [f"in {pv.name}({bound}), at {e.pos}"] + e.notes)
            raise moved from None
        finally:
            self.ct_depth -= 1
            self.folding = saved_folding
            self.trail_parent, self.trail_on = saved_trail
            self.ct_rets.pop()
        if isinstance(ret, T.UnionT) and not ret.raw:
            result = self.ct_into_union(result, ret, pos)
        if parent is not None and result is False:
            parent.append((self.call_text(pv, args), children))
            pv.ct_trails[key] = children
        if isinstance(result, (T.StructT, T.UnionT)):
            argtxt = ', '.join(self.ct_repr(a) for a in args)
            if result.origin is None:
                result.origin = (pv, key)
                if isinstance(result, T.StructT):
                    self.generic_structs.append(result)
                result.name = f'{pv.name}({argtxt})'
        pv.ct_cache[key] = result
        return result

    def ct_into_union(self, val, t: T.UnionT, pos):
        """What a procedure returning the union `t` returned, at compile time,
        as a value of `t` (`return value;` is its `ok`, `return .empty;` a
        variant without payload), as the same `return` does at run time."""
        if isinstance(val, UnionVal):
            if val.type is t:
                return val
            converted = self.ct_forward(val, t)
            if converted is not None:
                return converted
            return val
        if isinstance(val, EnumVal) and t.variant(val.name) is not None:
            return UnionVal(t, val.name)
        err = t.variant('err')
        if isinstance(val, EnumVal) and err is not None and isinstance(err.type, T.UnionT) \
                and err.type.variant(val.name) is not None:          # `return .overflow;` in a Result
            return UnionVal(t, 'err', UnionVal(err.type, val.name))
        ok = t.variant('ok')
        if ok is not None and ok.has_payload and val is not VOIDV:
            return UnionVal(t, 'ok', val)
        if ok is not None and not ok.has_payload and val is VOIDV:
            return UnionVal(t, 'ok')
        return val

    def ct_union_value(self, t: T.UnionT, name: str, payload):
        """`.{ .name = payload }` as a value of the union `t` at compile time,
        or of its `err` variant's union (a Result's error), as the same
        literal converts at run time."""
        var = t.variant(name)
        if var is not None and var.has_payload:
            return UnionVal(t, name, payload)
        err = t.variant('err')
        if var is None and err is not None and isinstance(err.type, T.UnionT):
            inner = self.ct_union_value(err.type, name, payload)
            if inner is not None:
                return UnionVal(t, 'err', inner)
        return None

    def ct_struct_value(self, t: T.StructT, items, pos) -> StructVal:
        """`T{ .x = 1 }` at compile time: every field, the missing ones from
        their defaults (`.{ .ctx = 0, .vtable = table& }` as a constant)."""
        self.complete(t)
        fields = {}
        for i, (name, v) in enumerate(items):
            f = t.field(name) if name is not None else (t.fields[i] if i < len(t.fields) else None)
            if f is None:
                self.err(f"'{t}' has no field '{name}'", pos)
            val = v.ct
            if isinstance(val, (int, *floats.FLOATS)) and not isinstance(val, bool) \
                    and isinstance(f.type, (T.IntT, T.FloatT)):
                val = self.ct_convert_number(val, f.type, pos)     # stored as the field's type
            fields[f.name] = val
        for f in t.fields:
            if f.name in fields:
                continue
            if f.default is None:
                self.err(f"missing field '{f.name}' in '{t}' literal", pos)
            dnode, dscope = f.default
            if isinstance(dnode, A.Undefined):
                fields[f.name] = ArrayVal(f.type, [None] * f.type.length) if isinstance(f.type, T.ArrayT) else None
                continue
            fields[f.name] = self.gen_ct_value(dnode, dscope, f.type).ct
        return StructVal(t, fields)

    def ct_forward(self, err: UnionVal, t: T.UnionT):
        """`try`'s conversion of an error into the procedure's error type, at
        compile time: the variant of the same name, or the variant that holds
        the whole error (`AllocError` into `Error.alloc`)."""
        same = t.variant(err.variant)
        if same is not None and (same.has_payload == (err.payload is not None)):
            return UnionVal(t, err.variant, err.payload)
        wraps = [x for x in t.variants if x.has_payload and x.type is err.type]
        if len(wraps) == 1:
            return UnionVal(t, wraps[0].name, err)
        for x in t.variants:                            # the Result's own error union
            if x.has_payload and isinstance(x.type, T.UnionT) and x.name == 'err':
                inner = self.ct_forward(err, x.type)
                if inner is not None:
                    return UnionVal(t, 'err', inner)
        return None

    def ct_repr(self, v) -> str:
        if isinstance(v, bytes):
            return '"' + v.decode('utf-8', 'replace') + '"'
        if isinstance(v, bool):
            return str(v).lower()
        if isinstance(v, UnionVal):
            return f'.{v.variant}'
        return str(v)

    @staticmethod
    def hashable(v):
        if isinstance(v, list):
            return tuple(v)
        return v

    def ct_type_of(self, val):
        """The Nox type of a compile-time value."""
        if isinstance(val, T.Type):
            return T.TYPE
        if isinstance(val, bool):
            return T.BOOL
        if isinstance(val, int):
            return T.UNTYPED_INT
        if floats.is_float(val):
            return T.UNTYPED_FLOAT
        if isinstance(val, UnionVal):
            return val.type
        if isinstance(val, EnumVal):
            return T.ENUMLIT
        if val is NULLV:
            return T.NULL
        if isinstance(val, (StructVal, ArrayVal, GlobalAddr)):
            return val.type
        if isinstance(val, MemberInfo):
            return {'field': T.FIELD_INFO, 'variant': T.VARIANT_INFO, 'decl': T.DECL_INFO}[val.kind]
        if isinstance(val, tuple):            # T.fields, T.variants, T.params, T.decls
            elems = {self.ct_type_of(v) for v in val}
            if len(elems) == 1:
                return T.array(len(val), elems.pop())
            return T.array(0, T.TYPE) if not val else T.COMPTIME
        if isinstance(val, bytes):
            return T.STR_SLICE
        return T.COMPTIME

    def ct_exec(self, stmts, scope: Scope):
        for s in stmts:
            self.ct_stmt(s, scope)

    def ct_stmt(self, s, scope: Scope):
        if isinstance(s, A.Using):
            scope.usings.append([s.value, scope, None])
            return
        if isinstance(s, A.Decl):
            if isinstance(s.target, A.Member):
                owner = self.ct(s.target.target, scope)
                if not isinstance(owner, T.Type):
                    self.err('can only attach declarations to types here', s.pos)
                sub = Scope(scope, 'ct')
                sub.self_type = owner
                ns = self.ext_sym(scope, owner, s.pos).ext.ns if T.is_primitive(owner) else owner.ns
                ns[s.target.name] = Sym('lazy', s.target.name, node=s, scope=sub, pos=s.pos)
                return
            if not isinstance(s.target, A.Name):
                self.err('unsupported declaration at compile time', s.pos)
            name = s.target.name
            declared = self.eval_type(s.type, scope) if s.type is not None else None
            if s.value is None or (isinstance(s.value, A.Undefined) and declared is not None):
                if declared is T.TYPE:
                    st = T.StructT(name)
                    st.pending = True
                    st._resolved = True
                    val = st
                elif isinstance(declared, T.ArrayT):
                    val = ArrayVal(declared, [None] * declared.length)   # its elements assigned later
                elif declared is not None:
                    val = 0 if isinstance(declared, (T.IntT, T.FloatT)) else None
                else:
                    val = None
            else:
                v = self.gen_ct_value(s.value, scope, declared, name_hint=name)
                val = v.ct
                self.name_value(val, name)
                if declared is None and isinstance(v.type, (T.IntT, T.FloatT, T.OptT, T.UnionT)):
                    declared = v.type           # `ch := text[i]*` stays a u8
            scope.define(Sym('const', name, value=val, type=declared or self.ct_type_of(val), pos=s.pos))
        elif isinstance(s, A.Assign) and isinstance(s.target, (A.Index, A.Member)):
            # `a[i] = v;`, `p.x += 1;`: a new value for the variable at the root
            target_t = self.ct_place_type(s.target, scope)
            new = self.gen_ct_value(s.value, scope, target_t).ct
            if s.op != '=':
                new = self.ct_binop(s.op[:-1], self.ct(s.target, scope), new, s.pos)
            if isinstance(new, (int, *floats.FLOATS)) and not isinstance(new, bool) \
                    and isinstance(target_t, (T.IntT, T.FloatT)):
                new = self.ct_convert_number(new, target_t, s.pos)
            self.ct_store(s.target, new, scope)
        elif isinstance(s, A.Assign):
            if not isinstance(s.target, A.Name):
                self.err('only assignments to variables, elements and fields are supported at compile time', s.pos)
            sym = self.lookup(s.target.name, scope, s.pos)
            if sym.kind != 'const':          # a runtime variable: this runs at run time
                raise NotComptime(f"cannot assign to '{s.target.name}' at compile time", s.pos)
            new = self.gen_ct_value(s.value, scope).ct
            if s.op != '=':
                op = s.op[:-1]
                new = self.ct_binop(op, sym.value, new, s.pos)
            old = sym.value
            if isinstance(old, T.StructT) and old.pending and isinstance(new, (T.StructT, T.UnionT)):
                self.adopt(old, new)
                return
            sym.value = new
        elif isinstance(s, A.Return):
            if s.value is None:
                raise CTReturn(VOIDV)
            # what a predicate returns is made of the calls that explain it
            saved, self.trail_on = self.trail_on, self.trail_parent is not None
            ret = self.ct_rets[-1] if self.ct_rets else None
            try:
                value = self.gen_ct_value(s.value, scope, ret).ct
            finally:
                self.trail_on = saved
            raise CTReturn(value)
        elif isinstance(s, A.Block):
            self.ct_exec(s.stmts, Scope(scope, 'ct'))
        elif isinstance(s, A.If):
            c = self.ct(s.cond, scope)
            if not isinstance(c, bool):
                self.err('condition must be a compile-time bool', s.cond.pos)
            if c:
                self.ct_exec(s.then.stmts, Scope(scope, 'ct'))
            elif isinstance(s.else_, A.If):
                self.ct_stmt(s.else_, scope)
            elif s.else_ is not None:
                self.ct_exec(s.else_.stmts, Scope(scope, 'ct'))
        elif isinstance(s, A.Switch):
            subj = self.ct(s.subject, scope)
            for arm in s.arms:
                if not arm.patterns:
                    self.ct_exec(arm.body.stmts, Scope(scope, 'ct'))
                    return
                for p in arm.patterns:
                    if self.ct_pattern_match(subj, p, scope):
                        sub = Scope(scope, 'ct')
                        if arm.capture is not None and isinstance(subj, UnionVal):
                            cname = arm.capture.target.name if isinstance(arm.capture, A.Decl) else arm.capture.name
                            sub.define(Sym('const', cname, value=subj.payload, type=self.ct_type_of(subj.payload)))
                        self.ct_exec(arm.body.stmts, sub)
                        return
            self.err('no switch prong matched at compile time', s.pos)
        elif isinstance(s, A.ExprStmt):
            self.gen_ct_value(s.expr, scope)
        elif isinstance(s, A.With):
            sub = Scope(scope, 'ct')
            for it in s.items:
                self.ct_stmt(it, sub)
            self.ct_stmt(s.body, sub)
        elif isinstance(s, A.While):
            steps = 0
            while True:
                c = self.ct(s.cond, scope)
                if not isinstance(c, bool):
                    self.err('condition must be a compile-time bool', s.cond.pos)
                if not c:
                    break
                steps += 1
                if steps > 1_000_000:
                    self.err('compile-time loop runs too long (more than a million iterations)', s.pos)
                try:
                    self.ct_exec(s.body.stmts, Scope(scope, 'ct'))
                except CTJump as j:
                    if j.label not in (None, s.label):
                        raise
                    if j.kind == 'break':
                        break
        elif isinstance(s, A.For) and len(s.items) == 1 and isinstance(s.items[0].iterable, A.Range) \
                and isinstance(s.items[0].capture, (str, type(None))) and s.items[0].step is None:
            it = s.items[0]
            lo = self.ct(it.iterable.lo, scope) if it.iterable.lo is not None else 0
            hi = self.ct(it.iterable.hi, scope)
            for i in range(lo, hi + (1 if it.iterable.inclusive else 0)):
                sub = Scope(scope, 'ct')
                if it.capture:
                    sub.define(Sym('const', it.capture, value=i, type=T.UNTYPED_INT))
                try:
                    self.ct_exec(s.body.stmts, sub)
                except CTJump as j:
                    if j.label not in (None, s.label):
                        raise
                    if j.kind == 'break':
                        break
        elif isinstance(s, A.For) and len(s.items) == 1 and isinstance(s.items[0].capture, (str, type(None))) \
                and s.items[0].step is None:
            it = s.items[0]
            items = self.ct(it.iterable, scope)
            elem_t = None
            if isinstance(items, ArrayVal):
                items, elem_t = items.items, items.type.elem
            if not isinstance(items, (tuple, bytes)):
                raise NotComptime('this loop cannot run at compile time', s.pos)
            for value in items:
                sub = Scope(scope, 'ct')
                if it.capture:
                    if value is None:
                        self.err('value is not initialized at compile time', it.iterable.pos)
                    sub.define(Sym('const', it.capture, value=value, type=elem_t or self.ct_type_of(value)))
                try:
                    self.ct_exec(s.body.stmts, sub)
                except CTJump as j:
                    if j.label not in (None, s.label):
                        raise
                    if j.kind == 'break':
                        break
        elif isinstance(s, (A.Break, A.Continue)) and getattr(s, 'value', None) is None:
            raise CTJump('break' if isinstance(s, A.Break) else 'continue', s.label)
        else:
            raise NotComptime('this statement cannot be evaluated at compile time', s.pos)

    def ct_place_type(self, node, scope):
        """The type of an element or field being assigned at compile time."""
        base = self.ct(node.target, scope)
        if isinstance(node, A.Index) and isinstance(base, ArrayVal):
            return base.type.elem
        if isinstance(node, A.Member) and isinstance(base, StructVal):
            f = base.type.field(node.name)
            return f.type if f is not None else None
        return None

    def ct_store(self, node, value, scope):
        """Stores `value` at a place known at compile time (`a`, `a[i]`,
        `a[i].x`, ...), rebuilding the containers on the way to the root."""
        if isinstance(node, A.Name):
            sym = self.lookup(node.name, scope, node.pos)
            if sym.kind != 'const':
                raise NotComptime(f"cannot assign to '{node.name}' at compile time", node.pos)
            sym.value = value
            return
        if isinstance(node, A.Index):
            base = self.ct(node.target, scope)
            if not isinstance(base, ArrayVal):
                raise NotComptime('this assignment cannot run at compile time', node.pos)
            i = self.ct(node.index, scope)
            if not isinstance(i, int) or not 0 <= i < len(base.items):
                self.err(f'index {i} out of bounds for array of length {len(base.items)}', node.pos)
            self.ct_store(node.target, base.replace(i, value), scope)
            return
        if isinstance(node, A.Member):
            base = self.ct(node.target, scope)
            if not isinstance(base, StructVal) or node.name not in base.fields:
                raise NotComptime('this assignment cannot run at compile time', node.pos)
            fields = dict(base.fields)
            fields[node.name] = value
            self.ct_store(node.target, StructVal(base.type, fields), scope)
            return
        raise NotComptime('this assignment cannot run at compile time', node.pos)

    def ct_pattern_match(self, subj, p, scope) -> bool:
        """Whether a compile-time switch subject matches a prong pattern."""
        if isinstance(p, A.EnumLit) and isinstance(subj, (UnionVal, EnumVal)):
            name = subj.variant if isinstance(subj, UnionVal) else subj.name
            return p.name == name
        if isinstance(p, A.Range):
            lo = self.gen_ct_value(p.lo, scope).ct if p.lo is not None else None
            hi = self.gen_ct_value(p.hi, scope).ct if p.hi is not None else None
            return (lo is None or subj >= lo) and (hi is None or (subj <= hi if p.inclusive else subj < hi))
        val = self.gen_ct_value(p, scope).ct
        if isinstance(val, EnumVal) and isinstance(subj, UnionVal):
            return val.name == subj.variant
        return val == subj

    def adopt(self, placeholder: T.StructT, src):
        """Turns a forward-declared type (`X: type;`) into the struct/union assigned to it, keeping its identity."""
        name = placeholder.name
        ns = placeholder.ns
        pid = placeholder.id
        placeholder.__class__ = src.__class__
        for k, v in src.__dict__.items():
            if k in ('id', 'ns', 'name', 'cname'):
                continue
            setattr(placeholder, k, v)
        placeholder.name = name
        placeholder.ns = ns
        placeholder.id = pid
        placeholder.pending = False

    def ct_binop(self, op, a, b, pos):
        try:
            return {
                '+': lambda: a + b, '-': lambda: a - b, '*': lambda: a * b,
                '/': lambda: a // b if isinstance(a, int) and isinstance(b, int) else a / b,
                '%': lambda: a % b, '<<': lambda: a << b, '>>': lambda: a >> b,
                '&': lambda: a & b, '|': lambda: a | b, '^': lambda: a ^ b,
            }[op]()
        except ZeroDivisionError:
            self.err('division by zero at compile time', pos)
        except TypeError:
            self.err(f"invalid operands for '{op}' at compile time", pos)

    def unify(self, pat, val, params: set, b: dict, scope: Scope) -> bool:
        """Matches a type pattern (AST) against a type/value, binding params."""
        if isinstance(val, T.Type):
            val = self.deep_settle(val, default=True)   # inferred locals get their type here
        if isinstance(pat, A.Name) and pat.name in params:
            if pat.name in b:
                return b[pat.name] == val or (b[pat.name] is val)
            b[pat.name] = val
            return True
        if isinstance(pat, A.Name) and pat.name == 'Self' and scope.get_self_type() is None:
            return True
        if isinstance(val, T.Type):
            if isinstance(pat, A.PtrType) and isinstance(val, T.PtrT):
                if pat.mut and not val.mut:
                    return False
                return self.unify(pat.elem, val.elem, params, b, scope)
            if isinstance(pat, A.ManyPtrType) and isinstance(val, T.ManyPtrT):
                return self.unify(pat.elem, val.elem, params, b, scope)
            if isinstance(pat, A.SliceType) and isinstance(val, (T.UnsizedT, T.ArrayT)):
                return self.unify(pat.elem, val.elem, params, b, scope)
            if isinstance(pat, A.ArrayType) and isinstance(val, T.ArrayT):
                if pat.length is not None and not self.unify(pat.length, val.length, params, b, scope):
                    return False
                return self.unify(pat.elem, val.elem, params, b, scope)
            if isinstance(pat, A.OptType) and isinstance(val, T.OptT):
                return self.unify(pat.elem, val.elem, params, b, scope)
            if isinstance(pat, A.TupleLit) and isinstance(val, T.TupleT):
                if len(pat.elems) != len(val.elems):
                    return False
                return all(self.unify(p, v, params, b, scope) for p, v in zip(pat.elems, val.elems))
            if isinstance(pat, A.Call) and isinstance(val, (T.StructT, T.UnionT)) and val.origin:
                pv, args = val.origin
                if not self.mentions(pat.func, params):
                    try:
                        f = self.ct(pat.func, scope)
                    except CompileError:
                        return False
                    if not (isinstance(f, ProcVal) and f.node is pv.node):
                        return False
                defaults = len(pv.node.params) - len(pat.args)
                if defaults < 0:
                    return False
                for pa, va in zip(pat.args, args):
                    if not self.unify(pa, va, params, b, scope):
                        return False
                return True
            if isinstance(pat, A.ComplType) and pat.elem is not None:
                return self.unify(pat.elem, val, params, b, scope)
        if self.mentions(pat, params):
            return False
        try:
            pv = self.ct(pat, scope)
        except CompileError:
            return False
        if isinstance(pv, EnumVal) and isinstance(val, UnionVal):
            return pv.name == val.variant
        return pv is val or (not isinstance(pv, T.Type) and pv == val)

    def mentions(self, node, params: set) -> bool:
        if isinstance(node, A.Name):
            return node.name in params
        if isinstance(node, A.Node):
            for v in node.__dict__.values():
                if isinstance(v, A.Node) and self.mentions(v, params):
                    return True
                if isinstance(v, list):
                    for x in v:
                        if isinstance(x, A.Node) and self.mentions(x, params):
                            return True
        return False

    def instantiate_generic(self, gv: GenericVal, b: dict, pos):
        """The declaration of a `with` block for concrete generic arguments (memoized)."""
        missing = [n for n, _ in gv.params if n not in b]
        if missing:
            self.err(f"cannot infer generic parameter '{missing[0]}' of '{gv.name}'", pos)
        key = tuple(self.hashable(b[n]) for n, _ in gv.params)
        if key in gv.instances:
            return gv.instances[key]
        sc = Scope(gv.scope, 'namespace')
        for n, tnode in gv.params:
            sc.define(Sym('const', n, value=b[n], type=self.ct_type_of(b[n])))
        if gv.owner is not None:
            sc.self_type = self.as_type(self.ct(gv.owner, sc), gv.owner.pos)
            self.member_clashes.append((sc.self_type, gv.name.split('.')[-1], gv.decl.pos))
        self.check_constraints(gv, b, sc, pos)
        d = gv.decl
        declared = self.eval_type(d.type, sc) if d.type is not None else None
        v = self.gen_ct_value(d.value, sc, declared, name_hint=gv.name)
        val = v.ct
        if isinstance(val, NamespaceVal) and gv.owner is not None:
            val.scope.ns_name = f'{sc.self_type}.{gv.name}'    # `Money.is` in messages
        if isinstance(val, ProcVal):
            val.generic_desc = f"{gv.name}({', '.join(f'{n} = {self.ct_repr(b[n])}' for n, _ in gv.params)})"
            args = ', '.join(self.ct_repr(b[n]) for n, _ in gv.params)
            owner = f'{sc.self_type}.' if gv.owner is not None else ''
            val.name = f'{owner}{gv.name}[{args}]' if gv.owner is None else f'{owner}{gv.name}'
        gv.instances[key] = (val, v.type)
        return val, v.type

    def check_constraints(self, gv: GenericVal, b: dict, sc: Scope, pos):
        """Runs the guards of a `with` block at compile time: calls that must
        not fail (`require(T.kind == .int)`)."""
        for c in gv.constraints:
            args = ', '.join(f'{n} = {self.ct_repr(b[n])}' for n, _ in gv.params)
            what = f"'{gv.name}' can't be used with {args}"
            where = [f'required at {self.start_pos(c.expr)}']
            try:
                v = self.gen_ct_value(c.expr, sc)
            except NotComptime:
                self.err(f'{what}: its guards must be known at compile time', pos, where)
            except CompileError as e:
                # a guard (`std.require(T, .number)`) said why
                self.err(f'{what}: {e.msg}', pos, [n for n in e.notes if not n.startswith('in ')] + where)
            if v.type is not T.VOID and v.type is not None:
                self.warn(f"the result of this expression ('{v.type}') is discarded: did you mean "
                          f"`require({self.source_text(c.expr)})`?", c.expr.pos,
                          ['`require(ok)` stops compilation when `ok` is false'])

    def call_text(self, pv, args) -> str:
        """`has.method(Money, "div", proc(Money, Money) -> Money)`: a call, with its values."""
        label = getattr(pv.scope, 'ns_name', None) if pv.scope is not None else None
        name = f'{label}.{pv.name}' if label else pv.name
        return f"{name}({', '.join(self.ct_repr(a) for a in args)})"

    def trail_notes(self, trail: list, text: str) -> list[str]:
        """`because ... is false`, for every call that made a requirement false,
        from the outside in. When the requirement is that one call, its own
        line would repeat the message."""
        notes = []

        def walk(nodes):
            for call, children in nodes:
                if children is None:           # a fact, not a call: `Circle.area` is `proc(*Circle) -> f64`
                    notes.append(f'because {call}')
                    continue
                notes.append(f'because `{call}` is false')
                walk(children)
        if len(trail) == 1 and not any(op in text for op in (' and ', ' or ', '!')):
            walk(trail[0][1])
        else:
            walk(trail)
        return notes

    def arg_source(self, node) -> str:
        """The source text of an argument (up to the `,` or `)` that ends it)."""
        start = self.start_pos(node)
        lines = self.sources.get(start.file, '').split('\n')
        line = lines[start.line - 1] if 0 < start.line <= len(lines) else ''
        depth, quote = 0, None
        for i in range(start.col - 1, len(line)):
            c = line[i]
            if quote:
                if c == quote and line[i - 1] != '\\':
                    quote = None
            elif c in '"\'':
                quote = c
            elif c in '([{':
                depth += 1
            elif c in ')]}':
                if depth == 0:
                    return line[start.col - 1:i].strip()
                depth -= 1
            elif c == ',' and depth == 0:
                return line[start.col - 1:i].strip()
        return line[start.col - 1:].strip()

    def start_pos(self, node):
        """Where an expression starts (a binary expression's own position is its operator)."""
        best = node.pos
        stack = [node]
        while stack:
            n = stack.pop()
            p = getattr(n, 'pos', None)
            if p is not None and best is not None and p.file == best.file and (p.line, p.col) < (best.line, best.col):
                best = p
            for v in vars(n).values() if hasattr(n, '__dict__') else ():
                if isinstance(v, A.Node):
                    stack.append(v)
                elif isinstance(v, list):
                    stack += [x for x in v if isinstance(x, A.Node)]
        return best

    def source_text(self, node) -> str:
        """The source of an expression statement (up to its `;`), for messages."""
        start = self.start_pos(node)
        lines = self.sources.get(start.file, '').split('\n')
        line = lines[start.line - 1] if 0 < start.line <= len(lines) else ''
        return line[start.col - 1:].split(';')[0].strip()

    def why_no_method(self, t, name, pos) -> list[str]:
        """Notes for a missing method that a `with` block declares, but whose
        guards exclude `t` (`u8` has no `neg`)."""
        notes = []
        for gv in self.generic_methods.get(name, []):
            b = {}
            params = {n for n, _ in gv.params}
            if self.is_bare_param(gv) and self.unify(gv.owner, t, params, b, gv.scope) \
                    and all(n in b for n in params):
                sc = Scope(gv.scope, 'namespace')
                for n, _ in gv.params:
                    sc.define(Sym('const', n, value=b[n], type=self.ct_type_of(b[n])))
                try:
                    self.check_constraints(gv, b, sc, pos)
                except CompileError as e:
                    reason = e.msg.split(': ', 1)[-1]
                    notes.append(f"'{name}' is declared at {gv.decl.pos} for the types its guards allow, "
                                 f"and '{t}' isn't one: {reason}")
        return notes

    def find_generic_method(self, t: T.Type, name, pos):
        """A generic method for receiver type `t`. A method declared on a bare
        parameter (`with T: type { T.add := ... }`) exists only for the types
        that satisfy its constraints; for a pattern like `List(T)`, a failing
        constraint is an error at the call."""
        for gv in self.generic_methods.get(name, []):
            b = {}
            params = {n for n, _ in gv.params}
            if self.unify(gv.owner, t, params, b, gv.scope):
                self.last_generic = gv
                if all(n in b for n in params):
                    if self.is_bare_param(gv) and not self.constraints_hold(gv, b, pos):
                        continue
                    return self.instantiate_generic(gv, b, pos)
                return gv, b
        return None

    @staticmethod
    def is_bare_param(gv: GenericVal) -> bool:
        return isinstance(gv.owner, A.Name) and gv.owner.name in {n for n, _ in gv.params}

    def constraints_hold(self, gv: GenericVal, b: dict, pos) -> bool:
        key = ('ok',) + tuple(self.hashable(b[n]) for n, _ in gv.params)
        if key not in gv.instances:
            sc = Scope(gv.scope, 'namespace')
            for n, _ in gv.params:
                sc.define(Sym('const', n, value=b[n], type=self.ct_type_of(b[n])))
            try:
                self.check_constraints(gv, b, sc, pos)
                gv.instances[key] = True
            except CompileError:
                gv.instances[key] = False
        return gv.instances[key]

    def instance(self, pv: ProcVal, ct_args: tuple, pos) -> Inst:
        """The monomorphized C function for a procedure and its compile-time arguments (memoized)."""
        key = tuple(self.hashable(a) for a in ct_args)
        inst = pv.instances.get(key)
        if inst is not None:
            return inst
        if pv.node is None:
            self.err('extern procedures cannot take compile-time arguments', pos)
        if pv.node.body is None:
            self.err(f"'{pv.name}' is a procedure type, not a procedure", pos)
        cname = pv.export_name or self.unique_name('f_' + sanitize(pv.name)[:48])
        inst = Inst(pv, ct_args, cname)
        # hidden parameters: the closure's own environment first (`nox_self`),
        # then those of the closures it is given (`nox_env0`, ...)
        inst.envs = ([pv.closure] if pv.closure is not None else []) + \
            [a.closure for a in ct_args if isinstance(a, ProcVal) and a.closure is not None]
        inst.used_at = pos
        inst.used_in = self.fn.inst if self.fn is not None else None
        pv.instances[key] = inst
        sc = Scope(pv.scope, 'proc')
        sc.self_type = pv.self_type
        sc.func = None
        it = iter(ct_args)
        rt_types = []
        for p in pv.node.params:
            if p.type is None:
                self.err(f"cannot infer the type of parameter '{p.name}'", p.pos)
            if self.is_type_param(p, sc):
                val = next(it)
                if p.noalias:
                    self.err(f"`noalias` is for pointer parameters: '{p.name}' is known at compile time", p.pos)
                if p.name:
                    sc.define(Sym('const', p.name, value=val, type=self.ct_type_of(val)))
            else:
                pt = self.eval_type(p.type, sc)
                if pt.is_comptime_only:
                    self.err(f"parameter '{p.name}' of type '{pt}' must be marked `compl`", p.pos)
                if p.noalias:
                    self.check_noalias_type(p, pt)
                inst.params.append((p.name, pt, p))
                rt_types.append(pt)
        node = pv.node
        if node.ret_inferred:
            self.err(f"cannot infer the return type of '{pv.name}'; write it after '->'", node.pos)
        inst.ret = self.eval_type(node.ret, sc) if node.ret is not None else T.VOID
        if inst.ret.is_comptime_only:
            self.err(f"'{pv.name}' returns '{inst.ret}', so it can only be called at compile time", node.pos)
        if inst.ret is not T.FORMAT:              # a Format itself: only `Format.from` (stmt_Return)
            self.no_kept_format(inst.ret, node.ret.pos if node.ret is not None else node.pos,
                                f"a return value (of '{pv.name}')")
        cc = None
        if node.callconv is not None:
            ccv = self.ct(node.callconv, sc)
            cc = ccv.name if isinstance(ccv, EnumVal) else str(ccv)
        inst.ptype = T.proc(rt_types, inst.ret, cc)
        inst.scope = sc
        self.instances.append(inst)
        self.queue.append(inst)
        return inst

    def returns_type(self, pv: ProcVal, ct_args: list) -> bool:
        """Whether a procedure returns `type` for these compile-time arguments (so it runs at compile time)."""
        node = pv.node
        if node is None or node.ret is None:
            return False
        if isinstance(node.ret, A.Name) and node.ret.name == 'type':
            return True
        try:
            sc = Scope(pv.scope, 'ct')
            sc.self_type = pv.self_type
            it = iter(ct_args)
            for p in node.params:
                if self.is_type_param(p, sc):
                    val = next(it, None)
                    if p.name:
                        sc.define(Sym('const', p.name, value=val, type=self.ct_type_of(val)))
            rt = self.ct(node.ret, sc)
            return rt is T.TYPE
        except (CompileError, NotComptime):
            return False

    def comptime_return(self, pv: ProcVal, ct_args: list):
        """The return type when it only exists at compile time (`proc(...)`,
        `str`, a namespace) or is declared known there (`-> compl bool`), so a
        call can only be run by the compiler."""
        node = pv.node
        if node is None or node.ret is None or node.body is None:
            return None
        try:
            sc = Scope(pv.scope, 'ct')
            sc.self_type = pv.self_type
            it = iter(ct_args)
            for p in node.params:
                if self.is_type_param(p, sc):
                    val = next(it, None)
                    if p.name:
                        sc.define(Sym('const', p.name, value=val, type=self.ct_type_of(val)))
            rt = self.ct(node.ret, sc)
            if isinstance(node.ret, A.ComplType):
                return rt                  # `-> compl bool`: known at compile time, so computed there
            return rt if isinstance(rt, T.Type) and rt.is_comptime_only else None
        except (CompileError, NotComptime):
            return None

    @staticmethod
    def is_type_function(pv: ProcVal) -> bool:
        r = pv.node.ret if pv.node is not None else None
        return isinstance(r, A.Name) and r.name == 'type'

    def is_ct_node(self, node, scope) -> bool:
        try:
            self.gen_ct_value(node, scope)
            return True
        except NotComptime:
            return False

    def ct_to_v(self, val, typ, pos) -> V:
        """Wraps a compile-time value into a V usable by expressions."""
        if isinstance(typ, T.OptT) and not isinstance(val, T.Type):    # `?u16`: null or a u16
            inner = V('NULL', T.NULL, lit=None) if val is NULLV else self.ct_to_v(val, typ.elem, pos)
            return V(self.coerce(inner, typ, pos) if self.fn is not None else None, typ, ct=val)
        if isinstance(val, T.Type):
            return V(None, T.TYPE, ct=val)
        if isinstance(val, bool):
            return V('true' if val else 'false', T.BOOL, ct=val)
        if isinstance(val, int):
            t = typ if isinstance(typ, (T.IntT, T.FloatT)) else T.UNTYPED_INT
            return V(self.int_code(val, t), t, ct=val)
        if floats.is_float(val):
            t = typ if isinstance(typ, T.FloatT) else T.UNTYPED_FLOAT
            val = floats.round_for(val, t if isinstance(t, T.FloatT) else None)
            return V(self.float_code(val, t), t, ct=val)
        if isinstance(val, bytes):
            # in run-time code, a constant `X := "abc"&;` is still a `*str` (the
            # interpreter keeps strings as values, whatever their type)
            if self.fn is not None and isinstance(typ, T.PtrT) and typ.is_slice:
                return self.name_v(val)
            if self.fn is not None and isinstance(typ, T.PtrT) and isinstance(typ.elem, T.ArrayT) \
                    and typ.elem.length == len(val):
                return V(f'(&{self.string_lit(val)})', typ, ct=val)      # `*[3]u8`
            return self.str_v(val)
        if isinstance(val, EnumVal):
            return V(None, T.ENUMLIT, ct=val, lit='enum')
        if isinstance(val, UnionVal):
            code = None if self.fn is None else self.union_ct_code(val)
            return V(code, val.type, ct=val)
        if val is VOIDV:
            return V(None, T.VOID, ct=VOIDV)
        if val is NULLV:
            return V('NULL' if self.fn is not None else None, T.NULL, ct=NULLV, lit=None)
        if isinstance(val, GlobalAddr):
            if isinstance(typ, T.PtrT) and typ != val.type and self.try_coerce_ptr(val.type, typ) is not None:
                code = self.coerce(V(val.code, val.type, ct=val), typ, pos)    # a `*[]T` field set from `table&`
                return V(code, typ, ct=GlobalAddr(code, typ))
            return V(val.code, val.type, ct=val)
        if isinstance(val, StructVal):
            code = None
            if self.fn is not None:
                parts = []
                for f in val.type.fields:
                    raw = val.fields[f.name]
                    if isinstance(raw, bytes) and isinstance(f.type, T.PtrT) and f.type.is_slice:
                        fv = self.name_v(raw)            # a `*str` field: its bytes, as `"..."&`
                    else:
                        fv = self.ct_to_v(raw, f.type, pos)
                    parts.append(f'.{self.field_cname(f.name)} = {self.coerce(fv, f.type, pos)}')
                code = f'(({self.ctype(val.type)}){{ {", ".join(parts)} }})'
            return V(code, val.type, ct=val)
        if isinstance(val, ArrayVal):
            code = None
            if self.fn is not None:
                et = val.type.elem
                parts = []
                for item in val.items:
                    if item is None:
                        self.err('value is not initialized at compile time', pos)
                    parts.append(self.coerce(self.ct_item_v(item, et, pos), et, pos))
                self.complete(val.type)
                if isinstance(val.type, T.VecT):
                    code = self.vec_of_items(parts, val.type)
                else:
                    code = f'(({self.ctype(val.type)}){{ .a = {{ {", ".join(parts)} }} }})'
            return V(code, val.type, ct=val)
        if val is None:
            self.err('value is not initialized at compile time', pos)
        if isinstance(val, NamespaceVal):
            return V(None, T.NAMESPACE, ct=val)
        if isinstance(val, (MemberInfo, tuple)):
            return V(None, self.ct_type_of(val), ct=val)
        return V(None, T.COMPTIME, ct=val)

    def ct_item_v(self, val, t, pos) -> V:
        """An element or field known at compile time, as a value of its
        declared type (a `*str` one is the string's address, `"..."&`)."""
        if isinstance(val, bytes) and isinstance(t, T.PtrT) and t.is_slice:
            return self.name_v(val)
        return self.ct_to_v(val, t, pos)

    def union_ct_code(self, uv: UnionVal) -> str:
        """C literal for a compile-time union value."""
        var = uv.type.variant(uv.variant)
        self.complete(uv.type)
        if var.has_payload:
            pv = self.ct_to_v(uv.payload, var.type, None)
            return self.make_union(uv.type, var, self.coerce(pv, var.type, None))
        return self.make_union(uv.type, var)
