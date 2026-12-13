"""Procedure calls: plain, method, generic, compile-time and builtin calls,
type conversions `T.from(x)` and the array helpers `.repeat` / `.cat`."""
from __future__ import annotations

from . import cformat
from .coerce import is_untyped
from .. import grammar as G
from ..errors import CompileError
from ..sema import floats
from ..sema import types as T
from ..sema.values import (NULLV, ArithOp, VOIDV, BoundMethod, EnumVal, GenericVal, Intrinsic, MemberGet, MemberInfo,
                           NamespaceVal, NotComptime, ProcVal, Scope, Sym, TypeMember, UnionVal, V)
from ..syntax import ast as A


class CallMixin:
    def gen_Call(self, node: A.Call, scope, expected):
        """Lowers a call: methods (`x.f()`), static members (`T.f()`), `.repeat`/`.cat` and plain calls."""
        f = node.func
        recv = None
        if isinstance(f, A.Member) and f.name in ('repeat', 'cat'):
            target = self.gen(f.target, scope)
            if target.lit in ('array', 'str', 'tuple') or isinstance(target.type, (T.ArrayT, T.TupleT)):
                return self.array_builtin(target, f.name, node, scope)
        if isinstance(f, A.Member):
            target = self.gen(f.target, scope)
            is_static = target.code is None and target.is_ct and (
                isinstance(target.ct, (T.Type, NamespaceVal, MemberInfo, TypeMember)) or target.type is T.NAMESPACE)
            if not is_static and f.name == 'store' and isinstance(self.settle(target.type), T.VecT):
                return self.vec_store(target, node, scope)
            if not is_static:
                self.found = None
                callee = self.method_callee(target, f.name, f, scope)
                self.note_member(f, callee.proc if isinstance(callee, BoundMethod) else callee)
                if isinstance(callee, BoundMethod):
                    return self.call_value(V(None, T.COMPTIME, ct=callee.proc, extra=getattr(callee, 'vt', None)),
                                           node, scope, expected, recv=callee.recv)
                return self.call_value(callee, node, scope, expected)
            self.found = None
            callee = self.member(target, f.name, f, scope)
            self.note_member(f, callee)
        else:
            callee = self.gen(f, scope)
        return self.call_value(callee, node, scope, expected)

    def call_has(self, tm: TypeMember, node: A.Call, scope) -> V:
        """`T.has.field("x")` (a struct field or union variant, of type `F`
        with `T.has.field("x", F)`), `T.has.decl("len")` (a declaration
        attached to the type, as seen from here: generic methods included)
        and `T.has.method("area", proc(T) -> f64)` (a declaration of exactly
        that type). When a member exists with another type, the requirement
        trail says which."""
        t, what, pos = tm.type, tm.name[4:], node.pos
        if isinstance(t, NamespaceVal):
            # a module or namespace: `m.has.decl("x")`, among what it exports
            arg = self.gen_ct_value(node.args[0], scope).ct if len(node.args) == 1 else None
            if what != 'decl' or not isinstance(arg, bytes):
                self.err("a module's 'has' has only 'decl', with a name: '.has.decl(\"name\")'", pos)
            ok = self.ns_lookup(t, arg.decode()) is not None
            return V('true' if ok else 'false', T.BOOL, ct=ok)
        arity = {'field': (1, 2), 'decl': (1, 1), 'method': (2, 2)}[what]
        if not arity[0] <= len(node.args) <= arity[1]:
            usage = {'field': 'a name, and optionally its type', 'decl': 'a name', 'method': 'a name and a type'}
            self.err(f"'{t}.has.{what}' takes {usage[what]}", pos)
        arg = self.gen_ct_value(node.args[0], scope).ct
        if not isinstance(arg, bytes):
            self.err(f"'{t}.has.{what}' takes the name as a string literal", node.args[0].pos)
        name = arg.decode()
        wanted = None
        if len(node.args) == 2:
            wanted = self.eval_type(node.args[1], scope)
        actual = None                              # the member's type, when it exists
        if what == 'field':
            if isinstance(t, T.StructT) and t.field(name) is not None:
                actual = t.field(name).type
            elif isinstance(t, T.UnionT) and t.variant(name) is not None:
                actual = t.variant(name).type or T.VOID
        elif self.type_has_decl(t, name, tm.scope, tm.start):
            if wanted is None:
                ok = True
            else:
                value = self.type_member(t, name, pos, tm.scope, tm.start)
                at = A.Name(pos, name)
                actual = self.member(value, 'type', A.Member(pos, at, 'type'), scope).ct
        if what == 'decl':
            ok = self.type_has_decl(t, name, tm.scope, tm.start)
        elif actual is None:
            ok = False
        else:
            ok = wanted is None or actual == wanted
        if not ok and self.trail_on and self.trail_parent is not None:
            args = f'"{name}"' + (f', {wanted}' if wanted is not None else '')
            why = [(f"`{t}.{name}` is `{actual}`", None)] if actual is not None else []
            self.trail_parent.append((f'{t}.has.{what}({args})', why))
        return V('true' if ok else 'false', T.BOOL, ct=ok)

    def note_member(self, f: A.Member, v):
        """Records what `x.name` found, for editors (see `note_hover`)."""
        if self.hover is not None and f.pos is not None and self.found is not None:
            kind, what = self.found
            p = f.pos
            self.note_hover(type(p)(p.file, p.line, p.col + 1), f.name, kind, what,
                            v if isinstance(v, V) else None)

    def array_elems(self, v: V, pos) -> list[V]:
        """The elements of an array/tuple value as a list of V (literals stay literal)."""
        if v.lit in ('array', 'tuple'):
            return list(v.extra)
        if v.lit == 'str':
            return [self.ct_to_v(c, T.U8, pos) for c in v.ct]
        self.need_rt(pos)
        t = v.type
        tmp = self.hoist(t, v.code, pos)
        if isinstance(t, T.ArrayT):
            return [V(f'{tmp}.a[{i}]', t.elem) for i in range(t.length)]
        return [V(f'{tmp}.f{i}', e) for i, e in enumerate(t.elems)]

    def array_builtin(self, target: V, name, node: A.Call, scope) -> V:
        """`a.repeat(n)` / `a.cat(b)`: compile-time construction of array and string literals."""
        pos = node.pos
        if len(node.args) != 1:
            self.err(f"'{name}' takes one argument", pos)
        elems = self.array_elems(target, pos)
        if name == 'repeat':
            n = self.ct(node.args[0], scope, T.USIZE)
            if not isinstance(n, int) or n < 0:
                self.err('repeat count must be a non-negative compile-time integer', node.args[0].pos)
            out = elems * n
        else:
            other = self.gen(node.args[0], scope)
            out = elems + self.array_elems(other, pos)
        if target.lit == 'str' and all(e.is_ct for e in out):
            return self.str_v(bytes(e.ct for e in out))
        kind = 'tuple' if target.lit == 'tuple' or isinstance(target.type, T.TupleT) else 'array'
        if self.fn is None:
            raise NotComptime('array operations at compile time', pos)
        return V(None, T.ANONLIT, lit=kind, extra=out)

    def method_callee(self, target: V, name, node, scope):
        """Resolves `target.name` used as a callee: a procedure-typed field, or a method bound to `target`."""
        t = target.type
        if target.lit:
            t = self.default_type(target, node.pos)
            target = V(self.coerce(target, t, node.pos), t, lval=False)
        base = t.elem if isinstance(t, T.PtrT) and not t.is_slice else t
        if isinstance(base, T.StructT) and (base.field(name) is not None or self.has_member(base, name)):
            return self.member(target, name, node, scope)
        if isinstance(base, T.UnionT) and base.raw and base.variant(name) is not None:
            return self.member(target, name, node, scope)
        m = self.find_method(t, name, node.pos, scope)
        if m is None:
            self.err(f"'{t}' has no method or field '{name}'", node.pos, self.why_no_method(t, name, node.pos))
        bm = BoundMethod(target, m.ct, name)
        bm.vt = m.extra
        return bm

    def call_value(self, callee: V, node: A.Call, scope, expected, recv: V | None = None) -> V:
        """Calls whatever `callee` evaluated to: builtin, conversion, procedure, generic or function pointer."""
        pos = node.pos
        val = callee.ct if callee.is_ct else None
        if isinstance(val, Intrinsic):
            return self.call_intrinsic(val.name, node, scope, expected)
        if isinstance(val, ArithOp):
            return self.call_arith_op(val, node, scope)
        if isinstance(val, TypeMember):
            return self.call_type_member(val, node, scope)
        if isinstance(val, MemberGet):
            if val.op == 'set':
                return self.member_set(val.info, node, scope)
            if val.op == 'active':       # `var.active(u)`, stage 1's `u.tag == var.tag`
                if len(node.args) != 1:
                    self.err("'active' takes the union value to test", node.pos)
                test = A.Binary(node.pos, '==', A.Member(node.pos, node.args[0], 'tag'), A.IntLit(node.pos, val.info.tag))
                return self.gen(test, scope)
            return self.member_get(val.info, node, scope)
        if isinstance(val, ProcVal):
            return self.call_proc(val, node, scope, expected, recv)
        if isinstance(val, list) and val and isinstance(val[0], GenericVal):
            return self.call_generic(val, node, scope, expected, recv, callee.extra)
        if isinstance(val, GenericVal):
            return self.call_generic([val], node, scope, expected, recv, callee.extra)
        t = callee.type
        if isinstance(t, T.PtrT) and isinstance(t.elem, T.ProcT):
            self.err(f"cannot call a procedure pointer ('{t}'): dereference it, `f*(...)`", pos)
        if isinstance(t, T.ProcT):
            self.need_rt(pos)
            args = node.args
            if recv is not None:
                self.err('cannot call a procedure field as a method', pos)
            if len(args) != len(t.params) and not (t.variadic and len(args) > len(t.params)):
                self.err(f'expected {len(t.params)} arguments, found {len(args)}', pos)
            codes = [self.coerce(self.gen(a, scope, pt), pt, a.pos) for a, pt in zip(args, t.params)]
            codes += [self.c_vararg(self.gen(a, scope), a.pos) for a in args[len(t.params):]]
            return V(f'{self.stack_call(t)}({callee.code})({", ".join(codes)})', t.ret)
        if callee.is_ct and isinstance(val, T.Type):
            self.err(f"cannot call type '{val}'; use `{val}{{ ... }}` or `{val}.from(x)`", pos)
        self.err(f'cannot call {self.describe_v(callee)}', pos)

    def call_proc(self, pv: ProcVal, node: A.Call, scope, expected, recv: V | None = None,
                  pre_args: list | None = None) -> V:
        """Calls a procedure value. Compile-time parameters select the instance; type functions are interpreted."""
        pos = node.pos
        if pv.extern_type is not None:
            inst = pv.instances[()]
            return self.emit_call(inst, node, scope, recv, pre_args, [])
        params = pv.node.params
        args = list(node.args)
        nargs = len(args) + (1 if recv is not None else 0)
        if nargs > len(params):
            self.err(f"too many arguments to '{pv.name}' (expected {len(params)}, found {nargs})", pos)
        if self.is_type_function(pv):
            if recv is not None:
                self.err('type functions cannot be called as methods', pos)
            vals = [self.gen_ct_value(a, scope).ct for a in args]
            res = self.ct_call(pv, [T.VOID if v is VOIDV else v for v in vals], pos)
            return self.ct_to_v(res, self.ct_type_of(res), pos)
        # evaluate compile-time parameters
        guard_trail = None
        psc = Scope(pv.scope, 'ct')
        psc.self_type = pv.self_type
        ct_args = []
        all_ct = True
        sources = ([('recv', recv)] if recv is not None else []) + [('node', a) for a in args]
        for i, p in enumerate(params):
            if self.is_type_param(p, psc):
                if i < len(sources):
                    kind, src = sources[i]
                    if kind == 'recv':
                        self.err('a receiver cannot be a compile-time parameter', pos)
                    ptype = None
                    if isinstance(p.type, A.ComplType) and p.type.elem is not None:
                        ptype = self.eval_type(p.type.elem, psc)
                    elif p.type is not None and not isinstance(p.type, A.ComplType):
                        pt = self.eval_type(p.type, psc)
                        if isinstance(pt, T.ProcT):      # a procedure argument: `apply(proc(a:) -> ..., x)`
                            ptype = pt
                    known = self.is_ct_node(src, scope)
                    traced = known and isinstance(p.type, A.ComplType) and ptype is T.BOOL
                    if traced:          # `require(ok)`: note why `ok` is false
                        trail = []
                        saved = self.trail_parent, self.trail_on
                        self.trail_parent, self.trail_on = trail, True
                    try:
                        cv = self.gen_ct_value(src, scope, ptype) if known else None
                        if cv is None and isinstance(src, A.FString) and self.fn is not None:
                            folded = self.fold_fstring(src, scope)   # `f"{b.len}"`: known here, from a runtime `b`
                            cv = self.gen(src, scope) if folded is not None else None
                    finally:
                        if traced:
                            self.trail_parent, self.trail_on = saved
                    if traced:
                        guard_trail = (trail, self.arg_source(src))
                    if cv is None:
                        self.err(f"argument for '{p.name}' must be known at compile time", src.pos)
                    value = cv.ct
                    if isinstance(ptype, T.ProcT) and cv.lit == 'proc':
                        value = self.type_proc_lit(value, ptype, src.pos)
                    if isinstance(ptype, T.UnionT) and isinstance(value, EnumVal):
                        value = UnionVal(ptype, value.name)
                    if value is VOIDV and not isinstance(p.type, A.ComplType):
                        value = T.VOID
                elif p.default is not None:
                    value = self.ct(p.default, psc)
                    if value is VOIDV:
                        value = T.VOID
                else:
                    self.err(f"missing argument '{p.name}' in call to '{pv.name}'", pos)
                ct_args.append(value)
                if p.name:
                    psc.define(Sym('const', p.name, value=value, type=self.ct_type_of(value)))
            else:
                all_ct = False
        if self.returns_type(pv, ct_args):
            if recv is not None:
                self.err('type functions cannot be called as methods', pos)
            res = self.ct_call(pv, ct_args, pos)
            return self.ct_to_v(res, self.ct_type_of(res), pos)
        if self.fn is None and pv.node.body is not None:
            return self.ct_call_runtime_proc(pv, params, sources, ct_args, psc, scope, pos, guard_trail)
        ct_ret = self.comptime_return(pv, ct_args)
        if ct_ret is not None:
            # `pick(true)` returning a `proc(...)`: only the compiler can run it
            try:
                return self.ct_call_runtime_proc(pv, params, sources, ct_args, psc, scope, pos, guard_trail)
            except NotComptime:
                self.err(f"'{pv.name}' returns '{ct_ret}', which only exists at compile time, "
                         f"so its arguments must be known at compile time", pos)
        if all_ct and pv.node.ret is None and pv.node.body is not None and recv is None \
                and not self.ct_unsafe.get(id(pv)):
            # a guard (`std.require(T, .int)`, or a bundle of them): every argument is
            # known and nothing comes back, so it runs here, at compile time, and a
            # failing one stops compilation at this call. One that can't run at
            # compile time (it prints, say) is an ordinary call.
            self.ct_probe = getattr(self, 'ct_probe', 0) + 1      # `ct` lets NotComptime through
            try:
                self.arg_trail = guard_trail
                self.ct_call(pv, ct_args, pos)
                return V(None, T.VOID, ct=VOIDV)
            except NotComptime:
                self.ct_unsafe[id(pv)] = True
            finally:
                self.ct_probe -= 1
        if any(isinstance(a, ProcVal) and a.closure is not None for a in ct_args):
            self.check_exclusive(ct_args, args, node.func.target if recv is not None and isinstance(node.func, A.Member) else None, scope)
        inst = self.instance(pv, tuple(ct_args), pos)
        return self.emit_call(inst, node, scope, recv, pre_args, self.ct_param_indices(pv, inst))

    def check_exclusive(self, ct_args, args, recv, scope):
        """A closure given in a call may write a local only if no argument of
        the same call reaches that local through a pointer (`x mut&`,
        `x&[..]`, `x.field&`): the callee could be using the pointer while
        the closure changes or moves what it points to (Swift's exclusivity,
        Rust's borrow, checked here at compile time)."""
        written = {}
        for a in ct_args:
            if isinstance(a, ProcVal) and a.closure is not None:
                names = written_names(a.node.body)
                for sym in a.closure.syms:
                    if sym.name in names:
                        written[id(sym)] = sym
        if not written:
            return
        nodes = list(args) + ([recv] if recv is not None else [])
        for arg in nodes:
            root, through_pointer = pointer_root(arg)
            if root is None or not through_pointer:
                continue
            sym = scope.find(root.name)
            if sym is not None and id(sym) in written:
                self.err(f"'{sym.name}' is changed by a closure given in this call, so it can't also be "
                         'passed by pointer to the same call', arg.pos,
                         ['the procedure could be using the pointer while the closure changes (or moves) '
                          f"'{sym.name}': pass one or the other, or copy what the procedure needs first"])

    def ct_call_runtime_proc(self, pv: ProcVal, params, sources, ct_args, psc, scope, pos, guard_trail=None) -> V:
        """Interprets an ordinary procedure call at compile time (constant
        initializers, `with` constraints). Raises NotComptime when an
        argument or a statement can't be evaluated."""
        vals, it = [], iter(ct_args)
        for i, p in enumerate(params):
            if self.is_type_param(p, psc):
                vals.append(next(it))
            elif i < len(sources):
                kind, src = sources[i]
                if kind == 'recv':
                    if not src.is_ct:
                        raise NotComptime(pos=pos)
                    vals.append(src.ct)
                else:
                    ptype = self.eval_type(p.type, psc) if p.type is not None else None
                    vals.append(self.gen_ct_value(src, scope, ptype).ct)
        self.arg_trail = guard_trail
        res = self.ct_call(pv, vals, pos)
        ret = self.eval_type(pv.node.ret, psc) if pv.node.ret is not None else T.VOID
        if isinstance(ret, T.OptT):         # `?u8`: null, or a value of the inner type
            inner = V('NULL', T.NULL, lit=None) if res is NULLV else self.ct_to_v(res, ret.elem, pos)
            code = self.coerce(inner, ret, pos) if self.fn is not None else None
            return V(code, ret, ct=res)
        return self.ct_to_v(res, ret if isinstance(ret, (T.IntT, T.FloatT)) else self.ct_type_of(res), pos)

    def ct_param_indices(self, pv: ProcVal, inst) -> list[int]:
        rt_nodes = [p for _, _, p in inst.params]
        return [i for i, p in enumerate(pv.node.params) if not any(p is q for q in rt_nodes)]

    def emit_call(self, inst, node: A.Call, scope, recv: V | None, pre_args, ct_indices) -> V:
        """Generates the C call of an instance, converting arguments and filling in defaults."""
        pos = node.pos
        self.need_rt(pos, f"call to '{inst.procval.name}'")
        under_try, self.try_operand = self.try_operand, False      # only this call, not its arguments
        sources = ([('v', recv)] if recv is not None else []) + \
            [('v', pre_args[i]) if pre_args and pre_args[i] is not None else ('n', a) for i, a in enumerate(node.args)]
        sources = [s for i, s in enumerate(sources) if i not in ct_indices]
        params = inst.params
        variadic = inst.ptype is not None and inst.ptype.variadic
        if len(sources) > len(params) and not variadic:
            self.err(f"too many arguments to '{inst.procval.name}'", pos)
        codes = []
        byref = self.byref_params(inst)
        for i, (pname, pt, pnode) in enumerate(params):
            if i < len(sources):
                kind, src = sources[i]
                if kind == 'v':
                    v = src
                    if recv is not None and v is recv and i == 0:
                        code = self.adapt_receiver(v, pt, pos, inst.procval.name)
                        codes.append(self.byref_arg(v, code, pt, getattr(v, 'node', None), scope)
                                     if i in byref else code)
                        continue
                else:
                    v = self.gen(src, scope, pt)
                code = self.coerce(v, pt, src.pos if kind == 'n' else pos)
                if i in byref:
                    code = self.byref_arg(v, code, pt, src if kind == 'n' else getattr(v, 'node', None), scope)
                codes.append(code)
            elif pnode is not None and pnode.default is not None:
                saved, self.call_site = self.call_site, pos     # for builtin.caller_location()
                try:
                    dv = self.gen(pnode.default, inst.scope, pt)
                finally:
                    self.call_site = saved
                code = self.coerce(dv, pt, pnode.default.pos)
                codes.append(self.byref_arg(dv, code, pt, None, scope) if i in byref else code)
            else:
                self.err(f"missing argument '{pname}' in call to '{inst.procval.name}'", pos)
        codes, checks = self.noalias_call(inst, codes, pos)
        for c in inst.envs:                                 # closures: their environments
            env = self.fn.closure_envs.get(id(c))
            if env is None:
                self.err(f"'{inst.procval.name}' uses local variables of a procedure, so it can only be called "
                         'there or in the procedures it is passed to', pos)
            if self.noalias_params(inst):
                self.err(f"'{inst.procval.name}' has `noalias` parameters, so it can't be given a closure", pos,
                         ['the closure may reach what a `noalias` pointer points to'])
            codes.append(env)
        var_types = []
        for kind, src in sources[len(params):]:            # C variadic arguments
            v = src if kind == 'v' else self.gen(src, scope)
            var_types.append(v.type)
            codes.append(self.c_vararg(v, src.pos if kind == 'n' else pos))
        if variadic and inst.procval.extern_name in cformat.FUNCTIONS and recv is None and not ct_indices:
            cformat.check_call(lambda m, p: self.err(m, p), inst.procval.extern_name, list(node.args),
                               [None] * len(params) + var_types, pos)
        call = f'{inst.cname}({", ".join(codes)})'
        if inst.procval.extern_name:
            self.audit('extern call', pos, f"'{inst.procval.extern_name}' (C's rules apply)")
            if self.stack_info is not None:     # C may call what it is given
                for pt in inst.ptype.params:
                    if self.is_proc_pointer(pt):
                        self.stack_info.to_c.add(self.stack_key(pt))
        if checks:                                          # noalias overlap checks (noalias.py)
            call = f'({checks}, {call})'
        if recv is not None and isinstance(node.func, A.Member):
            self.moved_container(node.func.target, inst, scope, pos)
        self.check_thread_call(inst, node, recv, scope, pos)
        lit = inst.procval.node if isinstance(inst.procval.node, A.ProcLit) else None
        undefined = self.undefined_params(lit) if lit is not None else ()
        released = self.released_params(lit) if lit is not None else ()
        if undefined or released:           # `x mut&.drop(a)`, `a.free(s)`: x, s undefined from here on
            arg_nodes = ([node.func.target if isinstance(node.func, A.Member) else None] if recv is not None else []) \
                + list(node.args)
            arg_nodes = [a for i, a in enumerate(arg_nodes) if i not in ct_indices]
            for i, (pname, _, _) in enumerate(params):
                if i < len(arg_nodes) and arg_nodes[i] is not None:
                    if pname in undefined:
                        self.undefine_arg(arg_nodes[i], scope)
                    if pname in released:
                        self.release_arg(arg_nodes[i], scope, inst.procval.name)
        sources = self.pointer_sources(inst) if lit is not None and self.fn is not None else None
        if sources:                         # `id(x&)` returns x's address (the lifetime rules)
            arg_nodes = ([node.func.target if isinstance(node.func, A.Member) else None] if recv is not None else []) \
                + list(node.args)
            arg_nodes = [a for i, a in enumerate(arg_nodes) if i not in ct_indices]
            given = [arg_nodes[i] if i < len(arg_nodes) else None
                     for i, (pname, _, _) in enumerate(params) if pname in sources]
            if given and all(a is not None for a in given):
                node.returns_from = (inst.procval.name, given)
        if self.error_traces and not under_try and self.is_error_union(inst.ret):
            # the caller handles the error itself: forget where it came from
            call = (f'({{ size_t tl_ = nox_trace_len; {self.ctype(inst.ret)} r_ = {call}; '
                    f'nox_trace_len = tl_; r_; }})')
        return V(call, inst.ret)

    def c_vararg(self, v: V, pos) -> str:
        """An argument for the `..` of a C function: C's default promotions
        (small integers to `int`, `f32` to `double`) apply, and only what C
        can receive there is allowed: numbers, bools and pointers."""
        t = v.type
        if t is T.UNTYPED_INT or t is T.UNTYPED_FLOAT:
            dt = self.default_type(v, pos)
            return self.coerce(v, dt, pos)
        if isinstance(t, (T.IntT, T.FloatT, T.BoolT, T.ManyPtrT)) or \
                (isinstance(t, T.PtrT) and not t.is_slice and not T.is_zero_ptr(t)) or \
                (isinstance(t, T.OptT) and t.is_ptr_like):
            if isinstance(t, T.IntT) and t.bits > 64:
                self.err(f"a '{t}' can't be passed to C's `..`", pos)
            return v.code if v.code is not None else self.coerce(v, self.default_type(v, pos), pos)
        if T.is_zero_ptr(t):
            self.err(f"a pointer to a zero-sized type ('{t}') can't be passed to C: it has no bits", pos)
        if isinstance(t, T.PtrT) and t.is_slice:
            self.err(f"a slice ('{t}') can't be passed to C's `..`: pass its `.ptr` (and its `.len`)", pos,
                     ['C strings also need a terminating zero: `"text\\x00"&.ptr`'])
        self.err(f"a '{t}' can't be passed to C's `..`: only numbers, bools and pointers", pos)

    def adapt_receiver(self, v: V, pt: T.Type, pos, name) -> str:
        """Receiver conversion: exact, pointer -> value (auto deref) or coercion."""
        t = v.type
        if t is pt:
            return v.code
        method = name.rsplit('.', 1)[-1]          # `List(T).len` is called as `x&.len()`
        if isinstance(t, T.PtrT) and not t.is_slice and (t.elem is pt or isinstance(t.elem, T.PtrT) and t.elem.elem is pt):
            # dereferencing is always written out too
            self.err(f"'{name}' takes its receiver by value; dereference the pointer: `x*.{method}(...)`", pos)
        if isinstance(pt, T.PtrT) and pt.elem is t:
            # taking an address is always written out
            how = 'x mut&' if pt.mut else 'x&'
            self.err(f"'{name}' takes a {'mutable ' if pt.mut else ''}pointer receiver; call it as `{how}.{method}(...)`", pos)
        if not self.coercible(v, pt, pos):
            # a declaration attached to the type whose first parameter isn't the receiver (`Point.new`)
            base = t
            while isinstance(base, T.PtrT) and not base.is_slice:
                base = base.elem
            self.err(f"'{method}' can't be called on a '{t}': its first parameter is a '{pt}'", pos,
                     [f"call it on the type: `{base}.{method}(...)`"])
        return self.coerce(v, pt, pos)

    def call_generic(self, gvs, node: A.Call, scope, expected, recv, partial=None) -> V:
        """Infers the generic parameters of a call from its argument types, then calls the instance."""
        pos = node.pos
        errors = []
        arg_vs = None
        for gv in gvs:
            vnode = gv.value_node
            if not isinstance(vnode, A.ProcLit):
                self.err(f"'{gv.name}' is not a procedure", pos)
            params = {n for n, _ in gv.params}
            b = dict(partial) if isinstance(partial, dict) else {}
            if arg_vs is None:
                arg_vs = [None if self.is_ct_only_arg(a, scope) else self.gen(a, scope) for a in node.args]
            plist = vnode.params
            srcs = ([recv] if recv is not None else []) + arg_vs
            ok = True
            deferred = []
            for p, a in zip(plist, srcs):
                if a is None or p.type is None:
                    continue
                at = self.settle_default(a.type)
                if a.lit or is_untyped(at):
                    if a.lit == 'null' or at is T.ENUMLIT or at is T.NULL:
                        continue
                    deferred.append((p, a))
                    continue
                if at.is_comptime_only:
                    continue
                if not self.unify(p.type, at, params, b, gv.scope):
                    if a is recv and isinstance(at, T.PtrT) and self.unify(p.type, at.elem, params, b, gv.scope):
                        continue
                    ok = False
                    errors.append(f"argument of type '{at}' does not match parameter '{p.name}'")
                    break
            if ok:
                for p, a in deferred:
                    if isinstance(p.type, A.Name) and p.type.name in params and p.type.name in b:
                        continue
                    if not self.mentions(p.type, params):
                        continue          # a concrete parameter type: the literal converts at the call
                    at = self.default_type(a, a.node.pos if a.node else pos)
                    if not self.unify(p.type, at, params, b, gv.scope):
                        ok = False
                        errors.append(f"argument of type '{at}' does not match parameter '{p.name}'")
                        break
            # comptime type args: `T: type` style params in generic procs
            for i, p in enumerate(plist):
                if p.name in params or not isinstance(p.type, A.Name):
                    continue
            if not ok:
                continue
            if not all(n in b for n in params):
                missing = [n for n in params if n not in b]
                errors.append(f"cannot infer '{missing[0]}'")
                continue
            pv, _ = self.instantiate_generic(gv, b, pos)
            pre = arg_vs
            return self.call_proc(pv, node, scope, expected, recv, pre_args=pre)
        self.err(f"no matching instance of '{gvs[0].name}' for this call", pos, errors[:3])

    def is_ct_only_arg(self, node, scope) -> bool:
        if isinstance(node, (A.Name, A.Member, A.PtrType, A.ArrayType, A.OptType, A.SliceType,
                             A.ManyPtrType, A.Call)):
            try:
                v = self.gen_ct_value(node, scope)
                return v.type is T.TYPE or v.type is T.COMPTIME
            except (NotComptime, CompileError):
                return False
        return False

    def call_type_member(self, tm: TypeMember, node: A.Call, scope) -> V:
        """`T.from(x)`: explicit numeric and pointer conversions
        (checked for integers); `T.truncate(x)`: the low bits of an integer."""
        t = tm.type
        pos = node.pos
        if tm.name.startswith('has.'):
            return self.call_has(tm, node, scope)
        if len(node.args) != 1:
            self.err(f"'{t}.{tm.name}' takes exactly one argument", pos)
        if tm.name == 'supports':
            ops = self.builtin_type('Operation')
            arg = self.gen_ct_value(node.args[0], scope, ops).ct
            if not (isinstance(arg, UnionVal) and arg.type is ops):
                self.err(f"'{t}.supports' takes a 'builtin.Operation'", node.args[0].pos,
                         ['operations: ' + ', '.join(f'.{v.name}' for v in ops.variants)])
            supported = self.type_supports(t)
            unknown = supported - {v.name for v in ops.variants}
            if unknown:
                self.err(f"lib/builtin.nox: 'Operation' lacks {', '.join(sorted(unknown))}, which the compiler uses", pos)
            ok = arg.variant in supported
            return V('true' if ok else 'false', T.BOOL, ct=ok)
        if tm.name == 'bitcast':
            return self.bitcast(self.gen(node.args[0], scope), t, node.args[0].pos)
        if tm.name == 'tag_of':          # `U.tag_of(u)`: stage 1's spelling of `u.tag`
            v = self.gen(node.args[0], scope, t)
            if isinstance(v.type, T.PtrT) and not v.type.is_slice or v.is_ct and v.type is t:
                return self.member(v, 'tag', node, scope)
            return self.member(V(self.coerce(v, t, pos), t, ct=v.ct if v.is_ct else None), 'tag', node, scope)
        if tm.name == 'splat':
            return self.vec_splat(t, node, scope)
        v = self.gen(node.args[0], scope, t)
        s = self.settle_default(v.type)
        if tm.name == 'from' and (isinstance(t, T.VecT) or isinstance(s, T.VecT)):
            self.need_rt(pos)
            return self.vec_convert(v, t, node.args[0].pos)
        if tm.name == 'unconst':
            return self.unconst(v, s, t, pos)
        if tm.name == 'truncate':
            if not (isinstance(s, T.IntT) or s is T.UNTYPED_INT):
                self.err(f"'{t}.truncate' expects an integer, found '{s}'", pos)
            if v.is_ct:
                return self.ct_to_v(self.wrap_int(v.ct, t), t, pos)
            return V(self.int_wrap(t, f'(({t.ctype})({v.code}))'), t)
        if v.is_ct and isinstance(v.ct, (int, *floats.FLOATS)) and not isinstance(v.ct, bool) and isinstance(t, (T.IntT, T.FloatT)):
            val = v.ct
            if isinstance(t, T.IntT):
                val = int(val)              # floats truncate toward zero
                if not t.min <= val <= t.max:
                    self.err(f"value {v.ct} does not fit in '{t}' ({t.min}..{t.max}); "
                             f"use {t}.truncate(x) to keep the low bits", pos)
            else:
                val = floats.round_for(val, t)           # to the precision of the type
            return self.ct_to_v(val, t, pos)
        self.need_rt(pos)
        ok = False
        zero = s if T.is_zero_ptr(s) or isinstance(s, T.OptT) and T.is_zero_ptr(s.elem) else \
            t if T.is_zero_ptr(t) or isinstance(t, T.OptT) and T.is_zero_ptr(t.elem) else None
        if zero is not None and s is not t:
            self.err(f"a pointer to a zero-sized type ('{zero}') has no address to convert: "
                     f"it has no bits at all", pos,
                     ['give the type a field, or use a pointer to something with a size'])
        if isinstance(s, (T.IntT, T.FloatT)) and isinstance(t, T.IntT):
            return V(self.int_convert(v.code, s, t, pos), t)
        if (isinstance(s, (T.IntT, T.FloatT)) or s is T.BOOL) and isinstance(t, (T.IntT, T.FloatT)):
            ok = True
        elif isinstance(s, (T.PtrT, T.ManyPtrT, T.OptT)) and isinstance(t, T.IntT) and t.bits >= self.tgt.pointer_bits:
            ok = not (isinstance(s, T.PtrT) and s.is_slice)
        elif (isinstance(s, T.IntT) or s is T.UNTYPED_INT) and isinstance(t, (T.PtrT, T.ManyPtrT, T.OptT)):
            ok = True
            self.audit('pointer cast', pos, f"'{t}' from the integer '{s}'")
        elif isinstance(s, (T.PtrT, T.ManyPtrT, T.OptT, T.ProcT)) and isinstance(t, (T.PtrT, T.ManyPtrT, T.OptT, T.ProcT)):
            if self.is_scalar_c(s) and self.is_scalar_c(t):
                ok = True
                if self.stack_info is not None and self.is_proc_pointer(s) and self.is_proc_pointer(t):
                    self.stack_info.alias(self.stack_key(t), self.stack_key(s))
                self.no_added_mut(s, t, pos)
                self.no_niche_cast(s, t, pos)
                self.audit_pointer_cast(s, t, pos)
            elif isinstance(s, T.PtrT) and s.is_slice and isinstance(t, T.PtrT) and t.is_slice:
                self.no_added_mut(s, t, pos)
                self.no_niche_cast(s, t, pos)
                self.audit_pointer_cast(s, t, pos)
                self.complete(t)
                es, et = self.sizeof(s.elem.elem, pos), self.sizeof(t.elem.elem, pos)
                tmp = self.fn.tmp('c')
                return V(f'({{ __typeof__({v.code}) {tmp} = {v.code}; ({self.ctype(t)}){{ ({self.ctype(t.elem.elem)} *){tmp}.ptr, {tmp}.len * {es} / {et} }}; }})', t)
        elif s is t:
            return V(v.code, t)
        elif v.lit or s is T.UNTYPED_INT or s is T.UNTYPED_FLOAT:
            return V(self.coerce(v, t, pos), t)
        if not ok:
            self.err(f"cannot convert '{s}' to '{t}'", pos)
        code = f'(({self.ctype(t)})({self.coerce(v, s, pos) if v.lit is None else v.code}))'
        if isinstance(t, (T.PtrT, T.ManyPtrT)) and (isinstance(s, (T.IntT, T.OptT)) or s is T.UNTYPED_INT):
            # a pointer is never null (`?*T` is the one that may be): `(*T).from(0)`,
            # `([*]u8).from(c_pointer)` of a null one
            if v.is_ct and v.ct == 0:
                self.err(f"'{t}' is never null: convert to '?{t}'", pos)
            if self.safe:
                tmp = self.fn.tmp('nn')
                code = (f'({{ __typeof__({code}) {tmp} = {code}; if (!{tmp}) '
                        f'{self.fail("null pointer", pos)}; {tmp}; }})')
        tp = t.elem if isinstance(t, T.OptT) else t
        sp = s.elem if isinstance(s, T.OptT) else s
        if isinstance(tp, (T.PtrT, T.ManyPtrT)) and not isinstance(tp.elem, T.ProcT) and self.safe:
            # a pointer that needs more alignment than the value guarantees
            # (`(*u32).from(bytes.ptr)`, `(*T).from(address)`): checked, as Zig's @alignCast
            want = self.known_align(tp)
            have = self.known_align(sp) if isinstance(sp, (T.PtrT, T.ManyPtrT)) else 1
            if have < want:
                tmp = self.fn.tmp('al')
                addr = f'{tmp}.ptr' if isinstance(tp, T.PtrT) and tp.is_slice else tmp
                code = (f'({{ __typeof__({code}) {tmp} = {code}; if ((uintptr_t){addr} % {want}) '
                        f'{self.fail("incorrect alignment", pos)}; {tmp}; }})')
        return V(code, t)

    @staticmethod
    def pointer_mut(t: T.Type) -> bool | None:
        """Whether a pointer (or optional pointer) type writes: None for
        other types (procedure pointers, integers)."""
        t = t.elem if isinstance(t, T.OptT) else t
        return t.mut if isinstance(t, (T.PtrT, T.ManyPtrT)) else None

    def no_added_mut(self, s: T.Type, t: T.Type, pos) -> None:
        """`T.from` between pointers never makes a read-only pointer writable:
        that is `unconst`, kept apart so it can't happen by accident (Zig's
        @constCast apart from @ptrCast)."""
        if self.pointer_mut(t) and self.pointer_mut(s) is False:
            tn, plain = self.type_call_name(t), self.with_mut(t, False)
            how = f"`{tn}.unconst(p)`" if self.with_mut(s, True) is t else \
                f"`{tn}.unconst({self.type_call_name(plain)}.from(p))`"
            self.err(f"'{tn}.from' can't make the read-only '{s}' writable", pos,
                     [f"use {how}; writing memory that is really read-only (a string literal, "
                      f"a constant) is undefined behaviour"])

    @staticmethod
    def cast_pointee(t: T.Type) -> T.Type | None:
        """What a pointer, many-item pointer or slice (or an optional one)
        points to, arrays taken apart (`[4]bool` -> `bool`); None for others."""
        t = t.elem if isinstance(t, T.OptT) else t
        if not isinstance(t, (T.PtrT, T.ManyPtrT)):
            return None
        e = t.elem.elem if isinstance(t, T.PtrT) and t.is_slice else t.elem
        while isinstance(e, T.ArrayT):
            e = e.elem
        return None if isinstance(e, T.ProcT) else e

    def no_niche_cast(self, s: T.Type, t: T.Type, pos) -> None:
        """`T.from` between pointers to two different types never makes a
        pointer to a type with invalid bit patterns (a niche: `bool`, an
        odd-width integer, a tagged union, an optional, anything holding a
        pointer), which would read whatever the other type left there.
        Untyped memory (bytes: `[*]u8`, `*[]u8`) converts to anything: it is
        how allocators and C hand out memory."""
        sp, tp = self.cast_pointee(s), self.cast_pointee(t)
        if sp is None or tp is None or sp is tp or isinstance(sp, T.IntT) and sp.bits == 8:
            return
        if isinstance(sp, T.UnsizedT) or isinstance(tp, T.UnsizedT) or self.niche_of(tp) is None:
            return
        if self.starts_with(tp, sp) or self.starts_with(sp, tp):
            return          # a struct.ordered and its first field (`(*mut File.Writer).from(w)`)
        tn = self.type_call_name(t)
        self.err(f"'{tn}.from' can't turn a pointer to '{sp}' into one to '{tp}': "
                 f"'{tp}' has invalid bit patterns, which a '{sp}' may hold", pos,
                 [f"go through bytes if the memory really holds a '{tp}': "
                  f"`{tn}.from(([*]u8).from(p))`"])

    def audit_pointer_cast(self, s: T.Type, t: T.Type, pos) -> None:
        """For `noxc audit`: a `T.from` between pointers to different types
        (the memory is trusted to hold a value of the new one). Viewing
        anything as bytes is left out: every byte pattern is a `u8`."""
        sp, tp = self.cast_pointee(s), self.cast_pointee(t)
        if sp is None or tp is None or sp is tp or isinstance(tp, T.IntT) and tp.bits == 8:
            return
        self.audit('pointer cast', pos, f"'{s}' to '{t}' (the memory must hold a '{tp}')")

    @staticmethod
    def starts_with(outer: T.Type, inner: T.Type) -> bool:
        """Whether `inner` is the first field of the `struct.ordered` `outer`
        (or of its first field, and so on): both start at the same address."""
        while isinstance(outer, T.StructT) and outer.ordered and outer.fields:
            outer = outer.fields[0].type
            if outer is inner:
                return True
        return False

    @staticmethod
    def type_call_name(t: T.Type) -> str:
        """A type as written before `.from`: `i32`, `(*mut u8)`."""
        n = str(t)
        return n if n[:1].isalpha() or n[:1] == '_' else f'({n})'

    @staticmethod
    def with_mut(t: T.Type, mut: bool) -> T.Type:
        """The pointer (or optional pointer) type `t`, writable or not."""
        if isinstance(t, T.OptT):
            return T.opt(CallMixin.with_mut(t.elem, mut))
        make = T.ptr if isinstance(t, T.PtrT) else T.manyptr
        return make(t.elem, mut, t.align, t.volatile)

    def unconst(self, v: V, s: T.Type, t: T.Type, pos) -> V:
        """`(*mut T).unconst(p)`: the read-only pointer `p` (a `*T`), writable.
        Nothing else may change; writing through it is undefined behaviour
        when the memory really is read-only."""
        if not self.pointer_mut(t):
            self.err(f"'{self.type_call_name(t)}.unconst' makes a pointer writable: name a `mut` pointer type", pos,
                     [f"`{self.type_call_name(self.with_mut(t, True))}.unconst(p)`"])
        if self.pointer_mut(s) is None or self.with_mut(s, True) is not t:
            self.err(f"'{self.type_call_name(t)}.unconst' expects '{self.with_mut(t, False)}', found '{s}'", pos,
                     ['it only adds `mut`; change the type with `T.from` first'])
        if s is t:
            return V(v.code, t)
        self.need_rt(pos)
        self.audit('unconst', pos, f"'{s}' made writable")
        return V(f'(({self.ctype(t)})({v.code}))', t)

    # ------------------------------------------------------------ bit casts
    def bit_layout(self, t: T.Type) -> int | None:
        """The size in bits of a type with a well-defined memory layout, which
        `bitcast` accepts: numbers, bool, `struct.packed`, `struct.ordered`,
        `union.raw` and arrays of those. None for the others (pointers, plain
        structs, tagged unions, optionals, slices, tuples, procedures)."""
        if isinstance(t, (T.IntT, T.FloatT)):
            return t.bits
        if t is T.BOOL:
            return 1
        if isinstance(t, T.ArrayT):
            n = self.bit_layout(t.elem)
            return None if n is None or n != self.sizeof(t.elem, None) * 8 else n * t.length
        if isinstance(t, (T.StructT, T.UnionT)):
            t.resolve()
        if isinstance(t, T.StructT) and (t.packed or t.ordered):
            if any(self.bit_layout(f.type) is None for f in t.fields):
                return None
            return sum(self.bit_layout(f.type) for f in t.fields) if t.packed else self.sizeof(t, None) * 8
        if isinstance(t, T.UnionT) and t.raw:
            if any(v.has_payload and self.bit_layout(v.type) is None for v in t.variants):
                return None
            return self.sizeof(t, None) * 8
        return None

    def bitcast(self, v: V, t: T.Type, pos) -> V:
        """`T.bitcast(x)`: the same bits, seen as a `T` (Zig's `@bitCast`).
        Both types need the same size in bits and a well-defined layout."""
        s = self.settle_default(v.type) if not v.lit else self.default_type(v, pos)
        if s in (T.UNTYPED_INT, T.UNTYPED_FLOAT) or (v.lit and v.lit not in ('array',)):
            self.err(f"'{t}.bitcast' needs a value of a sized type, not a literal: "
                     f"give it one first (`x: f32 = 1.5; {t}.bitcast(x)`)", pos)
        for side, what in ((s, 'value'), (t, 'target')):
            if self.bit_layout(side) is None:
                ptr = isinstance(side, (T.PtrT, T.ManyPtrT)) or isinstance(side, T.OptT) and side.is_ptr_like
                why = 'pointers convert with `T.from`' if ptr else \
                    'its memory layout is not fixed (use `struct.ordered` or `struct.packed`)'
                self.err(f"cannot bitcast {'from' if what == 'value' else 'to'} '{side}': {why}", pos)
        bits = self.bit_layout(s)
        if bits != self.bit_layout(t):
            self.err(f"'{s}' has {bits} bits and '{t}' has {self.bit_layout(t)}: a bitcast keeps the size", pos)
        scalar = lambda x: isinstance(x, T.IntT) or x is T.BOOL or isinstance(x, T.FloatT) and x.bits in (16, 32, 64)  # noqa: E731
        if v.is_ct and isinstance(v.ct, (int, *floats.FLOATS)) and scalar(s) and scalar(t):
            return self.ct_to_v(self.ct_bitcast(v.ct, s, t, pos), t, pos)
        self.need_rt(pos)
        self.complete(s)
        self.complete(t)
        code = self.coerce(v, s, pos)
        nbytes = (bits + 7) // 8
        tmp, res = self.fn.tmp('bc'), self.fn.tmp('bc')
        if not isinstance(s, T.IntT) and s is not T.BOOL and not isinstance(t, T.IntT) and t is not T.BOOL:
            # same bytes in memory (floats, arrays, raw/packed structs)
            return V(f'({{ {self.ctype(s)} {tmp} = {code}; {self.ctype(t)} {res}; '
                     f'__builtin_memcpy(&{res}, &{tmp}, {nbytes}); {res}; }})', t)
        u = T.primitive(f'u{bits}')                 # the bits, as an unsigned integer
        if isinstance(s, T.IntT) or s is T.BOOL:
            get = f'{u.ctype} {tmp} = ({u.ctype})({code});'
            if isinstance(s, T.IntT) and s.signed and s.odd:
                get += f' {tmp} &= {self.int_code(u.max, u)};'
        else:
            src = self.fn.tmp('bc')
            get = f'{self.ctype(s)} {src} = {code}; {u.ctype} {tmp} = 0; __builtin_memcpy(&{tmp}, &{src}, {nbytes});'
        if t is T.BOOL:
            put = f'({tmp} != 0)'
        elif isinstance(t, T.IntT):
            put = self.int_wrap(t, f'(({t.ctype}){tmp})') if t.signed and t.odd else f'(({t.ctype}){tmp})'
        else:
            put = f'({{ {self.ctype(t)} {res}; __builtin_memcpy(&{res}, &{tmp}, {nbytes}); {res}; }})'
        return V(f'({{ {get} {put}; }})', t)

    def ct_bitcast(self, val, s: T.Type, t: T.Type, pos):
        """A bitcast of a number known at compile time (16-, 32- and 64-bit floats)."""
        import struct
        fmt = {16: 'e', 32: 'f', 64: 'd'}
        if isinstance(s, T.FloatT):
            raw = int.from_bytes(struct.pack('<' + fmt[s.bits], float(val)), 'little')
        else:
            raw = int(val) & ((1 << s.bits) - 1)
        if isinstance(t, T.FloatT):
            return struct.unpack('<' + fmt[t.bits], raw.to_bytes(t.bits // 8, 'little'))[0]
        if t is T.BOOL:
            return raw != 0
        return self.wrap_int(raw, t)

    @staticmethod
    def wrap_int(val, t):
        val &= (1 << t.bits) - 1
        if t.signed and val > t.max:
            val -= 1 << t.bits
        return val


def written_names(node, out=None) -> set:
    """The names whose variables a piece of syntax may change: targets of
    assignments and of `mut&`, through fields and elements (not through a
    dereference), nested procedures included."""
    import dataclasses
    if out is None:
        out = set()
    target = None
    if isinstance(node, A.Assign):
        target = node.target
    elif isinstance(node, (A.AddrOf, A.ManyPtrOf)) and node.mut:
        target = node.target
    elif isinstance(node, A.Bind) and isinstance(node.capture, A.Name):
        target = node.capture
    while isinstance(target, (A.Member, A.Index)):
        target = target.target
    if isinstance(target, A.Name):
        out.add(target.name)
    if isinstance(node, list):
        for x in node:
            written_names(x, out)
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            if f.name != 'pos':
                written_names(getattr(node, f.name), out)
    return out


def pointer_root(node):
    """The variable an argument points into (`x&`, `x mut&[..]`,
    `x.f&`, `x[&]`), and whether a pointer is taken on the way."""
    pointer = False
    while True:
        if isinstance(node, (A.AddrOf, A.ManyPtrOf)):
            pointer = True
            node = node.target
        elif isinstance(node, (A.Member, A.Index)):
            node = node.target
        else:
            break
    return (node if isinstance(node, A.Name) else None), pointer
