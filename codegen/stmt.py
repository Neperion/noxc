"""Procedure bodies and statements.

Control flow is lowered to C blocks and `goto` labels so that `defer`s run
on every exit path: block end, `return`, `break`, `continue` and `try`.
Each scope keeps its defers; leaving scopes emits them in reverse order.
"""
from __future__ import annotations

import dataclasses
import os

from .context import FuncCtx
from .program import LINE_RESET, env_param_names, line_directive
from .ctypes import sanitize
from .noalias import pointer_kind
from ..errors import CompileError
from ..sema import types as T
from ..sema.values import VOIDV, EnumVal, NamespaceVal, NotComptime, Scope, Sym, UnionVal, V
from ..syntax import ast as A


def ast_children(n):
    """The nodes directly inside a syntax node, in source order."""
    for v in vars(n).values():
        if isinstance(v, (A.Node, A.SwitchArm, A.ForItem, A.FieldInit)):
            yield v
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, (A.Node, A.SwitchArm, A.ForItem, A.FieldInit)):
                    yield x


def mentions(n, name: str) -> bool:
    if isinstance(n, A.Name) and n.name == name:
        return True
    return any(mentions(c, name) for c in ast_children(n))


def mentioned_after(body, stmt, name: str) -> bool:
    """Whether `name` appears where it could run after `stmt`: later in a
    block around it, anywhere in a loop around it (or a labeled `switch`,
    which `continue` repeats), or in any `defer` of the procedure."""
    path = []

    def find(n) -> bool:
        if n is stmt:
            return True
        if isinstance(n, A.ProcLit):
            return False
        for c in ast_children(n):
            if find(c):
                path.append((n, c))
                return True
        return False
    if not find(body):
        return True

    def defers(n) -> bool:
        if isinstance(n, A.Defer) and mentions(n, name):
            return True
        return not isinstance(n, A.ProcLit) and any(defers(c) for c in ast_children(n))
    if defers(body):
        return True
    for parent, child in path:
        if isinstance(parent, (A.While, A.For)) or isinstance(parent, A.Switch) and parent.label:
            if mentions(parent, name):
                return True
        if isinstance(parent, A.Block):
            later = parent.stmts[parent.stmts.index(child) + 1:]
            if any(mentions(x, name) for x in later):
                return True
    return False


class StmtMixin:
    def compile_inst(self, inst):
        """Generates the C function of a procedure instance."""
        inst.compiled = True
        fn = self.infer_passes(lambda: self.compile_body(inst))
        start = end = ''
        node = getattr(inst.procval, 'node', None)
        if self.line_directives and getattr(node, 'pos', None) is not None and fn.lines:
            start, end = line_directive(node.pos.line, node.pos.file) + '\n', '\n' + LINE_RESET
        self.func_defs.append(start + self.proto(inst) + ' {\n' + '\n'.join(fn.lines) + '\n}' + end)

    def compile_body(self, inst) -> FuncCtx:
        """One pass over a procedure body (see InferMixin.infer_passes)."""
        pv = inst.procval
        fn = FuncCtx(inst.cname, inst.ret, inst)
        fn.safety = self.file_safety.get(pv.node.pos.file)     # (a file's top-level set_runtime_safety)
        saved = self.fn
        self.fn = fn
        try:
            sc = Scope(inst.scope, 'proc', func=fn)
            sc.self_type = inst.scope.self_type
            fn.root_scope = sc
            for c, n in zip(inst.envs, env_param_names(inst)):
                fn.closure_envs[id(c)] = n
            fn.assigned_names = self.assigned_names(pv.node.body)
            byref = self.byref_params(inst)
            noalias = self.noalias_params(inst)
            for i, (pname, pt, pnode) in enumerate(inst.params):
                if pname is None or pname == '_':
                    continue
                cname = f'p_{sanitize(pname)}'
                if i in byref:                  # taken by pointer, never written (byref.py)
                    cname = f'(*{cname})'
                elif i in noalias and pointer_kind(pt) == 'slice':  # a `restrict` slice (noalias.py)
                    cname = f'(*({self.ctype(pt)}*)&{cname})'
                psym = Sym('var', pname, type=pt, cname=cname, mut=i not in byref, func=fn,
                           pos=pnode.pos if pnode else None)
                psym.is_param = True
                sc.define(psym)
            self.block_body(pv.node.body.stmts, sc)
            for t, (at, local, _names) in fn.need_join.items():
                self.err(f"the thread '{t}' uses the address of '{local}' but is never joined in "
                         f"'{pv.name}'", at,
                         [f"'{local}' is gone once '{pv.name}' returns, and the thread may still be running: "
                          f"call `{t}.join()` before that"])
            ret = inst.ret
            if ret is not T.VOID and ret is not T.NORETURN:
                if not fn.dead and not getattr(fn, 'failed', False):   # (a failed `return` may be why)
                    # nothing is implied: `return .ok;`, `return null;` are written out
                    self.err(f"'{pv.name}' can reach its end without returning a value of type '{ret}'",
                             self.body_end(pv.node), [self.return_hint(ret)])
                fn.emit(self.fail(f"reached the end of \'{self.c_escape_str(pv.name)}\' without returning a value", None) + ';')
            elif ret is T.NORETURN:
                fn.emit(self.fail('a procedure returning Never returned', None) + ';')
        finally:
            self.fn = saved
        return fn

    def block_body(self, stmts, scope: Scope):
        saved = self.fn.safety                  # builtin.set_runtime_safety lasts until the block ends
        ended = None                            # the statement after which nothing runs
        warned = False                          # once per block
        if stmts:
            self.fn.first_stmt = (stmts[0], scope)   # where builtin.branch_hint may be
        for s in stmts:
            if ended is not None and not warned:
                what = {A.Return: '`return`', A.Break: '`break`', A.Continue: '`continue`'}.get(
                    type(ended), 'a call that never returns')
                self.warn('unreachable code', s.pos, [f'it comes after {what} (line {ended.pos.line})'])
                warned = True
            was_dead = self.fn.dead
            self.fn.current_stmt = s
            if self.recover:
                if not self.recovering_stmt(s, scope):
                    continue
            else:
                self.stmt(s, scope)
            # `break @label` on a labeled defer cancels it and goes on: only a
            # statement after which the code is dead counts
            if ended is None and not was_dead and self.fn.dead and \
                    isinstance(s, (A.Return, A.Break, A.Continue, A.ExprStmt)):
                ended = s
        self.emit_defers(scope)
        self.end_inner_addresses(scope)
        self.fn.safety = saved

    RECOVER_STATE = ('try_operand', 'meta_read', 'folding', 'call_site', 'trail_on', 'trail_parent', 'arg_trail')

    def recovering_stmt(self, s, scope) -> bool:
        """`check`: a statement that fails is reported and skipped, and the
        names it declares are poisoned, so their uses add no errors of
        their own. Returns whether it compiled."""
        fn = self.fn
        saved = (fn.lines, fn.indent, fn.in_defer, fn.safety,
                 [getattr(self, a, None) for a in self.RECOVER_STATE])
        try:
            self.stmt(s, scope)
            return True
        except CompileError as e:
            if getattr(e, 'guard', 0) == 2:
                raise                           # a guard of the procedure: the caller's error
            self.record_error(e)
        except RecursionError:
            self.record_error(CompileError('compiler recursion limit reached', s.pos))
        fn.lines, fn.indent, fn.in_defer, fn.safety, attrs = saved
        fn.failed = True
        self.failed_lines.add((s.pos.file, s.pos.line))
        for a, v in zip(self.RECOVER_STATE, attrs):
            if hasattr(self, a):
                setattr(self, a, v)
        for name in self.declared_names(s):
            scope.syms[name] = Sym('poison', name, pos=s.pos)
        return False

    @staticmethod
    def declared_names(s) -> list[str]:
        if not isinstance(s, A.Decl):
            return []
        t = s.target
        if isinstance(t, A.Name):
            return [t.name]
        if isinstance(t, A.TupleLit):
            return [x.name for x in getattr(t, 'items', getattr(t, 'elems', [])) if isinstance(x, A.Name)]
        return []

    # ------------------------------------------------------------ definite initialization
    def mark_written(self, node, scope, partial=False):
        """A write to `node` (a variable, or a field/element of one) counts as
        initializing the variable it is rooted at.

        Assigning the whole variable is tracked per path (`if c { x = 1; }`
        leaves `x` possibly uninitialized). Writing a field or an element, or
        handing out its memory (`x mut&`, `x[a..b]`), counts everywhere after
        it, even from inside a loop or a branch: that keeps the usual
        fill-a-buffer loops legal."""
        fn = self.fn
        if fn is None or not fn.uninit:
            return
        partial = partial or not isinstance(node, A.Name)
        while isinstance(node, (A.Member, A.Index)):
            node = node.target
        if isinstance(node, A.Name):
            sc = scope
            while sc is not None and node.name not in sc.syms:
                sc = sc.parent
            if sc is not None:
                sym = sc.syms[node.name]
                fn.uninit.discard(sym)
                if partial:
                    fn.touched.add(sym)

    def flow_state(self):
        return frozenset(self.fn.uninit), self.fn.dead, dict(self.fn.stale)

    def flow_set(self, state):
        self.fn.uninit, self.fn.dead = set(state[0]) - self.fn.touched, state[1]
        self.fn.stale = dict(state[2])

    def flow_join(self, states):
        """After branches: a variable is initialized only if every reachable
        branch initialized it, and a pointer may dangle if it does in any."""
        live = [st for st in states if not st[1]]
        stale = {}
        for st in live:
            stale.update(st[2])
        if live:
            self.flow_set((frozenset().union(*(st[0] for st in live)), False, stale))
        else:
            self.flow_set((frozenset(), True, {}))

    def flow_after_loop(self, entry):
        """After a loop: its body may not have run (nothing it initializes
        counts), but what it may have freed stays suspect."""
        stale = {**entry[2], **self.fn.stale}
        self.flow_set(entry)
        self.fn.stale = stale

    @staticmethod
    def std_thread_proc(inst) -> str | None:
        """The name of a procedure of lib/std/thread.nox (`Thread.spawn`), else None."""
        sc = inst.procval.scope
        while sc is not None and not getattr(sc, 'module', None):
            sc = sc.parent
        mod = os.path.normpath(sc.module) if sc is not None else ''
        return inst.procval.name if mod.endswith(os.path.join('std', 'thread.nox')) else None

    def check_thread_call(self, inst, node, recv, scope, pos):
        """A thread given the address of a local must be joined in the
        procedure that started it: the local is gone once it returns."""
        fn = self.fn
        name = self.std_thread_proc(inst) if fn is not None else None
        if name in ('join', 'detach', 'Thread.join', 'Thread.detach'):
            t = node.func.target if recv is not None and isinstance(node.func, A.Member) else None
            key = next((k for k, (_at, _l, names) in fn.need_join.items()
                        if isinstance(t, A.Name) and t.name in names), None)
            if key is not None:
                at, local, _names = fn.need_join.pop(key)
                if name.endswith('detach'):
                    self.err(f"detaches the thread '{t.name}', which uses the address of '{local}'", pos,
                             [f"'{local}' is gone once '{fn.inst.procval.name}' returns, and a detached "
                              f"thread may still be running then: join it instead"])
            return
        if name != 'Thread.spawn' or len(node.args) < 3 or not isinstance(node.args[2], A.TupleLit):
            return
        local = next((s for s in (self.local_address(e, scope) for e in node.args[2].elems) if s is not None), None)
        if local is None:
            return
        s = fn.current_stmt
        target = s.target if isinstance(s, (A.Decl, A.Assign)) and getattr(s, 'op', '=') == '=' else None
        if isinstance(s, A.ExprStmt) or isinstance(target, A.Name) and target.name == '_':
            self.err(f"starts a thread that uses the address of '{local.name}' and drops it", pos,
                     [f"keep the thread (`t := try Thread.spawn(...)`) and call `t.join()` before "
                      f"'{fn.inst.procval.name}' returns: '{local.name}' is gone then"])
        if isinstance(target, A.Name):
            fn.need_join[target.name] = (pos, local.name, self.flow_names(fn.inst.procval.node, target.name))

    @staticmethod
    def flow_names(proc_node, name: str) -> set:
        """`name` and the captures its value flows into (`if r.ok => t:`,
        `switch r { .ok => t: ... }`, `r? => t`), in a procedure's body."""
        names = {name}

        def root(n):
            while isinstance(n, (A.Member, A.Unwrap, A.Deref, A.AddrOf, A.Index)):
                n = n.target
            return n.name if isinstance(n, A.Name) else None

        def cap_name(c):
            c = c.target if isinstance(c, A.Decl) else c
            return c.name if isinstance(c, A.Name) and c.name != '_' else None

        def walk(x):
            if isinstance(x, A.Bind) and root(x.value) in names and cap_name(x.capture):
                names.add(cap_name(x.capture))
            if isinstance(x, A.Switch) and root(x.subject) in names:
                for arm in x.arms:
                    if arm.capture is not None and cap_name(arm.capture):
                        names.add(cap_name(arm.capture))
            if isinstance(x, list):
                for y in x:
                    walk(y)
            elif isinstance(x, (A.Node, A.SwitchArm, A.ForItem, A.FieldInit)):
                for y in vars(x).values():
                    if isinstance(y, (A.Node, list, A.SwitchArm)):
                        walk(y)
        walk(getattr(proc_node, 'body', None))
        return names

    def note_inner_address(self, sym, name, value, scope):
        """`p = x&;` with `x` declared in a block that `p` outlives: once
        that block ends, reading `p` reads memory that is gone."""
        held = self.local_address(value, scope)
        if held is None:
            return
        held_sc = p_sc = None
        sc = scope
        while sc is not None:
            if held_sc is None and sc.syms.get(held.name) is held:
                held_sc = sc
            if sc.syms.get(name) is sym:
                p_sc = sc
                break
            if sc.kind == 'proc':
                break
            sc = sc.parent
        if held_sc is not None and p_sc is not None and held_sc is not p_sc:
            self.fn.inner_address[sym] = (held, held_sc, value.pos)

    def end_inner_addresses(self, scope):
        """A block ends: the pointers to its locals kept outside it dangle."""
        fn = self.fn
        for p, (x, sc, at) in list(fn.inner_address.items()):
            if sc is scope:
                del fn.inner_address[p]
                fn.stale[p] = (f"'{p.name}' points to '{x.name}', which is gone since its block ended",
                               [f"'{p.name}' was given the address of '{x.name}' at {at}; declare '{x.name}' "
                                f"where '{p.name}' is, or copy the value out of the block"])

    def emit_defers(self, scope: Scope):
        for body, dscope, flag in reversed(scope.defers):
            self.emit_defer_body(body, dscope, flag)

    def emit_defer_body(self, body, dscope, flag):
        fn = self.fn
        fn.in_defer += 1
        try:
            if flag:
                fn.emit(f'if ({flag}) {{')
            else:
                fn.emit('{')
            fn.indent += 1
            sub = Scope(dscope, 'block')
            self.stmt(body, sub)
            self.emit_defers(sub)
            fn.indent -= 1
            fn.emit('}')
        finally:
            fn.in_defer -= 1

    def exit_scopes(self, scope: Scope, stop: Scope | None):
        """Emits defers from `scope` up to (not including) `stop`."""
        s = scope
        while s is not None and s is not stop:
            self.emit_defers(s)
            if s.kind == 'proc':
                break
            s = s.parent

    def stmt(self, node, scope: Scope):
        meth = getattr(self, 'stmt_' + type(node).__name__, None)
        if meth is None:
            self.err(f'{type(node).__name__} is not a statement', node.pos)
        if self.line_directives and node.pos is not None and self.fn is not None:
            # debuggers step through the Nox source: this statement's C comes from its line
            self.fn.lines.append(line_directive(node.pos.line, node.pos.file))
        meth(node, scope)

    def stmt_ExprStmt(self, node: A.ExprStmt, scope):
        """An expression used as a statement."""
        e = node.expr
        if isinstance(e, A.Bind):
            v = self.gen(e, scope)
            self.fn.emit(f'(void){v.code};')
            return
        v = self.gen(e, scope)
        if v.code is None:
            if v.is_ct and v.ct is not VOIDV and not isinstance(v.ct, (T.Type,)):
                return
            return
        if v.code == '':
            return
        if v.type is T.VOID or v.type is T.NORETURN:
            self.fn.emit(f'{v.code};')
            if v.type is T.NORETURN:
                self.fn.dead = True
        else:
            self.warn(f"the result of this expression ('{v.type}') is discarded", e.pos,
                      ['write `_ = ...;` to discard it on purpose'])
            if v.lit:
                return
            self.fn.emit(f'(void){v.code};')

    def stmt_Block(self, node: A.Block, scope):
        """`{ ... }` and labeled blocks `@l { ... }`."""
        fn = self.fn
        sc = Scope(scope, 'block')
        if node.label:
            sc.label = node.label
            sc.break_label = fn.tmp('brk')
        fn.emit('{')
        fn.indent += 1
        self.block_body(node.stmts, sc)
        fn.indent -= 1
        fn.emit('}')
        if sc.break_label:
            fn.emit(f'{sc.break_label}: ;')
            self.flow_join([self.flow_state()] + sc.flow_breaks)

    def local_cname(self, name: str) -> str:
        return self.fn.tmp(sanitize(name))

    def stmt_Decl(self, node: A.Decl, scope: Scope):
        """Local declarations: constants (types, procedures), variables, statics, externs and attachments."""
        fn = self.fn
        if isinstance(node.value, A.Undefined):           # `x: T = undefined;` is `x: T;`
            if node.type is None:
                self.err('`undefined` has no type to give: `x: T = undefined;`', node.value.pos)
            node = dataclasses.replace(node, value=None)
            started_undefined = True
        else:
            started_undefined = False
        if isinstance(node.target, A.Name) and node.target.name == '_':
            self.underscore_declared(node.pos, '`_ = value;`')
        if node.is_extern:
            sym = Sym('lazy', node.target.name, node=node, scope=scope, pos=node.pos)
            scope.define(sym)
            self.resolve_sym(sym, node.pos)
            return
        if isinstance(node.target, A.TupleLit):
            self.destructure(node.target, node.value, scope, node.pos)
            return
        if isinstance(node.target, A.Member):
            owner = self.ct(node.target.target, scope)
            sub = Scope(scope, 'namespace')
            if isinstance(owner, T.Type):
                sub.self_type = owner
                ns = self.ext_sym(scope, owner, node.pos).ext.ns if T.is_primitive(owner) else owner.ns
                ns[node.target.name] = Sym('lazy', node.target.name, node=node, scope=sub, pos=node.pos)
            elif isinstance(owner, NamespaceVal):
                owner.scope.syms[node.target.name] = Sym('lazy', node.target.name, node=node, scope=sub, pos=node.pos)
            else:
                self.err('can only attach declarations to types and namespaces', node.pos)
            return
        if not isinstance(node.target, A.Name):
            self.err('invalid declaration', node.pos)
        name = node.target.name
        declared = None
        type_node, align = self.split_align(node.type, scope)
        if type_node is not None:
            tv = self.ct(type_node, scope, T.TYPE)
            if isinstance(tv, tuple) and tv and tv[0] == 'infer_array':
                declared = ('infer', tv[1])
            else:
                declared = self.as_type(tv, type_node.pos)
        if isinstance(declared, tuple):
            v = self.gen(node.value, scope, None) if node.value is not None else None
            if v is None or v.lit not in ('array', 'str', 'tuple'):
                self.err("'[.]T' needs an array literal initializer", node.pos)
            n = len(v.extra) if v.lit != 'str' else len(v.ct)
            declared = T.array(n, declared[1])
        if declared is T.TYPE and node.value is None:
            st = T.StructT(name)
            st.pending = True
            st._resolved = True
            scope.define(Sym('const', name, value=st, type=T.TYPE, pos=node.pos))
            return
        if node.value is not None and not node.is_static:
            # compile-time constants (types, procedures, namespaces)
            if declared is None or declared is T.TYPE or declared.is_comptime_only:
                v = self.gen(node.value, scope, declared)
                comptime_number = declared in (T.UNTYPED_INT, T.UNTYPED_FLOAT) and v.is_ct
                if comptime_number or v.lit == 'str' or (v.code is None and v.is_ct and
                                       (v.type in (T.TYPE, T.COMPTIME, T.NAMESPACE) or v.lit == 'proc'
                                        or v.type.is_comptime_only)):
                    self.name_value(v.ct, name)
                    vt = declared if comptime_number else v.type
                    scope.define(Sym('const', name, value=v.ct, type=vt, pos=node.pos))
                    return
            else:
                v = self.gen(node.value, scope, declared)
        elif node.value is not None:
            v = self.gen(node.value, scope, declared)
        else:
            v = None
        if v is not None and v.type is T.VOID:
            self.err(f"cannot declare '{name}' with no value (the expression returns nothing)", node.pos)
        if v is not None and v.type is T.NORETURN:
            fn.emit(f'{v.code};')
            return
        if declared is not None:
            t = declared
        elif v is None:
            t = None
        elif v.lit is None and v.type in (T.UNTYPED_INT, T.UNTYPED_FLOAT):
            t = self.local_numeric_type(v, node)
        else:
            t = (v.lit == 'array' and self.local_array_type(v, node)) or self.default_type(v, node.value.pos)
        cname = self.local_cname(name)
        sym = Sym('var', name, type=t, cname=cname, mut=True, func=fn, pos=node.pos, node=node)
        if t is None:
            # `x:;` -- type inferred from the first assignment
            fn.emit(f'/*decl {cname}*/')
            sym.decl_line = (fn.lines, len(fn.lines) - 1, fn.indent)
            scope.define(sym)
            return
        if t.is_comptime_only:
            notes = ['give it a sized type such as i32'] if t in (T.UNTYPED_INT, T.UNTYPED_FLOAT) else []
            self.err(f"variable '{name}' cannot have type '{t}' at runtime", node.pos, notes)
        self.no_kept_format(t, node.pos, f"variable '{name}'")
        self.complete(t)
        if align is not None:
            self.check_align(align, t, node.type.pos)
        aligned = self.align_attr(align)
        sym.align = align                       # `x&` is a `*align(N) T`
        if v is None and node.is_static and started_undefined:      # `static x: T = undefined;`
            fn.emit(f'static {"_Thread_local " if node.is_thread else ""}{self.ctype(t)} {cname}{aligned};')
        elif v is None and node.is_static:
            self.err(f"static '{name}' needs a value", node.pos,
                     ['nothing is zero-initialized implicitly; write `static name: T = value;`'])
        elif v is None:
            fn.emit(f'{self.ctype(t)} {cname}{aligned};')      # undefined until assigned
            if not (isinstance(t, T.ArrayT) and t.length == 0):
                fn.uninit.add(sym)
        else:
            code = self.coerce(v, t, node.value.pos)
            if node.is_thread:
                if not v.is_ct and not self.is_constant_data(node.value, scope):
                    self.err(f"the value of 'static.thread {name}' must be known at compile time", node.value.pos,
                             ['each thread starts with its own copy of it, set before any code runs'])
                fn.emit(f'static _Thread_local {self.ctype(t)} {cname}{aligned} = {code};')
            elif node.is_static and v.is_ct and self.is_c_constant(code):   # set by C
                fn.emit(f'static {self.ctype(t)} {cname}{aligned} = {code};')
            elif node.is_static:
                fn.emit(f'static {self.ctype(t)} {cname}{aligned};')
                fn.emit(f'static bool {cname}_init = false;')
                fn.emit(f'if (!{cname}_init) {{ {cname}_init = true; {cname} = {code}; }}')
            else:
                fn.emit(f'{self.ctype(t)} {cname}{aligned} = {code};')
                self.note_local_address(sym, node.value, scope)
                self.note_borrow(sym, node.value, scope)
        scope.define(sym)
        self.note_hover(node.target.pos, name, 'sym', sym)

    def destructure(self, target: A.TupleLit, value_node, scope, pos):
        """`(a:, b) = value;` on tuples, arrays and structs."""
        self.destructure_value(target, self.gen(value_node, scope), scope, pos)

    def destructure_value(self, target: A.TupleLit, v: V, scope, pos):
        """Takes `v` apart into the names of `target` (also the captures
        `=> (a:, b:)` of `if`, `while` and `switch`)."""
        t = self.default_type(v, pos)
        code = self.coerce(v, t, pos)
        tmp = self.hoist(t, code, pos)
        n = len(target.elems)
        if isinstance(t, T.TupleT):
            if len(t.elems) != n:
                self.err(f'cannot destructure {len(t.elems)} values into {n}', pos)
            parts = [(f'{tmp}.f{i}', e) for i, e in enumerate(t.elems)]
        elif isinstance(t, T.ArrayT):
            if t.length != n:
                self.err(f'cannot destructure {t.length} values into {n}', pos)
            parts = [(f'{tmp}.a[{i}]', t.elem) for i in range(n)]
        elif isinstance(t, T.StructT):
            fl = [f for f in t.fields if f.type is not T.VOID]
            if len(fl) != n:
                self.err(f'cannot destructure {len(fl)} fields into {n}', pos)
            parts = [(f'{tmp}.{self.field_cname(f.name)}', f.type) for f in fl]
        else:
            self.err(f"cannot destructure a value of type '{t}'", pos)
        for elem, (code_i, et) in zip(target.elems, parts):
            ev = V(code_i, et)
            if isinstance(elem, A.Decl) and isinstance(elem.target, A.Name) and elem.value is None:
                name = elem.target.name
                dt = self.eval_type(elem.type, scope) if elem.type is not None else et
                cname = self.local_cname(name)
                self.complete(dt)
                self.fn.emit(f'{self.ctype(dt)} {cname} = {self.coerce(ev, dt, elem.pos)};')
                scope.define(Sym('var', name, type=dt, cname=cname, mut=True, func=self.fn, pos=elem.pos))
            elif isinstance(elem, A.Name) and elem.name == '_':
                continue
            elif isinstance(elem, A.Decl) and isinstance(elem.target, A.Name) and elem.target.name == '_':
                self.underscore_declared(elem.pos, '`_` (without `:`)')
            else:
                self.assign_to(elem, ev, scope, elem.pos)

    def assign_undefined(self, node: A.Assign, scope):
        """`x = undefined;` (a local) or `p* = undefined;` (what a pointer
        points to): no value from here on. Reading `x` again before assigning
        it is a compile error (and `p* = undefined;` on a parameter in a
        procedure's body undefines the argument at its calls: see
        `undefined_params`). In debug and safe builds the bytes become 0xAA,
        as in Zig, so a read the compiler can't see stands out."""
        fn = self.fn
        if node.op != '=':
            self.err('`undefined` is only assigned with `=`', node.pos)
        target = node.target
        if isinstance(target, A.Name):
            sym = self.find_sym(target.name, scope)
            if sym is None or sym.kind != 'var' or sym.func is not fn:
                self.err(f"only a local variable can be made undefined, not '{target.name}'", target.pos)
            code = sym.cname
            if self.safe:
                fn.emit(f'memset(&{code}, 0xAA, sizeof {code});')
            if not fn.in_defer:
                fn.uninit.add(sym)
                fn.touched.discard(sym)
                fn.undefined_at[sym] = node.pos
            return
        if isinstance(target, A.Deref):
            saved, self.meta_read = self.meta_read, True
            try:
                p = self.gen(target.target, scope)
            finally:
                self.meta_read = saved
            if not (isinstance(p.type, T.PtrT) and not p.type.is_slice and p.type.mut):
                self.err(f"`p* = undefined;` needs a writable pointer ('*mut T'), not '{p.type}'", target.pos)
            if self.safe:
                fn.emit(f'memset({p.code}, 0xAA, sizeof *({p.code}));')
            return
        self.err('only a whole variable (`x = undefined;`) or what a pointer points to '
                 '(`p* = undefined;`) can be made undefined', target.pos)

    def undefined_params(self, lit: A.ProcLit) -> set[str]:
        """The parameters `p` of a procedure whose body ends with `p* =
        undefined;` among its own statements (not in a branch): after a call,
        what the argument `x mut&` pointed to is undefined."""
        cached = self.undef_cache.get(id(lit))
        if cached is not None:
            return cached
        out = set()
        names = {p.name for p in lit.params if p.name}
        body = lit.body.stmts if isinstance(lit.body, A.Block) else []
        for st in body:
            if isinstance(st, A.Assign) and st.op == '=' and isinstance(st.value, A.Undefined) \
                    and isinstance(st.target, A.Deref) and isinstance(st.target.target, A.Name) \
                    and st.target.target.name in names:
                out.add(st.target.target.name)
        self.undef_cache[id(lit)] = out
        return out

    def released_params(self, lit: A.ProcLit) -> set[str]:
        """The parameters `p` of a procedure whose body says `p = undefined;`
        among its own statements (not in a branch): the procedure frees what
        `p` points to (`Allocator.free`, `Allocator.destroy`), so after a call
        the variable passed as the argument is undefined: `a.free(s); a.free(s);`
        is an error, as a use after `drop` is."""
        key = ('released', id(lit))
        cached = self.undef_cache.get(key)
        if cached is not None:
            return cached
        names = {p.name for p in lit.params if p.name}
        body = lit.body.stmts if isinstance(lit.body, A.Block) else []
        out = {st.target.name for st in body
               if isinstance(st, A.Assign) and st.op == '=' and isinstance(st.value, A.Undefined)
               and isinstance(st.target, A.Name) and st.target.name in names}
        self.undef_cache[key] = out
        return out

    def release_arg(self, a, scope, callee: str = ''):
        """After a call that frees what a parameter points to: the local
        variable passed to it (`a.destroy(node)`) now points to freed memory,
        and reading it is an error until it is assigned again."""
        fn = self.fn
        if fn is None or fn.in_defer or not isinstance(a, A.Name):
            return
        sym = self.find_sym(a.name, scope)
        if sym is not None and sym.kind == 'var' and sym.func is fn:
            fn.uninit.add(sym)
            fn.touched.discard(sym)
            fn.undefined_at[sym] = f"{a.pos} (freed by '{callee}')" if callee else a.pos

    def undefine_arg(self, a, scope):
        """After a call: a variable passed as `x mut&` to a parameter the
        procedure leaves undefined is undefined (`list mut&.drop(a)`)."""
        fn = self.fn
        if fn is None or fn.in_defer:
            return
        if isinstance(a, A.AddrOf) and a.mut and isinstance(a.target, A.Name):
            sym = self.find_sym(a.target.name, scope)
            if sym is not None and sym.kind == 'var' and sym.func is fn:
                fn.uninit.add(sym)
                fn.touched.discard(sym)
                fn.undefined_at[sym] = a.pos

    def stmt_Assign(self, node: A.Assign, scope):
        """Assignment, compound assignment, union variant assignment and slice copies."""
        if isinstance(node.target, A.Call):
            hint = ''
            if isinstance(node.target.func, A.Member) and node.target.func.name == 'get':
                hint = ': `f.set(x mut&, v)` sets a member found by reflection'
            self.err(f'cannot assign to the result of a call{hint}', node.target.pos)
        if isinstance(node.value, A.Undefined):
            self.assign_undefined(node, scope)
            return
        if node.op == '=':
            self.check_stored_address(node.target, node.value, scope)
        if isinstance(node.target, A.Name) and self.fn is not None:   # holds something else now
            sym = self.find_sym(node.target.name, scope)
            for d in (self.fn.holds_local, self.fn.borrows, self.fn.stale, self.fn.inner_address):
                d.pop(sym, None)
            if node.op == '=' and sym is not None and sym.kind == 'var' and sym.func is self.fn:
                self.note_inner_address(sym, node.target.name, node.value, scope)
        if isinstance(node.target, A.TupleLit):
            if node.op != '=':
                self.err('compound assignment cannot destructure', node.pos)
            self.destructure(node.target, node.value, scope, node.pos)
            return
        if isinstance(node.target, A.Name) and node.target.name == '_':
            v = self.gen(node.value, scope)
            if v.code:
                self.fn.emit(f'(void)({self.value_code(v, node.pos) if v.lit else v.code});')
            return
        dst = None
        if node.op == '=' and isinstance(node.target, A.Index) and isinstance(node.target.index, A.Range):
            dst = self.gen(node.target, scope)
            if isinstance(dst.type, T.UnsizedT):     # `arr[i..j] = src` (bounds known at run time)
                if not dst.mut:
                    self.err('cannot copy into an immutable array', node.pos)
                dst = V(dst.code, T.slice_of(dst.type.elem, True))
            elif isinstance(dst.type, T.ArrayT):     # `arr[0..2] = [9, 9]`: an array assignment
                dst = None
        if dst is not None:
            if not dst.type.mut:
                self.err('cannot copy into an immutable slice', node.pos)
            st = T.slice_of(dst.type.elem.elem, False)
            v = self.gen(node.value, scope, st)
            src = self.coerce(v, st, node.value.pos)
            d, sr = self.fn.tmp('dst'), self.fn.tmp('src')
            self.fn.emit(f'{{ {self.ctype(st)} {d} = {dst.code}; {self.ctype(st)} {sr} = {src}; '
                         f'if ({d}.len != {sr}.len) {self.fail("slice copy with mismatched lengths", node.pos)}; '
                         f'if ({d}.len) memmove({d}.ptr, {sr}.ptr, {d}.len * sizeof(*{d}.ptr)); }}')
            return
        if node.op == '=':
            if not isinstance(node.target, A.Name):
                self.mark_written(node.target, scope)   # writing a field or element initializes
            # union variant assignment: u.variant = value
            if isinstance(node.target, A.Member) and not isinstance(node.target.name, int):
                tv = self.gen(node.target.target, scope)
                ut = tv.type.elem if isinstance(tv.type, T.PtrT) and not tv.type.is_slice else tv.type
                if isinstance(ut, T.UnionT) and not ut.raw and ut.variant(node.target.name) is not None:
                    base = f'(*{tv.code})' if ut is not tv.type else tv.code
                    mut = tv.type.mut if ut is not tv.type else tv.mut
                    if not mut:
                        self.err('cannot assign to an immutable value', node.pos)
                    var = ut.variant(node.target.name)
                    payload = None
                    if var.has_payload:
                        v = self.gen(node.value, scope, var.type)
                        payload = self.coerce(v, var.type, node.value.pos)
                    self.fn.emit(f'{base} = {self.make_union(ut, var, payload)};')
                    return
            saved_member, self.assigned_member = getattr(self, 'assigned_member', None), node.target
            try:
                target = self.lvalue(node.target, scope, initializing=True)
            finally:
                self.assigned_member = saved_member
            if target is None:
                return
            v = self.gen(node.value, scope, target.type)
            if target.type is T.VOID and not isinstance(node.target, A.Name):
                # a `()` field or element has no storage (`HashMap(K, ())` is a set):
                # only the value's side effects remain
                self.coerce(v, T.VOID, node.pos)
                if v.code and v.code not in ('0', '((void)0)', '(void)0'):
                    self.fn.emit(f'(void)({v.code});')
                return
            self.assign_to(node.target, v, scope, node.pos, target=target)
            if self.fn is not None:
                self.check_stored_address(node.target, node.value, scope)   # through a call (`g = id(x&);`)
                if isinstance(node.target, A.Name):
                    sym = self.find_sym(node.target.name, scope)
                    if sym is not None and sym.kind == 'var' and sym.func is self.fn and \
                            isinstance(node.value, (A.Call, A.Unwrap)):
                        self.note_inner_address(sym, node.target.name, node.value, scope)
                self.check_param_store(node, scope)
            return
        target = self.lvalue(node.target, scope)
        op = node.op[:-1]
        v = self.gen(node.value, scope, target.type)
        t = target.type
        if isinstance(t, T.ManyPtrT) and op in ('+', '-'):
            off = f'((intptr_t)({v.code}))' if isinstance(self.settle(v.type), T.IntT) \
                else self.coerce(v, T.ISIZE, node.pos)
            self.fn.emit(f'{target.code} {op}= {off};')
            return
        if isinstance(self.settle(t), T.VecT):         # item by item, like `v = v op w`
            if isinstance(node.target, A.Name):
                self.fn.emit(f'{target.code} = {self.vec_binary(op, V(target.code, t), v, node.pos).code};')
            else:
                res = self.vec_binary(op, V('(*p_)', t), v, node.pos).code
                self.fn.emit(f'{{ __typeof__(&({target.code})) p_ = &({target.code}); *p_ = {res}; }}')
            return
        if not t.is_numeric:
            self.err(f"'{node.op}' expects a number, found '{t}'", node.pos)
        if op in ('<<', '>>'):
            code = self.coerce(v, self.default_type(v, node.pos), node.pos)
        else:
            code = self.coerce(v, t, node.value.pos)
        t = self.settle(t)
        if isinstance(t, T.FlexT):
            t = self.flex_default(t)
        if op in ('/', '%') and v.is_ct and v.ct == 0:
            self.err('division by zero', node.pos)
        if op == '%' and isinstance(t, T.FloatT):
            self.fn.emit(f'{target.code} = fmodl({target.code}, {code});')
        elif isinstance(t, T.IntT) and op in ('+', '-', '*', '/', '%', '<<', '>>'):
            if op in ('<<', '>>') and v.is_ct:
                self.check_shift_amount(v.ct, t, node.pos)
            b_ct = v.ct if v.is_ct and isinstance(v.ct, int) else None
            if isinstance(node.target, A.Name) or t.odd:     # odd widths may be bit-fields: no `&`
                self.fn.emit(f'{target.code} = {self.int_arith(op, t, target.code, code, node.pos, b_ct)};')
            else:
                self.fn.emit(f'{{ __typeof__(&({target.code})) p_ = &({target.code}); *p_ = {self.int_arith(op, t, "*p_", code, node.pos, b_ct)}; }}')
        else:
            self.fn.emit(f'{target.code} {op}= {code};')

    def lvalue(self, node, scope, initializing=False) -> V | None:
        """An assignable expression (checks mutability). With `initializing`,
        a plain `x = ...` doesn't read `x`."""
        if isinstance(node, A.Name):
            if node.name == '_':
                return None
            sym = self.lookup(node.name, scope, node.pos)
            sym = self.resolve_sym(sym, node.pos)
            if sym.kind == 'var' and sym.type is None:
                return V(sym.cname, None, lval=True, mut=True, extra=sym)
            if sym.kind == 'const':
                if isinstance(sym.value, T.StructT) and sym.value.pending:
                    return V(None, T.TYPE, extra=sym)
                self.err(f"cannot assign to constant '{node.name}'", node.pos,
                         ['top-level declarations are constants; declare it `static` to make it a mutable global'])
        saved, self.meta_read = self.meta_read, self.meta_read or (initializing and isinstance(node, A.Name))
        try:
            v = self.gen(node, scope)
        finally:
            self.meta_read = saved
        if not v.lval:
            self.err('cannot assign to this expression', node.pos)
        if not v.mut:
            notes = []
            if isinstance(node, A.Name):
                notes.append('global variables are immutable unless declared `static`')
            else:
                notes.append('write through a `*mut` pointer (`x mut&`) to modify')
            self.err('cannot assign to an immutable value', node.pos, notes)
        return v

    def assign_to(self, node, v: V, scope, pos, target: V | None = None):
        """Emits an assignment of `v` to a target (also completes `x:;` declarations and forward-declared types)."""
        if target is None:
            target = self.lvalue(node, scope, initializing=True)
            if target is None:
                if v.code:
                    self.fn.emit(f'(void)({v.code});')
                return
        if target.type is T.TYPE and isinstance(target.extra, Sym):
            ph = target.extra.value
            if not (v.is_ct and isinstance(v.ct, (T.StructT, T.UnionT))):
                self.err('a forward-declared type must be assigned a struct or union type', pos)
            self.adopt(ph, v.ct)
            return
        if target.type is None:
            sym: Sym = target.extra
            if v.lit is None and v.type in (T.UNTYPED_INT, T.UNTYPED_FLOAT):
                t = self.local_numeric_type(v, sym.node)
            else:
                t = (v.lit == 'array' and self.local_array_type(v, sym.node)) or self.default_type(v, pos)
            self.no_kept_format(t, pos, f"variable '{sym.name}'")
            sym.type = t
            lines, idx, indent = sym.decl_line
            self.complete(t)
            lines[idx] = '    ' * indent + f'{self.ctype(t)} {sym.cname} = {self.zero(t)};'
            target = V(sym.cname, t, lval=True, mut=True)
        code = self.coerce(v, target.type, pos)
        if v.type is T.NORETURN:
            self.fn.emit(f'{code};')
            self.fn.dead = True
            return
        self.fn.emit(f'{target.code} = {code};')
        self.mark_written(node, scope)

    def cond_parts(self, cond, scope: Scope):
        """Returns (setup_lines, cond_code, binder) for if/while conditions.

        binder(scope) defines the captured variable inside the body scope."""
        if isinstance(cond, A.Bind):
            setup, c, val, vt, kind = self.fallible(cond.value, scope)
            if kind == 'bare':
                self.whole_fallible(cond.value.target if isinstance(cond.value, A.AddrOf) else cond.value,
                                    scope, '=>')
            cap = cond.capture

            if isinstance(cap, A.Decl) and isinstance(cap.target, A.Name) and cap.target.name == '_':
                self.underscore_declared(cap.pos, '`=> _`')

            def binder(sc, cap=cap, val=val, vt=vt):
                if isinstance(cap, A.Decl) and isinstance(cap.target, A.Name):
                    name = cap.target.name
                    if name == '_' or vt is T.VOID:
                        return
                    t = vt
                    if cap.type is not None:
                        t = self.eval_type(cap.type, sc)
                    cname = self.local_cname(name)
                    self.complete(t)
                    self.fn.emit(f'{self.ctype(t)} {cname} = {self.coerce(V(val, vt), t, cap.pos)};')
                    sc.define(Sym('var', name, type=t, cname=cname, mut=True, func=self.fn, pos=cap.pos))
                elif isinstance(cap, A.Name) and cap.name != '_':
                    tgt = self.lvalue(cap, sc)
                    if tgt is not None:
                        self.assign_to(cap, V(val, vt), sc, cap.pos, target=tgt)
                elif isinstance(cap, A.TupleLit):
                    self.destructure_value(cap, V(val, vt), sc, cap.pos)
            return setup, c, binder
        v = self.gen(cond, scope, T.BOOL)
        if v.type is not T.BOOL:
            notes = ['reduce the mask with `.all()` or `.any()`'] if isinstance(v.type, T.VecT) else None
            self.err(f"condition must be a bool, found '{v.type}'", cond.pos, notes)
        return [], v.code, None

    @staticmethod
    def bind_chain(cond):
        """The terms of an `and` chain that declares a name with `=>` in one
        of them (`if a and x => v: and v > 0 { }`), else None. Each name is
        visible in the terms after its own and in the body."""
        terms = []

        def flatten(n):
            if isinstance(n, A.Binary) and n.op == 'and':
                flatten(n.left)
                flatten(n.right)
            else:
                terms.append(n)
        flatten(cond)
        if len(terms) > 1 and any(isinstance(t, A.Bind) and isinstance(t.capture, A.Decl) for t in terms):
            return terms
        return None

    def open_chain(self, terms, sc: Scope) -> int:
        """Emits one nested `if` per term of a bind chain, binding as it
        goes into `sc`; returns how many blocks to close."""
        fn = self.fn
        for t in terms:
            if isinstance(t, A.Bind):
                setup, c, binder = self.cond_parts(t, sc)
                for l in setup:
                    fn.emit(l)
                fn.emit(f'if ({c}) {{')
                fn.indent += 1
                if binder:
                    binder(sc)
            else:
                v = self.gen(t, sc, T.BOOL)
                if v.type is not T.BOOL:
                    self.err(f"condition must be a bool, found '{v.type}'", t.pos)
                fn.emit(f'if ({v.code}) {{')
                fn.indent += 1
        return len(terms)

    def close_chain(self, depth: int):
        for _ in range(depth):
            self.fn.indent -= 1
            self.fn.emit('}')

    def decided_condition(self, node, scope):
        """A condition whose value is known at compile time although part of
        it runs: `x and <false>` is false and `x or <true>` true, whatever
        `x` gives. Returns (value, the run-time parts to evaluate in order)
        or None. Only a decisive right side that is itself fully known is
        taken, so nothing that would have run is skipped, and nothing that
        wouldn't have run is run."""
        def known(n):
            try:
                v = self.gen_ct_value(n, scope, T.BOOL)
            except (NotComptime, CompileError):
                return None
            return v.ct if isinstance(v.ct, bool) else None
        if isinstance(node, A.Unary) and node.op == '!':
            d = self.decided_condition(node.operand, scope)
            return None if d is None else (not d[0], d[1])
        if not (isinstance(node, A.Binary) and node.op in ('and', 'or')):
            return None
        decisive = node.op == 'or'                 # `and` is decided by false, `or` by true
        ld = self.decided_condition(node.left, scope)
        if ld is not None and ld[0] == decisive:
            return ld                              # the right side never runs
        r = known(node.right)
        if r is None or r != decisive:
            return None
        l = known(node.left)
        if l is not None:
            return None                            # all known: the ordinary pruning
        return (decisive, [node.left])

    def stmt_If(self, node: A.If, scope):
        """`if`, with compile-time pruning and `=> capture` bindings."""
        fn = self.fn
        chain = self.bind_chain(node.cond)
        if chain is not None:
            return self.chain_if(node, chain, scope)
        if not isinstance(node.cond, A.Bind):
            try:
                cv = self.gen_ct_value(node.cond, scope, T.BOOL)
            except (NotComptime, CompileError):
                cv = None
            effects = []
            if cv is None or not isinstance(cv.ct, bool):
                decided = self.decided_condition(node.cond, scope)
                if decided is not None:            # `x and T == bool`: known, but `x` still runs
                    cv = V(None, T.BOOL, ct=decided[0])
                    effects = decided[1]
            if cv is not None and isinstance(cv.ct, bool):
                for e in effects:
                    v = self.gen(e, scope, T.BOOL)
                    fn.emit(f'(void)({v.code});')
                if cv.ct:
                    self.stmt_Block(node.then, scope)
                elif isinstance(node.else_, A.If):
                    self.stmt_If(node.else_, scope)
                elif node.else_ is not None:
                    self.stmt_Block(node.else_, scope)
                return
        sc = Scope(scope, 'block')
        brk = None
        if node.label:
            sc.label = node.label
            brk = sc.break_label = fn.tmp('brk')
        fn.emit('{')
        fn.indent += 1
        setup, c, binder = self.cond_parts(node.cond, sc)
        for l in setup:
            fn.emit(l)
        fn.emit(f'if ({c}) {{')
        fn.indent += 1
        body = Scope(sc, 'block')
        if binder:
            binder(body)
        before = self.flow_state()
        self.block_body(node.then.stmts, body)
        after_then = self.flow_state()
        self.flow_set(before)
        fn.indent -= 1
        if node.else_ is not None:
            fn.emit('} else {')
            fn.indent += 1
            if isinstance(node.else_, A.If):
                self.stmt_If(node.else_, sc)
            else:
                self.block_body(node.else_.stmts, Scope(sc, 'block'))
            fn.indent -= 1
        fn.emit('}')
        fn.indent -= 1
        fn.emit('}')
        self.flow_join([after_then, self.flow_state()] + sc.flow_breaks)
        if brk:
            fn.emit(f'{brk}: ;')

    def chain_if(self, node: A.If, terms, scope):
        """`if a and x => v: { } else { }`: nested tests, a flag for the else."""
        fn = self.fn
        sc = Scope(scope, 'block')
        brk = None
        if node.label:
            sc.label = node.label
            brk = sc.break_label = fn.tmp('brk')
        ok = fn.tmp('ok')
        fn.emit('{')
        fn.indent += 1
        fn.emit(f'bool {ok} = false;')
        fn.emit('{')
        fn.indent += 1
        chain = Scope(sc, 'block')
        before = self.flow_state()
        depth = self.open_chain(terms, chain)
        fn.emit(f'{ok} = true;')
        self.block_body(node.then.stmts, Scope(chain, 'block'))
        after_then = self.flow_state()
        self.flow_set(before)
        self.close_chain(depth)
        fn.indent -= 1
        fn.emit('}')
        if node.else_ is not None:
            fn.emit(f'if (!{ok}) {{')
            fn.indent += 1
            if isinstance(node.else_, A.If):
                self.stmt_If(node.else_, sc)
            else:
                self.block_body(node.else_.stmts, Scope(sc, 'block'))
            fn.indent -= 1
            fn.emit('}')
        else:
            fn.emit(f'(void){ok};')
        fn.indent -= 1
        fn.emit('}')
        self.flow_join([after_then, self.flow_state()] + sc.flow_breaks)
        if brk:
            fn.emit(f'{brk}: ;')

    def loop_scope(self, scope, label):
        """A scope with break/continue labels for a loop."""
        sc = Scope(scope, 'block')
        sc.is_loop = True
        sc.label = label
        sc.break_label = self.fn.tmp('brk')
        sc.continue_label = self.fn.tmp('cont')
        return sc

    def stmt_While(self, node: A.While, scope):
        """`while cond { }`, re-evaluating bindings each iteration."""
        entry = self.flow_state()     # the body may not run: it initializes nothing after the loop
        try:
            forever = self.while_loop(node, scope)
        finally:
            self.flow_after_loop(entry)
        if forever:
            self.fn.dead = True       # `while true` without a `break`: nothing after it runs

    def while_loop(self, node: A.While, scope):
        fn = self.fn
        sc = self.loop_scope(scope, node.label)
        fn.emit('for (;;) {')
        fn.indent += 1
        chain = self.bind_chain(node.cond)
        if chain is not None:
            # `while a and x => v: { }`: nested tests; a flag leaves the loop
            ok = fn.tmp('ok')
            fn.emit(f'bool {ok} = false;')
            fn.emit('{')
            fn.indent += 1
            inner = Scope(sc, 'block')
            depth = self.open_chain(chain, inner)
            fn.emit(f'{ok} = true;')
            self.block_body(node.body.stmts, Scope(inner, 'block'))
            self.close_chain(depth)
            fn.indent -= 1
            fn.emit('}')
            fn.emit(f'if (!{ok}) break;')
            fn.emit(f'{sc.continue_label}: ;')
            fn.indent -= 1
            fn.emit('}')
            fn.emit(f'{sc.break_label}: ;')
            return False
        setup, c, binder = self.cond_parts(node.cond, sc)
        for l in setup:
            fn.emit(l)
        if c != 'true':
            fn.emit(f'if (!({c})) break;')
        body = Scope(sc, 'block')
        fn.emit('{')
        fn.indent += 1
        if binder:
            binder(body)
        self.block_body(node.body.stmts, body)
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.continue_label}: ;')
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.break_label}: ;')
        return c == 'true' and binder is None and not getattr(sc, 'broken', False)

    def stmt_For(self, node: A.For, scope):
        """`for a: in x, i: in 0.. { }`: ranges, arrays, slices and pointers, iterated in lockstep."""
        entry = self.flow_state()
        try:
            items = self.ct_list(node, scope)
            if items is not None:
                self.unrolled_for(node, items, scope)
            else:
                self.for_loop(node, scope)
        finally:
            self.flow_after_loop(entry)

    def ct_list(self, node: A.For, scope):
        """The items, when the loop is over a compile-time list (`for f: in T.fields`)."""
        if len(node.items) != 1 or isinstance(node.items[0].iterable, A.Range):
            return None
        it = node.items[0].iterable
        if not isinstance(it, (A.Member, A.Name, A.Index)):
            return None
        saved = self.capture()
        try:
            v = self.gen(it, scope)          # `p.type.fields` is compile-time even if p isn't
        except (NotComptime, CompileError):
            v = None
        self.release(saved)
        return v.ct if v is not None and v.is_ct and v.code is None and isinstance(v.ct, tuple) else None

    def unrolled_for(self, node: A.For, items: tuple, scope):
        """A loop over a compile-time list is unrolled (Zig's `inline for`): the
        body is compiled once per item, with the capture a compile-time constant,
        so each copy can use the item's type (`f.get(x)`, `if f.type == i32`)."""
        fn = self.fn
        item = node.items[0]
        if isinstance(item.capture, list) or item.step is not None:
            self.err('a loop over a compile-time list takes one plain capture', item.pos)
        if isinstance(item.capture, A.Name):
            self.err('a loop over a compile-time list declares its capture', item.pos,
                     [f'write `{item.capture.name}:` (its items are compile-time values)'])
        sc = self.loop_scope(scope, node.label)
        fn.emit('{')
        fn.indent += 1
        for value in items:
            body = Scope(sc, 'block')
            if item.capture:
                body.define(Sym('const', item.capture, value=value, type=self.ct_type_of(value), pos=item.pos))
            sc.continue_label = fn.tmp('cont')
            fn.emit('{')
            fn.indent += 1
            self.block_body(node.body.stmts, body)
            fn.indent -= 1
            fn.emit('}')
            fn.emit(f'{sc.continue_label}: ;')
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.break_label}: ;')

    def for_loop(self, node: A.For, scope):
        fn = self.fn
        outer = Scope(scope, 'block')
        fn.emit('{')
        fn.indent += 1
        idx = fn.tmp('i')
        lens = []
        captures = []
        for item in node.items:
            for cap in (item.capture if isinstance(item.capture, list) else [item.capture]):
                if isinstance(cap, A.Name) and self.find_sym(cap.name, outer) is None:
                    self.err(f"use of undeclared identifier '{cap.name}'", cap.pos,
                             [f'`{cap.name}` alone assigns a variable that exists; '
                              f'write `{cap.name}:` to declare a new one'])
            it = item.iterable
            step = None
            if item.step is not None:
                sv = self.gen(item.step, outer, T.ISIZE)
                step = sv
            ctype_t = self.eval_type(item.capture_type, outer) if item.capture_type is not None else None
            if isinstance(item.capture, A.Name) and isinstance(it, A.Range):
                # `for n in 0..10` counts in the existing `n`'s type
                st = self.lookup(item.capture.name, outer, item.capture.pos)
                if isinstance(getattr(st, 'type', None), T.IntT):
                    ctype_t = st.type
            if isinstance(it, A.Range):
                lo = self.gen(it.lo, outer, ctype_t) if it.lo is not None else None
                hi = self.gen(it.hi, outer, ctype_t) if it.hi is not None else None
                t = ctype_t
                if t is None:
                    typed = [x.type for x in (lo, hi) if x is not None and isinstance(x.type, T.IntT)]
                    t = typed[0] if typed else T.USIZE
                if not isinstance(t, T.IntT):
                    self.err(f"range capture must be an integer, found '{t}'", item.pos)
                lo_c = self.coerce(lo, t, it.lo.pos) if lo is not None else '0'
                ln = fn.tmp('lo')
                fn.emit(f'{t.ctype} {ln} = {lo_c};')
                st_code = '1'
                neg = False
                if step is not None:
                    if step.is_ct and isinstance(step.ct, int):
                        if step.ct == 0:
                            self.err('step cannot be 0', item.step.pos)
                        neg = step.ct < 0
                        st_code = str(abs(step.ct))
                    else:
                        st_code = fn.tmp('st')
                        fn.emit(f'int64_t {st_code} = {self.coerce(step, T.I64, item.step.pos)};')
                        self.err('range step must be a compile-time integer', item.step.pos)
                if hi is not None:
                    hn = fn.tmp('hi')
                    hc = self.coerce(hi, t, it.hi.pos)
                    fn.emit(f'{t.ctype} {hn} = {hc}{" + 1" if it.inclusive else ""};')
                    cnt = fn.tmp('n')
                    fn.emit(f'size_t {cnt} = {hn} > {ln} ? (size_t)(({hn} - {ln} + {st_code} - 1) / {st_code}) : 0;')
                    lens.append(cnt)
                    if neg:
                        val = f'(({t.ctype})({hn} - 1 - ({t.ctype}){idx} * {st_code}))'
                    else:
                        val = f'(({t.ctype})({ln} + ({t.ctype}){idx} * {st_code}))'
                else:
                    if neg:
                        self.err('a reverse range needs an end', item.pos)
                    val = f'(({t.ctype})({ln} + ({t.ctype}){idx} * {st_code}))'
                captures.append((item, V(val, t)))
                continue
            v = self.gen(it, outer)
            t = v.type
            stride = '1'
            if step is not None:
                if not (step.is_ct and isinstance(step.ct, int) and step.ct > 0):
                    if step.is_ct and step.ct < 0:
                        self.err('negative steps are only supported on ranges', item.step.pos)
                    self.err('step must be a positive compile-time integer', item.step.pos)
                stride = str(step.ct)
            if v.lit == 'str':                  # iterate the bytes of the literal's array
                t = T.array(len(v.ct), T.U8)
                v = V(self.string_lit(v.ct), t, lval=True)
            if v.lit in ('array', 'anon', 'tuple'):
                at = self.default_type(v, it.pos)
                v = V(self.hoist(at, self.coerce(v, at, it.pos), it.pos), at, lval=True, mut=True)
                t = at
            tn = fn.tmp('it')
            if isinstance(t, T.ArrayT):
                if v.lval:
                    fn.emit(f'__typeof__({v.code}) *{tn} = &({v.code});')
                    base = f'(*{tn})'
                else:
                    fn.emit(f'{self.ctype(t)} {tn} = {v.code};')
                    base = tn
                cnt = fn.tmp('n')
                fn.emit(f'size_t {cnt} = ({t.length} + {stride} - 1) / {stride};')
                lens.append(cnt)
                captures.append((item, V(f'{base}.a[{idx} * {stride}]', t.elem, lval=True, mut=False)))
            elif isinstance(t, T.PtrT) and isinstance(t.elem, T.ArrayT):
                fn.emit(f'{self.ctype(t)} {tn} = {v.code};')
                cnt = fn.tmp('n')
                fn.emit(f'size_t {cnt} = ({t.elem.length} + {stride} - 1) / {stride};')
                lens.append(cnt)
                captures.append((item, V(f'(&(*{tn}).a[{idx} * {stride}])', T.ptr(t.elem.elem, t.mut,
                                                                                   volatile=t.volatile))))
            elif isinstance(t, T.PtrT) and t.is_slice:
                self.complete(t)
                fn.emit(f'{self.ctype(t)} {tn} = {v.code};')
                cnt = fn.tmp('n')
                fn.emit(f'size_t {cnt} = ({tn}.len + {stride} - 1) / {stride};')
                lens.append(cnt)
                captures.append((item, V(f'(&{tn}.ptr[{idx} * {stride}])', T.ptr(t.elem.elem, t.mut,
                                                                               volatile=t.volatile))))
            elif isinstance(t, T.UnsizedT):
                fn.emit(f'__typeof__({v.code}) {tn} = {v.code};')
                cnt = fn.tmp('n')
                fn.emit(f'size_t {cnt} = ({tn}.len + {stride} - 1) / {stride};')
                lens.append(cnt)
                captures.append((item, V(f'{tn}.ptr[{idx} * {stride}]', t.elem)))
            else:
                self.err(f"cannot iterate over a value of type '{t}'", it.pos,
                         ['iterate arrays, slices (`*[]T`), `x mut&` for pointers, or ranges `a..b`'])
        if not lens:
            self.err('for loop has no bounded iterable (all ranges are open-ended)', node.pos)
        total = lens[0] if len(lens) == 1 else fn.tmp('n')
        if len(lens) > 1:
            fn.emit(f'size_t {total} = {lens[0]};')
            for l in lens[1:]:
                fn.emit(f'if ({l} < {total}) {total} = {l};')
        sc = self.loop_scope(outer, node.label)
        fn.emit(f'for (size_t {idx} = 0; {idx} < {total}; {idx}++) {{')
        fn.indent += 1
        body = Scope(sc, 'block')
        fn.emit('{')
        fn.indent += 1
        for item, cv in captures:
            self.bind_capture(item.capture, cv, body, item.pos)
        self.block_body(node.body.stmts, body)
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.continue_label}: ;')
        fn.indent -= 1
        fn.emit('}')
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.break_label}: ;')

    def bind_capture(self, cap, v: V, scope, pos):
        """Declares a for-loop capture (`x:`), assigns an existing variable
        (`x`), or destructures."""
        if cap is None:
            return
        if isinstance(cap, A.Name):
            self.assign_to(cap, v, scope, cap.pos)
            return
        if isinstance(cap, list):
            t = v.type
            tn = self.hoist(t, v.code, pos)
            if isinstance(t, T.PtrT):
                t = t.elem
                tn = f'(*{tn})'
            if isinstance(t, T.TupleT):
                parts = [V(f'{tn}.f{i}', e) for i, e in enumerate(t.elems)]
            elif isinstance(t, T.ArrayT):
                parts = [V(f'{tn}.a[{i}]', t.elem) for i in range(t.length)]
            else:
                self.err(f"cannot destructure a value of type '{t}'", pos)
            if len(parts) != len(cap):
                self.err(f'cannot destructure {len(parts)} values into {len(cap)}', pos)
            for c, p in zip(cap, parts):
                self.bind_capture(c, p, scope, pos)
            return
        cname = self.local_cname(cap)
        self.complete(v.type)
        self.fn.emit(f'{self.ctype(v.type)} {cname} = {v.code};')
        scope.define(Sym('var', cap, type=v.type, cname=cname, mut=True, func=self.fn, pos=pos))

    def stmt_Switch(self, node: A.Switch, scope):
        """`switch`: compile-time prong selection, or an if-chain; labeled switches loop on `continue`."""
        fn = self.fn
        subj = self.gen(node.subject, scope)
        if isinstance(subj.type, T.OptT):
            text = self.source_text(node.subject).split('{')[0].strip()
            self.err(f"cannot switch on an optional ('{subj.type}')", node.subject.pos,
                     [f'test it with `if {text}? => v: {{ }} else {{ }}`'])
        by_ref = any(a.by_ref for a in node.arms)
        # compile-time switch: only emit the matching prong
        if subj.is_ct and not by_ref and node.label is None and (subj.code is None or isinstance(subj.ct, (UnionVal, bool))):
            chosen = None
            try:
                for arm in node.arms:
                    if not arm.patterns or any(self.ct_pattern_match(subj.ct, p, scope) for p in arm.patterns):
                        chosen = arm
                        break
            except (NotComptime, CompileError):
                chosen = 'runtime'
            if chosen is None:
                self.err('no switch prong matches this compile-time value', node.pos)
            if chosen != 'runtime' and isinstance(subj.ct, UnionVal) and all(a.patterns for a in node.arms):
                # known at compile time, but every variant is still covered, as at run time
                covered = {p.name for a in node.arms for p in a.patterns if isinstance(p, A.EnumLit)}
                ut = subj.ct.type
                missing = [v.name for v in ut.variants if v.name not in covered]
                if missing and all(isinstance(p, A.EnumLit) for a in node.arms for p in a.patterns):
                    self.err(f"switch on '{ut}' is not exhaustive: missing {', '.join('.' + m for m in missing)}",
                             node.pos, ['add the missing prongs or an `else { }` prong'])
            if chosen != 'runtime':
                arm = chosen
                sub = Scope(scope, 'block')
                fn.emit('{')
                fn.indent += 1
                if arm.capture is not None and isinstance(subj.ct, UnionVal) and subj.ct.payload is not None:
                    self.bind_switch_capture(arm.capture, self.ct_to_v(subj.ct.payload, None, arm.pos), sub)
                self.block_body(arm.body.stmts, sub)
                fn.indent -= 1
                fn.emit('}')
                return
        t = self.default_type(subj, node.pos) if subj.type is not T.ENUMLIT else None
        if t is None:
            self.err('cannot switch on an enum literal without a type', node.pos)
        sc = Scope(scope, 'block')
        sc.label = node.label
        sc.break_label = fn.tmp('brk')
        fn.emit('{')
        fn.indent += 1
        sv = fn.tmp('sw')
        self.complete(t)
        if by_ref:
            if not subj.lval or not subj.mut:
                self.err('switch prongs with `mut&` need a mutable lvalue subject', node.subject.pos)
            fn.emit(f'{self.ctype(t)} *{sv}_p = &({subj.code});')
            access = f'(*{sv}_p)'
        else:
            fn.emit(f'{self.ctype(t)} {sv} = {self.coerce(subj, t, node.subject.pos)};')
            access = sv
        if node.label:
            sc.switch_var = access
            sc.switch_type = t
            sc.switch_top = fn.tmp('swtop')
            fn.emit(f'{sc.switch_top}: ;')
        has_else = any(not a.patterns for a in node.arms)
        covered = set()
        first = True
        before, arm_states = self.flow_state(), []
        for arm in node.arms:
            if not arm.patterns:
                continue
            conds = []
            payload = None
            for p in arm.patterns:
                c, var = self.switch_cond(p, access, t, scope, arm)
                conds.append(c)
                if var is not None:
                    covered.add(var.name)
                    if var.has_payload:
                        payload = var
                elif isinstance(t, T.BoolT) and isinstance(p, A.BoolLit):
                    covered.add(p.value)
            kw = 'if' if first else 'else if'
            first = False
            fn.emit(f'{kw} ({" || ".join(conds)}) {{')
            fn.indent += 1
            body = Scope(sc, 'block')
            if arm.capture is not None:
                if isinstance(t, T.UnionT):
                    if payload is None:
                        self.err('this prong has no payload to capture', arm.pos)
                    pc = self.union_payload(t, payload, access)
                    if arm.by_ref:
                        cv = V(f'(&{pc})', T.ptr(payload.type, True))
                    else:
                        cv = V(pc, payload.type)
                else:
                    cv = V(f'(&{access})', T.ptr(t, True)) if arm.by_ref else V(access, t)
                self.bind_switch_capture(arm.capture, cv, body)
            self.flow_set(before)
            self.block_body(arm.body.stmts, body)
            arm_states.append(self.flow_state())
            fn.indent -= 1
            fn.emit('}')
        else_arm = next((a for a in node.arms if not a.patterns), None)
        if else_arm is not None:
            if first:
                fn.emit('{')
            else:
                fn.emit('else {')
            fn.indent += 1
            self.flow_set(before)
            self.block_body(else_arm.body.stmts, Scope(sc, 'block'))
            arm_states.append(self.flow_state())
            fn.indent -= 1
            fn.emit('}')
        else:
            missing = None
            if isinstance(t, T.UnionT) and not t.raw:
                missing = [v.name for v in t.variants if v.name not in covered]
                if missing:
                    self.err(f"switch on '{t}' is not exhaustive: missing {', '.join('.' + m for m in missing)}",
                             node.pos, ['add the missing prongs or an `else { }` prong'])
            elif not (t is T.BOOL and covered == {True, False}):
                self.err('switch must be exhaustive; add an `else { }` prong', node.pos)
            if not first:
                fn.emit(f'else {self.fail("switch reached an impossible value", node.pos)};')
        fn.indent -= 1
        fn.emit('}')
        fn.emit(f'{sc.break_label}: ;')
        self.flow_join(arm_states + sc.flow_breaks)

    def bind_switch_capture(self, cap, v: V, scope):
        if isinstance(cap, A.Decl) and isinstance(cap.target, A.Name):
            name = cap.target.name
            if name == '_':
                self.underscore_declared(cap.pos, '`=> _`')
            cname = self.local_cname(name)
            self.complete(v.type)
            self.fn.emit(f'{self.ctype(v.type)} {cname} = {v.code};')
            scope.define(Sym('var', name, type=v.type, cname=cname, mut=True, func=self.fn, pos=cap.pos))
        elif isinstance(cap, A.Name):
            if cap.name == '_':
                return
            self.assign_to(cap, v, scope, cap.pos)
        elif isinstance(cap, A.TupleLit):
            self.destructure_value(cap, v, scope, cap.pos)        # `=> (a:, b:)`
        else:
            self.err('invalid capture: write `=> name:` (a new variable), `=> name` (an existing one), '
                     '`=> (a:, b:)` (taken apart) or `=> _`', cap.pos)

    def switch_cond(self, p, access, t, scope, arm):
        """Returns (C condition, matched union variant or None)."""
        pos = p.pos
        if isinstance(t, T.UnionT) and not t.raw:
            name = None
            if isinstance(p, A.EnumLit):
                name = p.name
            else:
                pv = self.gen(p, scope, t)
                if isinstance(pv.ct, UnionVal):
                    name = pv.ct.variant
                elif isinstance(pv.ct, EnumVal):
                    name = pv.ct.name
                else:
                    self.err(f"expected a variant of '{t}' like `.name`", pos)
            var = t.variant(name)
            if var is None:
                self.err(f"'{t}' has no variant '{name}'", pos,
                         [f"variants: {', '.join(v.name for v in t.variants)}"])
            return f'{self.union_tag(t, access)} == {var.tag}', var
        if isinstance(p, A.Range):
            lo = self.gen(p.lo, scope, t) if p.lo is not None else None
            hi = self.gen(p.hi, scope, t) if p.hi is not None else None
            conds = []
            if lo is not None:
                conds.append(f'{access} >= {self.coerce(lo, t, pos)}')
            if hi is not None:
                conds.append(f'{access} {"<=" if p.inclusive else "<"} {self.coerce(hi, t, pos)}')
            return '(' + ' && '.join(conds or ['true']) + ')', None
        v = self.gen(p, scope, t)
        if t is T.BOOL and v.type is T.BOOL and not v.is_ct:
            return f'(({access}) == ({v.code}))', None
        if isinstance(t, T.PtrT) and t.is_slice and t.elem.elem is T.U8:
            return f'nox_str_eq({access}, {self.coerce(v, t, pos)})', None
        return f'{self.eq_code(access, self.coerce(v, t, pos), t)}', None

    def stmt_With(self, node: A.With, scope):
        """`with decls stmt`: declarations scoped to one statement."""
        fn = self.fn
        sc = Scope(scope, 'block')
        fn.emit('{')
        fn.indent += 1
        for it in node.items:
            if isinstance(it, A.Decl):
                self.stmt_Decl(it, sc)
            elif isinstance(it, A.Assign):
                self.stmt_Assign(it, sc)
            elif isinstance(it, A.Using):
                self.stmt_Using(it, sc)          # `with using std.math { ... }`: names only inside
            else:
                self.err('`with` expects declarations like `x := value` or `using namespace`', it.pos)
        self.stmt(node.body, sc)
        self.emit_defers(sc)
        fn.indent -= 1
        fn.emit('}')

    def stmt_Defer(self, node: A.Defer, scope: Scope):
        """Registers a defer on the current scope (labeled defers get a run flag)."""
        if self.fn.in_defer:
            self.err('defer inside a defer is not allowed', node.pos)
        flag = None
        if node.label:
            flag = self.fn.tmp('df')
            self.fn.emit(f'bool {flag} = true;')
        scope.defers.append((node.body, scope, flag))
        if node.label:
            scope.syms['@' + node.label] = Sym('const', '@' + node.label, value=flag)

    def stmt_Using(self, node: A.Using, scope: Scope):
        scope.usings.append([node.value, scope, None])

    def stmt_Export(self, node, scope):
        self.err('export is only allowed at module level', node.pos)

    def emit_return_code(self, code, scope, pos):
        """Emits defers then `return code;` (code already of the return type)."""
        fn = self.fn
        if fn.in_defer:
            self.err('cannot return from inside a defer', pos)
        if self.has_pending_defers(scope):
            if code is None or code == '':
                self.exit_scopes(scope, None)
                fn.emit('return;')
                return
            tmp = fn.tmp('ret')
            fn.emit(f'{self.ctype(fn.ret)} {tmp} = {code};')
            self.exit_scopes(scope, None)
            fn.emit(f'return {tmp};')
        else:
            fn.emit('return;' if code in (None, '') else f'return {code};')

    def has_pending_defers(self, scope):
        s = scope
        while s is not None:
            if s.defers:
                return True
            if s.kind == 'proc':
                break
            s = s.parent
        return False

    def stmt_Return(self, node: A.Return, scope):
        """`return [value]` (an empty Result `ok` may be implied)."""
        fn = self.fn
        if fn is self.init_fn:
            self.err('return is not allowed here', node.pos)
        rt = fn.ret
        if node.value is None:
            if rt is T.VOID:
                self.emit_return_code(None, scope, node.pos)
                fn.dead = True
                return
            self.err(f"missing return value of type '{rt}'", node.pos, [self.return_hint(rt)])
        self.check_escaping_address(node.value, scope)
        v = self.gen(node.value, scope, rt)
        self.check_escaping_address(node.value, scope)      # through a call (`return id(x&);`)
        if v.type is T.NORETURN:
            fn.emit(f'{v.code};')
            return
        if rt is T.VOID:
            if v.type is T.VOID:
                if v.code:
                    fn.emit(f'{v.code};')
                self.emit_return_code(None, scope, node.pos)
                return
            self.err(f"procedure '{fn.inst.procval.name}' does not return a value", node.pos)
        if rt is T.FORMAT:
            # a procedure returns only a `Format.from(p, write)`: an f-string
            # points into this frame, and so would `p` if it were a local's
            if not (isinstance(v.extra, tuple) and v.extra[0] == 'format_from'):
                self.err("a procedure can return a Format only from `Format.from(value, write)`: "
                         "an f-string points to the values it prints, in this procedure's frame", node.value.pos)
            if v.extra[1] is not None:              # a value held in the Format can't dangle
                self.check_escaping_address(v.extra[1], scope)
        code = self.coerce(v, rt, node.value.pos)
        if self.error_traces and self.is_error_union(rt):
            ok = rt.variant('ok')                # returning an error: where it starts
            tmp = fn.tmp('rv')
            fn.emit(f'{self.ctype(rt)} {tmp} = {code};')
            fn.emit(f'if ({self.union_tag(rt, tmp)} != {ok.tag}) nox_trace_push({self.loc(node.pos)});')
            code = tmp
        self.emit_return_code(code, scope, node.pos)
        fn.dead = True

    def local_storage(self, node, scope):
        """The local variable whose own memory `node` is (`x`, `x.field`,
        `x[i]` of an array), or None when the memory may be elsewhere (a
        pointer is followed on the way, or the root isn't a local)."""
        path = []
        while isinstance(node, (A.Member, A.Index)):
            path.append(node)
            node = node.target
        if not isinstance(node, A.Name) or node.name == '_':
            return None
        sym = self.find_sym(node.name, scope)
        if sym is None or sym.kind != 'var' or sym.func is not self.fn or sym.cname is None \
                or getattr(sym.node, 'is_static', False):
            return None
        t = sym.type
        for step in reversed(path):              # every step must stay inside the variable
            if isinstance(t, T.PtrT) or t is None:
                return None
            if isinstance(step, A.Member):
                f = t.field(step.name) if isinstance(t, T.StructT) and isinstance(step.name, str) else None
                if f is None:
                    return None
                t = f.type
            else:
                if not isinstance(t, T.ArrayT):
                    return None
                t = t.elem
        return sym

    @staticmethod
    def assigned_names(body) -> set:
        """The names a procedure body assigns (`q = ...`, `q += ...`) or hands
        out writable (`q mut&`): such a variable may hold something else later."""
        out = set()

        def walk(n):
            if isinstance(n, A.Assign) and isinstance(n.target, A.Name):
                out.add(n.target.name)
            if isinstance(n, A.AddrOf) and n.mut and isinstance(n.target, A.Name):
                out.add(n.target.name)
            if isinstance(n, A.Node):
                for v in vars(n).values():
                    if isinstance(v, A.Node):
                        walk(v)
                    elif isinstance(v, (list, tuple)):
                        for x in v:
                            if isinstance(x, A.Node):
                                walk(x)
                            elif hasattr(x, '__dict__'):
                                for y in vars(x).values():
                                    if isinstance(y, A.Node):
                                        walk(y)
        walk(body)
        return out

    def pointer_sources(self, inst):
        """The pointer parameters the pointer a procedure returns can only
        come from: every `return` gives one of them (`return p;`), a part of
        what it points to (`p[1..]`, `p[i]`, `p*.f&`) or `null`, and none of
        them is assigned in the body. The lifetime rules then see through a
        call one step, with no annotations: `id(x&)` is `x`'s address. None
        when a `return` gives anything else (a pointer read from memory, a
        call, a cast)."""
        cache = self.__dict__.setdefault('pointer_sources_cache', {})
        if id(inst) in cache:
            return cache[id(inst)]
        cache[id(inst)] = None
        lit = inst.procval.node if isinstance(inst.procval.node, A.ProcLit) else None
        if lit is None or lit.body is None or not self.holds_pointer(inst.ret):
            return None

        def is_pointer(t):
            t = t.elem if isinstance(t, T.OptT) else t
            return isinstance(t, (T.PtrT, T.ManyPtrT))
        ptrs = {n for n, t, _p in inst.params if n and is_pointer(t)} - self.assigned_names(lit.body)
        returns = []

        def walk(n):
            if isinstance(n, A.ProcLit):
                return                           # a closure's returns are its own
            if isinstance(n, A.Return):
                returns.append(n)
            for c in ast_children(n):
                walk(c)
        walk(lit.body)
        sources = set()
        for r in returns:
            got = self.derived_from(r.value, ptrs)
            if got is None:
                return None
            sources |= got
        cache[id(inst)] = frozenset(sources) or None
        return cache[id(inst)]

    def derived_from(self, node, ptrs: set):
        """The parameters among `ptrs` whose memory `node` points into, or
        None if it may point anywhere else (see `pointer_sources`)."""
        if isinstance(node, A.NullLit):
            return set()
        if isinstance(node, A.Name):
            return {node.name} if node.name in ptrs else None
        if isinstance(node, A.Unwrap):
            return self.derived_from(node.target, ptrs)
        if isinstance(node, A.Index):            # `p[i]`, `p[a..b]`: an element or a part of it
            return {node.target.name} if isinstance(node.target, A.Name) and node.target.name in ptrs else None
        if isinstance(node, A.AddrOf):           # `p*.f&`, `p*[i]&`
            t = node.target
            while isinstance(t, (A.Member, A.Index)):
                t = t.target
            if isinstance(t, A.Deref) and isinstance(t.target, A.Name) and t.target.name in ptrs:
                return {t.target.name}
            return None
        if isinstance(node, A.IfExpr):
            a, b = self.derived_from(node.then, ptrs), self.derived_from(node.else_, ptrs)
            return None if a is None or b is None else a | b
        return None

    def check_param_store(self, node, scope):
        """`h*.next = x&;` with `h` a pointer parameter and `x` a local: the
        caller's memory keeps the address of memory that is gone once the
        procedure returns. Only what is certain: nothing that could run
        after the store mentions `h` again (a later statement, the loop it
        is in, a `defer`), so nothing can put something else there."""
        fn = self.fn
        if fn is None or fn.in_defer or fn.inst is None or node.op != '=':
            return
        root, through = node.target, False
        while isinstance(root, (A.Member, A.Index, A.Deref)):
            through = through or isinstance(root, (A.Deref, A.Index))
            root = root.target
        if not through or not isinstance(root, A.Name):
            return
        pnames = {n for n, t, _p in fn.inst.params if n}
        lit = fn.inst.procval.node
        if root.name not in pnames or not isinstance(lit, A.ProcLit) or root.name in fn.assigned_names:
            return
        sym = self.find_sym(root.name, scope)
        if sym is None or not getattr(sym, 'is_param', False):
            return
        vals = node.value.items if isinstance(node.value, (A.AnonLit, A.TypedLit)) else None
        held = next((h for h in (self.local_address(v, scope) for v in
                                 ([it.value for it in vals] if vals is not None else [node.value])) if h is not None), None)
        if held is None or not getattr(held, 'func', None) is fn:
            return
        st = getattr(held, 'type', None)
        if isinstance(st, (T.StructT, T.TupleT)) and T.is_zero_ptr(T.ptr(st)):
            return
        if mentioned_after(lit.body, node, root.name):
            return
        name = fn.inst.procval.name
        self.err(f"stores the address of '{held.name}' through the parameter '{root.name}', where it "
                 f"outlives '{name}'", node.value.pos,
                 [f"'{held.name}' is gone once '{name}' returns, and nothing after this changes what "
                  f"'{root.name}' points to; allocate it, or put something else there before returning"])

    def local_address(self, node, scope):
        """The local whose memory `node` is the address of: `x&`, `x.f&`,
        `arr&[a..b]`, a local that holds such an address and is never
        reassigned (`q := x&;`), or a call returning a pointer it got from
        such an argument (`id(x&)`: see `pointer_sources`; known once the
        call is generated). None otherwise."""
        if isinstance(node, A.Unwrap):
            node = node.target
        if isinstance(node, A.Call):
            through = getattr(node, 'returns_from', None)
            if through is None:
                return None
            held = [self.local_address(a, scope) for a in through[1]]
            return held[0] if held and all(h is not None for h in held) else None
        if isinstance(node, A.Index) and isinstance(node.index, A.Range):
            node = node.target                   # `arr&[a..b]`: a slice of `arr`
        if isinstance(node, A.Name):
            sym = self.find_sym(node.name, scope)
            return self.fn.holds_local.get(sym) if sym is not None else None
        if not isinstance(node, A.AddrOf):
            return None
        target = node.target
        if isinstance(target, A.Index) and isinstance(target.index, A.Range):
            target = target.target               # `arr[a..b]&`
        return self.local_storage(target, scope)

    def note_local_address(self, sym, value, scope):
        """`q := x&;`: q holds x's address, as long as nothing reassigns q."""
        if value is None or sym.name in self.fn.assigned_names:
            return
        held = self.local_address(value, scope)
        if held is not None:
            self.fn.holds_local[sym] = held

    def note_borrow(self, sym, value, scope):
        """`p := c.get_ptr(k);` (a method of the local container c giving a
        pointer, or a value holding pointers) or `p := c.elems;`: p points
        into c's memory, which a call that may reallocate c moves."""
        if value is None or sym.name in self.fn.assigned_names or not self.holds_pointer(sym.type):
            return
        node = value
        if isinstance(node, A.Unwrap):
            node = node.target
        if isinstance(node, A.Call) and isinstance(node.func, A.Member):
            node = node.func.target
        elif not (isinstance(node, A.Member) and node.name == 'elems'):
            return
        while isinstance(node, (A.AddrOf, A.Member)):
            node = node.target
        if isinstance(node, A.Name):
            c = self.find_sym(node.name, scope)
            if c is not None and c.kind == 'var' and c.func is self.fn and isinstance(c.type, T.StructT):
                self.fn.borrows[sym] = (c, scope)

    def holds_pointer(self, t, depth=0) -> bool:
        if depth > 3 or t is None:
            return False
        if isinstance(t, (T.PtrT, T.ManyPtrT)):
            return True
        if isinstance(t, T.OptT):
            return self.holds_pointer(t.elem, depth + 1)
        if isinstance(t, T.StructT):
            return any(self.holds_pointer(f.type, depth + 1) for f in t.fields)
        return False

    def moved_container(self, recv_node, inst, scope, pos):
        """After `c mut&.m(a, ...)` with an Allocator among m's parameters
        (it may reallocate c): pointers taken from c earlier in the same
        block may point to freed memory."""
        fn = self.fn
        if fn is None or not fn.borrows:
            return
        if not any(isinstance(pt, T.StructT) and pt.name == 'Allocator' for _n, pt, _p in inst.params):
            return
        node = recv_node
        if not (isinstance(node, A.AddrOf) and node.mut and isinstance(node.target, A.Name)):
            return
        if fn.in_defer:
            return                               # runs at the end of the block, not here
        c = self.find_sym(node.target.name, scope)
        for p, (cont, _sc) in list(fn.borrows.items()):
            if cont is c:                        # anywhere after: on the paths through this call
                call = inst.procval.name
                fn.stale[p] = (f"'{p.name}' may point to memory '{c.name}' no longer has",
                               [f"'{p.name}' points into '{c.name}', and '{call}' at {pos} may have moved "
                                f"'{c.name}'s memory (it takes an allocator); get the pointer again after it"])

    def check_escaping_address(self, value, scope):
        """`return x&;` with `x` a local: the memory is gone once the procedure
        returns. Only what is certain is an error (an address taken directly
        in the returned expression)."""
        node = value
        items = node.items if isinstance(node, (A.AnonLit, A.TypedLit)) else None
        if items is not None:                    # `.{ .p = x& }`: the address leaves inside the value
            for it in items:
                self.check_escaping_address(it.value, scope)
            return
        if isinstance(node, (A.ArrayLit, A.TupleLit)):
            for e in node.elems:
                self.check_escaping_address(e, scope)
            return
        sym = self.local_address(node, scope)
        if sym is None:
            return
        st = getattr(sym, 'type', None)
        if isinstance(st, (T.StructT, T.TupleT)) and T.is_zero_ptr(T.ptr(st)):
            return                               # zero-sized: its address is static (see `gen_AddrOf`)
        params = {f'p_{sanitize(n)}' for n, _t, _p in self.fn.inst.params if n}
        who = 'parameter' if sym.cname in params else 'local variable'
        notes = []
        if isinstance(node, A.Name):
            notes.append(f"'{node.name}' holds the address of '{sym.name}' (and is never reassigned)")
        call = node.target if isinstance(node, A.Unwrap) else node
        if isinstance(call, A.Call) and getattr(call, 'returns_from', None):
            notes.append(f"'{call.returns_from[0]}' returns a pointer into what its argument points to, "
                         f"here '{sym.name}'")
        self.err(f"returns the address of {who} '{sym.name}', which is gone once "
                 f"'{self.fn.inst.procval.name}' returns", value.pos,
                 notes + ['allocate it instead (`p := try a.create(T); p* = ...; return p;`), '
                          'or have the caller pass a pointer to fill'])

    def check_stored_address(self, target, value, scope):
        """`g = x&;` with g a global or static: the global outlives the local."""
        root = target
        while isinstance(root, (A.Member, A.Index)):
            root = root.target
        if not isinstance(root, A.Name):
            return
        g = self.find_sym(root.name, scope)
        static_local = g is not None and getattr(g.node, 'is_static', False)
        if g is None or g.kind != 'var' or not (g.func is None or static_local):
            return
        vals = value.items if isinstance(value, (A.AnonLit, A.TypedLit)) else None
        for v in ([it.value for it in vals] if vals is not None else [value]):
            sym = self.local_address(v, scope)
            if sym is not None:
                what = 'static' if static_local else 'global'
                self.err(f"stores the address of '{sym.name}' in the {what} '{root.name}', which outlives it",
                         v.pos, [f"'{sym.name}' is gone once '{self.fn.inst.procval.name}' returns; "
                                 f"allocate it, or make it a `static` too"])

    def underscore_declared(self, pos, instead: str):
        """`_ :=`, `for _: in`, `=> _:`: `_` is a sink that always exists, so
        it is assigned to, never declared."""
        self.err('`_` is never declared: it is a sink you assign to', pos, [f'write {instead}'])

    @staticmethod
    def return_hint(rt) -> str:
        """What to write to return from a procedure returning `rt`."""
        ok = rt.variant('ok') if isinstance(rt, T.UnionT) and not rt.raw else None
        if ok is not None and not ok.has_payload:
            return 'write `return .ok;`: success is never implied'
        if isinstance(rt, T.OptT):
            return 'write `return null;` (or a value): nothing is implied'
        return 'every path must end with `return value;`'

    def body_end(self, proc_node):
        """The position of a procedure body's closing brace (or its start)."""
        end = getattr(proc_node.body, 'end', None)
        return end if end is not None else proc_node.pos

    @staticmethod
    def is_error_union(t) -> bool:
        """A union `try` works on: an `ok` variant and something else."""
        return isinstance(t, T.UnionT) and not t.raw and t.variant('ok') is not None and len(t.variants) > 1

    def find_target(self, scope: Scope, label, pos, kind):
        """The loop or labeled scope a break/continue refers to."""
        s = scope
        while s is not None and s.kind != 'proc':
            if label is None:
                if s.is_loop:
                    return s
            elif s.label == label:
                return s
            s = s.parent
        if label is None:
            self.err(f"'{kind}' outside of a loop", pos)
        return None

    def stmt_Break(self, node: A.Break, scope):
        """`break`, `break @label` (also cancels a labeled defer)."""
        fn = self.fn
        if fn.in_defer:
            self.err('cannot break out of a defer', node.pos)
        # labeled defer cancellation
        if node.label is not None:
            s = scope
            while s is not None:
                flag = s.syms.get('@' + node.label)
                if flag is not None:
                    fn.emit(f'{flag.value} = false;')
                    return
                if s.label == node.label or s.kind == 'proc':
                    break
                s = s.parent
        target = self.find_target(scope, node.label, node.pos, 'break')
        if target is None:
            self.err(f"unknown label '@{node.label}'", node.pos)
        self.exit_scopes(scope, target)
        self.emit_defers(target)
        fn.emit(f'goto {target.break_label};')
        target.broken = True
        if not target.is_loop:
            target.flow_breaks.append(self.flow_state())
        fn.dead = True

    def stmt_Continue(self, node: A.Continue, scope):
        """`continue`, `continue @label`, `continue @switch value`."""
        fn = self.fn
        if fn.in_defer:
            self.err('cannot continue inside a defer', node.pos)
        target = self.find_target(scope, node.label, node.pos, 'continue')
        if target is None:
            self.err(f"unknown label '@{node.label}'", node.pos)
        if target.switch_top is not None:
            if node.value is None:
                self.err('`continue` on a labeled switch needs a value', node.pos)
            v = self.gen(node.value, scope, target.switch_type)
            code = self.coerce(v, target.switch_type, node.value.pos)
            tmp = fn.tmp('nx')
            fn.emit(f'{self.ctype(target.switch_type)} {tmp} = {code};')
            self.exit_scopes(scope, target)
            fn.emit(f'{target.switch_var} = {tmp};')
            fn.emit(f'goto {target.switch_top};')
            fn.dead = True
            return
        if not target.is_loop:
            self.err(f"'@{node.label}' is not a loop", node.pos)
        if node.value is not None:
            self.err('`continue` with a value only works on labeled switches', node.pos)
        self.exit_scopes(scope, target)
        fn.emit(f'goto {target.continue_label};')
        fn.dead = True
