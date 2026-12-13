"""Large parameters passed by pointer.

A parameter is a copy, so in C a large struct is copied at every call. When
nothing can tell the difference, the instance takes a pointer instead:

- the parameter is larger than two pointers (C passes it in memory anyway);
- the body never assigns it, or any part of it (`p = ...`, `p.x = ...`,
  `p[i] += ...`, a capture or loop variable reusing its name), and never
  takes a mutable address of it (`p mut&`, `p[mut&]`, a `*v` capture of
  it), so it can't change while the procedure runs (`p&` only reads);
- the procedure is an ordinary one: not exported, not `proc.inline`, no
  calling convention, not C's.

The caller passes the address of a local it never takes the address of
(nothing else can write it during the call), and otherwise of a copy made
at the call, as before. A procedure used as a value (`f&`) is called through
a small thunk that takes the value and passes its address, so procedure
pointers keep the plain C signature (the thunk also turns a slice into the
`restrict` slice a `noalias` parameter takes, noalias.py).
"""
from __future__ import annotations

from ..errors import CompileError
from ..sema import types as T
from ..syntax import ast as A
from .noalias import pointer_kind

BYREF_MIN_SIZE = 17       # bytes: more than two 64-bit registers


def root_name(node):
    """The variable an lvalue or address expression starts from (`p` in
    `p.a[1].b`), or None."""
    while isinstance(node, (A.Member, A.Index, A.Deref, A.Unwrap, A.ManyPtrOf)):
        node = node.target
    if isinstance(node, A.Choice):
        return root_name(node.deref)
    return node.name if isinstance(node, A.Name) else None


def touched_names(body) -> set:
    """Names a body assigns or takes the address of, in any form."""
    out = set()

    def capture(c):
        if isinstance(c, A.Name):
            out.add(c.name)
        elif isinstance(c, (list, tuple)):
            for x in c:
                capture(x)
        elif isinstance(c, A.TupleLit):
            for x in c.elems:
                capture(x)

    def walk(n):
        if isinstance(n, A.Assign):
            if isinstance(n.target, A.TupleLit):
                capture(n.target)
            r = root_name(n.target)
            if r is not None:
                out.add(r)
        elif isinstance(n, (A.AddrOf, A.ManyPtrOf)) and n.mut:   # `p&` only reads
            r = root_name(n.target)
            if r is not None:
                out.add(r)
        elif isinstance(n, A.Bind):
            capture(n.capture)
        elif isinstance(n, A.For):
            for it in n.items:
                capture(it.capture)
        elif isinstance(n, A.Switch):
            for arm in n.arms:
                capture(arm.capture)
                if arm.by_ref:
                    r = root_name(n.subject)
                    if r is not None:
                        out.add(r)
        children(n)

    def children(n):
        for v in vars(n).values():
            if isinstance(v, A.Node):
                walk(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, A.Node):
                        walk(x)
                    elif hasattr(x, '__dict__'):
                        children(x)
            elif v is not None and hasattr(v, '__dict__') and not isinstance(v, (str, bytes)):
                children(v)

    walk(body)
    return out


def addressed_names(body) -> set:
    """Names a body takes the address of (`x&`, `x.f mut&`, `x[&]`, a `*v`
    capture of `x`, a closure using `x`): only through those can a local
    change behind its back."""
    out = set()

    def walk(n):
        if isinstance(n, (A.AddrOf, A.ManyPtrOf)):
            r = root_name(n.target)
            if r is not None:
                out.add(r)
        elif isinstance(n, A.Switch) and any(arm.by_ref for arm in n.arms):
            r = root_name(n.subject)
            if r is not None:
                out.add(r)
        elif isinstance(n, A.ProcLit) and n.body is not None:
            # a closure reaches the locals it uses by address (expr.py make_closure)
            from .expr import free_names
            out.update(free_names(n.body))
        children(n)

    def children(n):
        for v in vars(n).values():
            if isinstance(v, A.Node):
                walk(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, A.Node):
                        walk(x)
                    elif hasattr(x, '__dict__'):
                        children(x)
            elif v is not None and hasattr(v, '__dict__') and not isinstance(v, (str, bytes)):
                children(v)

    walk(body)
    return out


class ByRefMixin:

    def byref_params(self, inst) -> frozenset:
        """Indexes of the parameters `inst` takes by pointer (decided once)."""
        if inst.byref is None:
            inst.byref = frozenset(self.find_byref(inst))
        return inst.byref

    def find_byref(self, inst):
        pv = inst.procval
        node = pv.node
        if inst.extern or pv.export_name or not isinstance(node, A.ProcLit) or node.body is None \
                or node.inline or node.callconv is not None:
            return ()
        if inst.ptype is not None and inst.ptype.variadic:
            return ()
        big = [i for i, (name, t, _) in enumerate(inst.params)
               if name and name != '_' and self.is_large_param(t)]
        if not big:
            return ()
        touched = touched_names(node.body)
        return [i for i in big if inst.params[i][0] not in touched]

    def is_large_param(self, t) -> bool:
        if not isinstance(t, (T.StructT, T.UnionT, T.TupleT, T.ArrayT, T.OptT)):
            return False
        try:
            self.complete(t)
            return self.sizeof(t, None) >= BYREF_MIN_SIZE
        except CompileError:
            return False

    def byref_arg(self, v, code: str, pt, arg_node, scope) -> str:
        """The C argument for a parameter taken by pointer: the address of
        a local nothing else can write during the call, else of a copy."""
        fn = self.fn
        if isinstance(arg_node, A.Name) and code == v.code and fn is not None and fn.inst is not None:
            sym = self.find_sym(arg_node.name, scope)
            if sym is not None and sym.kind == 'var' and sym.func is fn \
                    and not getattr(sym.node, 'is_static', False) and sym.type is pt:
                if fn.addressed is None:
                    fn.addressed = addressed_names(fn.inst.procval.node.body)
                if sym.name not in fn.addressed:
                    return f'(&{code})'
        tmp = fn.tmp('arg')
        fn.emit(f'{self.ctype(pt)} {tmp};')
        return f'({tmp} = {code}, &{tmp})'

    def callable_cname(self, inst) -> str:
        """The C function to use where `inst` is a value (a procedure
        pointer): itself, or a thunk taking every parameter by value."""
        if not self.byref_params(inst) and not self.has_restrict_slice(inst):
            return inst.cname
        thunk = getattr(inst, 'thunk', None)
        if thunk is None:
            thunk = inst.thunk = inst.cname + '_v'
            proto = self.proto(inst, name=thunk, by_value=True)
            noalias = self.noalias_params(inst)

            def arg(i, n, t):
                p = f'p_{self.c_ident(n or "_")}'
                if i in inst.byref:
                    return f'&{p}'
                if i in noalias and pointer_kind(t) == 'slice':
                    return f'*({self.restrict_ctype(t)}*)&{p}'
                return p
            args = ', '.join(arg(i, n, t) for i, (n, t, _) in enumerate(inst.params))
            call = f'{inst.cname}({args})'
            body = f'{call};' if inst.ret is T.VOID or inst.ret is T.NORETURN else f'return {call};'
            self.helper_protos.append(proto + ';')
            self.helper_defs.append(f'{proto} {{\n    {body}\n}}')
        return thunk
