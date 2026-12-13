"""Compile-time values, symbols and scopes.

`V` is what lowering an expression produces: C code plus its type and, when
known, its compile-time value. The other classes are the compile-time values
themselves (procedures, generics, namespaces, enum literals, ...), symbols
and lexical scopes.
"""
from __future__ import annotations

from ..syntax import ast as A
from . import types as T


class _NotCT:
    def __repr__(self):
        return 'NOTCT'


NOTCT = _NotCT()


class NotComptime(Exception):
    """Raised when an expression has to be evaluated at compile time but can't."""

    def __init__(self, msg='expression is not known at compile time', pos=None):
        super().__init__(msg)
        self.msg = msg
        self.pos = pos


class Inferred:
    """`V.extra` of a use of a local whose type its uses decide (`x := 0`),
    once a use has decided it: every other use must have the same type."""
    __slots__ = ('sym',)

    def __init__(self, sym):
        self.sym = sym


class V:
    """Result of lowering an expression."""
    __slots__ = ('code', 'type', 'ct', 'lval', 'mut', 'lit', 'node', 'extra')

    def __init__(self, code, type, ct=NOTCT, lval=False, mut=False, lit=None, node=None, extra=None):
        self.code = code      # C expression (None for comptime-only values)
        self.type = type
        self.ct = ct          # comptime value or NOTCT
        self.lval = lval      # addressable
        self.mut = mut        # writable
        self.lit = lit        # literal kind needing context: str, array, anon, enum, null, tuple, proc
        self.node = node
        self.extra = extra

    @property
    def is_ct(self):
        return self.ct is not NOTCT

    def __repr__(self):
        return f'V({self.code!r}: {self.type}, ct={self.ct!r})'


# --------------------------------------------------------------- comptime values

class EnumVal:
    """`.name` enum literal."""

    def __init__(self, name: str):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, EnumVal) and other.name == self.name

    def __hash__(self):
        return hash(('enum', self.name))

    def __repr__(self):
        return f'.{self.name}'


class UnionVal:
    """Comptime value of a union type (only payload-less variants)."""

    def __init__(self, type: T.UnionT, variant: str, payload=None):
        self.type = type
        self.variant = variant
        self.payload = payload

    def __eq__(self, other):
        return isinstance(other, UnionVal) and other.type is self.type and \
            other.variant == self.variant and other.payload == self.payload

    def __hash__(self):
        return hash(('union', self.type.id, self.variant))

    def __repr__(self):
        return f'{self.type}.{self.variant}'


class VoidVal:
    def __repr__(self):
        return '()'


VOIDV = VoidVal()


class NullVal:
    """`null` at compile time (an optional without a value)."""

    def __repr__(self):
        return 'null'


NULLV = NullVal()


class StructVal:
    """A struct value at compile time: its field values by name."""

    def __init__(self, type, fields: dict):
        self.type = type
        self.fields = fields

    def __eq__(self, other):
        return isinstance(other, StructVal) and other.type is self.type and other.fields == self.fields

    def __hash__(self):
        return hash((id(self.type), tuple(sorted((k, repr(v)) for k, v in self.fields.items()))))

    def __repr__(self):
        return f'{self.type}{{{", ".join(f".{k} = {v!r}" for k, v in self.fields.items())}}}'


class ArrayVal:
    """An array value at compile time (`[N]T`): its items, each a compile-time
    value or None while undefined. Never changed in place: an assignment to
    an element makes a new one, so copies stay values."""

    def __init__(self, type, items):
        self.type = type
        self.items = tuple(items)

    def replace(self, i: int, value) -> 'ArrayVal':
        items = list(self.items)
        items[i] = value
        return ArrayVal(self.type, items)

    def __eq__(self, other):
        return isinstance(other, ArrayVal) and other.type is self.type and other.items == self.items

    def __hash__(self):
        return hash((id(self.type), tuple(repr(v) for v in self.items)))

    def __repr__(self):
        return '[' + ', '.join(repr(v) for v in self.items) + ']'


class GlobalAddr:
    """The address of a global or a procedure at compile time: a C
    constant (`&name`), known before the program runs."""

    def __init__(self, code: str, type):
        self.code = code
        self.type = type

    def __eq__(self, other):
        return isinstance(other, GlobalAddr) and other.code == self.code

    def __hash__(self):
        return hash(self.code)

    def __repr__(self):
        return self.code


class ProcVal:
    """A procedure literal closed over its defining scope."""

    def __init__(self, node: A.ProcLit, scope: 'Scope', name: str, self_type=None):
        self.node = node
        self.scope = scope
        self.name = name
        self.self_type = self_type
        self.extern_name: str | None = None
        self.extern_lib: str | None = None
        self.extern_type: T.ProcT | None = None
        self.export_name: str | None = None    # `extern f := proc ...`: defined as the C symbol `f`
        self.instances: dict = {}
        self.ct_cache: dict = {}
        self.ct_trails: dict = {}      # args -> why a predicate was false (see Compiler.ct_call)
        self.closure = None            # a literal that uses locals of its procedure (Closure)

    def __repr__(self):
        return f'<proc {self.name}>'


class GenericVal:
    """A declaration inside a `with` block that still needs its parameters."""

    def __init__(self, params, decl: A.Decl, scope: 'Scope', name: str, owner=None, constraints=()):
        self.params = params          # list[(name, type_node)]
        self.constraints = constraints  # statements of the `with` block, checked per instance
        self.decl = decl
        self.scope = scope
        self.name = name
        self.owner = owner            # pattern node for methods (List(T)), else None
        self.instances: dict = {}

    @property
    def value_node(self):
        return self.decl.value

    def __repr__(self):
        return f'<generic {self.name}>'


class ArithOp:
    """`i32.wrapping.add`, `u8.saturating.sub`, ...: an integer operation in a
    mode other than "panic on overflow". Made by the compiler (Nox can't
    express it), but called and passed around like a procedure."""
    def __init__(self, mode: str, op: str, type):
        self.mode = mode      # 'wrapping' or 'saturating'
        self.op = op          # 'add', 'sub', 'mul', 'neg', 'shl'
        self.type = type

    def __repr__(self):
        return f'<{self.type}.{self.mode}.{self.op}>'


class Intrinsic:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return f'<builtin {self.name}>'


class TypeMember:
    """`T.from` / `T.new` conversion helpers and similar bound intrinsics."""

    def __init__(self, name: str, type, scope=None, start=None):
        self.name = name
        self.type = type
        self.scope = scope       # where it was written (has_decl sees that scope's extensions)
        self.start = start       # or the `i32` it was reached through (`m.i32.has_decl`)


class MemberInfo:
    """A field of a struct or tuple, or a variant of a union, as found in
    `T.fields` / `T.variants`: `.name`, `.type`, `.index`, and for fields
    `.has_default`, for variants `.tag`. `info.get(x)` reads it from `x`."""

    def __init__(self, kind: str, name: str, type, index: int, owner, has_default=False, tag=None, lookup=None):
        self.kind = kind          # 'field' | 'variant' | 'decl'
        self.lookup = lookup      # decls: (scope, start) to find the declaration with
        self.name = name
        self.type = type
        self.index = index
        self.owner = owner        # the struct / tuple / union type
        self.has_default = has_default
        self.tag = tag

    def __eq__(self, other):
        return isinstance(other, MemberInfo) and (other.owner, other.index, other.kind) == \
            (self.owner, self.index, self.kind)

    def __hash__(self):
        return hash((id(self.owner), self.index, self.kind))

    def __str__(self):
        return f'.{self.name}: {self.type}'


class MemberGet:
    """`info.get` or `info.set`, bound to its MemberInfo."""

    def __init__(self, info: MemberInfo, op: str = 'get'):
        self.info = info
        self.op = op


class NamespaceVal:
    def __init__(self, scope: 'Scope', name: str, exports=None):
        self.scope = scope
        self.name = name
        self.exports = exports   # set of names or None
        self.type = T.StructT(name)  # carrier for attached members (X.y := ...)
        self.type._resolved = True

    def __repr__(self):
        return f'<namespace {self.name}>'


class BoundMethod:
    def __init__(self, recv: V, proc, name: str):
        self.recv = recv
        self.proc = proc
        self.name = name


# --------------------------------------------------------------- symbols

class Sym:
    __slots__ = ('kind', 'name', 'value', 'type', 'cname', 'mut', 'node', 'scope',
                 'func', 'pos', 'state', 'decl_line', 'used', 'ext', 'align', 'is_param', 'addr_code')

    def __init__(self, kind, name, value=None, type=None, cname=None, mut=False,
                 node=None, scope=None, func=None, pos=None):
        self.kind = kind      # const | var | lazy | generic
        self.name = name
        self.value = value
        self.type = type
        self.cname = cname
        self.mut = mut
        self.node = node
        self.scope = scope
        self.func = func      # owning FuncCtx for locals, None for globals
        self.pos = pos
        self.state = None     # for lazy: None | 'resolving' | 'done'
        self.decl_line = None  # (list, index) for vars declared without type
        self.used = False
        self.ext = None       # TypeExt: methods added to a primitive type in this scope
        self.align = None     # `x: align(N) T`: the variable's alignment
        self.is_param = False
        self.addr_code = None   # a global's address in C, when not `(&cname)` (read-only ones)

    def __repr__(self):
        return f'Sym({self.kind} {self.name})'


class TypeExt:
    """Declarations attached to a primitive type (`i32.clamp := ...`) in one
    scope. They are visible where that scope's `i32` is: in the scope, and
    wherever its `i32` is imported (`i32 := import("ext").i32;`, `using`).
    `base` is the `i32` it extends, when it was imported."""
    def __init__(self, base: 'Sym | None' = None):
        self.ns: dict[str, Sym] = {}
        self.base = base


class Scope:
    def __init__(self, parent: 'Scope | None', kind: str = 'block', module=None, func=None):
        self.parent = parent
        self.kind = kind          # universe | module | namespace | proc | block | ct
        self.syms: dict[str, Sym] = {}
        self.usings: list = []
        self.module = module if module is not None else (parent.module if parent else None)
        self.func = func if func is not None else (parent.func if parent else None)
        self.self_type = None
        # control flow (runtime scopes)
        self.defers: list = []    # (Defer node, Scope, flag cname | None)
        self.label: str | None = None
        self.break_label: str | None = None
        self.continue_label: str | None = None
        self.is_loop = False
        self.switch_var: str | None = None     # labeled switch: (var, top label)
        self.switch_top: str | None = None
        self.switch_type = None
        self.flow_breaks: list = []   # definite-initialization states at `break`s to this scope
        self.exports: set | None = None
        self.ct_locals = kind == 'ct'

    on_define = None     # set by `noxc ide` to learn where variables are declared (hover)

    def define(self, sym: Sym):
        if Scope.on_define is not None:
            Scope.on_define(sym)
        prim = T.primitive(sym.name) if self.kind != 'universe' else None
        if prim is not None and sym.kind != 'lazy' and sym.value is not prim:
            from ..errors import CompileError
            raise CompileError(f"'{sym.name}' is a builtin type: it can't be declared again, only extended "
                               f"(`{sym.name}.name := ...`)", sym.pos)
        self.syms[sym.name] = sym
        return sym

    def lookup_local(self, name):
        return self.syms.get(name)

    def find(self, name):
        """The symbol `name` in this scope or an enclosing one (no imports, no errors)."""
        s = self
        while s is not None:
            sym = s.syms.get(name)
            if sym is not None:
                return sym
            s = s.parent
        return None

    def get_self_type(self):
        s = self
        while s is not None:
            if s.self_type is not None:
                return s.self_type
            s = s.parent
        return None
