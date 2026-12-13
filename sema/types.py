"""Nox type representations.

Types are interned so that structurally equal types are the same Python
object, which makes type equality an `is` comparison. Structs and unions are
nominal: evaluating a `struct { }` expression always makes a new type.

The builtin numeric types are created from grammar/types.json.
"""
from __future__ import annotations

import itertools

from ..grammar import TYPES

_ids = itertools.count(1)


class Type:
    kind = 'type'

    def __init__(self):
        self.id = next(_ids)
        self.ns: dict = {}          # attached declarations: name -> Symbol
        self.cname: str | None = None

    # -- classification helpers -------------------------------------------
    @property
    def is_float(self):
        return isinstance(self, FloatT)

    @property
    def is_numeric(self):
        return isinstance(self, (IntT, FloatT, UntypedIntT, UntypedFloatT, FlexT))

    @property
    def is_comptime_only(self):
        if isinstance(self, (ArrayT, OptT)):
            return self.elem.is_comptime_only
        # unsized arrays (`[]T`, `str`) don't store their length: only a
        # compile-time value can be one (a string literal); at run time they
        # live behind a slice `*[]T`
        return isinstance(self, (TypeT, UntypedIntT, UntypedFloatT, NullT, EnumLitT,
                                 NamespaceT, AnonLitT, ComptimeT, UnsizedT, ProcT)) or getattr(self, 'comptime_only', False)

    def __repr__(self):
        return f'<{self}>'


class IntT(Type):
    kind = 'int'

    def __init__(self, name: str, bits: int, signed: bool, ctype: str):
        super().__init__()
        self.name = name
        self.bits = bits
        self.signed = signed
        self.ctype = ctype
        self.range = (bits, bits)    # C's types (`c.int`): the sizes C allows, [fewest, most]
        self.sign_varies = False     # `c.char`: signed on some targets, unsigned on others

    @property
    def min(self):
        return -(1 << (self.bits - 1)) if self.signed else 0

    @property
    def max(self):
        return (1 << (self.bits - 1)) - 1 if self.signed else (1 << self.bits) - 1

    @property
    def storage(self) -> int:
        """Bits of the C integer type holding it (`u3` is stored in 8)."""
        return next(s for s in (8, 16, 32, 64, 128) if self.bits <= s)

    @property
    def odd(self) -> bool:
        """Narrower than its C storage, so results need range checks or masking."""
        return self.bits != self.storage

    @property
    def uctype(self) -> str:
        """The unsigned C type of the same storage size."""
        return 'unsigned __int128' if self.storage == 128 else f'uint{self.storage}_t'

    def __str__(self):
        return self.name


class FloatT(Type):
    kind = 'float'

    def __init__(self, name: str, bits: int, ctype: str, suffix: str = ''):
        super().__init__()
        self.name = name
        self.bits = bits
        self.ctype = ctype
        self.suffix = suffix   # C literal suffix (f, L, Q)

    def __str__(self):
        return self.name


class SimpleT(Type):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def __str__(self):
        return self.name


class BoolT(SimpleT):
    kind = 'bool'


class VoidT(SimpleT):
    kind = 'void'


class NoReturnT(SimpleT):
    kind = 'noreturn'


class TypeT(SimpleT):
    kind = 'typetype'


class UntypedIntT(SimpleT):
    kind = 'untyped_int'


class UntypedFloatT(SimpleT):
    kind = 'untyped_float'


class NullT(SimpleT):
    kind = 'null'


class EnumLitT(SimpleT):
    kind = 'enumlit'


class AnonLitT(SimpleT):
    kind = 'anonlit'


class NamespaceT(SimpleT):
    kind = 'namespace'


class FormatT(SimpleT):
    """A runtime f-string: its formatting procedure and the values it
    formats, which live on the stack of the code that built it."""
    kind = 'format'


class ComptimeT(SimpleT):
    """Type of comptime-only values (procs that are not yet instantiated, ...)"""
    kind = 'comptime'


class FlexT(Type):
    """Type of an untyped runtime local (`x := 0`) whose type is still being
    inferred from its uses (Rust-like). `family` is 'int' or 'float'.

    Flexible types that meet are linked (union-find); meeting a concrete
    type binds the whole group. Unbound groups get the default type."""
    kind = 'flex'

    def __init__(self, family: str, key):
        super().__init__()
        self.family = family
        self.key = key            # the declaration this type belongs to
        self.link: FlexT | None = None
        self.bound: Type | None = None

    def root(self) -> 'FlexT':
        r = self
        while r.link is not None:
            r = r.link
        return r

    @property
    def resolved(self) -> 'Type | None':
        return self.root().bound

    def accepts(self, t: Type) -> bool:
        """Can this group be bound to concrete type `t`?"""
        return isinstance(t, IntT if self.family == 'int' else FloatT)

    def __str__(self):
        r = self.resolved
        return str(r) if r is not None else ('{integer}' if self.family == 'int' else '{float}')


class PtrT(Type):
    kind = 'ptr'

    def __init__(self, elem: Type, mut: bool, align: int = 0, volatile: bool = False):
        super().__init__()
        self.elem = elem
        self.mut = mut
        self.align = align        # `*align(16) T`: more than T's alignment (0: T's own)
        self.volatile = volatile  # `*volatile T`: every access through it happens, in order

    @property
    def is_slice(self):
        return isinstance(self.elem, UnsizedT)

    def __str__(self):
        al = f'align({self.align}) ' if self.align else ''
        vo = 'volatile ' if self.volatile else ''
        return f"*{'mut ' if self.mut else ''}{vo}{al}{self.elem}"


class ManyPtrT(Type):
    kind = 'manyptr'

    def __init__(self, elem: Type, mut: bool, align: int = 0, volatile: bool = False):
        super().__init__()
        self.elem = elem
        self.mut = mut
        self.align = align        # `[*]align(16) T`
        self.volatile = volatile  # `[*]volatile T`

    def __str__(self):
        al = f'align({self.align}) ' if self.align else ''
        vo = 'volatile ' if self.volatile else ''
        return f"[*{'mut' if self.mut else ''}]{vo}{al}{self.elem}"


class UnsizedT(Type):
    """[]T -- an array of unknown length; only usable behind a pointer."""
    kind = 'unsized'

    def __init__(self, elem: Type):
        super().__init__()
        self.elem = elem

    def __str__(self):
        if self.elem is U8:
            return 'str'
        return f'[]{self.elem}'


class ArrayT(Type):
    kind = 'array'

    def __init__(self, length: int, elem: Type):
        super().__init__()
        self.length = length
        self.elem = elem

    def __str__(self):
        return f'[{self.length}]{self.elem}'


class VecT(Type):
    """`Vec(N, T)`: N numbers (or bools) operated on together (SIMD). In C, a
    GCC vector (`__attribute__((vector_size))`); a `Vec(N, bool)` holds
    0 or -1 in bytes, as C's vector comparisons give."""
    kind = 'vector'

    def __init__(self, length: int, elem: Type):
        super().__init__()
        self.length = length
        self.elem = elem

    def __str__(self):
        return f'Vec({self.length}, {self.elem})'


class OptT(Type):
    kind = 'opt'

    def __init__(self, elem: Type):
        super().__init__()
        self.elem = elem

    @property
    def is_ptr_like(self):
        return is_ptr_like(self.elem)

    def __str__(self):
        return f'?{self.elem}'


class TupleT(Type):
    kind = 'tuple'

    def __init__(self, elems: tuple):
        super().__init__()
        self.elems = elems

    def __str__(self):
        if len(self.elems) == 1:
            return f'({self.elems[0]},)'
        return '(' + ', '.join(map(str, self.elems)) + ')'


class ProcT(Type):
    kind = 'proc'

    def __init__(self, params: tuple, ret: Type, callconv: str | None, variadic: bool = False):
        super().__init__()
        self.params = params
        self.ret = ret
        self.callconv = callconv
        self.variadic = variadic      # C's `...`: only for extern C functions

    def __str__(self):
        r = '' if isinstance(self.ret, VoidT) else f' -> {self.ret}'
        params = [str(p) for p in self.params] + (['..'] if self.variadic else [])
        return f"proc({', '.join(params)}){r}"


class Field:
    def __init__(self, name: str, type: Type, default=None, using=False, pos=None, align=None):
        self.name = name
        self.type = type
        self.default = default   # AST node or None
        self.using = using
        self.pos = pos
        self.align = align       # `name: align(N) T`, or None


class Variant:
    def __init__(self, name: str, type: Type | None, tag: int, pos=None):
        self.name = name
        self.type = type   # None or VOID for no payload
        self.tag = tag
        self.pos = pos

    @property
    def has_payload(self):
        return self.type is not None and not isinstance(self.type, VoidT)


class Lazy:
    """Mixin for nominal types whose members are evaluated on demand."""

    def init_lazy(self, name, resolver):
        """Sets up on-demand evaluation of the members."""
        self.name = name
        self._resolver = resolver   # callable(self) -> None that fills members
        self._resolved = resolver is None
        self._resolving = False
        self.origin = None          # (proc value, args tuple) for generic instances
        self.pending = False        # `X: type;` placeholder not defined yet

    def resolve(self):
        """Evaluates the members now (re-entrant calls are ignored)."""
        if self._resolved:
            return
        if self._resolving:
            return
        self._resolving = True
        try:
            self._resolver(self)
        finally:
            self._resolving = False
        self._resolved = True


class StructT(Type, Lazy):
    kind = 'struct'

    def __init__(self, name: str, resolver=None):
        super().__init__()
        self.init_lazy(name, resolver)
        self._fields: list[Field] = []
        self.packed = False
        self.ordered = False         # `struct.ordered`: fields in declaration order, C's layout
        self.anonymous = False

    @property
    def fields(self) -> list[Field]:
        self.resolve()
        return self._fields

    def field(self, name):
        for f in self.fields:
            if f.name == name:
                return f
        return None

    def __str__(self):
        if self.anonymous:
            return 'struct { ' + ', '.join(f'{f.name}: {f.type}' for f in self.fields) + ' }'
        return self.name


class UnionT(Type, Lazy):
    kind = 'union'

    def __init__(self, name: str, resolver=None):
        super().__init__()
        self.init_lazy(name, resolver)
        self._variants: list[Variant] = []
        self.raw = False
        self.tag_type: Type | None = None

    @property
    def variants(self) -> list[Variant]:
        self.resolve()
        return self._variants

    def variant(self, name):
        for v in self.variants:
            if v.name == name:
                return v
        return None

    def __str__(self):
        return self.name


# ------------------------------------------------------------------ interning

_cache: dict = {}


def _intern(key, factory):
    t = _cache.get(key)
    if t is None:
        t = factory()
        _cache[key] = t
    return t


def ptr(elem: Type, mut: bool = False, align: int = 0, volatile: bool = False) -> PtrT:
    return _intern(('ptr', elem.id, mut) + ((align,) if align else ()) + (('v',) if volatile else ()),
                   lambda: PtrT(elem, mut, align, volatile))


def manyptr(elem: Type, mut: bool = False, align: int = 0, volatile: bool = False) -> ManyPtrT:
    return _intern(('many', elem.id, mut) + ((align,) if align else ()) + (('v',) if volatile else ()),
                   lambda: ManyPtrT(elem, mut, align, volatile))


def unsized(elem: Type) -> UnsizedT:
    return _intern(('unsized', elem.id), lambda: UnsizedT(elem))


def slice_of(elem: Type, mut: bool = False) -> PtrT:
    return ptr(unsized(elem), mut)


def array(n: int, elem: Type) -> ArrayT:
    return _intern(('array', n, elem.id), lambda: ArrayT(n, elem))


def vec(n: int, elem: Type) -> VecT:
    return _intern(('vec', n, elem.id), lambda: VecT(n, elem))


def opt(elem: Type) -> OptT:
    return _intern(('opt', elem.id), lambda: OptT(elem))


def tuple_of(elems) -> Type:
    elems = tuple(elems)
    if not elems:
        return VOID
    return _intern(('tuple',) + tuple(e.id for e in elems), lambda: TupleT(elems))


def proc(params, ret: Type, callconv=None, variadic: bool = False) -> ProcT:
    params = tuple(params)
    if callconv in ('C', 'c'):
        callconv = None              # Nox procedures already use C's convention: the same type
    return _intern(('proc', callconv, variadic, ret.id) + tuple(p.id for p in params),
                   lambda: ProcT(params, ret, callconv, variadic))


# ------------------------------------------------------------------ builtins

BOOL = BoolT('bool')
VOID = VoidT('()')
NORETURN = NoReturnT('Never')      # `builtin.Never`, the empty union `union {}`
TYPE = TypeT('type')
UNTYPED_INT = UntypedIntT('int')               # `int`: integer literals and compile-time integers
UNTYPED_FLOAT = UntypedFloatT('compl f128')     # float literals and compile-time floats: `compl f128`
NULL = NullT('null')
ENUMLIT = EnumLitT('enum literal')
ANONLIT = AnonLitT('anonymous literal')
NAMESPACE = NamespaceT('namespace')
COMPTIME = ComptimeT('comptime value')
FORMAT = FormatT('Format')

#: every builtin type by name (numbers come from types.json)
BUILTIN_TYPES: dict[str, Type] = {}
for _d in TYPES['integers']:
    BUILTIN_TYPES[_d['name']] = IntT(_d['name'], _d['bits'], _d['signed'], _d['c'])
for _d in TYPES['floats']:
    BUILTIN_TYPES[_d['name']] = FloatT(_d['name'], _d['bits'], _d['c'], _d.get('suffix', ''))
    BUILTIN_TYPES[_d['name']].precision = _d['precision']
    BUILTIN_TYPES[_d['name']].max_exp = _d['max_exp']

U8 = BUILTIN_TYPES['u8']
U16 = BUILTIN_TYPES['u16']
U32 = BUILTIN_TYPES['u32']
I64 = BUILTIN_TYPES['i64']
ISIZE = BUILTIN_TYPES['isize']
USIZE = BUILTIN_TYPES['usize']
I32 = BUILTIN_TYPES['i32']
#: Rust-like defaults for untyped runtime values and range captures
INT = BUILTIN_TYPES[TYPES['defaults']['int']]
F64 = BUILTIN_TYPES[TYPES['defaults']['float']]
RANGE_INT = BUILTIN_TYPES[TYPES['defaults']['range']]

STR = unsized(U8)

BUILTIN_TYPES.update({'bool': BOOL, 'type': TYPE, 'str': STR, 'namespace': NAMESPACE})
BUILTIN_TYPES[TYPES['comptime_int']] = UNTYPED_INT

def _descriptor(name: str, fields) -> StructT:
    """A compile-time-only struct of builtin.nox (it holds `type` values)."""
    st = StructT(name)
    st._fields = [Field(n, t) for n, t in fields]
    st.comptime_only = True
    return st


# `T.fields` / `T.variants` items: builtin.Field and builtin.Variant
FIELD_INFO = _descriptor('Field', [('name', STR_SLICE := slice_of(BUILTIN_TYPES['u8'])), ('value_type', TYPE),
                                   ('index', UNTYPED_INT), ('has_default', BOOL)])
VARIANT_INFO = _descriptor('Variant', [('name', STR_SLICE), ('value_type', TYPE),
                                       ('index', UNTYPED_INT), ('tag', UNTYPED_INT)])
# `T.decls` items: builtin.Decl (a method's `value_type` is its procedure type)
DECL_INFO = _descriptor('Decl', [('name', STR_SLICE), ('value_type', TYPE), ('index', UNTYPED_INT)])

_odd_ints: dict[str, IntT] = {}
_C_INT_STORAGE = {8: 'int8_t', 16: 'int16_t', 32: 'int32_t', 64: 'int64_t', 128: '__int128'}


def primitive(name: str) -> 'Type | None':
    """The builtin type a name denotes (`i32`, `bool`, `u3`, ...), or None.
    Such names can't be declared again: only extended (`i32.m := ...`)."""
    return BUILTIN_TYPES.get(name) or odd_int(name)


def is_primitive(t: 'Type') -> bool:
    name = getattr(t, 'name', None)
    return isinstance(name, str) and primitive(name) is t


def odd_int(name: str) -> IntT | None:
    """Arbitrary width integers like `u3` or `i7`, stored in the next C type."""
    if name in _odd_ints:
        return _odd_ints[name]
    if len(name) < 2 or name[0] not in 'iu' or not name[1:].isdigit():
        return None
    bits = int(name[1:])
    if not 0 < bits <= TYPES['odd_int_max_bits']:
        return None
    signed = name[0] == 'i'
    size = next(s for s in _C_INT_STORAGE if bits <= s)
    base = _C_INT_STORAGE[size]
    if not signed:
        base = 'unsigned __int128' if size == 128 else 'u' + base
    t = IntT(name, bits, signed, base)
    _odd_ints[name] = t
    return t


def is_zero_sized(t: Type, seen=None) -> bool:
    """A type with no bits: `()`, a struct or tuple of zero-sized fields,
    an array of none or of zero-sized items, a pointer to one."""
    if t is VOID:
        return True
    seen = seen or set()
    if id(t) in seen:
        return False
    seen.add(id(t))
    if isinstance(t, ArrayT):
        return t.length == 0 or is_zero_sized(t.elem, seen)
    if isinstance(t, StructT):
        # `struct.ordered` has C's layout (C's opaque types are `struct.ordered { }`): never zero-sized
        return not t.packed and not t.ordered and \
            all(is_zero_sized(f.type, seen) for f in t.fields)
    if isinstance(t, TupleT):
        return all(is_zero_sized(e, seen) for e in t.elems)
    if isinstance(t, PtrT):
        return is_zero_ptr(t)
    return False


def is_zero_ptr(t: Type) -> bool:
    """`*T` with a zero-sized struct, tuple or `()` as `T`: no bits either
    (Zig's rule), so it never dangles. A `*[0]T` stays a real pointer: it
    converts to a slice, which needs an address."""
    return isinstance(t, PtrT) and not t.is_slice and not t.volatile and \
        isinstance(t.elem, (StructT, TupleT)) and is_zero_sized(t.elem) or \
        isinstance(t, PtrT) and t.elem is VOID


def is_ptr_like(t: Type) -> bool:
    """Pointers that are a single C pointer (so `?T` can use NULL)."""
    return isinstance(t, (PtrT, ManyPtrT, ProcT)) and not (isinstance(t, PtrT) and t.is_slice) \
        and not is_zero_ptr(t)
