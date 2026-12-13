"""Numeric typing rules: Zig-style integer widening and Rust-like inference
of untyped locals.

* An integer converts implicitly only when no value can be lost
  (`widens`): same signedness and at least as many bits, or unsigned into a
  strictly wider signed type. Compile-time constants convert when they fit.
  Anything else needs `T.from(x)`.
* `x := 0` (or `x := 1.5`) gives `x` a `FlexT`: a placeholder that is bound
  by the first concrete type it meets (an annotated variable, a parameter, an
  index, the other operand of an arithmetic operator, ...). Each procedure is
  compiled in two passes: the first discovers the bindings, the second
  generates code with the settled types. Placeholders that nothing binds
  default to `i32` / `f64` (grammar/types.json "defaults").
"""
from __future__ import annotations

from ..sema import types as T


def is_integer(t) -> bool:
    """Integer types, integer literals and integer placeholders."""
    return isinstance(t, T.IntT) or t is T.UNTYPED_INT or (isinstance(t, T.FlexT) and t.family == 'int')


def int_fits_float(s: T.IntT, t: T.FloatT) -> bool:
    """Does float type `t` hold every value of integer type `s` exactly? (Zig:
    `u24` and `i25` fit in `f32`, `u25` doesn't.)"""
    return s.range[1] - (1 if s.signed and not s.sign_varies else 0) <= t.precision


def exact_in_float(n: int, t: T.FloatT) -> bool:
    """Is the integer `n` exactly a value of float type `t`?"""
    n = abs(n)
    if n == 0:
        return True
    if n.bit_length() > t.max_exp:
        return False
    while n % 2 == 0:
        n //= 2
    return n.bit_length() <= t.precision


def widens(s: T.IntT, t: T.IntT) -> bool:
    """Can every value of integer type `s` be represented by `t`, on every
    target? C's types count with the sizes C guarantees (`c.int` has 16 to 32
    bits), so a conversion that compiles on one target compiles on all."""
    if s is t:
        return True
    most, fewest = s.range[1], t.range[0]
    if t.sign_varies:                            # `c.char`: only from itself
        return False
    if s.sign_varies:                            # `c.char` into a type holding both i8 and u8
        return t.signed and fewest > most
    if s.signed == t.signed:
        return fewest >= most
    return not s.signed and t.signed and fewest > most


class InferMixin:
    def init_infer(self):
        self.flex_fixed: dict | None = None   # decl -> settled type (2nd pass); None outside procedures
        self.flex_vars: list[T.FlexT] = []    # placeholders created in the current pass

    # ------------------------------------------------------------ placeholders
    def local_numeric_type(self, v, key):
        """Type of a new local initialized with an untyped number: the settled
        type in the second pass, else a fresh placeholder (outside procedure
        bodies: the default type)."""
        family = 'float' if v.type is T.UNTYPED_FLOAT else 'int'
        if self.flex_fixed is None:
            return T.F64 if family == 'float' else T.INT
        if key in self.flex_fixed:
            return self.flex_fixed[key]
        f = T.FlexT(family, key)
        self.flex_vars.append(f)
        return f

    def local_array_type(self, v, key):
        """Type of a new local initialized with an array literal whose elements
        are all untyped numbers or placeholders (`a := [1, n]`): an array of a
        placeholder shared with those elements, so uses of the array decide the
        element type. None when the literal has a concrete element type."""
        elems = v.extra
        if self.flex_fixed is None or not elems:
            return None
        family = 'int'
        for e in elems:
            et = self.settle(e.type)
            if e.lit is not None or not (et in (T.UNTYPED_INT, T.UNTYPED_FLOAT) or isinstance(et, T.FlexT)):
                return None
            if et is T.UNTYPED_FLOAT or isinstance(et, T.FlexT) and et.family == 'float':
                family = 'float'
        if key in self.flex_fixed:
            elem = self.flex_fixed[key]
        else:
            elem = T.FlexT(family, key)
            self.flex_vars.append(elem)
            for e in elems:
                if isinstance(e.type, T.FlexT) and not self.bind_flex(e.type, elem):
                    return None
        return T.array(len(elems), elem)

    def unify_flex(self, s: T.Type, t: T.Type) -> bool:
        """Matches two types that differ only by placeholders (`[2]{integer}`
        and `[2]i64`), binding the placeholders."""
        s, t = self.settle(s), self.settle(t)
        if s is t:
            return True
        if isinstance(s, T.FlexT) or isinstance(t, T.FlexT):
            f, o = (s, t) if isinstance(s, T.FlexT) else (t, s)
            return (isinstance(o, T.FlexT) or f.accepts(o)) and self.bind_flex(f, o)
        if type(s) is not type(t):
            return False
        if isinstance(s, T.ArrayT):
            return s.length == t.length and self.unify_flex(s.elem, t.elem)
        if isinstance(s, (T.PtrT, T.ManyPtrT)):
            return (s.mut or not t.mut) and self.unify_flex(s.elem, t.elem)
        if isinstance(s, (T.UnsizedT, T.OptT)):
            return self.unify_flex(s.elem, t.elem)
        return False

    def deep_settle(self, t: T.Type, default: bool = False) -> T.Type:
        """`t` with bound placeholders replaced inside arrays, pointers and
        optionals (`[2]{integer}` becomes `[2]i64` once bound); with `default`,
        unbound ones take their default type."""
        if isinstance(t, T.FlexT):
            return self.settle_default(t) if default else self.settle(t)
        if isinstance(t, T.ArrayT):
            e = self.deep_settle(t.elem, default)
            return t if e is t.elem else T.array(t.length, e)
        if isinstance(t, (T.PtrT, T.ManyPtrT)):
            e = self.deep_settle(t.elem, default)
            return t if e is t.elem else (T.ptr if isinstance(t, T.PtrT) else T.manyptr)(e, t.mut)
        if isinstance(t, T.UnsizedT):
            e = self.deep_settle(t.elem, default)
            return t if e is t.elem else T.unsized(e)
        if isinstance(t, T.OptT):
            e = self.deep_settle(t.elem, default)
            return t if e is t.elem else T.opt(e)
        return t

    @staticmethod
    def flex_leaf(t: T.Type) -> T.Type:
        """The innermost element type of nested arrays, pointers and optionals."""
        while isinstance(t, (T.ArrayT, T.PtrT, T.ManyPtrT, T.UnsizedT, T.OptT)):
            t = t.elem
        return t

    def has_flex(self, t: T.Type, bound: bool = False) -> bool:
        """Does `t` contain an unbound placeholder (with `bound`: a bound one)?"""
        if isinstance(t, T.FlexT):
            return False                      # a bare placeholder is handled on its own
        leaf = self.flex_leaf(t)
        return isinstance(leaf, T.FlexT) and (leaf.resolved is not None) == bound

    @staticmethod
    def settle(t: T.Type) -> T.Type:
        """The concrete type behind a placeholder, if already bound."""
        if isinstance(t, T.FlexT):
            return t.resolved or t
        return t

    def settle_default(self, t: T.Type) -> T.Type:
        """Like `settle`, but binds an unbound placeholder to its default."""
        if isinstance(t, T.FlexT):
            r = t.root()
            if r.bound is None:
                r.bound = T.F64 if r.family == 'float' else T.INT
            return r.bound
        return t

    def flex_default(self, t: T.FlexT) -> T.Type:
        return t.resolved or (T.F64 if t.family == 'float' else T.INT)

    @staticmethod
    def bind_flex(f: T.FlexT, t: T.Type) -> bool:
        """Binds a placeholder group to `t` (a concrete type or another group)."""
        r = f.root()
        if isinstance(t, T.FlexT):
            o = t.root()
            if o is r:
                return True
            if r.family != o.family:
                return False
            if r.bound is not None and o.bound is None:
                o.bound = r.bound
            r.link = o
            return r.bound is None or o.bound is r.bound
        if r.bound is not None:
            return r.bound is t
        if not r.accepts(t):
            return False
        r.bound = t
        return True

    def flex_snapshot(self):
        return [(f, f.link, f.bound) for f in self.flex_vars]

    @staticmethod
    def flex_restore(snap):
        for f, link, bound in snap:
            f.link, f.bound = link, bound

    # ------------------------------------------------------------ procedure passes
    def infer_passes(self, compile_body):
        """Runs `compile_body()` until the types of untyped locals are settled.

        Returns whatever the last (code generating) pass returned."""
        saved = self.flex_fixed, self.flex_vars
        fixed: dict = {}
        try:
            while True:
                self.flex_fixed, self.flex_vars = fixed, []
                result = compile_body()
                if not self.flex_vars:
                    return result
                for f in self.flex_vars:
                    fixed[f.key] = self.flex_default(f)
        finally:
            self.flex_fixed, self.flex_vars = saved

    # ------------------------------------------------------------ integers
    def int_peer(self, l, r, lt: T.IntT, rt: T.IntT):
        """Common type of two integer operands (Zig peer resolution), or None."""
        if lt is rt:
            return lt
        if l.is_ct and self.fits(l.ct, rt):
            return rt
        if r.is_ct and self.fits(r.ct, lt):
            return lt
        if widens(lt, rt):
            return rt
        if widens(rt, lt):
            return lt
        return None

    @staticmethod
    def fits(val, t: T.IntT) -> bool:
        return isinstance(val, int) and not isinstance(val, bool) and t.min <= val <= t.max
