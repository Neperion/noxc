"""Implicit conversions.

`coerce(v, t)` returns the C code of value `v` converted to type `t`, or
reports why it can't. This is where literals get their final type (untyped
numbers, strings, `[..]`, `.{..}`, `.name`, `null`) and where values flow
into optionals, unions, slices and procedure pointers.
"""
from __future__ import annotations

import re

from ..errors import CompileError
from ..sema import types as T
from ..sema.values import VOIDV, GenericVal, Inferred, NotComptime, ProcVal, Scope, Sym, UnionVal, V
from ..syntax import ast as A
from .infer import exact_in_float, int_fits_float, widens


def is_untyped(t) -> bool:
    """Is `t` the type of an untyped numeric literal?"""
    return t is T.UNTYPED_INT or t is T.UNTYPED_FLOAT


class CoerceMixin:
    def default_type(self, v: V, pos) -> T.Type:
        """The type a value gets when nothing else decides (untyped literals -> int/f64, literals -> their natural type)."""
        t = self.settle(v.type)
        if t is T.UNTYPED_INT:
            return T.INT
        if t is T.UNTYPED_FLOAT:
            return T.F64
        if v.lit == 'array':
            return self.array_lit_type(v, None, pos)
        if v.lit == 'anon':
            return self.anon_struct_type(v, pos)
        if v.lit == 'tuple':
            return T.tuple_of(self.default_type(e, pos) for e in v.extra)
        if t is T.NULL:
            self.err("cannot infer a type for 'null'; add a type like `x: ?T = null`", pos)
        if t is T.ENUMLIT:
            self.err(f"cannot infer the type of '.{v.ct.name}'; add a type annotation", pos)
        if v.lit == 'proc':
            self.err('cannot infer the parameter types of this procedure', pos)
        if t is T.COMPTIME or t is T.TYPE or t is T.NAMESPACE:
            self.err(f'{self.describe_value(v.ct)} only exists at compile time', pos)
        return t

    def value_code(self, v: V, pos) -> str:
        """C code for a value at its own (defaulted) type."""
        t = self.default_type(v, pos)
        return self.coerce(v, t, pos)

    def check_coercible(self, v: V, t: T.Type, pos):
        if self.fn is None:
            return
        if v.code is None and v.is_ct and v.lit is None and v.type is t:
            return      # a compile-time value of that very type (a global resolved from run-time code)
        self.coerce(v, t, pos)

    def coerce(self, v: V, t: T.Type, pos, what: str = 'value') -> str:
        """C code of `v` converted to type `t`; a compile error if the conversion is not allowed."""
        s = v.type
        if t is T.TYPE and s is T.TYPE:
            return None
        if s is t and v.lit is None:
            if v.code is None:
                if v.ct is VOIDV:
                    return ''
                if isinstance(v.ct, UnionVal) and self.fn is not None:
                    return self.union_ct_code(v.ct)
                self.need_rt(pos)
                self.err(f'{self.describe_value(v.ct)} only exists at compile time', pos)
            return v.code
        if s is T.NORETURN:
            if t in (T.VOID, T.NORETURN) or self.fn is None:
                return v.code
            # C wants a value here: there is none, the call never returns
            self.complete(t)
            return f'({{ {v.code}; __builtin_unreachable(); ({self.ctype(t)}){{0}}; }})'
        if t is T.VOID:
            if s is T.VOID:
                return v.code or ''
            self.err(f"expected no value, found '{s}'", pos)
        code = self.try_coerce(v, t, pos)
        if code is None:
            notes = []
            ct_c = next((x for x in (t, self.settle(v.type)) if isinstance(x, T.IntT) and x.name.startswith('c.')), None)
            if ct_c is not None and isinstance(self.settle(v.type), T.IntT) and isinstance(t, T.IntT):
                lo, hi = ct_c.range
                notes.append(f"C guarantees '{ct_c}' {lo} bits" + (f" (at most {hi})" if hi != lo else '') +
                             f" on every target, whatever its size here: convert with {t}.from(x)")
            if v.extra == 'subarray' and isinstance(t, (T.PtrT, T.OptT)):
                notes.append('`arr[a..b]` is that part of the array itself: take its address, '
                             '`arr[a..b]&` (or slice a pointer: `arr&[a..b]`)')
            if v.lit in ('str', 'array') and isinstance(t.elem if isinstance(t, T.OptT) else t, (T.PtrT, T.ManyPtrT)):
                what = {'str': '"..."&', 'array': '[...]&'}[v.lit]
                if v.extra == 'fstring':
                    what = 'f"..."&'
                elif v.extra == 'made':
                    what = 'T.name&'
                notes.append(f'a literal is a value: pointers to it are written out, `{what}`')
            sv = self.settle(v.type)
            if isinstance(sv, (T.PtrT, T.ManyPtrT)) and isinstance(t, (T.PtrT, T.ManyPtrT)) and t.align \
                    and sv.elem is t.elem and self.ptr_align(sv) < t.align:
                notes.append(f'a pointer only gains alignment through ({t}).from(p), which checks it at run time')
            if self.settle(v.type).is_numeric and self.settle(t).is_numeric and not is_untyped(v.type):
                notes.append(f'only conversions that cannot lose information are implicit; use {t}.from(x)')
            if t is T.FORMAT and isinstance(v.type, T.PtrT) and self.try_coerce_ptr(v.type, T.slice_of(T.U8)):
                notes.append('a `*str` is a pointer: dereference it, `text*` (a string value converts)')
            if isinstance(sv, (T.StructT, T.UnionT)) and isinstance(t, type(sv)) and sv.origin and t.origin \
                    and sv.origin[0].node is t.origin[0].node:
                notes.append('instances of one generic type convert only when the one change is pointers held '
                             'by value losing `mut` (`Result(E, *mut T)` to `Result(E, *T)`), never behind a '
                             '`*mut`, where the copy could store a read-only pointer that the original reads as mutable')
            if v.type is T.FORMAT:
                notes.append('an f-string with values known only at run time is a `Format`, not a string: '
                             'it formats into whatever receives it')
                notes.append(self.KEEP_FORMAT_NOTES[1])
            self.err(f"cannot convert {self.describe_v(v)} to '{t}'", pos, notes)
        return code

    def same_inferred(self, v: V, t: T.Type, pos):
        """A local whose uses decide its type (`x := 0`) has one type: a use as
        another number type is an error, not a conversion (Rust's rule; the
        order of the uses doesn't matter)."""
        if not isinstance(v.extra, Inferred) or v.is_ct:
            return
        if isinstance(t, T.OptT):
            t = t.elem
        if isinstance(t, T.FlexT):
            t = t.resolved
        if isinstance(t, (T.IntT, T.FloatT)) and t is not v.type:
            name = v.extra.sym.name
            self.err(f"'{name}' is used as '{t}' here, but other uses make it '{v.type}'", pos,
                     [f"the uses of '{name}' decide its type, and they must all agree: give it a type "
                      f"(`{name}: {v.type} = ...`) and convert where it's used as another, `{t}.from({name})`"])

    def describe_v(self, v: V) -> str:
        """Human readable description of a value for error messages."""
        if v.lit == 'str':
            return {'fstring': 'compile-time f-string', 'made': 'compile-time string'}.get(v.extra, 'string literal')
        if v.lit == 'array':
            return 'array literal'
        if v.lit == 'anon':
            return 'anonymous literal'
        if v.lit == 'null' or v.type is T.NULL:
            return "'null'"
        if v.type is T.ENUMLIT:
            return f"'.{v.ct.name}'"
        if v.type is T.UNTYPED_INT:
            return f'integer literal {v.ct}' if v.is_ct else 'integer'
        if v.type in (T.COMPTIME, T.TYPE, T.NAMESPACE):
            return self.describe_value(v.ct)
        return f"value of type '{v.type}'"

    def try_coerce(self, v: V, t: T.Type, pos) -> str | None:
        """Implicit conversion rules. Returns C code, or None if `v` cannot become a `t`."""
        s = v.type
        if isinstance(v.extra, Inferred):
            self.same_inferred(v, self.settle(t), pos)
        if t is T.FORMAT and v.lit is None:
            return self.str_to_format(v, pos)
        if isinstance(t, T.VecT) and v.lit in ('array', 'tuple'):
            return self.coerce_to_vec(v, t, pos)
        # ---------------------------------------------------- literals
        if v.lit == 'str':
            return self.coerce_str(v, t, pos)
        if v.lit == 'array':
            return self.coerce_array_lit(v, t, pos)
        if v.lit == 'anon':
            return self.coerce_anon(v, t, pos)
        if v.lit == 'tuple':
            return self.coerce_tuple_lit(v, t, pos)
        if v.lit == 'proc':
            return self.coerce_proc_lit(v, t, pos)
        # ---------------------------------------------------- inferred locals
        if (self.has_flex(s) or self.has_flex(t)) and not isinstance(s, T.FlexT) and not isinstance(t, T.FlexT):
            if self.unify_flex(s, t):
                return v.code
            # different shapes (`*[3]{integer}` to `*[]i32`): the element types meet
            fs, ft = self.flex_leaf(s), self.flex_leaf(t)
            if isinstance(fs, T.FlexT) and fs.resolved is None and not isinstance(ft, T.FlexT):
                self.unify_flex(fs, ft)
            elif isinstance(ft, T.FlexT) and ft.resolved is None and not isinstance(fs, T.FlexT):
                self.unify_flex(ft, fs)
            s2, t2 = self.deep_settle(s, True), self.deep_settle(t, True)
            return self.try_coerce(V(v.code, s2, v.ct, v.lval, v.mut), t2, pos)
        if self.has_flex(s, True) or self.has_flex(t, True):
            s2, t2 = self.deep_settle(s), self.deep_settle(t)
            if s2 is not s or t2 is not t:
                return self.try_coerce(V(v.code, s2, v.ct, v.lval, v.mut), t2, pos)
        if isinstance(s, T.FlexT):
            if s.resolved is not None:
                return self.try_coerce(V(v.code, s.resolved, v.ct, v.lval, v.mut), t, pos)
            if isinstance(t, T.FlexT) or s.accepts(self.settle(t)):
                return v.code if self.bind_flex(s, self.settle(t)) else None
            if not isinstance(t, (T.OptT, T.UnionT)):
                return None
        if isinstance(t, T.FlexT):
            if t.resolved is not None:
                return self.try_coerce(v, t.resolved, pos)
            if s is T.UNTYPED_INT or (s is T.UNTYPED_FLOAT and t.family == 'float'):
                return v.code
            return v.code if t.accepts(s) and self.bind_flex(t, s) else None
        if s is T.UNTYPED_INT:
            if isinstance(t, T.IntT):
                if v.is_ct:
                    self.ct_convert_number(v.ct, t, pos)
                    return self.int_code(v.ct, t)
                return f'(({t.ctype})({v.code}))'
            if isinstance(t, T.FloatT):
                if v.is_ct:
                    return self.ct_int_to_float(v.ct, t, pos)
                return f'(({t.ctype})({v.code}))'
        if s is T.UNTYPED_FLOAT and isinstance(t, T.FloatT):
            if v.is_ct:                                  # rounded to t; too large is an error
                return self.float_code(self.ct_convert_number(v.ct, t, pos), t)
            return f'(({t.ctype})({v.code}))'
        if s is T.UNTYPED_FLOAT and isinstance(t, T.IntT) and v.is_ct:
            val = self.ct_convert_number(v.ct, t, pos)
            return self.int_code(val, t)
        if s is T.NULL:
            if isinstance(t, T.OptT):
                return self.opt_null(t)
            if isinstance(t, T.UnionT) and not t.raw:
                cands = [var for var in t.variants if isinstance(var.type, T.OptT)]
                cands.sort(key=lambda var: var.name != 'ok')
                if cands:
                    var = cands[0]
                    return self.make_union(t, var, self.coerce(v, var.type, pos))
            return None
        if s is t:
            return self.coerce(V(v.code, s, v.ct), t, pos)
        # ---------------------------------------------------- numbers
        if isinstance(s, T.IntT) and isinstance(t, T.IntT):
            if v.is_ct:
                self.ct_convert_number(v.ct, t, pos)
            elif not widens(s, t):
                return None
            return f'(({t.ctype})({v.code}))'
        if isinstance(s, T.FloatT) and isinstance(t, T.FloatT):
            if s.bits <= t.bits or v.is_ct:
                return f'(({t.ctype})({v.code}))'
            return None
        if isinstance(s, T.IntT) and isinstance(t, T.FloatT):
            if v.is_ct:
                return self.ct_int_to_float(v.ct, t, pos)
            if int_fits_float(s, t):                 # Zig: every value of s fits exactly
                return f'(({t.ctype})({v.code}))'
            return None
        # ---------------------------------------------------- optionals
        if isinstance(t, T.OptT):
            if isinstance(s, T.OptT) and s is not t.elem:
                inner = self.try_coerce_ptr(s.elem, t.elem) if s.is_ptr_like and t.is_ptr_like else None
                if inner is not None:
                    return f'(({self.ctype(t)})({v.code}))'
                return None
            code = self.try_coerce(v, t.elem, pos) if not (s is t.elem) else v.code
            if code is None:
                return None
            if t.is_ptr_like:
                return code
            return self.make_opt(t, code)
        # ---------------------------------------------------- pointers
        if isinstance(s, (T.PtrT, T.ManyPtrT)) and isinstance(t, (T.PtrT, T.ManyPtrT)):
            conv = self.try_coerce_ptr(s, t)
            if conv is None:
                return None
            if conv == 'slice':
                n = s.elem.length
                self.complete(t)
                return f'(({self.ctype(t)}){{ ({v.code})->a, {n} }})'
            if conv == 'many_from_array':
                return f'(({v.code})->a)'
            if conv == 'cast':
                return f'(({self.ctype(t)})({v.code}))'
            if conv == 'slice_cast':
                self.complete(t)
                return f'(*({self.ctype(t)} *)&(({self.ctype(s)}[]){{{v.code}}})[0])'
            return v.code
        # ---------------------------------------------------- procs
        if v.is_ct and isinstance(v.ct, (ProcVal, list)) and isinstance(t, T.PtrT) and isinstance(t.elem, T.ProcT):
            self.err(f"expected a procedure pointer '{t}': take the procedure's address, `f&`", pos)
        if v.is_ct and isinstance(v.ct, ProcVal) and isinstance(t, T.ProcT):
            return self.proc_pointer(v.ct, t, pos)
        if v.is_ct and isinstance(v.ct, list) and v.ct and isinstance(v.ct[0], GenericVal) and isinstance(t, T.ProcT):
            return self.generic_proc_pointer(v.ct, t, pos)
        # ---------------------------------------------------- generic instances
        if self.drops_mut(s, t):
            # `Result(E, *mut T)` to `Result(E, *T)`: the same bits, read-only
            self.complete(s)
            self.complete(t)
            return f'(*({self.ctype(t)} *)&(({self.ctype(s)}[]){{{v.code}}})[0])'
        # ---------------------------------------------------- unions
        if isinstance(t, T.UnionT) and not t.raw:
            if s is T.ENUMLIT:
                var = t.variant(v.ct.name)
                if var is None:
                    # `.name` of a variant's payload union: `.out_of_memory` into
                    # `Result(AllocError, T)` is an `err`, `.end` into `Result(E, Token)` an `ok`
                    inner = [x for x in t.variants if x.has_payload and isinstance(x.type, T.UnionT)
                             and not x.type.raw and x.type.variant(v.ct.name) is not None]
                    if len(inner) == 1:
                        return self.make_union(t, inner[0], self.coerce(v, inner[0].type, pos))
                    if len(inner) > 1:
                        self.err(f"'.{v.ct.name}' is ambiguous in '{t}': it is a variant of "
                                 + ' and '.join(f"'{x.name}'" for x in inner), pos)
                if var is None:
                    self.err(f"'{t}' has no variant '{v.ct.name}'", pos,
                             [f"variants: {', '.join(x.name for x in t.variants)}"])
                if var.has_payload:
                    self.err(f"variant '.{var.name}' of '{t}' needs a payload of type '{var.type}'", pos)
                return self.make_union(t, var)
            if isinstance(s, T.UnionT):
                # a union value goes into the one variant holding exactly its
                # type (an `os.Error` into `Result(os.Error, T)`), never deeper
                exact = [x for x in t.variants if x.has_payload and x.type is s]
                if len(exact) == 1:
                    return self.make_union(t, exact[0], self.coerce(v, s, pos))
                if exact:
                    return None
                # else the variant holding an optional of it (`ok: ?U`), as a struct
                # value goes: never into a variant of a nested union
                wrapped = [x for x in t.variants if x.has_payload and isinstance(x.type, T.OptT) and x.type.elem is s]
                wrapped.sort(key=lambda x: x.name != 'ok')
                if len(wrapped) == 1 or (wrapped and wrapped[0].name == 'ok'):
                    return self.make_union(t, wrapped[0], self.coerce(v, wrapped[0].type, pos))
                return None
            var = self.pick_variant(t, v, pos)
            if var is not None:
                inner = self.coerce(v, var.type, pos)
                return self.make_union(t, var, inner)
            return None
        if isinstance(t, T.UnionT) and t.raw:
            return None
        # ---------------------------------------------------- arrays / tuples
        if isinstance(s, T.TupleT) and isinstance(t, T.ArrayT) and len(s.elems) == t.length:
            tmp = self.fn.tmp('tu') if self.fn else 'x'
            self.need_rt(pos)
            parts = [self.coerce(V(f'{tmp}.f{i}', e), t.elem, pos) for i, e in enumerate(s.elems)]
            self.complete(t)
            return f'({{ {self.ctype(s)} {tmp} = {v.code}; ({self.ctype(t)}){{{{ {", ".join(parts)} }}}}; }})'
        return None

    def drops_mut(self, s, t, seen=None) -> bool:
        """Whether `s` and `t` are instances of the same generic type whose
        values differ only by pointers that lose `mut` where they are held by
        value (`Result(E, *mut T)` and `Result(E, *T)`): the same bits, and
        nothing reachable through a `*mut` changes type, so the copy can't
        store a read-only pointer where the original reads a mutable one
        (`List(*mut T)` keeps its items behind `*mut []T`: no conversion)."""
        if not (isinstance(s, (T.StructT, T.UnionT)) and type(s) is type(t) and s is not t
                and s.origin and t.origin and s.origin[0].node is t.origin[0].node):
            return False
        return self.same_but_mut(s, t, set() if seen is None else seen)

    def same_but_mut(self, s, t, seen) -> bool:
        """`s` converts to `t` by losing `mut` on pointers held by value."""
        if s is t:
            return True
        if (id(s), id(t)) in seen:
            return True
        seen.add((id(s), id(t)))
        if isinstance(s, T.PtrT) and isinstance(t, T.PtrT):
            return self.try_coerce_ptr(s, t) in ('same', 'cast') and not getattr(t, 'align', 0)
        if isinstance(s, T.OptT) and isinstance(t, T.OptT):
            return self.same_but_mut(s.elem, t.elem, seen)
        if isinstance(s, T.TupleT) and isinstance(t, T.TupleT):
            return len(s.elems) == len(t.elems) and all(
                self.same_but_mut(a, b, seen) for a, b in zip(s.elems, t.elems))
        if isinstance(s, T.ArrayT) and isinstance(t, T.ArrayT):
            return s.length == t.length and self.same_but_mut(s.elem, t.elem, seen)
        if isinstance(s, T.StructT) and isinstance(t, T.StructT) and s.origin and t.origin \
                and s.origin[0].node is t.origin[0].node:
            return s.ordered == t.ordered and len(s.fields) == len(t.fields) and all(
                a.name == b.name and self.same_but_mut(a.type, b.type, seen) for a, b in zip(s.fields, t.fields))
        if isinstance(s, T.UnionT) and isinstance(t, T.UnionT) and s.origin and t.origin \
                and s.origin[0].node is t.origin[0].node and s.raw == t.raw:
            return len(s.variants) == len(t.variants) and all(
                a.name == b.name and a.has_payload == b.has_payload
                and (not a.has_payload or self.same_but_mut(a.type, b.type, seen))
                for a, b in zip(s.variants, t.variants))
        return False

    def try_coerce_ptr(self, s, t):
        """Implicit pointer conversions. Returns None (not allowed), 'same'
        (same C value), 'slice' (`*[N]T` -> `*[]T`), 'many_from_array'
        (`*[N]T` -> `[*]T`) or 'cast' (`**mut T` -> `**T`)."""
        if getattr(t, 'mut', False) and not getattr(s, 'mut', False):
            return None                              # never gain mutability
        if getattr(s, 'volatile', False) and not getattr(t, 'volatile', False):
            return None                              # never lose volatile (gaining it is fine)
        if getattr(t, 'align', 0) and not (isinstance(s, (T.PtrT, T.ManyPtrT)) and self.ptr_align(s) >= t.align):
            return None                              # alignment is only lost implicitly, never gained
        if isinstance(s, T.PtrT) and isinstance(t, T.PtrT):
            if s.elem is t.elem:
                return 'same'                        # alignment changes nothing in C
            if isinstance(t.elem, T.UnsizedT) and isinstance(s.elem, T.ArrayT) and s.elem.elem is t.elem.elem:
                return 'slice'
            if isinstance(s.elem, T.PtrT) and isinstance(t.elem, T.PtrT) and not s.mut \
                    and self.try_coerce_ptr(s.elem, t.elem) == 'same':
                return 'cast'
            return None
        if isinstance(s, T.PtrT) and isinstance(t, T.ManyPtrT):
            if isinstance(s.elem, T.ArrayT) and s.elem.elem is t.elem:
                return 'many_from_array'
            if s.elem is t.elem and not s.is_slice:
                return 'same'
            return None
        if isinstance(s, T.ManyPtrT) and isinstance(t, T.ManyPtrT) and s.elem is t.elem:
            return 'same'
        return None

    def pick_variant(self, u: T.UnionT, v: V, pos):
        """The variant of union `u` that a value converts into (exact type first, `ok` wins ties)."""
        cands = []
        for var in u.variants:
            if not var.has_payload:
                continue
            if var.type is v.type:
                cands.append(var)
        if not cands:
            for var in u.variants:
                if var.has_payload and self.coercible(v, var.type, pos):
                    cands.append(var)
        if not cands:
            return None
        for var in cands:
            if var.name == 'ok':
                return var
        if len(cands) > 1:
            exact = [c for c in cands if c.type is v.type]
            if len(exact) == 1:
                return exact[0]
            self.err(f"ambiguous conversion to '{u}': matches variants "
                     f"{', '.join(c.name for c in cands)}; use `.{{ .name = value }}`", pos)
        return cands[0]

    def coercible(self, v: V, t: T.Type, pos) -> bool:
        """Whether `v` converts to `t`, without emitting anything."""
        if self.fn is None:
            return v.type is t
        saved = (self.fn.lines, self.fn.indent, self.fn.counter)
        snap = self.flex_snapshot()
        self.fn.lines = list(self.fn.lines)
        try:
            return self.try_coerce(v, t, pos) is not None
        except CompileError:
            return False
        finally:
            self.fn.lines, self.fn.indent, self.fn.counter = saved
            self.flex_restore(snap)

    KEEP_FORMAT_NOTES = [
        'pass it straight to what writes it out: `println(f"...")`, `w.print(f"...")`, '
        'or a parameter of type `Format`',
        'to keep the text, write it into memory: `f"...".allocate(a)` or '
        '`f"...".write_to(buf mut&)`',
    ]

    def holds_format(self, t, seen=None) -> bool:
        """Whether a value of type `t` would hold a `Format`: directly, or in
        an optional, an array or a union variant (`Result(E, Format)`).
        Struct fields can't be Formats at all."""
        if t is T.FORMAT:
            return True
        if isinstance(t, (T.OptT, T.ArrayT)):
            return self.holds_format(t.elem, seen)
        if isinstance(t, T.UnionT):
            seen = seen or set()
            if id(t) in seen:
                return False
            seen.add(id(t))
            return any(self.holds_format(v.type, seen) for v in t.variants)
        return False

    def no_kept_format(self, t, pos, what: str):
        """A runtime f-string points to the values it prints, in the frame of
        the procedure that wrote it: it is passed down, never kept."""
        if self.holds_format(t):
            self.err(f"an f-string can't be kept in {what}: it points to the values it prints",
                     pos, self.KEEP_FORMAT_NOTES)

    def str_to_format(self, v: V, pos):
        """A string where a `Format` is expected: a format that writes it. A
        `str` value (`panic("...")`, `panic(text*)`), never a `*str`: the
        pointer is dereferenced explicitly."""
        if v.type is not T.STR:
            return None
        if v.is_ct and isinstance(v.ct, bytes):
            if self.fn is None:
                return None
            code = self.name_v(v.ct).code
        else:
            code = v.code                       # `text*`: the slice it came from
        self.need_rt(pos)
        tmp = self.fn.tmp('fstr')
        self.fn.emit(f'nox_str {tmp} = {code};')
        if not getattr(self, 'format_run_str', None):
            self.format_run_str = 'nox_format_run_str'
            proto = 'static void nox_format_run_str(const void *env, void *b)'
            self.helper_protos.append(proto + ';')
            self.helper_defs.append(f'{proto} {{\n    {self.fmt_proc("write_bytes", (), pos)}'
                                    f'(({self.fmt_type("Buffer")} *)b, *(const nox_str *)env);\n}}')
        self.stack_taken('nox_format_run_str', 'nox_format', 'a str as a Format')
        return f'((nox_format){{ nox_format_run_str, &{tmp} }})'

    def coerce_str(self, v: V, t: T.Type, pos):
        """A string literal is a value: it converts to `[N]u8` (and optionals and
        unions of it). Pointers to it are explicit: `"hi"&` is a `*[2]u8`, which
        converts to `*str`."""
        b = v.ct
        n = len(b)
        if t is T.FORMAT:                               # a string is a Format
            return self.str_to_format(v, pos)
        if t is T.STR:
            return None if self.fn is None else self.string_lit(b)
        if self.fn is None:
            raise NotComptime('string literal used at runtime', pos)
        name = self.string_lit(b)
        if isinstance(t, T.ArrayT) and t.elem is T.U8:
            if t.length != n:
                self.err(f"string of length {n} does not fit in '{t}'", pos)
            return name
        if isinstance(t, T.OptT):
            inner = self.coerce_str(v, t.elem, pos)
            if inner is None:
                return None
            if t.is_ptr_like:
                return inner
            return self.make_opt(t, inner)
        if isinstance(t, T.UnionT) and not t.raw:
            var = None
            for x in t.variants:
                if x.has_payload and self.coerce_str_ok(x.type):
                    var = x
                    break
            if var is not None:
                inner = self.coerce_str(v, var.type, pos)
                return self.make_union(t, var, inner)
        return None

    @staticmethod
    def coerce_str_ok(t):
        return isinstance(t, T.ArrayT) and t.elem is T.U8

    def array_lit_type(self, v: V, elem: T.Type | None, pos) -> T.ArrayT:
        elems = v.extra
        if elem is None:
            elem = self.peer_type([e for e in elems], pos) if elems else T.INT
        return T.array(len(elems), elem)

    def ct_int_to_float(self, n: int, t: T.FloatT, pos) -> str:
        """A compile-time integer as a float: only when the float holds it exactly."""
        if not exact_in_float(n, t):
            self.err(f"'{t}' cannot represent the integer {n} exactly; convert with {t}.from(x)", pos)
        return self.float_code(float(n), t) if abs(n) < 2 ** 53 else f'(({t.ctype}){n})'

    def peer_type(self, vs: list[V], pos) -> T.Type:
        """Common type of several values (array elements, both sides of `a if c else b`)."""
        # pointers to strings of different lengths (`"ab"&`, `"abc"&`) meet as `*str`
        if len(vs) > 1 and all(isinstance(e.type, T.PtrT) and not e.type.mut and
                               (e.type.is_slice or isinstance(e.type.elem, T.ArrayT)) and e.type.elem.elem is T.U8
                               for e in vs) and len({e.type for e in vs}) > 1:
            return T.slice_of(T.U8)
        t = None
        for e in vs:
            et = self.settle(e.type)
            if isinstance(et, T.FlexT):
                et = T.UNTYPED_FLOAT if et.family == 'float' else T.UNTYPED_INT
            if e.lit in ('array', 'anon', 'tuple', 'str'):
                et = self.default_type(e, pos)
            if t is None or is_untyped(t):
                if t is T.UNTYPED_INT and et is T.UNTYPED_FLOAT:
                    t = T.UNTYPED_FLOAT
                elif t is None or is_untyped(et) is False or et is T.UNTYPED_FLOAT:
                    t = et if not (t is T.UNTYPED_FLOAT and et is T.UNTYPED_INT) else t
                continue
            if is_untyped(et) or et is t:
                continue
            if isinstance(t, T.IntT) and isinstance(et, T.IntT):
                peer = self.int_peer(V(None, t), V(None, et), t, et)
                if peer is None:
                    self.err(f"incompatible integer types '{t}' and '{et}'; convert with {t}.from(x)", pos)
                t = peer
            elif isinstance(t, T.FloatT) and isinstance(et, T.FloatT):
                t = t if t.bits >= et.bits else et
            elif isinstance(t, T.IntT) and isinstance(et, T.FloatT) and int_fits_float(t, et):
                t = et
            elif isinstance(t, T.FloatT) and isinstance(et, T.IntT) and int_fits_float(et, t):
                pass
            elif et is T.NULL and not isinstance(t, T.OptT):
                t = T.opt(t)
            elif t is T.NULL:
                t = T.opt(et)
            elif (peer := self.pointer_peer(t, et)) is not None:
                t = peer
            elif not (isinstance(t, T.OptT) and (et is t.elem or et is T.NULL)):
                self.err(f"incompatible types '{t}' and '{et}'", pos)
        if t is T.UNTYPED_INT:
            return T.INT
        if t is T.UNTYPED_FLOAT:
            return T.F64
        return t

    def pointer_peer(self, a: T.Type, b: T.Type):
        """Common type of two pointers (or optional pointers): the one the
        other converts to (`*mut T` and `*T` meet in `*T`), else None."""
        ptr = (T.PtrT, T.ManyPtrT)
        oa, ob = isinstance(a, T.OptT), isinstance(b, T.OptT)
        ea, eb = (a.elem if oa else a), (b.elem if ob else b)
        if not (isinstance(ea, ptr) and isinstance(eb, ptr)):
            return None
        if self.try_coerce_ptr(eb, ea) is not None:
            t = ea
        elif self.try_coerce_ptr(ea, eb) is not None:
            t = eb
        else:
            return None
        return T.opt(t) if oa or ob else t

    ZERO = re.compile(r'(?:\(\(\w+\)\s*)?\(?(?:0+(?:\.0*)?(?:[uU]?[lL]{0,2}|f)|false|NULL)\)?\)?')

    def drop_zeros(self, parts: list[str]) -> list[str]:
        """An array initializer without its trailing zeros, which C fills
        in (`[0].repeat(4096)` is `{{ 0 }}`, not 4,096 zeros)."""
        n = len(parts)
        while n > 1 and self.ZERO.fullmatch(parts[n - 1]):
            n -= 1
        return parts[:n]

    def coerce_array_lit(self, v: V, t: T.Type, pos):
        """Array literal `[a, b]` to an array or an optional array."""
        elems: list[V] = v.extra
        if isinstance(t, T.ArrayT):
            if t.length != len(elems):
                self.err(f"array literal has {len(elems)} elements, expected {t.length}", pos)
            parts = self.drop_zeros([self.coerce(e, t.elem, pos) for e in elems])
            self.complete(t)
            return f'(({self.ctype(t)}){{{{ {", ".join(parts)} }}}})'
        if isinstance(t, T.OptT):
            inner = self.coerce_array_lit(v, t.elem, pos)
            if inner is None:
                return None
            return self.make_opt(t, inner)
        return None

    def coerce_tuple_lit(self, v: V, t: T.Type, pos):
        """Tuple literal `(a, b)` to a tuple, a homogeneous array, an optional or a Result `ok`."""
        elems: list[V] = v.extra
        if isinstance(t, T.TupleT):
            if len(t.elems) != len(elems):
                self.err(f'tuple has {len(elems)} elements, expected {len(t.elems)}', pos)
            parts = [f'.f{i} = {self.coerce(e, et, pos)}' for i, (e, et) in enumerate(zip(elems, t.elems))
                     if et is not T.VOID]
            self.complete(t)
            return f'(({self.ctype(t)}){{ {", ".join(parts)} }})'
        if isinstance(t, T.ArrayT):
            if t.length != len(elems):
                self.err(f'tuple has {len(elems)} elements, expected {t.length}', pos)
            parts = self.drop_zeros([self.coerce(e, t.elem, pos) for e in elems])
            self.complete(t)
            return f'(({self.ctype(t)}){{{{ {", ".join(parts)} }}}})'
        if isinstance(t, T.OptT):
            inner = self.coerce_tuple_lit(v, t.elem, pos)
            if inner is None:
                return None
            return self.make_opt(t, inner)
        if isinstance(t, T.UnionT) and not t.raw:
            var = t.variant('ok')
            if var is not None and var.has_payload:
                inner = self.coerce_tuple_lit(v, var.type, pos)
                if inner is not None:
                    return self.make_union(t, var, inner)
            var = self.literal_variant(t, v, pos)
            if var is not None:
                return self.make_union(t, var, self.coerce(v, var.type, pos))
        return None

    def literal_variant(self, u: T.UnionT, v: V, pos):
        """The variant of `u` that a literal (`(1, 2)`, `.{ .radius = 2.0 }`)
        converts into: the only one whose payload it fits. Several is an
        error, as for any value."""
        cands = [var for var in u.variants if var.has_payload and var.name != 'ok'
                 and self.coercible(v, var.type, pos)]
        if len(cands) > 1:
            self.err(f"ambiguous conversion to '{u}': matches variants "
                     f"{', '.join(c.name for c in cands)}; use `.{{ .name = value }}`", pos)
        return cands[0] if cands else None

    def anon_struct_type(self, v: V, pos) -> T.StructT:
        """The anonymous struct (or tuple) type of an untargeted `.{ ... }` literal."""
        items = v.extra
        if any(name is None for name, _ in items):
            return T.tuple_of(self.default_type(e, pos) for _, e in items)
        key = ('anon',) + tuple((n, self.default_type(e, pos).id) for n, e in items)
        cache = self.__dict__.setdefault('_anon_structs', {})
        st = cache.get(key)
        if st is None:
            st = T.StructT('struct')
            st.anonymous = True
            st._fields = [T.Field(n, self.default_type(e, pos)) for n, e in items]
            cache[key] = st
        return st

    def coerce_anon(self, v: V, t: T.Type, pos):
        """`.{ ... }` to a struct, union variant, array, tuple or optional of those."""
        items: list = v.extra   # list[(name|None, V)]
        node = v.node
        if isinstance(t, T.OptT):
            inner = self.coerce_anon(v, t.elem, pos)
            if inner is None:
                return None
            return self.make_opt(t, inner)
        if isinstance(t, T.StructT):
            return self.struct_init(t, items, pos)
        if isinstance(t, T.UnionT):
            named = [n for n, _ in items if n is not None]
            if len(items) == 1 and named and t.variant(named[0]) is not None:
                var = t.variant(named[0])
                if not var.has_payload:
                    self.err(f"variant '{var.name}' has no payload", pos)
                if t.raw:
                    self.complete(t)
                    return f'(({self.ctype(t)}){{ .{self.field_cname(var.name)} = {self.coerce(items[0][1], var.type, pos)} }})'
                inner = self.coerce(items[0][1], var.type, pos)
                return self.make_union(t, var, inner)
            if len(items) == 1 and named and not t.raw:
                # `.{ .syntax = msg }` into `Result(ParseError, T)`: a variant of the `err` union
                inner = [x for x in t.variants if x.has_payload and isinstance(x.type, T.UnionT)
                         and not x.type.raw and x.type.variant(named[0]) is not None]
                if len(inner) == 1:
                    return self.make_union(t, inner[0], self.coerce_anon(v, inner[0].type, pos))
            var = t.variant('ok')
            if var is not None and var.has_payload:
                inner = self.coerce_anon(v, var.type, pos)
                if inner is not None:
                    return self.make_union(t, var, inner)
            if not t.raw:
                var = self.literal_variant(t, v, pos)      # `.{ .radius = 2.0 }`: the variant it fits
                if var is not None:
                    return self.make_union(t, var, self.coerce(v, var.type, pos))
            return None
        if isinstance(t, T.ArrayT):
            if any(n is not None for n, _ in items):
                return None
            return self.coerce_array_lit(V(None, None, lit='array', extra=[e for _, e in items]), t, pos)
        if isinstance(t, T.TupleT):
            return self.coerce_tuple_lit(V(None, None, lit='tuple', extra=[e for _, e in items]), t, pos)
        return None

    def struct_init(self, st: T.StructT, items, pos) -> str:
        """C compound literal for struct `st` from positional or named field values (defaults filled in)."""
        fields = st.fields
        inits = {}
        positional = all(n is None for n, _ in items)
        if positional:
            if len(items) > len(fields):
                self.err(f"too many values for '{st}' ({len(items)} given, {len(fields)} fields)", pos)
            for f, (_, e) in zip(fields, items):
                inits[f.name] = e
        else:
            for n, e in items:
                if n is None:
                    self.err('cannot mix named and positional fields', pos)
                if st.field(n) is None:
                    self.err(f"'{st}' has no field '{n}'", pos)
                if n in inits:
                    self.err(f"field '{n}' is initialized twice", pos)
                inits[n] = e
        parts = []
        for f in fields:
            if f.type is T.VOID:
                continue
            if f.name in inits:
                parts.append(f'.{self.field_cname(f.name)} = {self.coerce(inits[f.name], f.type, pos)}')
            elif f.default is not None:
                dnode, dscope = f.default
                if isinstance(dnode, A.Undefined):
                    # `items: [N]T = undefined`: a literal may leave it unset. In debug and
                    # safe builds its bytes are 0xAA, as for every undefined value
                    if self.safe and self.fn is not None:
                        self.complete(f.type)
                        ct = self.ctype(f.type)
                        parts.append(f'.{self.field_cname(f.name)} = ({{ {ct} u_; memset(&u_, 0xAA, sizeof u_); u_; }})')
                    continue
                dv = self.gen(dnode, dscope, f.type)
                parts.append(f'.{self.field_cname(f.name)} = {self.coerce(dv, f.type, pos)}')
            else:
                self.err(f"missing field '{f.name}' in a literal of '{st}'", pos,
                         [f"'{f.name}' has no default value; give it one (`{f.name}: {f.type} = ...`) "
                          'or set it in the literal'])
        self.complete(st)
        return f'(({self.ctype(st)}){{ {", ".join(parts)} }})'

    def coerce_proc_lit(self, v: V, t: T.Type, pos):
        """A procedure literal with inferred parameter types, typed by the expected procedure type."""
        if not isinstance(t, T.ProcT):
            return None
        return self.proc_pointer(self.type_proc_lit(v.ct, t, pos), t, pos)

    def type_proc_lit(self, pv: ProcVal, pt: T.ProcT, pos) -> ProcVal:
        """A copy of a procedure literal with its inferred parameter types filled in from `pt`."""
        node = pv.node
        if len(node.params) != len(pt.params):
            self.err(f'procedure takes {len(node.params)} parameters, expected {len(pt.params)}', pos)
        # build a concrete copy of the literal with the parameter types filled in
        sc = Scope(pv.scope, 'namespace')
        params = []
        for i, (p, ptype) in enumerate(zip(node.params, pt.params)):
            tname = f'__param_type_{i}'
            sc.define(Sym('const', tname, value=ptype, type=T.TYPE))
            params.append(A.Param(p.pos, p.name, p.type or A.Name(p.pos, tname), p.default))
        sc.define(Sym('const', '__ret_type', value=pt.ret, type=T.TYPE))
        ret = node.ret if node.ret is not None else (A.Name(node.pos, '__ret_type') if node.ret_inferred else None)
        lit = A.ProcLit(node.pos, params, ret, False, node.body, node.callconv)
        typed = ProcVal(lit, sc, pv.name, pv.self_type)
        typed.closure = pv.closure
        return typed

    def proc_pointer(self, pv: ProcVal, pt: T.ProcT, pos) -> str:
        """C function name of a non-generic procedure used as a value of procedure type `pt`."""
        if pv.extern_type is not None:
            inst = pv.instances[()]
        else:
            if any(self.is_type_param(p, Scope(pv.scope, 'ct')) for p in pv.node.params):
                self.err(f"'{pv.name}' has compile-time parameters and cannot be used as a value", pos)
            inst = self.instance(pv, (), pos)
        if inst.envs:
            self.err(f"'{pv.name}' uses local variables of a procedure, so it can't be a procedure pointer: "
                     'it can only be called, or passed to a procedure parameter', pos,
                     ["a closure doesn't outlive the call it is passed to, and a pointer could"])
        if inst.ptype.params != pt.params or inst.ptype.ret is not pt.ret:
            self.err(f"procedure '{pv.name}' has type '{inst.ptype}', expected '{pt}'", pos)
        self.need_rt(pos)
        cname = self.callable_cname(inst)
        self.stack_taken(cname, inst.ptype)
        return cname

    def generic_proc_pointer(self, gvs, pt: T.ProcT, pos) -> str:
        for gv in gvs:
            node = gv.value_node
            if not isinstance(node, A.ProcLit) or len(node.params) != len(pt.params):
                continue
            b = {}
            params = {n for n, _ in gv.params}
            ok = all(self.unify(p.type, a, params, b, gv.scope) for p, a in zip(node.params, pt.params))
            if ok and all(n in b for n in params):
                pv, _ = self.instantiate_generic(gv, b, pos)
                return self.proc_pointer(pv, pt, pos)
        self.err(f"cannot use generic '{gvs[0].name}' as '{pt}'", pos)
