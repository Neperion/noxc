"""SIMD vectors: `Vec(N, T)`.

A `Vec(4, f32)` is four `f32` operated on together. In C it is a GCC
vector (`typedef float V __attribute__((vector_size(16)))`), which GCC and
Clang compile to the CPU's SIMD instructions (SSE, AVX, NEON), or to
plain loops where there are none.

- Items: integers of 8, 16, 32 or 64 bits, `f32`, `f64`, `bool`. The
  length is a power of two. A `Vec(N, bool)` (a mask) is stored as bytes
  holding 0 or -1, what C's vector comparisons give, so masks combine with
  `&`-like operations directly.
- Operators apply item by item, both operands of the same vector type (an
  untyped literal is repeated: `v * 2`): arithmetic, bit operations and
  shifts on integers, arithmetic on floats, `and`/`or`/`!` on masks, and
  comparisons, which give a mask. On integers, checked builds check each
  item exactly as for single numbers (the same code, in a loop); `fast`
  and `small` builds use the vector operation as it is.
- `v[i]` is an item (bounds checked); items of a mask are read-only.
- An array literal is a vector where one is expected (`v: Vec(4, i32) =
  [1, 2, 3, 4];`); array values convert explicitly, both ways
  (`Vec(4, i32).from(a)`, `[4]i32.from(v)`); and `Vec(N, U).from(v)` converts each item as
  `U.from` does (checked).
- `Vec(N, T).splat(x)`; reductions (`sum`, `min`, `max`, `all`, `any`)
  are Nox code in lib/builtin.nox, on top of indexing.
"""
from __future__ import annotations

from ..sema import types as T
from ..sema.values import V
from ..syntax import ast as A

VEC_ITEMS = (8, 16, 32, 64)
MAX_VEC_ALIGN = 16          # GCC caps a vector's alignment (x86-64 and AArch64, no -mavx)


def is_vec(t) -> bool:
    return isinstance(t, T.VecT)


class SimdMixin:

    def vec_type(self, n, elem, pos) -> T.VecT:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n & (n - 1):
            self.err(f"a vector's length is a power of two (1, 2, 4, 8, ...), not {n}", pos)
        ok = (isinstance(elem, T.IntT) and elem.bits in VEC_ITEMS and elem.storage == elem.bits) or \
            (isinstance(elem, T.FloatT) and elem.bits in (32, 64)) or elem is T.BOOL
        if not ok:
            self.err(f"a vector holds integers of 8 to 64 bits, f32, f64 or bool, not '{elem}'", pos)
        return T.vec(n, elem)

    # ------------------------------------------------------------ C type
    def lane_ctype(self, t: T.VecT) -> str:
        return 'int8_t' if t.elem is T.BOOL else self.ctype(t.elem)

    def vec_ctype(self, t: T.VecT) -> str:
        name = f'nox_vec{t.length}_{self.tname(t.elem)}'
        if t.id not in self.type_state:
            self.type_state[t.id] = 'done'
            size, align = self.vec_layout(t)
            self.type_forwards.append(
                f'typedef {self.lane_ctype(t)} {name} __attribute__((vector_size({size})));\n'
                f'_Static_assert(sizeof({name}) == {size} && _Alignof({name}) == {align}, "noxc layout of {t}");')
        return name

    def vec_layout(self, t: T.VecT):
        size = t.length * (1 if t.elem is T.BOOL else self.sizeof(t.elem, None))
        return size, min(size, MAX_VEC_ALIGN)

    # ------------------------------------------------------------ conversions
    def coerce_to_vec(self, v: V, t: T.VecT, pos, explicit=False, splat=False):
        """An array literal (implicitly), an array of the same items
        (`explicit`: `Vec(N, T).from(a)`) or an untyped number (`splat`:
        an operand) as a vector; None when `v` isn't one of those."""
        s = self.settle(v.type)
        if v.lit in ('array', 'tuple'):
            if len(v.extra) != t.length:
                self.err(f'{len(v.extra)} items for a vector of {t.length}', pos)
            return self.vec_of_items([self.coerce(e, t.elem, pos) for e in v.extra], t)
        if explicit and isinstance(s, T.ArrayT) and s.elem is t.elem and s.length == t.length:
            self.need_rt(pos)
            return self.vec_from_array(v.code, t)
        if splat and s in (T.UNTYPED_INT, T.UNTYPED_FLOAT) and t.elem is not T.BOOL:
            return self.vec_splat_code(self.coerce(v, t.elem, pos), t)
        return None

    def vec_item_code(self, code: str, t: T.VecT) -> str:
        return f'(-({code}))' if t.elem is T.BOOL else code

    def vec_of_items(self, codes, t: T.VecT) -> str:
        return f'(({self.ctype(t)}){{ {", ".join(self.vec_item_code(c, t) for c in codes)} }})'

    def vec_splat_code(self, code: str, t: T.VecT) -> str:
        self.need_rt(None)
        tmp = self.fn.tmp('x')
        item = self.vec_item_code(tmp, t)
        return (f'({{ {self.lane_ctype(t)} {tmp} = {code}; '
                f'({self.ctype(t)}){{ {", ".join([item] * t.length)} }}; }})')

    def vec_from_array(self, code: str, t: T.VecT) -> str:
        """An array's bytes as a vector (the same layout, item for item; a
        mask's bools become 0 or -1)."""
        if t.elem is T.BOOL:
            return self.vec_map(code, T.array(t.length, T.BOOL), t, lambda x: f'(-(int8_t)({x}))', array=True)
        tmp = self.fn.tmp('a')
        return f'({{ __typeof__({code}) {tmp} = {code}; {self.ctype(t)} v_; memcpy(&v_, &{tmp}, sizeof v_); v_; }})'

    def vec_to_array(self, code: str, s: T.VecT, at: T.ArrayT) -> str:
        self.complete(at)
        tmp = self.fn.tmp('v')
        fix = f' for (int i_ = 0; i_ < {s.length}; i_++) r_.a[i_] = {tmp}[i_] != 0;' if s.elem is T.BOOL else \
            f' memcpy(&r_, &{tmp}, sizeof r_);'
        return f'({{ {self.ctype(s)} {tmp} = {code}; {self.ctype(at)} r_;{fix} r_; }})'

    def vec_map(self, code: str, s, t: T.VecT, item, array=False) -> str:
        """`item(x)` (C code of one result item from one source item) for
        each item: a loop GCC vectorizes when there is nothing to check."""
        tmp = self.fn.tmp('v')
        src = f'{tmp}.a[i_]' if array else f'{tmp}[i_]'
        return (f'({{ __typeof__({code}) {tmp} = {code}; {self.ctype(t)} r_; '
                f'for (int i_ = 0; i_ < {t.length}; i_++) r_[i_] = {item(src)}; r_; }})')

    def vec_convert(self, v: V, t, pos):
        """`T.from(v)` with a vector on either side; None if neither is one."""
        s = self.settle(v.type)
        if isinstance(t, T.ArrayT) and is_vec(s):
            if t.length != s.length or t.elem is not s.elem:
                self.err(f"cannot convert '{s}' to '{t}': the array needs {s.length} items of type '{s.elem}'", pos)
            return V(self.vec_to_array(v.code, s, t), t)
        if not is_vec(t):
            return None
        if is_vec(s):
            if s.length != t.length:
                self.err(f"cannot convert '{s}' to '{t}': not the same number of items", pos)
            if s is t:
                return V(v.code, t)
            if t.elem is T.BOOL or s.elem is T.BOOL:
                self.err(f"cannot convert '{s}' to '{t}': masks convert only to masks", pos)
            if not self.safe or (isinstance(t.elem, T.FloatT)) or \
                    (isinstance(s.elem, T.IntT) and isinstance(t.elem, T.IntT) and
                     s.elem.min >= t.elem.min and s.elem.max <= t.elem.max):
                return V(f'__builtin_convertvector({v.code}, {self.ctype(t)})', t)
            # checked item by item, as `U.from(x)` is
            return V(self.vec_map(v.code, s, t, lambda x: self.int_convert(x, s.elem, t.elem, pos)), t)
        if isinstance(s, T.PtrT) and s.is_slice and s.elem.elem is t.elem:
            return V(self.vec_load(v.code, s, t, pos), t)
        code = self.coerce_to_vec(v, t, pos, explicit=True)
        if code is None:
            self.err(f"cannot convert '{s}' to '{t}'", pos)
        return V(code, t)

    def vec_len_check(self, slice_code: str, t: T.VecT, pos) -> str:
        if not self.safe:
            return ''
        return f'nox_check_vec_len({slice_code}.len, {t.length}, {self.loc(pos)}); '

    def vec_load(self, code: str, st, t: T.VecT, pos) -> str:
        """`Vec(N, T).from(s)`: the N items of the slice `s` (checked)."""
        self.need_rt(pos)
        s, ct = self.fn.tmp('s'), self.ctype(t)
        if t.elem is T.BOOL:
            fill = f'for (int i_ = 0; i_ < {t.length}; i_++) r_[i_] = -(int8_t){s}.ptr[i_]; '
        else:
            fill = f'memcpy(&r_, {s}.ptr, sizeof r_); '
        return f'({{ {self.ctype(st)} {s} = {code}; {self.vec_len_check(s, t, pos)}{ct} r_; {fill}r_; }})'

    def vec_store(self, target: V, node: A.Call, scope) -> V:
        """`v.store(dst)`: copies the items into the slice `dst` (checked)."""
        t = self.settle(target.type)
        if len(node.args) != 1:
            self.err(f"'{t}.store' takes one slice: `v.store(dst[i..i + {t.length}] mut&)`", node.pos)
        st = T.slice_of(t.elem, True)
        d = self.gen(node.args[0], scope, st)
        self.need_rt(node.pos)
        dc = self.coerce(d, st, node.args[0].pos)
        v, s = self.fn.tmp('v'), self.fn.tmp('s')
        if t.elem is T.BOOL:
            copy = f'for (int i_ = 0; i_ < {t.length}; i_++) {s}.ptr[i_] = {v}[i_] != 0; '
        else:
            copy = f'memcpy({s}.ptr, &{v}, sizeof {v}); '
        return V(f'({{ {self.ctype(t)} {v} = {target.code}; {self.ctype(st)} {s} = {dc}; '
                 f'{self.vec_len_check(s, t, node.pos)}{copy}(void)0; }})', T.VOID)

    # ------------------------------------------------------------ items
    def vec_index(self, target: V, idx: V, ic: str, node) -> V:
        t = target.type
        if idx.is_ct and not 0 <= idx.ct < t.length:
            self.err(f'index {idx.ct} out of bounds for a vector of length {t.length}', node.pos)
        i = ic if idx.is_ct else self.check_index(ic, t.length, self.loc(node.pos))
        if t.elem is T.BOOL:
            return V(f'(({target.code})[{i}] != 0)', T.BOOL)
        return V(f'({target.code})[{i}]', t.elem, lval=target.lval, mut=target.mut)

    # ------------------------------------------------------------ operators
    def vec_operands(self, op, l: V, r: V, pos):
        """Both operands as C code of one vector type (literals repeated)."""
        lt, rt = self.settle(l.type), self.settle(r.type)
        t = lt if is_vec(lt) else rt
        if is_vec(lt) and is_vec(rt) and lt is not rt:
            self.err(f"'{op}' needs two vectors of the same type, found '{lt}' and '{rt}'", pos)
        codes = []
        for v, vt in ((l, lt), (r, rt)):
            if is_vec(vt):
                codes.append(v.code)
                continue
            code = self.coerce_to_vec(v, t, pos, splat=True) if v.lit in ('array', 'tuple') or \
                vt in (T.UNTYPED_INT, T.UNTYPED_FLOAT) else None
            if code is None:
                self.err(f"'{op}' needs two vectors of the same type, found '{lt}' and '{rt}'", pos,
                         [f'repeat a single value with `{t}.splat(x)`'])
            codes.append(code)
        return t, codes[0], codes[1]

    def vec_binary(self, op: str, l: V, r: V, pos) -> V:
        self.need_rt(pos, "vector arithmetic")
        t, a, b = self.vec_operands(op, l, r, pos)
        e = t.elem
        mask = T.vec(t.length, T.BOOL)
        if op in ('==', '!=', '<', '<=', '>', '>='):
            if e is T.BOOL and op not in ('==', '!='):
                self.err(f"'{op}' doesn't order bools", pos)
            return V(f'__builtin_convertvector(({a}) {op} ({b}), {self.ctype(mask)})', mask)
        if e is T.BOOL:
            if op not in ('and', 'or'):
                self.err(f"'{op}' doesn't apply to masks ('{t}'): they take `and`, `or` and `!`", pos)
            return V(f'(({a}) {"&" if op == "and" else "|"} ({b}))', t)
        if op in ('and', 'or'):
            self.err(f"'{op}' expects masks (Vec(N, bool)), found '{t}'", pos)
        if isinstance(e, T.FloatT):
            if op not in ('+', '-', '*', '/'):
                self.err(f"'{op}' doesn't apply to vectors of floats", pos)
            return V(f'(({a}) {op} ({b}))', t)
        if op not in ('+', '-', '*', '/', '%', '&', '|', '^', '<<', '>>'):
            self.err(f"'{op}' doesn't apply to vectors", pos)
        if op in ('&', '|', '^') or not self.safe:
            return V(f'(({a}) {op} ({b}))', t)
        # checked: each item as a single number would be
        ta, tb = self.fn.tmp('a'), self.fn.tmp('b')
        item = self.int_arith(op, e, f'{ta}[i_]', f'{tb}[i_]', pos)
        return V(f'({{ {self.ctype(t)} {ta} = {a}, {tb} = {b}, r_; '
                 f'for (int i_ = 0; i_ < {t.length}; i_++) r_[i_] = {item}; r_; }})', t)

    def vec_unary(self, op: str, v: V, pos) -> V:
        self.need_rt(pos, "vector arithmetic")
        t = self.settle(v.type)
        e = t.elem
        if op == '!':
            if e is not T.BOOL:
                self.err(f"'!' expects a mask (Vec(N, bool)), found '{t}'", pos)
            return V(f'(~({v.code}))', t)
        if op == '~':
            if not isinstance(e, T.IntT):
                self.err(f"'~' expects a vector of integers, found '{t}'", pos)
            return V(f'(~({v.code}))', t)
        if op == '-':
            if isinstance(e, T.FloatT):
                return V(f'(-({v.code}))', t)
            if not (isinstance(e, T.IntT) and e.signed):
                self.err(f"'-' expects a vector of signed numbers, found '{t}'", pos)
            if not self.safe:
                return V(f'(-({v.code}))', t)
            return V(self.vec_map(v.code, t, t, lambda x: self.int_negate(e, x, pos)), t)
        self.err(f"'{op}' doesn't apply to vectors", pos)

    def vec_splat(self, t: T.VecT, node: A.Call, scope) -> V:
        if len(node.args) != 1:
            self.err(f"'{t}.splat' takes one value", node.pos)
        x = self.gen(node.args[0], scope, t.elem)
        self.need_rt(node.pos)
        return V(self.vec_splat_code(self.coerce(x, t.elem, node.args[0].pos), t), t)
