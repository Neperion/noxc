"""Checked integer arithmetic.

Integer overflow is an error: at compile time it stops compilation, at run
time it panics. The C code uses GCC's `__builtin_*_overflow`, which checks
against the C storage type; types narrower than their storage (`u3`, `i12`)
get an extra range check, so a `u3` never holds 8.

Shifts follow Rust: the shift amount must be smaller than the bit width
(otherwise panic) and bits shifted out are lost. Conversions follow Zig:
`T.from(x)` panics when the value doesn't fit, `T.truncate(x)` keeps the
low bits.
"""
from __future__ import annotations

from .. import grammar as G
from ..sema import types as T
from ..sema.values import NULLV, ArithOp, NamespaceVal, Scope, Sym, V

_BUILTIN = {'+': 'add', '-': 'sub', '*': 'mul'}


class ArithMixin:
    def int_bounds_bad(self, t: T.IntT, x: str) -> str | None:
        """C condition that `x` (in t's storage type) is outside t's range."""
        if not t.odd:
            return None
        hi = f'{x} > {self.int_code(t.max, t)}'
        return f'({x} < {self.int_code(t.min, t)} || {hi})' if t.signed else f'({hi})'

    def int_wrap(self, t: T.IntT, code: str) -> str:
        """Keeps the low `t.bits` bits of a value in t's storage type."""
        if not t.odd:
            return code
        if not t.signed:
            return f'(({t.ctype})(({code}) & {self.int_code(t.max, t)}))'
        sh = t.storage - t.bits
        return f'(({t.ctype})(({t.ctype})(({t.uctype})({code}) << {sh}) >> {sh}))'

    def overflow_panic(self, pos) -> str:
        self.need_rt(pos)
        return self.fail('integer overflow', pos)

    # ------------------------------------------------ wrapping and saturating
    def arith_namespace(self, t: T.IntT, mode: str) -> NamespaceVal:
        """`i32.wrapping` / `i32.saturating`: the operations of that mode, as a
        namespace (so `using i32.wrapping;` then `add(a, b)` works)."""
        key = (t, mode)
        if key not in self.arith_namespaces:
            sc = Scope(None, 'namespace')
            for op in G.ARITH_MODES[mode]:
                sc.syms[op] = Sym('const', op, value=ArithOp(mode, op, t), type=T.COMPTIME)
            self.arith_namespaces[key] = NamespaceVal(sc, f'{t}.{mode}')
        return self.arith_namespaces[key]

    def arith_op_type(self, f: ArithOp) -> T.ProcT:
        t = f.type
        params = [t] if f.op == 'neg' else [t, T.U32 if f.op == 'shl' else t]
        return T.proc(tuple(params), T.opt(t) if f.mode == 'checked' else t)

    def call_arith_op(self, f: ArithOp, node, scope) -> V:
        """`i32.wrapping.add(a, b)`: wrapping keeps the low bits of the exact
        result (two's complement); saturating clamps it to the type's range."""
        t, pos = f.type, node.pos
        ptypes = self.arith_op_type(f).params
        if len(node.args) != len(ptypes):
            self.err(f"'{t}.{f.mode}.{f.op}' takes {len(ptypes)} argument{'s' if len(ptypes) > 1 else ''}", pos)
        vs = [self.gen(a, scope, pt) for a, pt in zip(node.args, ptypes)]
        codes = [self.coerce(v, pt, a.pos) for v, pt, a in zip(vs, ptypes, node.args)]
        if f.mode == 'checked':
            return self.checked_op(f, vs, codes)
        if all(v.is_ct for v in vs):
            return self.ct_to_v(self.ct_arith_op(f, [v.ct for v in vs]), t, pos)
        self.need_rt(pos)
        return V(self.wrapping_code(f.op, t, codes) if f.mode == 'wrapping'
                 else self.saturating_code(f.op, t, codes), t)

    def checked_op(self, f: ArithOp, vs: list, codes: list[str]) -> V:
        """`i32.checked.add(a, b)`: the result, or null when it doesn't fit."""
        t = f.type
        rt = T.opt(t)
        null = self.opt_null(rt) if self.fn is not None else None
        if all(v.is_ct for v in vs):
            args = [v.ct for v in vs]
            exact = {'add': lambda: args[0] + args[1], 'sub': lambda: args[0] - args[1],
                     'mul': lambda: args[0] * args[1], 'neg': lambda: -args[0]}[f.op]()
            ok = t.min <= exact <= t.max
            if self.fn is None:             # at compile time: an optional value
                return V(None, rt, ct=exact if ok else NULLV)
            if ok:
                return V(self.make_opt(rt, self.int_code(exact, t)), rt, ct=exact)
            return V(null, rt, ct=NULLV)
        if f.op == 'neg':
            a, b = '0', codes[0]
            op = 'sub'
        else:
            (a, b), op = codes, f.op
        bad = self.int_bounds_bad(t, 'r_')
        cond = f'__builtin_{op}_overflow(a_, b_, &r_)' + (f' || {bad}' if bad else '')
        return V(f'({{ {t.ctype} a_ = {a}, b_ = {b}, r_; ({cond}) ? {null} : {self.make_opt(rt, "r_")}; }})', rt)

    def ct_arith_op(self, f: ArithOp, args):
        t = f.type
        a = args[0]
        b = args[1] if len(args) > 1 else None
        exact = {'add': lambda: a + b, 'sub': lambda: a - b, 'mul': lambda: a * b,
                 'neg': lambda: -a, 'shl': lambda: a << b if b < 4096 else (0 if a == 0 else a * 2 ** 4096)}[f.op]()
        if f.mode == 'wrapping':
            return self.wrap_int(exact, t)
        return max(t.min, min(t.max, exact))

    def wrapping_code(self, op: str, t: T.IntT, codes: list[str]) -> str:
        # computed on unsigned integers (at least `unsigned int`, so C's
        # promotions can't overflow), then brought back into t
        u = 'unsigned int' if t.storage < 32 else t.uctype
        if op == 'neg':
            raw = f'(0u - ({u})({codes[0]}))'
        else:
            raw = f'(({u})({codes[0]}) {"+-*"["add sub mul".split().index(op)]} ({u})({codes[1]}))'
        return self.int_wrap(t, f'(({t.ctype}){raw})') if t.odd else f'(({t.ctype}){raw})'

    def saturating_code(self, op: str, t: T.IntT, codes: list[str]) -> str:
        lo, hi = self.int_code(t.min, t), self.int_code(t.max, t)
        a, b = codes
        if op == 'shl':
            if t.signed:
                return (f'({{ {t.ctype} a_ = {a}; uint32_t b_ = {b}; '
                        f'a_ == 0 ? a_ : b_ >= {t.bits - 1} ? (a_ < 0 ? {lo} : {hi}) : '
                        f'a_ > ({hi} >> b_) ? {hi} : a_ < ({lo} >> b_) ? {lo} : '
                        f'({t.ctype})(({t.uctype})a_ << b_); }})')
            return (f'({{ {t.ctype} a_ = {a}; uint32_t b_ = {b}; '
                    f'a_ == 0 ? a_ : b_ >= {t.bits} || a_ > ({hi} >> b_) ? {hi} : ({t.ctype})(a_ << b_); }})')
        builtin = {'add': 'add', 'sub': 'sub', 'mul': 'mul'}[op]
        if not t.signed:
            clamp = {'add': hi, 'sub': lo, 'mul': hi}[op]
        else:
            clamp = {'add': f'(b_ > 0 ? {hi} : {lo})', 'sub': f'(b_ < 0 ? {hi} : {lo})',
                     'mul': f'((a_ < 0) == (b_ < 0) ? {hi} : {lo})'}[op]
        out = (f'r_ > {hi} || r_ < {lo}' if t.signed else f'r_ > {hi}') if t.odd else '0'
        return (f'({{ {t.ctype} a_ = {a}, b_ = {b}, r_; '
                f'(__builtin_{builtin}_overflow(a_, b_, &r_) || {out}) ? {clamp} : r_; }})')

    def int_arith(self, op: str, t: T.IntT, a: str, b: str, pos, b_ct=None) -> str:
        """`a op b` in type t, panicking on overflow, division by zero and bad shifts.
        `b_ct` is the right operand's value when it is known at compile time."""
        ovf = self.overflow_panic(pos)
        if op in _BUILTIN and not self.safe and not t.odd:
            # unchecked: the plain operation (it wraps: `-fwrapv`), which C
            # compilers vectorize; an overflow test ending in
            # `__builtin_unreachable()` would stop them
            return f'(({t.ctype})({a} {op} {b}))'
        if op in _BUILTIN:
            bad = self.int_bounds_bad(t, 'r_')
            cond = f'__builtin_{_BUILTIN[op]}_overflow({a}, {b}, &r_)' + (f' || {bad}' if bad else '')
            return f'({{ {t.ctype} r_; if ({cond}) {ovf}; r_; }})'
        if op in ('/', '%'):
            if b_ct is not None and (b_ct != -1 or not t.signed):
                return f'(({t.ctype})({a} {op} {b}))'          # known non-zero divisor
            zero = '' if b_ct is not None else f'if (!d_) {self.fail("division by zero", pos)}; '
            res = f'r_ = ({t.ctype})(a_ {op} d_);'
            if t.signed:   # MIN / -1 overflows (and is undefined in C)
                neg = (f'if (__builtin_sub_overflow(({t.ctype})0, a_, &r_){" || " + self.int_bounds_bad(t, "r_") if t.odd else ""}) {ovf};'
                       if op == '/' else 'r_ = 0;')
                res = f'if (d_ == -1) {{ {neg} }} else {res}'
            return f'({{ {t.ctype} a_ = {a}; {t.ctype} d_ = {b}; {t.ctype} r_; {zero}{res} r_; }})'
        if op in ('<<', '>>'):
            check = '' if b_ct is not None else \
                f'if ((nox_umax)(s_) >= {t.bits}) {self.fail("shift amount too large", pos)}; '
            res = self.int_wrap(t, f'({t.ctype})(({t.uctype})a_ << s_)') if op == '<<' else '(a_ >> s_)'
            return f'({{ {t.ctype} a_ = {a}; __typeof__({b}) s_ = {b}; {check}({t.ctype}){res}; }})'
        raise AssertionError(op)

    def int_negate(self, t: T.IntT, code: str, pos) -> str:
        if not t.signed:
            self.err(f"cannot negate an unsigned integer of type '{t}'", pos)
        return self.int_arith('-', t, f'({t.ctype})0', code, pos)

    def check_shift_amount(self, amount: int, t: T.IntT, pos):
        if not 0 <= amount < t.bits:
            self.err(f"shift amount {amount} is out of range for '{t}' (0..{t.bits - 1})", pos)

    def int_convert(self, code: str, s: T.Type, t: T.IntT, pos) -> str:
        """Run-time `T.from(x)` from an integer or float: panics if the value doesn't fit."""
        if isinstance(s, T.FloatT):
            lo = f'{float(t.min - 1).hex()}L' if t.bits < 64 else f'{float(t.min).hex()}L'
            lo_op = '>' if t.bits < 64 else '>='
            cond = f'!(v_ {lo_op} {lo} && v_ < {float(t.max + 1).hex()}L)'
        elif isinstance(s, T.IntT):
            conds = []
            if t.min > s.min:
                conds.append(f'v_ < {self.int_code(t.min, s)}')
            if t.max < s.max:
                conds.append(f'v_ > {self.int_code(t.max, s)}')
            if not conds:
                return f'(({t.ctype})({code}))'
            cond = ' || '.join(conds)
        else:
            return f'(({t.ctype})({code}))'
        self.need_rt(pos)
        return (f'({{ __typeof__({code}) v_ = {code}; if ({cond}) '
                f'{self.fail(f"value does not fit in \'{t}\'", pos)}; ({t.ctype})v_; }})')
