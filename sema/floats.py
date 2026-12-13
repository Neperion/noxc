"""Float values known at compile time.

A finite value is an exact `Fraction`; infinities and NaN are Python floats.
Values are rounded to the precision of their type, as the hardware would:
untyped float constants to `f128` (like Zig's `comptime_float`), typed ones
to `f16`, `f32`, `f64`, `f80` or `f128` (their `precision` and `max_exp`
come from grammar/types.json).
"""
from __future__ import annotations

import math
from fractions import Fraction

#: the Python types of compile-time float values
FLOATS = (Fraction, float)

#: the precision of untyped float constants (f128's)
UNTYPED_PRECISION, UNTYPED_MAX_EXP = 113, 16384


def parse(text: str) -> Fraction:
    """The exact value of a float literal: `1.5e10`, `0x1.8p3`."""
    if not text.lower().startswith('0x'):
        return Fraction(text)
    body = text[2:].lower()
    mant, _, exp = body.partition('p')
    whole, _, frac = mant.partition('.')
    digits = int((whole + frac) or '0', 16)
    return Fraction(digits, 16 ** len(frac)) * Fraction(2) ** int(exp or '0')


def is_float(x) -> bool:
    return isinstance(x, FLOATS) and not isinstance(x, bool)


def round_to(x, precision: int = UNTYPED_PRECISION, max_exp: int = UNTYPED_MAX_EXP):
    """`x` rounded to a binary float with `precision` significant bits (round
    to nearest, ties to even). Too large a value becomes an infinity."""
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return x
        x = Fraction(x)
    if isinstance(x, int):
        x = Fraction(x)
    if x == 0:
        return x
    sign = -1 if x < 0 else 1
    a = abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()   # 2**e <= a < 2**(e + 2)
    if Fraction(2) ** e > a:
        e -= 1
    e = max(e, 2 - max_exp)                                        # subnormals keep fewer bits
    shift = precision - 1 - e
    scaled = a * Fraction(2) ** shift
    n = math.floor(scaled)
    rest = scaled - n
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n % 2 == 1):
        n += 1
    r = Fraction(n) / Fraction(2) ** shift
    if r >= Fraction(2) ** max_exp:
        return sign * math.inf
    return sign * r


def round_for(x, t):
    """`x` rounded to float type `t` (or to the untyped precision)."""
    precision = getattr(t, 'precision', UNTYPED_PRECISION)
    max_exp = getattr(t, 'max_exp', UNTYPED_MAX_EXP)
    return round_to(x, precision, max_exp)


def to_c(x, t) -> str:
    """A C literal for `x` (already rounded to `t`)."""
    suffix = getattr(t, 'suffix', '')
    if isinstance(x, float) and math.isnan(x):
        return '(0.0/0.0)'
    if isinstance(x, float) and math.isinf(x):
        return '(1.0/0.0)' if x > 0 else '(-1.0/0.0)'
    x = Fraction(x)
    if getattr(t, 'precision', 53) <= 53 and abs(x) < Fraction(2) ** 1024:
        return repr(float(x)) + suffix      # exact: f16, f32 and f64 values are doubles
    return hex_literal(x) + suffix


def hex_literal(x: Fraction) -> str:
    """An exact C hex float literal, `0x1.8p+3`."""
    if x == 0:
        return '0x0p+0'
    sign = '-' if x < 0 else ''
    a = abs(x)
    e = 0
    num, den = a.numerator, a.denominator           # a = num / den, den a power of two
    while den > 1:
        den //= 2
        e -= 1
    return f'{sign}0x{num:x}p{e:+d}'


def show(x) -> str:
    """A compile-time float for messages: `1e+300`, or `1e400` beyond f64."""
    try:
        return repr(float(x))
    except OverflowError:
        x = Fraction(x)
        exp = len(str(abs(x.numerator) // x.denominator)) - 1
        return f"{'-' if x < 0 else ''}{abs(x) / Fraction(10) ** exp:.6g}e{exp}"
