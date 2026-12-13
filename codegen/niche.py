"""Niches: bit patterns a type never uses, where an optional keeps its null
and a union its tag.

A niche is a run of `count` values, from `start`, of the unsigned integer of
`width` bytes at byte `offset` of a value that no valid value of the type
holds: 0 in a pointer (a slice's too), 2..255 in a `bool`, 128..255 in the byte of a `u7`,
the unused numbers of a union's tag, the `has` byte of an optional that has
no niche of its own. A struct, tuple or array has the best niche of its
fields (the one with the most values). Packed structs and C unions
(`union.raw`) have none.

`?T` whose `T` has a niche is `T`'s size: null is the niche's first value
(`?bool` is 1 byte, `??bool` too). A union is stored in the niche of its
largest payload (Rust's niche filling) when the niche has a value for every
other variant and the other payloads fit in the bytes beside the niche: each
other variant is a niche value, its payload before or after the niche.
`union.tag(T)` and `union.raw` keep their layout.

In C such an optional is `union X { T v; struct { uint8_t p_[offset]; uintN_t n; } x; }`:
`v` is the value and `x.n` reads the niche (GNU C allows reading a union
member other than the one written last). A union adds a member per other
payload, `struct { ...; uintN_t n; ...; P val; } vK`, which holds the niche
value too, so one designated initializer builds it.
"""
from __future__ import annotations

from ..sema import types as T


class Niche:
    __slots__ = ('offset', 'width', 'start', 'count')

    def __init__(self, offset: int, width: int, start: int, count: int):
        self.offset, self.width, self.start, self.count = offset, width, start, count

    def shifted(self, offset=0, used=0):
        """The niche at `offset` more bytes, with its first `used` values taken."""
        if self.count - used <= 0:
            return None
        return Niche(self.offset + offset, self.width, self.start + used, self.count - used)


class UnionNiche:
    """How a niche-filled union is stored: `main` (the variant whose payload
    is `v`), the niche, the other variants in niche order, and where each
    other payload goes (`place`: variant name -> byte offset)."""
    __slots__ = ('niche', 'main', 'others', 'place')

    def __init__(self, niche, main, others, place):
        self.niche, self.main, self.others, self.place = niche, main, others, place


def best(niches):
    out = None
    for n in niches:
        if n is not None and (out is None or n.count > out.count):
            out = n
    return out


class NicheMixin:

    def niche_of(self, t: T.Type) -> Niche | None:
        """The niche of a type, or None."""
        t = self.settle_default(t)
        cache = self.__dict__.setdefault('_niches', {})
        if t.id in cache:
            return cache[t.id]
        cache[t.id] = None                       # a type holding itself by value has none
        n = self.find_niche(t)
        cache[t.id] = n
        return n

    def find_niche(self, t: T.Type) -> Niche | None:
        p = self.tgt.sizes['pointer']
        if t is T.BOOL:
            return Niche(0, 1, 2, 254)
        if isinstance(t, T.IntT):
            if not t.odd or t.range != (t.bits, t.bits) or t.storage > 64:
                return None
            width = t.storage // 8
            # in the storage read unsigned: u7 uses 0..127, i7 0..63 and 192..255
            return Niche(0, width, 1 << (t.bits - 1 if t.signed else t.bits), (1 << t.storage) - (1 << t.bits))
        if T.is_zero_ptr(t):
            return None                          # no bits, no spare values
        if isinstance(t, (T.PtrT, T.ManyPtrT, T.ProcT)):
            return Niche(0, p, 0, 1)             # a slice's pointer too: never null, even when empty
        if isinstance(t, T.OptT):
            r = self.opt_repr(t)
            if r == 'ptr':
                return None
            if r == 'plain':                     # the `has` byte, after the value
                return Niche(self.sizeof(t.elem, None), 1, 2, 254)
            return r.shifted(used=1)
        if isinstance(t, T.UnionT):
            t.resolve()
            if t.raw:
                return None
            r = self.union_repr(t)
            if r != 'tagged':
                return r.niche.shifted(used=len(r.others))
            w = self.sizeof(self.union_tag_type(t), None)
            start = max((v.tag for v in t.variants), default=-1) + 1
            return Niche(0, w, start, (1 << (8 * w)) - start) if start < (1 << (8 * w)) else None
        if isinstance(t, T.ArrayT):
            return self.niche_of(t.elem) if t.length > 0 else None
        if isinstance(t, T.TupleT):
            ts = [e for e in t.elems if e is not T.VOID]
            return best(self.niche_of(e) and self.niche_of(e).shifted(off)
                        for e, off in zip(ts, self.struct_offsets(ts)))
        if isinstance(t, T.StructT):
            t.resolve()
            if t.packed:
                return None
            fs = [f for f in self.memory_order(t) if f.type is not T.VOID]
            offs = self.struct_offsets([(f.type, f.align) for f in fs])
            return best(self.niche_of(f.type) and self.niche_of(f.type).shifted(off)
                        for f, off in zip(fs, offs))
        return None

    def struct_offsets(self, ts) -> list[int]:
        """The offset of each member of a C struct (as `struct_layout`)."""
        off, out = 0, []
        for ft in ts:
            ft, align = ft if isinstance(ft, tuple) else (ft, None)
            s, a = self.layout(ft, None)
            a = max(a, align or 1)
            off = (off + a - 1) // a * a
            out.append(off)
            off += s
        return out

    # ------------------------------------------------------------ representations

    def opt_repr(self, t: T.OptT):
        """'ptr' (a C pointer, NULL for null), 'plain' (`{ v; has }`) or the
        Niche of the payload that holds null."""
        if t.is_ptr_like:
            return 'ptr'
        n = self.niche_of(t.elem)
        return n if n is not None else 'plain'

    def union_repr(self, t: T.UnionT):
        """'raw' (a C union), 'tagged' (`{ tag; union { ... } u; }`) or a
        UnionNiche: the other variants in the niche of the largest payload."""
        t.resolve()
        if t.raw:
            return 'raw'
        cache = self.__dict__.setdefault('_union_reprs', {})
        if t.id in cache:
            return cache[t.id]
        cache[t.id] = 'tagged'
        r = 'tagged'
        if t.tag_type is None and len(t.variants) > 1:
            r = self.place_in_niche(t) or 'tagged'
        cache[t.id] = r
        return r

    def place_in_niche(self, t: T.UnionT):
        """The UnionNiche of `t`, or None: the largest payload (then the one
        with the most niche values) holds the tag in its niche; every other
        payload goes right after the niche, or else at offset 0 if it ends
        before the niche, and is aligned no more than the main payload."""
        dataful = [v for v in t.variants if v.has_payload]
        if not dataful:
            return None
        def key(v):
            n = self.niche_of(v.type)
            return (-self.sizeof(v.type, None), -(n.count if n else 0))
        main = min(dataful, key=key)
        n = self.niche_of(main.type)
        others = [v for v in t.variants if v is not main]
        if n is None or n.count < len(others):
            return None
        size, align = self.layout(main.type, None)
        place = {}
        for v in others:
            if not v.has_payload:
                continue
            s, a = self.layout(v.type, None)
            if a > align:
                return None
            after = (n.offset + n.width + a - 1) // a * a
            if after + s <= size:
                place[v.name] = after
            elif s <= n.offset:
                place[v.name] = 0
            else:
                return None
        return UnionNiche(n, main, others, place)

    def niche_filled(self, t: T.Type):
        """The Niche a `?T` or union is stored in, or None."""
        if isinstance(t, T.OptT):
            r = self.opt_repr(t)
        elif isinstance(t, T.UnionT):
            r = self.union_repr(t)
            return r if isinstance(r, UnionNiche) else None
        else:
            return None
        return r if isinstance(r, Niche) else None

    @staticmethod
    def niche_uint(n: Niche) -> str:
        return f'uint{8 * n.width}_t'

    @staticmethod
    def niche_lit(n: Niche, value: int) -> str:
        return f'(({NicheMixin.niche_uint(n)}){value}ULL)'

    def niche_struct(self, n: Niche) -> str:
        """The C member that reads a niche."""
        pad = f'uint8_t p_[{n.offset}]; ' if n.offset else ''
        return f'struct {{ {pad}{self.niche_uint(n)} n; }} x;'

    # ------------------------------------------------------------ optionals in C

    def opt_has(self, t: T.OptT, code: str) -> str:
        """C condition: the optional `code` (evaluated once) is not null."""
        r = self.opt_repr(t)
        if r == 'ptr':
            return f'(({code}) != NULL)'
        if r == 'plain':
            return f'(({code}).has)'
        return f'(({code}).x.n != {self.niche_lit(r, r.start)})'

    def opt_val(self, t: T.OptT, code: str) -> str:
        """C expression of the value inside a non-null optional (an lvalue if `code` is)."""
        if self.opt_repr(t) == 'ptr':
            return code
        return f'({code}).v'

    def opt_null(self, t: T.OptT) -> str:
        r = self.opt_repr(t)
        if r == 'ptr':
            return 'NULL'
        self.complete(t)
        if r == 'plain':
            return f'(({self.ctype(t)}){{}})'
        return f'(({self.ctype(t)}){{ .x.n = {self.niche_lit(r, r.start)} }})'

    # ------------------------------------------------------------ unions in C

    def union_member(self, u: T.UnionT, r: UnionNiche, var: T.Variant) -> str:
        """The C member of a niche-filled union holding `var`'s payload and the
        niche value: `struct { [p_] n; [q_] val; }` or `struct { val; [p_] n; }`."""
        n, off = r.niche, r.place[var.name]
        pt = self.ctype(var.type)
        if off == 0 and n.offset > 0:            # before the niche
            size = self.sizeof(var.type, None)
            gap = f'uint8_t p_[{n.offset - size}]; ' if n.offset > size else ''
            return f'struct {{ {pt} val; {gap}{self.niche_uint(n)} n; }}'
        pad = f'uint8_t p_[{n.offset}]; ' if n.offset else ''
        gap = off - n.offset - n.width
        gap = f'uint8_t q_[{gap}]; ' if gap else ''
        return f'struct {{ {pad}{self.niche_uint(n)} n; {gap}{pt} val; }}'

    def union_members(self, u: T.UnionT, r: UnionNiche) -> list[str]:
        """The C members of a niche-filled union."""
        out = [f'{self.ctype(r.main.type)} v;', self.niche_struct(r.niche)]
        for k, var in enumerate(r.others):
            if var.has_payload:
                self.complete(var.type)
                out.append(f'{self.union_member(u, r, var)} v{k};')
        return out

    def union_make(self, u: T.UnionT, r: UnionNiche, var: T.Variant, code: str | None) -> str:
        ct = self.ctype(u)
        if var is r.main:
            return f'(({ct}){{ .v = {code} }})'
        k = r.others.index(var)
        value = self.niche_lit(r.niche, r.niche.start + k)
        if not var.has_payload:
            return f'(({ct}){{ .x.n = {value} }})'
        return f'(({ct}){{ .v{k}.n = {value}, .v{k}.val = {code} }})'

    def union_tag(self, u: T.UnionT, code: str) -> str:
        """C expression of the tag of union value `code` (evaluated once)."""
        r = self.union_repr(u)
        if not isinstance(r, UnionNiche):
            return f'({code}).tag'
        return f'{self.union_tag_helper(u, r)}({code})'

    def union_payload(self, u: T.UnionT, var: T.Variant, code: str) -> str:
        """C expression of variant `var`'s payload in `code` (an lvalue if `code` is)."""
        r = self.union_repr(u)
        if isinstance(r, UnionNiche):
            if var is r.main:
                return f'({code}).v'
            return f'({code}).v{r.others.index(var)}.val'
        return f'({code}).u.{self.field_cname(var.name)}'

    def union_tag_helper(self, u: T.UnionT, r: UnionNiche) -> str:
        helpers = self.__dict__.setdefault('_tag_helpers', {})
        if u.id in helpers:
            return helpers[u.id]
        name = f'nox_tag_{self.tname(u)}'
        helpers[u.id] = name
        ct = self.ctype(u)
        self.complete(u)
        tt = self.ctype(self.union_tag_type(u))
        n = r.niche
        un = self.niche_uint(n)
        proto = f'static inline {tt} {name}({ct} u)'
        self.helper_protos.append(proto + ';')
        table = ', '.join(str(v.tag) for v in r.others)
        self.helper_defs.append(
            proto + ' {\n'
            f'    static const {tt} tags[] = {{ {table} }};\n'
            f'    {un} d = ({un})(u.x.n - {self.niche_lit(n, n.start)});\n'
            f'    return d < {len(r.others)} ? tags[d] : {r.main.tag};\n}}')
        return name
