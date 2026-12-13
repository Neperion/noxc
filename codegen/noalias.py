"""`noalias` parameters: C's `restrict`.

`proc(noalias dst: *mut []u8, src: *[]u8)` promises that, during the call,
the memory `dst` points to is reached through `dst` only: no other argument
points into it. Like `static` or `extern`, it is a modifier of the
declaration (`Param.noalias`), not part of the parameter's type. The C compiler may then keep values in registers across
writes and vectorize loops without checking for overlap first.

- A pointer or many-pointer parameter (also an optional one) is declared
  `T *restrict p`. C ignores qualifiers on parameters when it compares
  function types, so procedure pointers are unchanged.
- A slice parameter has the type of its slice struct with a `restrict`
  pointer (`<slice>_r`, the same layout), which GCC honors; the body reads
  it as the ordinary slice. The caller passes a copy as that type, and a
  procedure used as a value (`f&`) goes through a thunk taking the plain
  slice (byref.py's thunks).
- In checked builds (`debug`, `safe`) the call first compares the memory
  of each `noalias` argument with that of every other pointer argument
  (all of a slice, the first element of a many-pointer) and panics if
  they overlap, unless both are read-only. In `fast` and `small` builds
  nothing is checked: an overlap is undefined behavior, as in C and Zig.
"""
from __future__ import annotations

from ..errors import CompileError
from ..sema import types as T


def pointer_kind(t):
    """'slice', 'ptr' (a single C pointer to data) or None."""
    if isinstance(t, T.OptT):
        if not t.is_ptr_like:
            return None
        t = t.elem
    if isinstance(t, T.PtrT):
        if t.is_slice:
            return 'slice'
        return None if isinstance(t.elem, T.ProcT) else 'ptr'
    if isinstance(t, T.ManyPtrT):
        return 'ptr'
    return None


def is_mut_pointer(t) -> bool:
    if isinstance(t, T.OptT):
        t = t.elem
    return bool(getattr(t, 'mut', False))


class NoAliasMixin:

    def noalias_params(self, inst) -> frozenset:
        """Indexes of the parameters declared `noalias`."""
        na = getattr(inst, 'noalias', None)
        if na is None:
            na = inst.noalias = frozenset(i for i, (_, _, p) in enumerate(inst.params)
                                          if p is not None and getattr(p, 'noalias', False))
        return na

    def check_noalias_type(self, p, pt):
        if pointer_kind(pt) is None:
            self.err(f"`noalias` is for pointer parameters: '{p.name}' is a '{pt}'", p.pos,
                     ['it promises that no other argument points into the memory this one points to'])

    def restrict_ctype(self, t) -> str:
        """The C type of a `noalias` parameter."""
        if pointer_kind(t) == 'slice':
            if isinstance(t, T.OptT):
                t = t.elem
            base = self.ctype(t)
            name = base + '_r'
            if name not in self.restrict_slices:
                self.restrict_slices.add(name)
                self.complete(t)
                self.type_defs.append(
                    f'typedef struct {{ {self.ctype(t.elem.elem)} *restrict ptr; size_t len; }} {name};')
            return name
        return f'{self.ctype(t)} restrict'

    def has_restrict_slice(self, inst) -> bool:
        return any(pointer_kind(inst.params[i][1]) == 'slice' for i in self.noalias_params(inst))

    def pointer_range(self, code: str, t):
        """(start address, size in bytes) of the memory an argument points to."""
        kind = pointer_kind(t)
        if isinstance(t, T.OptT):
            t = t.elem
        elem = t.elem.elem if kind == 'slice' else t.elem
        try:
            self.complete(elem)
            size = self.sizeof(elem, None)
        except CompileError:
            size = 1
        if kind == 'slice':
            return f'{code}.ptr', f'{code}.len * {size}'
        return code, str(size)

    def noalias_call(self, inst, codes: list, pos) -> tuple[list, str]:
        """The arguments of a call to `inst` adapted to its `noalias`
        parameters, and the overlap checks to run first ('' if none)."""
        na = self.noalias_params(inst)
        if not na:
            return codes, ''
        fn = self.fn
        params = inst.params
        byref = self.byref_params(inst)
        pointers = [i for i, (_, t, _) in enumerate(params) if pointer_kind(t) and i < len(codes)]
        pairs = [(i, j) for i in sorted(na) for j in pointers
                 if j != i and not (j in na and j < i) and (is_mut_pointer(params[i][1]) or is_mut_pointer(params[j][1]))]
        checks = []
        if self.safe and pairs:
            codes = list(codes)
            pre = []
            for i, (_, t, _) in enumerate(params[:len(codes)]):
                tmp = fn.tmp('arg')
                fn.emit(f'{self.ctype(t)} {"*" if i in byref else ""}{tmp};')
                pre.append(f'{tmp} = {codes[i]}')
                codes[i] = tmp
            for i, j in pairs:
                a, an = self.pointer_range(codes[i], params[i][1])
                b, bn = self.pointer_range(codes[j], params[j][1])
                msg = self.c_escape_str(f"noalias argument '{params[i][0]}' of '{inst.procval.name}' "
                                        f"overlaps argument '{params[j][0]}'")
                checks.append(f'(nox_overlaps({a}, {an}, {b}, {bn}) ? {self.fail(msg, pos)} : (void)0)')
            checks = pre + checks
        for i in na:
            if i < len(codes) and pointer_kind(params[i][1]) == 'slice':
                rt = self.restrict_ctype(params[i][1])
                if checks:                                  # already a temporary
                    codes[i] = f'(*({rt}*)&{codes[i]})'
                else:
                    tmp = fn.tmp('arg')
                    fn.emit(f'{self.ctype(params[i][1])} {tmp};')
                    codes = list(codes)
                    codes[i] = f'({tmp} = {codes[i]}, *({rt}*)&{tmp})'
        return codes, ', '.join(checks)
