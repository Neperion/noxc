"""Compiler builtins: `import` and the procedures of builtin.nox.

Each builtin `name` listed in grammar/backend.json ("intrinsics") is
implemented by a method `intrinsic_<name>(node, scope, expected) -> V`.
To add a builtin, add it to the JSON and write the method.
"""
from __future__ import annotations

import os

from .. import grammar as G
from ..errors import CompileError
from ..sema import types as T
from ..sema.values import VOIDV, ProcVal, Scope, Sym, UnionVal, V
from ..syntax import ast as A
from ..syntax.parser import parse

STR = T.slice_of(T.U8)


class IntrinsicMixin:
    def call_intrinsic(self, name: str, node: A.Call, scope, expected) -> V:
        """Dispatches a call to a builtin procedure, after checking the number
        of arguments against its signature."""
        impl = getattr(self, 'intrinsic_' + name, None)
        if impl is None:
            self.err(f"unknown builtin '{name}'", node.pos)
        if name in self.generic_builtins:
            n = len(self.provided_types[name][0].params)
        else:
            n = len(self.builtin_proc_type(name, node.pos).params)
        if len(node.args) != n and not (name == 'assemble' and 1 <= len(node.args) <= n):   # (the last three may be left out)
            self.err(f"'{name}' takes {n} argument{'s' if n != 1 else ''}", node.pos)
        return impl(node, scope, expected)

    def builtin_proc_type(self, name: str, pos) -> T.ProcT:
        """The procedure type of a builtin, as lib/builtin.nox declares it."""
        if name in self.generic_builtins:
            self.err(f"'{name}' is generic: it has a procedure type per use, not one", pos)
        if name not in self.intrinsic_types:
            node, scope = self.provided_types[name]
            self.intrinsic_types[name] = self.eval_type(node, scope)
        return self.intrinsic_types[name]

    # ------------------------------------------------------------ compile time
    def intrinsic_import(self, node, scope, expected):
        path = self.ct_str(node.args[0], scope, 'import')
        return V(None, T.NAMESPACE, ct=self.import_module(path, node.pos.file, node.pos))

    def intrinsic_assemble(self, node, scope, expected):
        """`builtin.assemble(text);` at the top level: global assembly,
        emitted as written. Its procedures are declared with `extern`.
        Inside a procedure: inline assembly (inline_assembly)."""
        if self.fn is not None:
            return self.inline_assembly(node, scope)
        self.global_asm.append(self.ct_str(node.args[0], scope, 'assemble'))
        self.audit('assembly', node.pos, 'builtin.assemble: global assembly', top_level=True)
        return V(None, T.VOID, ct=VOIDV)

    def intrinsic_read_file(self, node, scope, expected):
        """`builtin.read_file("data.txt")`: the file's bytes as a `str`, read at
        compile time, relative to the file that calls it (like `import`)."""
        path = self.ct_str(node.args[0], scope, 'read_file')
        full = os.path.join(os.path.dirname(os.path.abspath(node.pos.file)), path)
        try:
            with open(full, 'rb') as f:
                data = f.read()
        except OSError as e:
            self.err(f"cannot read '{path}': {e.strerror}", node.args[0].pos)
        return self.str_v(data)

    def ct_str(self, arg, scope, name: str) -> str:
        """A `str` argument of a builtin: any string known at compile time."""
        v = self.gen(arg, scope, T.STR)
        if v.type is not T.STR:                  # a `*str` is dereferenced explicitly: `path*`
            note = ['a `*str` is a pointer: dereference it, `path*`'] if isinstance(v.type, T.PtrT) else []
            self.err(f"'{name}' takes a str, not '{v.type}'", arg.pos, note)
        if not (v.is_ct and isinstance(v.ct, bytes)):
            if v.type is T.STR:
                self.err(f"the argument of '{name}' must be known at compile time", arg.pos)
            self.err(f"'{name}' takes a str, not '{v.type}'", arg.pos)
        return v.ct.decode()

    def intrinsic_compile_error(self, node, scope, expected):
        e = CompileError(self.ct_str(node.args[0], scope, 'compile_error'), node.pos)
        e.guard = True              # a message meant for whoever called the procedure
        raise e

    def intrinsic_compile_log(self, node, scope, expected):
        """`compile_log(message)`: shown by the Nox compiler; the frozen
        bootstrap compiler only accepts it (lib/builtin.nox declares it)."""
        return V(None, T.VOID, ct=VOIDV)

    def intrinsic_stack_need(self, node, scope, expected):
        """`stack_need(p)`: the Nox compiler's (filled in from gcc's call
        graph); the frozen bootstrap compiler only accepts its declaration
        in lib/builtin.nox (the compiler doesn't use it)."""
        self.err("'stack_need' is the Nox compiler's (stage 1)", node.pos)

    def intrinsic_call_stack(self, node, scope, expected):
        """`call_stack(out)`: the procedures on the call stack; none in the
        frozen bootstrap compiler (std's DebugAllocator then shows no trace)."""
        return V('((size_t)0)', T.USIZE)

    # the 8-byte general registers inline assembly may name, by processor
    REGISTERS = {
        'x86_64': ('rax', 'rbx', 'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14', 'r15'),
        'aarch64': tuple(f'x{n}' for n in range(29) if n != 18),
        'riscv64': tuple(f'a{n}' for n in range(8)) + tuple(f't{n}' for n in range(7)) + tuple(f's{n}' for n in range(1, 12)),
    }

    def inline_assembly(self, node, scope):
        """`builtin.assemble(text, inputs, Outputs, changes)` in a procedure
        (the Nox compiler: inline_asm.nox): here only what std's Linux
        system calls need (std.os.linux.syscall) on 64-bit processors:
        registers named by the inputs' and outputs' fields, 8-byte values,
        written as GCC's extended `asm` with register variables."""
        def refuse(what, pos):
            self.err(f"inline assembly: the frozen bootstrap compiler takes {what}", pos)
        regs = self.REGISTERS.get(self.tgt.arch)
        if regs is None:
            refuse("it on x86-64, AArch64 and RISC-V 64 only", node.pos)
        text = self.ct_str(node.args[0], scope, 'assemble')
        inputs = []                                 # (register, C code)
        if len(node.args) > 1:
            lit = node.args[1]
            if not isinstance(lit, A.AnonLit):
                refuse("inputs written as a literal, `.{ .rax = n }`", lit.pos)
            for it in lit.items:
                if it.name not in regs:
                    refuse("registers named, `.rax = n`", it.value.pos)
                inputs.append((it.name, self.coerce(self.gen(it.value, scope, T.USIZE), T.USIZE, it.value.pos)))
        outs = []
        out_t = None
        if len(node.args) > 2:
            out_t = self.eval_type(node.args[2], scope)
            if not isinstance(out_t, T.StructT):
                refuse("its outputs as a struct type", node.args[2].pos)
            for f in out_t.fields:
                if f.name not in regs or self.sizeof(f.type, node.args[2].pos) != 8:
                    refuse("outputs in registers named, of 8 bytes", node.args[2].pos)
                outs.append(f)
        clobbers = ['"cc"', '"memory"']
        if len(node.args) > 3:
            lit = node.args[3]
            if not isinstance(lit, A.AnonLit):
                refuse("the changes written as a literal, `.{ .rcx = true }`", lit.pos)
            for it in lit.items:
                if not isinstance(it.value, A.BoolLit):
                    refuse("the changes written `.rcx = true`", it.value.pos)
                if it.name == 'memory':
                    if not it.value.value:
                        clobbers.remove('"memory"')
                elif it.name in regs:
                    if it.value.value:
                        clobbers.append(f'"{it.name}"')
                else:
                    refuse("registers named in the changes", it.value.pos)
        self.audit('assembly', node.pos, 'builtin.assemble: inline assembly')
        k = self.fn.tmp('asm')
        lines = [f'uintptr_t {k}_in{n} = {code};' for n, (_, code) in enumerate(inputs)]
        read = {r for r, _ in inputs}
        for n, (r, _) in enumerate(inputs):
            lines.append(f'register uintptr_t {k}_{r} __asm__("{r}") = {k}_in{n};')
        for f in outs:
            if f.name not in read:
                lines.append(f'register uintptr_t {k}_{f.name} __asm__("{f.name}");')
        written = {f.name for f in outs}
        out_ops = ', '.join(f'"{"+" if f.name in read else "="}r"({k}_{f.name})' for f in outs)
        in_ops = ', '.join(f'"r"({k}_{r})' for r, _ in inputs if r not in written)
        body = text.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\t', '\\t').replace('%', '%%')
        lines.append(f'__asm__ __volatile__("{body}" : {out_ops} : {in_ops} : {", ".join(clobbers)});')
        if not outs:
            return V('({ ' + ' '.join(lines) + ' (void)0; })', T.VOID)
        made = ', '.join(f'.{self.field_cname(f.name)} = ({self.ctype(f.type)}){k}_{f.name}' for f in outs)
        lines.append(f'({self.ctype(out_t)}){{ {made} }};')
        return V('({ ' + ' '.join(lines) + ' })', out_t)

    def intrinsic_sqrt(self, node, scope, expected):
        """`sqrt(x)`: the square root of an f32 or an f64 (the Nox compiler:
        the CPU's instruction, and known at compile time; here C's)."""
        if len(node.args) != 1:
            self.err("'sqrt' takes one argument", node.pos)
        f32 = T.BUILTIN_TYPES['f32']
        v = self.gen(node.args[0], scope, expected if expected in (f32, T.F64) else T.F64)
        t = f32 if v.type is f32 else T.F64
        code = self.coerce(v, t, node.args[0].pos)
        return V(f"__builtin_sqrt{'f' if t is f32 else ''}({code})", t)

    def intrinsic_proc_name(self, node, scope, expected):
        """`proc_name(start)`: no procedure table in the frozen bootstrap
        compiler."""
        return self.made_str(b'')

    def intrinsic_Ended(self, node, scope, expected):
        """`Ended(T, s)`, `NonZero(T)`, `NonMax(T)`, `NonNan(T)`: types of the
        Nox compiler; the frozen bootstrap compiler only accepts their
        declarations in lib/builtin.nox (the compiler doesn't use them)."""
        self.err("'Ended' and the niche types are the Nox compiler's (stage 1)", node.pos)

    intrinsic_NonZero = intrinsic_Ended
    intrinsic_NonMax = intrinsic_Ended
    intrinsic_NonNan = intrinsic_Ended

    def intrinsic_Vec(self, node, scope, expected):
        """`Vec(4, f32)`: a SIMD vector type (simd.py)."""
        n = self.ct(node.args[0], scope, T.USIZE)
        elem = self.eval_type(node.args[1], scope)
        return V(None, T.TYPE, ct=self.vec_type(n, elem, node.pos))

    def intrinsic_compile_time(self, node, scope, expected):
        """compile_time(): true while the code runs at compile time."""
        ct = self.fn is None and not self.folding
        return V('true' if ct else 'false', T.BOOL, ct=ct)

    def intrinsic_caller_location(self, node, scope, expected):
        """caller_location(): "file:line:col" of this call or, as a default
        argument, of the call that uses the default."""
        pos = self.call_site or node.pos
        return self.made_str(f'{os.path.basename(pos.file)}:{pos.line}:{pos.col}'.encode())

    def intrinsic_panic_exit_code(self, node, scope, expected):
        """panic_exit_code(): the exit code of a panic (grammar/backend.json)."""
        return self.ct_to_v(G.PANIC_EXIT_CODE, T.UNTYPED_INT, node.pos)

    # ------------------------------------------------------------ build and target
    def enum_result(self, name: str, variant: str, node):
        """A builtin returning a payload-less variant of a union of builtin.nox."""
        t = self.builtin_proc_type(name, node.pos).ret
        if t.variant(variant) is None:
            variant = 'other'
        return self.gen_EnumLit(A.EnumLit(node.pos, variant), None, t)

    def intrinsic_is_test(self, node, scope, expected):
        return self.ct_to_v(self.kind == 'test', T.BOOL, node.pos)

    # (only the self-hosted compiler fuzzes: `nox test --fuzz`)
    def intrinsic_is_fuzz(self, node, scope, expected):
        return self.ct_to_v(False, T.BOOL, node.pos)

    def intrinsic_optimize_mode(self, node, scope, expected):
        return self.enum_result('optimize_mode', self.mode, node)

    def intrinsic_target_os(self, node, scope, expected):
        return self.enum_result('target_os', self.tgt.os, node)

    def intrinsic_target_arch(self, node, scope, expected):
        return self.enum_result('target_arch', self.tgt.arch, node)

    def intrinsic_target_endian(self, node, scope, expected):
        return self.enum_result('target_endian', self.tgt.endian, node)

    def intrinsic_target_cpu(self, node, scope, expected):
        """`builtin.target.cpu`: the frozen bootstrap compiler builds for no
        named CPU."""
        return self.str_v(b'')

    def intrinsic_links_libc(self, node, scope, expected):
        """`builtin.target.libc`: the frozen bootstrap compiler links the C
        library, except on a target without an OS."""
        return self.ct_to_v(self.tgt.os != 'freestanding', T.BOOL, node.pos)

    def intrinsic_set_runtime_safety(self, node, scope, expected):
        """`builtin.set_runtime_safety(false);`: checks off until the block ends
        (the block restores the previous setting, see `block_body`)."""
        if self.fn is None or self.fn is self.init_fn:
            self.err('set_runtime_safety works inside a procedure body', node.pos)
        v = self.gen(node.args[0], scope, T.BOOL)
        if not (v.is_ct and isinstance(v.ct, bool)):
            self.err('the argument of set_runtime_safety must be known at compile time', node.args[0].pos)
        self.fn.safety = v.ct
        if v.ct is False:
            self.audit('safety off', node.pos, 'set_runtime_safety(false): checks off until the block ends')
        return V(None, T.VOID, ct=VOIDV)

    # ------------------------------------------------------------ formatting
    def intrinsic_write_format(self, node, scope, expected):
        """`builtin.write_format(f, ctx, write)`: runs the f-string's
        formatting procedure, handing each piece of text to `write(ctx, bytes)`.
        Everything else (writers, `f.allocate(a)`) is library code on top."""
        self.need_rt(node.pos, 'write_format')
        sig = self.builtin_proc_type('write_format', node.pos)
        f = self.coerce(self.gen(node.args[0], scope, T.FORMAT), T.FORMAT, node.args[0].pos)
        ctx = self.coerce(self.gen(node.args[1], scope, sig.params[1]), sig.params[1], node.args[1].pos)
        wt = sig.params[2]
        write = self.coerce(self.gen(node.args[2], scope, wt), wt, node.args[2].pos)
        fc = self.field_cname
        tmp = self.fn.tmp('fbuf')
        self.fn.emit(f'{self.fmt_type("Buffer")} {tmp};')
        self.fn.emit(f'{tmp}.{fc("ctx")} = {ctx}; {tmp}.{fc("sink")} = {write}; '
                     f'{tmp}.{fc("len")} = 0; {tmp}.{fc("failed")} = false;')
        self.fn.emit(f'{{ nox_format f_ = {f}; {self.stack_call("nox_format")}f_.run(f_.env, &{tmp}); }}')
        self.fn.emit(f'{self.fmt_proc("flush", (), node.pos)}(&{tmp});')
        return V(f'(!{tmp}.{fc("failed")})', T.BOOL)

    def intrinsic_format_from(self, node, scope, expected):
        """`Format.from(value, write)`: a `Format` whose procedure is `write`
        and whose values are `value*`; `write(value, b)` runs when the
        Format is formatted."""
        self.need_rt(node.pos, 'Format.from')
        v = self.gen(node.args[0], scope)
        if not isinstance(v.type, T.PtrT) and v.lit is None and not v.type.is_comptime_only \
                and not isinstance(v.type, T.ProcT) and v.type is not T.VOID \
                and self.sizeof(v.type, node.args[0].pos) <= self.tgt.pointer_bits // 8:
            return self.format_inline(node, scope, v)
        if not isinstance(v.type, T.PtrT) or v.type.is_slice or isinstance(v.type.elem, T.ProcT):
            self.err(f"Format.from takes a pointer to the value it prints (`Format.from(x&, write&)`), "
                     f"or a value that fits in a pointer ({self.tgt.pointer_bits // 8} bytes), "
                     f"not {self.describe_v(v)}", node.args[0].pos)
        elem = v.type.elem
        out = T.ptr(self.fmt_decl('Buffer'), True)
        want = T.ptr(T.proc((T.ptr(elem), out), T.VOID))
        w = self.coerce(self.gen(node.args[1], scope, want), want, node.args[1].pos)
        if T.is_zero_ptr(v.type):
            # no value to point at: the procedure itself goes in the environment,
            # and a helper calls it with the pointer that has no bits
            wt = self.ctype(want)
            helper = 'nox_format_zero_' + wt.replace('*', 'p').replace(' ', '_').replace('(', '_').replace(')', '_').replace(',', '_')
            if helper not in self.format_zero_helpers:
                self.format_zero_helpers.add(helper)
                proto = f'static void {helper}(const void *env, void *b)'
                self.helper_protos.append(proto + ';')
                self.helper_defs.append(f'{proto} {{\n    {self.stack_call(want)}(({wt})env)((nox_zptr){{ }}, b);\n}}')
            self.stack_taken(helper, 'nox_format', 'Format.from', node.pos)
            code = f'((void)({v.code}), (nox_format){{ {helper}, (const void *)({w}) }})'
            return V(code, T.FORMAT, extra=('format_from', node.args[0]))
        if self.stack_info is not None:      # the procedure is the Format's own
            self.stack_info.alias('nox_format', self.stack_key(want), self.fn.name)
        code = f'((nox_format){{ (void (*)(const void *, void *))({w}), (const void *)({v.code}) }})'
        return V(code, T.FORMAT, extra=('format_from', node.args[0]))

    def format_inline(self, node, scope, v):
        """`Format.from(value, write&)` with a value that fits in a pointer:
        the Format holds the value's bits in place of the pointer, and a
        helper made for `write` copies them out and passes their address.
        `write` must be known at compile time (the helper calls it by name)."""
        t = v.type
        out = T.ptr(self.fmt_decl('Buffer'), True)
        want = T.ptr(T.proc((T.ptr(t), out), T.VOID))
        wv = self.gen(node.args[1], scope, want)
        w = self.coerce(wv, want, node.args[1].pos)
        arg = node.args[1]
        known = isinstance(arg, A.AddrOf) and isinstance(self.gen(arg.target, scope).ct, ProcVal)
        if not known:
            self.err('Format.from with a value (not a pointer) needs a procedure known at compile time: '
                     '`Format.from(value, write&)`', node.args[1].pos)
        ct = self.ctype(t)
        key = (w, ct)
        helper = self.format_inline_helpers.get(key)
        if helper is None:
            helper = f'nox_format_value_{len(self.format_inline_helpers)}'
            self.format_inline_helpers[key] = helper
            proto = f'static void {helper}(const void *env, void *b)'
            self.helper_protos.append(proto + ';')
            self.helper_defs.append(f'{proto} {{\n    {ct} v_; memcpy(&v_, &env, sizeof v_);\n'
                                    f'    ({w})(&v_, b);\n}}')
        self.stack_taken(helper, 'nox_format', 'Format.from', node.pos)
        tmp = self.fn.tmp('fval')
        self.fn.emit(f'union {{ {ct} v; const void *p; }} {tmp}; {tmp}.p = 0; {tmp}.v = {self.coerce(v, t, node.args[0].pos)};')
        return V(f'((nox_format){{ {helper}, {tmp}.p }})', T.FORMAT, extra=('format_from', None))

    # ------------------------------------------------------------ calls and atomics
    def intrinsic_call(self, node, scope, expected):
        """`builtin.call(f, args)`: calls `f` with the items of the tuple `args`
        as its arguments (what `Thread.spawn` and `Stream.async` need)."""
        args_node = node.args[1]
        if isinstance(args_node, A.TupleLit):           # written out: the items are the arguments
            return self.gen(A.Call(node.pos, node.args[0], list(args_node.elems)), scope, expected)
        v = self.gen(args_node, scope)
        t = v.type
        if not isinstance(t, T.TupleT):
            self.err(f"'call' takes its arguments as a tuple, not a '{t}'", args_node.pos,
                     ['`builtin.call(f, (a, b))`; one argument is `(a,)`, none is `()`'])
        sub = Scope(scope, 'block', func=self.fn)
        name = f'nox_call_args_{id(node)}'
        if self.fn is not None:
            tmp = self.hoist(t, self.coerce(v, t, args_node.pos), args_node.pos)
            sub.define(Sym('var', name, type=t, cname=tmp, mut=True, func=self.fn, pos=args_node.pos))
        else:
            sub.define(Sym('const', name, value=v.ct, type=t))
        ref = A.Name(args_node.pos, name)
        call = A.Call(node.pos, node.args[0], [A.Member(args_node.pos, ref, i) for i in range(len(t.elems))])
        return self.gen(call, sub, expected)

    ATOMIC_ORDERS = {'relaxed': '__ATOMIC_RELAXED', 'acquire': '__ATOMIC_ACQUIRE', 'release': '__ATOMIC_RELEASE',
                     'acq_rel': '__ATOMIC_ACQ_REL', 'seq_cst': '__ATOMIC_SEQ_CST'}
    ATOMIC_OPS = {'xchg': 'exchange_n', 'add': 'fetch_add', 'sub': 'fetch_sub', 'bit_and': 'fetch_and',
                  'bit_or': 'fetch_or', 'bit_xor': 'fetch_xor', 'nand': 'fetch_nand', 'max': 'fetch_max',
                  'min': 'fetch_min'}

    def atomic_order(self, node, scope, what='order') -> str:
        ot = self.builtin_type('AtomicOrder')
        v = self.gen_ct_value(node, scope, ot)
        if not (isinstance(v.ct, UnionVal) and v.ct.type is ot):
            self.err(f"an atomic {what} is a `builtin.AtomicOrder` known at compile time", node.pos,
                     ['`.relaxed`, `.acquire`, `.release`, `.acq_rel` or `.seq_cst`'])
        return self.ATOMIC_ORDERS[v.ct.variant]

    def atomic_ptr(self, node, scope, mut: bool):
        """The pointer an atomic operation works through, and its item type
        (an integer, `bool`, a pointer or an optional pointer of 1 to 8 bytes)."""
        v = self.gen(node, scope)
        t = v.type
        if not isinstance(t, T.PtrT) or t.is_slice or (mut and not t.mut):
            self.err(f"an atomic operation needs a {'`*mut T`' if mut else '`*T`'}, not a '{t}'", node.pos)
        e = t.elem
        ok = isinstance(e, (T.IntT, T.PtrT, T.ManyPtrT)) or e is T.BOOL or \
            (isinstance(e, T.OptT) and e.is_ptr_like)
        if not ok or self.sizeof(e, node.pos) not in (1, 2, 4, 8):
            self.err(f"atomic operations work on integers, bools and pointers of 1 to 8 bytes, not '{e}'", node.pos)
        return v.code, e

    def intrinsic_atomic_load(self, node, scope, expected):
        self.need_rt(node.pos, 'atomic_load')
        p, e = self.atomic_ptr(node.args[0], scope, False)
        order = self.atomic_order(node.args[1], scope)
        if order in ('__ATOMIC_RELEASE', '__ATOMIC_ACQ_REL'):
            self.err('a load can\'t be `.release` or `.acq_rel`', node.args[1].pos)
        return V(f'__atomic_load_n({p}, {order})', e)

    def intrinsic_atomic_store(self, node, scope, expected):
        self.need_rt(node.pos, 'atomic_store')
        p, e = self.atomic_ptr(node.args[0], scope, True)
        val = self.coerce(self.gen(node.args[1], scope, e), e, node.args[1].pos)
        order = self.atomic_order(node.args[2], scope)
        if order in ('__ATOMIC_ACQUIRE', '__ATOMIC_ACQ_REL'):
            self.err('a store can\'t be `.acquire` or `.acq_rel`', node.args[2].pos)
        self.fn.emit(f'__atomic_store_n({p}, {val}, {order});')
        return V('((void)0)', T.VOID)

    def intrinsic_atomic_rmw(self, node, scope, expected):
        """`atomic_rmw(p, .add, n, order)`: changes `p*` in one indivisible
        step and returns its previous value."""
        self.need_rt(node.pos, 'atomic_rmw')
        p, e = self.atomic_ptr(node.args[0], scope, True)
        opt = self.builtin_type('AtomicRmwOp')
        op = self.gen_ct_value(node.args[1], scope, opt).ct
        if not (isinstance(op, UnionVal) and op.type is opt):
            self.err('the operation is a `builtin.AtomicRmwOp` known at compile time', node.args[1].pos)
        if op.variant != 'xchg' and not isinstance(e, T.IntT):
            self.err(f"`.{op.variant}` works on integers; `{e}` only has `.xchg`", node.args[1].pos)
        val = self.coerce(self.gen(node.args[2], scope, e), e, node.args[2].pos)
        order = self.atomic_order(node.args[3], scope)
        if op.variant in ('max', 'min'):            # no __atomic_fetch_max in GCC: a compare-exchange loop
            tmp, new = self.fn.tmp('old'), self.fn.tmp('new')
            cmp = '>' if op.variant == 'max' else '<'
            ct = self.ctype(e)
            return V(f'({{ {ct} {new} = {val}; {ct} {tmp} = __atomic_load_n({p}, __ATOMIC_RELAXED); '
                     f'while (!({tmp} {cmp} {new} ? 1 : __atomic_compare_exchange_n({p}, &{tmp}, {new}, 1, '
                     f'{order}, __ATOMIC_RELAXED))) {{ }} {tmp}; }})', e)
        return V(f'__atomic_{self.ATOMIC_OPS[op.variant]}({p}, {val}, {order})', e)

    def cmpxchg(self, node, scope, weak: bool):
        p, e = self.atomic_ptr(node.args[0], scope, True)
        exp = self.coerce(self.gen(node.args[1], scope, e), e, node.args[1].pos)
        new = self.coerce(self.gen(node.args[2], scope, e), e, node.args[2].pos)
        ok, fail = self.atomic_order(node.args[3], scope), self.atomic_order(node.args[4], scope, 'failure order')
        if fail in ('__ATOMIC_RELEASE', '__ATOMIC_ACQ_REL'):
            self.err('the failure order of a compare-exchange is a load: not `.release` or `.acq_rel`',
                     node.args[4].pos)
        rt = T.opt(e)
        self.complete(rt)
        tmp = self.fn.tmp('cur')
        code = (f'({{ {self.ctype(e)} {tmp} = {exp}; __atomic_compare_exchange_n({p}, &{tmp}, {new}, '
                f'{1 if weak else 0}, {ok}, {fail}) ? {self.opt_null(rt)} : {self.make_opt(rt, tmp)}; }})')
        return V(code, rt)

    def intrinsic_atomic_cmpxchg(self, node, scope, expected):
        """`atomic_cmpxchg(p, expected, new, success, failure)`: sets `p*`
        to `new` if it is `expected`; null when it did, else the value it found."""
        self.need_rt(node.pos, 'atomic_cmpxchg')
        return self.cmpxchg(node, scope, False)

    def intrinsic_atomic_cmpxchg_weak(self, node, scope, expected):
        self.need_rt(node.pos, 'atomic_cmpxchg_weak')
        return self.cmpxchg(node, scope, True)

    def intrinsic_fence(self, node, scope, expected):
        self.need_rt(node.pos, 'fence')
        self.fn.emit(f'__atomic_thread_fence({self.atomic_order(node.args[0], scope)});')
        return V('((void)0)', T.VOID)

    def intrinsic_spin_hint(self, node, scope, expected):
        self.need_rt(node.pos, 'spin_hint')
        arch = self.tgt.arch
        if arch in ('x86_64', 'x86'):
            return V('__builtin_ia32_pause()', T.VOID)
        if arch in ('aarch64', 'arm64'):
            return V('__asm__ __volatile__("yield")', T.VOID)
        return V('((void)0)', T.VOID)

    # ------------------------------------------------------------ control
    def intrinsic_unreachable(self, node, scope, expected):
        """unreachable(): a panic where the safety checks are on, otherwise
        `__builtin_unreachable()`, which the C compiler takes as a fact."""
        if self.fn is None and not self.folding:
            e = CompileError('reached unreachable code', node.pos)
            e.guard = True
            raise e
        self.need_rt(node.pos, 'unreachable')
        return V(self.fail('reached unreachable code', node.pos), T.NORETURN)

    HINT_ATTRS = {'likely': 'hot', 'unlikely': 'cold', 'cold': 'cold'}

    def intrinsic_branch_hint(self, node, scope, expected):
        """`builtin.branch_hint(.cold)`, the first statement of a block: a hot
        or cold label there (GCC lays out the code by it), or, first in a
        procedure body, a hot or cold procedure (see `proc_hint`)."""
        ht = self.builtin_type('BranchHint')
        if len(node.args) != 1:
            self.err('branch_hint takes one hint: `.likely`, `.unlikely` or `.cold`', node.pos)
        v = self.gen_ct_value(node.args[0], scope, ht)
        if not (isinstance(v.ct, UnionVal) and v.ct.type is ht):
            self.err('a branch hint is a `builtin.BranchHint` known at compile time', node.args[0].pos,
                     ['`.likely`, `.unlikely` or `.cold`'])
        if self.fn is None or self.fn is self.init_fn:
            return V(None, T.VOID, ct=VOIDV)            # compile time: nothing to lay out
        first = self.fn.first_stmt
        if first is None or not (isinstance(first[0], A.ExprStmt) and first[0].expr is node) or first[1] is not scope:
            self.err('`branch_hint` must be the first statement of a block', node.pos)
        if scope is self.fn.root_scope:
            return V(None, T.VOID, ct=VOIDV)            # the procedure's attribute (proc_hint)
        label = self.fn.tmp('hint')
        self.fn.emit(f'NOX_HINT({label}, {self.HINT_ATTRS[v.ct.variant]})')
        return V(None, T.VOID, ct=VOIDV)

    def proc_hint(self, body) -> str:
        """`__attribute__((cold)) ` (or hot) for a procedure whose body starts
        with `branch_hint(...)` (`builtin.branch_hint`, or the name brought
        in by `using`); checked when the body is compiled."""
        if body is None or not body.stmts or not isinstance(body.stmts[0], A.ExprStmt):
            return ''
        call = body.stmts[0].expr
        if not isinstance(call, A.Call) or len(call.args) != 1 or not isinstance(call.args[0], A.EnumLit):
            return ''
        f = call.func
        if not ((isinstance(f, A.Name) and f.name == 'branch_hint') or
                (isinstance(f, A.Member) and f.name == 'branch_hint')):
            return ''
        attr = self.HINT_ATTRS.get(call.args[0].name)
        return f'__attribute__(({attr})) ' if attr else ''

    def intrinsic_trap(self, node, scope, expected):
        self.need_rt(node.pos, 'trap')
        return V('__builtin_trap()', T.NORETURN)

    def intrinsic_args(self, node, scope, expected):
        self.need_rt(node.pos, 'args')
        self.uses_args = True
        return V('nox_argv_global', T.slice_of(STR))
