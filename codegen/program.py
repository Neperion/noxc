"""Whole-program driver: entry points, the compile queue and assembly of
the final C file (prelude, types, prototypes, globals, functions, main).

Modes:
  exe    compile `main` and everything it reaches
  test   compile every top-level `test...` procedure and run them all
  check  resolve every declaration and compile every concrete procedure
"""
from __future__ import annotations

import os
import re

from .. import grammar as G
from ..sema import types as T
from ..errors import CompileError
from ..syntax import ast as A
from ..sema.values import NamespaceVal, NotComptime, ProcVal, Scope, VOIDV
from .context import Inst, ModuleVal

PRELUDE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'runtime', 'prelude.c')
ARGV_T = T.slice_of(T.slice_of(T.U8))


def read_prelude() -> str:
    with open(PRELUDE_PATH, encoding='utf-8') as f:
        return f.read()


LINE_RESET = '#line NOX_RESET'      # back to the C file's own lines (after a procedure)
GENERATED = '<generated>'            # the C file's name in `#line`s, until it has one (`name_c_file`)


def line_directive(line: int, path: str) -> str:
    """`#line 12 "C:\\x\\main.nox"`: what follows comes from that line of that file."""
    escaped = os.path.abspath(path).replace('\\', '\\\\').replace('"', '\\"')
    return f'#line {line} "{escaped}"'


def finish_line_directives(code: str) -> str:
    """Each LINE_RESET becomes `#line N "<generated>"` giving the C lines
    after it their own numbers again (errors from the C compiler, the
    runtime in a debugger)."""
    if LINE_RESET not in code:
        return code
    lines = code.split('\n')
    for i, text in enumerate(lines):
        if text == LINE_RESET:
            lines[i] = f'#line {i + 2} "{GENERATED}"'
    return '\n'.join(lines)


def name_c_file(code: str, c_path: str) -> str:
    """Puts the path the C is written to in its `#line`s."""
    if GENERATED not in code:
        return code
    name = c_path.replace('\\', '\\\\')
    return re.sub(r'^(#line \d+) "<generated>"$', lambda m: f'{m.group(1)} "{name}"', code, flags=re.M)


class ProgramMixin:
    # ------------------------------------------------------------ entry points
    def compile_program(self, main_file: str, mode: str = 'exe', source: str | None = None) -> str:
        """Compiles `main_file` (or `source`, as if it were that file's
        contents) and returns the complete C program."""
        self.kind = mode
        self.recover = mode == 'check'           # report every error, not just the first
        try:
            code = self.compile_entries(main_file, mode, source)
        except CompileError as e:
            if not self.recover:
                raise
            self.record_error(e)
        if self.errors:
            raise self.errors[0]
        return finish_line_directives(code) if self.line_directives else code

    def compile_entries(self, main_file: str, mode: str, source: str | None) -> str:
        if os.path.abspath(main_file) == self.builtin_path:
            # lib/builtin.nox itself: check it as the builtin module, not as a second copy
            if source is not None:
                self.builtin_module = self.make_builtin_module(source)
            mod = self.builtin_module
        elif source is not None:
            mod = self.load_source(source, os.path.abspath(main_file))
        else:
            mod = self.load_file(main_file)
        entries: list[tuple[str, Inst]] = []
        if mode == 'exe':
            sym = mod.scope.syms.get('main')
            if sym is None:
                self.err(f"no 'main' procedure in {main_file}")
            self.resolve_sym(sym, sym.pos)
            if not (sym.kind == 'const' and isinstance(sym.value, ProcVal)):
                self.err("'main' must be a procedure", sym.pos)
            entries.append(('main', self.instance(sym.value, (), sym.pos)))
        elif mode == 'check':
            self.check_scope(mod.scope)
        elif mode == 'lib':
            pass                                    # a library: its exported procedures
        else:
            for name, sym in list(mod.scope.syms.items()):
                if not name.startswith('test') or self.test_filter not in name:
                    continue
                self.resolve_sym(sym, sym.pos)
                if sym.kind == 'const' and isinstance(sym.value, ProcVal) and not sym.value.node.params:
                    entries.append((name, self.instance(sym.value, (), sym.pos)))
        if mode in ('exe', 'test'):
            # all of the file is checked, used or not, as `check` (and so the
            # editor) does: what shows an error there doesn't build
            self.check_scope(mod.scope)
        if mode in ('exe', 'test', 'check'):
            self.check_own_modules(mod)
        self.compile_exports()
        self.run_top_level()
        self.drain()
        while self.run_top_level() or self.exports:   # files imported while compiling
            self.compile_exports()
            self.drain()
        self.check_member_clashes()
        if mode == 'test':
            self.leak_check = self.testing_hook('t_alloc', 'leaked')
            self.skip_check = self.testing_hook('skip', 'skipped')
        return self.emit_program(entries, mode)

    def run_top_level(self) -> bool:
        """Evaluates the top-level `_ := expr;` of every loaded file, at compile
        time (like Zig's `comptime { }` blocks): compile-time checks, and
        `builtin.assemble`. Returns whether there were any."""
        ran = False
        while self.top_level_runs:
            expr, pos, scope = self.top_level_runs.pop(0)
            if self.recover:
                try:
                    self.run_one(expr, pos, scope)
                except CompileError as e:
                    self.record_error(e)
            else:
                self.run_one(expr, pos, scope)
            ran = True
        return ran

    def run_one(self, expr, pos, scope):
            try:
                v = self.gen_ct_value(expr, scope)
            except NotComptime as e:
                self.err(f'a top-level statement runs at compile time: {e.msg}', e.pos or pos)
            except CompileError as e:
                if e.pos is None or e.pos.file == pos.file:
                    raise
                # a check failing in a library (`std.assert`): report it at the check
                raise CompileError(e.msg, expr.pos, [f'raised in {e.pos.file}:{e.pos.line}'] + e.notes) from None
            if v.type not in (T.VOID, T.NORETURN) and v.ct is not VOIDV:
                self.warn(f"the result of this expression ('{v.type}') is discarded", expr.pos,
                          ['a top-level statement runs for its effect; declare a constant to keep a value'])

    def testing_hook(self, used: str, hook: str) -> Inst | None:
        """A procedure of lib/std/testing.nox that `noxc test` calls after each
        test (`leaked`, `skipped`), when the tests used what it reports on
        (`used`: the allocator's procedures, `skip`)."""
        testing = next((m for path, m in self.modules.items()
                        if path.replace('\\', '/').endswith('/std/testing.nox')), None)
        if testing is None:
            return None
        syms = testing.scope.syms
        sym = syms.get(used)
        if sym is None or sym.kind != 'const' or not isinstance(sym.value, ProcVal) or not sym.value.instances:
            return None
        h = self.resolve_sym(syms[hook], None)
        inst = self.instance(h.value, (), None)
        self.drain()
        return inst

    def check_scope(self, scope: Scope, depth=0):
        """Resolves every declaration of a scope and compiles every concrete
        (non-generic) procedure, including methods attached to its types."""
        if depth > 8:
            return
        for sym in list(scope.syms.values()):
            if sym.kind not in ('generic', 'poison'):
                self.checking(sym, depth)
        self.resolve_pending()
        for t in list(self.module_types()):
            for sym in list(t.ns.values()):
                if sym.kind == 'lazy' and sym.scope.module == scope.module:
                    self.checking(sym, depth)

    def check_own_modules(self, main_mod):
        """Every procedure of the program's own files is compiled, called or
        not (a missing `return .ok;` is an error even in one nobody calls).
        The library's files (lib/) are checked by its own tests instead, so
        that a program doesn't pay for all of it."""
        lib = [os.path.abspath(d) + os.sep for d in self.lib_dirs]
        done = {id(main_mod)}
        while True:
            todo = [m for path, m in list(self.modules.items()) if id(m) not in done
                    and not any(os.path.abspath(path).startswith(d) for d in lib) and path.endswith('.nox')]
            if not todo:
                return
            for m in todo:
                done.add(id(m))
                self.check_scope(m.scope)
            self.drain()

    def checking(self, sym, depth):
        """Resolves and checks one declaration; while recovering, an error
        is kept and the next declaration is checked."""
        if c_header_import(sym.node):
            return       # imported where it's used: `poll.h` is for other systems than Windows
        try:
            self.resolve_sym(sym, sym.pos)
            self.check_value(sym, depth)
        except CompileError as e:
            if not self.recover:
                raise
            self.record_error(e)

    def module_types(self):
        """Every named type declared at the top level of a loaded module."""
        seen = set()
        for mod in self.modules.values():
            for sym in mod.scope.syms.values():
                if sym.kind == 'const' and isinstance(sym.value, T.Type) and sym.value.id not in seen:
                    seen.add(sym.value.id)
                    yield sym.value

    def check_value(self, sym, depth):
        if sym.kind != 'const':
            return
        v = sym.value
        if isinstance(v, ProcVal) and v.node is not None and v.node.body is not None:
            sc = Scope(v.scope, 'ct')
            concrete = (not any(self.is_type_param(p, sc) for p in v.node.params)
                        and all(p.type is not None for p in v.node.params)
                        and not v.node.ret_inferred and not self.returns_type(v, [])
                        and self.comptime_return(v, []) is None)
            if concrete:
                self.instance(v, (), sym.pos)
        elif isinstance(v, NamespaceVal) and not isinstance(v, ModuleVal):
            self.check_scope(v.scope, depth + 1)
        elif isinstance(v, T.StructT):
            v.resolve()
        elif isinstance(v, T.UnionT):
            v.resolve()

    @staticmethod
    def c_quote(text: str) -> str:
        """A C string literal holding `text` exactly."""
        out = []
        for b in text.encode():
            c = chr(b)
            if c in '\\"':
                out.append('\\' + c)
            elif c == '\n':
                out.append('\\n')
            elif 32 <= b < 127:
                out.append(c)
            else:
                out.append(f'\\{b:03o}')
        return '"' + ''.join(out) + '"'

    def drain(self):
        """Compiles queued procedure instances and defines pending C types."""
        while self.queue or self.pending_types:
            while self.queue:
                inst = self.queue.pop(0)
                if not inst.compiled:
                    try:
                        self.compile_inst(inst)
                    except CompileError as e:
                        if getattr(e, 'guard', 0) == 2 and inst.used_at is not None:
                            e = self.guard_failed(inst, e)
                        else:
                            e.notes += self.used_from(inst)
                        if not self.recover:
                            raise e from None
                        self.record_error(e)        # and on with the other procedures
            self.flush_types()

    def guard_failed(self, inst, e: CompileError) -> CompileError:
        """A guard at the top of a procedure with compile-time parameters
        (`parse_int(T: type, ...)` starting with `require(T, .int)`) failed: the
        error is the call's, which chose `T`."""
        pv = inst.procval
        names = [p.name for p in pv.node.params if self.is_type_param(p, pv.scope)]
        bound = ', '.join(f'{n} = {self.ct_repr(a)}' for n, a in zip(names, inst.ct_args))
        moved = CompileError(f"'{pv.name}' can't be used with {bound}: {e.msg}", inst.used_at,
                             e.notes + [f'required at {e.pos}'] + self.used_from(inst.used_in))
        moved.guard = 3
        return moved

    def used_from(self, inst) -> list[str]:
        """Notes leading from a generic instance back to the code that needed it
        (`in half(T = bool), used at main.nox:9:9`)."""
        notes, seen = [], set()
        while inst is not None and id(inst) not in seen and inst.used_at is not None:
            seen.add(id(inst))
            desc = getattr(inst.procval, 'generic_desc', None)
            if desc is None and inst.ct_args:
                desc = f"{inst.procval.name}({', '.join(self.ct_repr(a) for a in inst.ct_args)})"
            if desc is None:
                break                         # an ordinary procedure: the chain ends here
            notes.append(f'in {desc}, used at {inst.used_at}')
            inst = inst.used_in
        return notes

    # ------------------------------------------------------------ entry glue
    def call_entry(self, name: str, inst: Inst) -> str:
        if not inst.params:
            return f'{inst.cname}()'
        if len(inst.params) == 1 and inst.params[0][1] is ARGV_T:
            return f'{inst.cname}(nox_argv)'
        self.err(f"'{name}' must take no parameters or `argv: *[]*str`")

    def format_error(self, ut, var: str, errv, stream: str) -> list[str]:
        """C lines writing the payload of an `err` variant to a C stream."""
        fc = self.field_cname
        if not getattr(self, 'stdio_write_helper', None):
            self.stdio_write_helper = 'nox_write_stdio'
            proto = (f'static bool nox_write_stdio({self.ctype(T.USIZE)} ctx, nox_str s)')
            self.helper_protos.append(proto + ';')
            self.helper_defs.append(proto + ' {\n    return fwrite(s.ptr, 1, s.len, (FILE *)ctx) == s.len;\n}')
        lines = [f'{self.fmt_type("Buffer")} eb;',
                 f'eb.{fc("ctx")} = ({self.ctype(T.USIZE)}){stream}; eb.{fc("sink")} = nox_write_stdio; '
                 f'eb.{fc("len")} = 0; eb.{fc("failed")} = false;']
        if errv.has_payload:
            lines.append(self.fmt_stmt('&eb', self.union_payload(ut, errv, var), errv.type))
        lines.append(f'{self.fmt_proc("flush")}(&eb);')
        return lines

    def main_glue(self, name: str, inst: Inst) -> tuple[list[str], str]:
        """Body of C `main` that runs the Nox `main` and its exit status."""
        call, r = self.call_entry(name, inst), inst.ret
        if r is T.VOID or r is T.NORETURN:
            return [f'{call};'], 'return 0;'
        if isinstance(r, T.IntT):
            return [], f'return (int)({call});'
        errv = r.variant('err') if isinstance(r, T.UnionT) else None
        if errv is None:
            return [f'(void){call};'], 'return 0;'
        lines = [f'{self.ctype(r)} r = {call};', f'if ({self.union_tag(r, "r")} == {errv.tag}) {{']
        lines += ['    fflush(stdout);', '    fputs("error: ", stderr);']
        lines += ['    ' + l for l in self.format_error(r, 'r', errv, 'stderr')]
        lines += ['    fputs("\\n", stderr);',
                  '    nox_trace_print();',
                  '    return 1;', '}']
        return lines, 'return 0;'

    def test_glue(self, name: str, inst: Inst) -> list[str]:
        """C lines that run one test and count it as passed, failed (an error
        result, or allocations of `std.testing.allocator` left unfreed) or
        skipped (`std.testing.skip`)."""
        call, r = self.call_entry(name, inst), inst.ret
        lines = [f'printf("test {self.c_escape_str(name)} ... "); fflush(stdout);', '{', '    bool ok = true;',
                 '    nox_trace_len = 0;']
        errv = r.variant('err') if isinstance(r, T.UnionT) else None
        lines.append(f'    {self.ctype(r)} r = {call};' if errv is not None else f'    {call};')
        if self.leak_check is not None:
            lines.append(f'    size_t leaks = {self.leak_check.cname}();')
        if self.skip_check is not None:
            lines += [f'    {self.ctype(self.skip_check.ret)} why = {self.skip_check.cname}();',
                      '    if (why.len) { printf("SKIP (%.*s)\\n", (int)why.len, (const char *)why.ptr); skipped++; }',
                      '    else {']
        else:
            lines.append('    {')
        if errv is not None:
            lines += [f'    if ({self.union_tag(r, "r")} == {errv.tag}) {{', '        ok = false;']
            lines += ['        printf("FAIL (");']
            lines += ['        ' + l for l in self.format_error(r, 'r', errv, 'stdout')]
            lines += ['        printf(")\\n");', '        fflush(stdout);',
                      '        nox_trace_print();', '    }']
        if self.leak_check is not None:
            lines.append('    if (ok && leaks) { ok = false; printf("FAIL (allocations not freed: %zu)\\n", leaks); }')
        lines += ['    if (ok) { passed++; printf("ok\\n"); } else failed++;', '    }', '}']
        return lines

    # ------------------------------------------------------------ assembly
    def emit_program(self, entries, mode) -> str:
        """Assembles the complete C translation unit."""
        if mode == 'test':
            glue = ['int passed = 0, failed = 0, skipped = 0;']
            for name, inst in entries:
                glue += self.test_glue(name, inst)
            glue += ['printf("%d passed, %d failed", passed, failed);',
                     'if (skipped) printf(", %d skipped", skipped);', 'printf("\\n");']
            main_ret = 'return failed ? 1 : 0;'
        elif mode == 'exe':
            glue, main_ret = self.main_glue(*entries[0])
        else:
            glue, main_ret = [], 'return 0;'
        need_argv = any(inst.params for _, inst in entries) or self.uses_args
        if need_argv:
            self.complete(ARGV_T)
        self.drain()
        protos = [self.proto(inst) + ';' for inst in self.instances if not inst.extern]
        self.drain()

        out = ['/* Generated by noxc -- the Nox compiler. Do not edit. */',
               f'#define NOX_PANIC_EXIT {G.PANIC_EXIT_CODE}',
               *(['#define NOX_CRASH_HANDLER 1'] if self.runtime_safety and mode != 'lib' else []),
               read_prelude(),
               '/* ---- types ---- */', *self.type_forwards, *self.type_defs,
               '/* ---- externs ---- */', *self.extern_protos,
               '/* ---- global assembly (builtin.assemble) ---- */',
               *(f'__asm__({self.c_quote(text)});' for text in self.global_asm),
               '/* ---- string literals ---- */', *self.string_defs,
               '/* ---- prototypes ---- */', *protos, *self.helper_protos,
               '/* ---- globals ---- */']
        if need_argv:
            out.append(f'static {self.ctype(ARGV_T)} nox_argv_global;')
        out += self.globals
        if mode == 'lib':
            # no `main`: the globals are set up when the library is loaded
            out += ['__attribute__((constructor)) static void nox_init_globals(void) {', *self.init_fn.lines, '}',
                    '/* ---- procedures ---- */', *self.func_defs, *self.helper_defs]
            return '\n'.join(out) + '\n'
        out += ['static void nox_init_globals(void) {', *self.init_fn.lines, '}',
                '/* ---- procedures ---- */', *self.func_defs, *self.helper_defs,
                '/* the arguments live as long as the program: a global keeps them (not a leak, for LeakSanitizer) */',
                'nox_str *nox_args_memory;',
                'int main(int argc, char **argv) {',
                '    nox_crash_init(&argc);',
                '    nox_str *nox_args = nox_args_memory = (nox_str *)nox_xalloc(sizeof(nox_str) * (size_t)argc);',
                '    for (int i = 0; i < argc; i++) {',
                '        nox_args[i].ptr = (uint8_t *)argv[i];',
                '        nox_args[i].len = strlen(argv[i]);',
                '    }']
        if need_argv:
            out += [f'    {self.ctype(ARGV_T)} nox_argv = {{nox_args, (size_t)argc}};',
                    '    nox_argv_global = nox_argv;']
        else:
            out.append('    (void)nox_args;')
        out.append('    nox_init_globals();')
        out += ['    ' + g for g in glue]
        out += ['    fflush(stdout);', '    ' + main_ret, '}']
        return '\n'.join(out) + '\n'

    def proto(self, inst: Inst, name: str | None = None, by_value: bool = False) -> str:
        """C prototype of a procedure instance (`by_value`: of its thunk
        taking every parameter by value, without `restrict`: byref.py)."""
        params = []
        byref = () if by_value else self.byref_params(inst)
        noalias = () if by_value else self.noalias_params(inst)
        for i, (pname, t, _) in enumerate(inst.params):
            self.complete(t)
            star = '*' if i in byref else ''
            ct = self.restrict_ctype(t) if i in noalias else self.ctype(t)
            params.append(f'{ct} {star}p_{self.c_ident(pname or "_")}')
        params += [f'void *{n}' for n in env_param_names(inst)]
        self.complete(inst.ret)
        cc = self.callconv_attr(inst.ptype.callconv if inst.ptype else None)
        noreturn = 'NOX_NORETURN ' if inst.ret is T.NORETURN else ''
        storage = 'NOX_EXPORT ' if inst.procval.export_name else 'static '
        if inst.procval.node is not None and inst.procval.node.inline:
            storage += 'inline __attribute__((always_inline)) '
        elif inst.procval.node is not None and inst.procval.node.noinline:
            storage += '__attribute__((noinline)) '
        if inst.procval.node is not None:
            storage += self.proc_hint(inst.procval.node.body)
        if by_value:
            storage = 'static '
        return f'{storage}{noreturn}{self.ctype(inst.ret)} {cc}{name or inst.cname}({", ".join(params) or "void"})'


def c_header_import(node) -> bool:
    """Whether a declaration is `name := import("header.h")`."""
    v = getattr(node, 'value', None)
    if not (isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name == 'import'
            and v.args and isinstance(v.args[0], A.StrLit)):
        return False
    path = v.args[0].value
    return (path.decode() if isinstance(path, bytes) else path).endswith('.h')


def env_param_names(inst) -> list:
    """The C names of an instance's hidden closure parameters (Inst.envs)."""
    own = inst.procval.closure
    names, k = [], 0
    for c in inst.envs:
        if c is own and not names:
            names.append('nox_self')
        else:
            names.append(f'nox_env{k}')
            k += 1
    return names
