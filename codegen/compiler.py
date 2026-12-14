"""The `Compiler`: modules, declarations and symbol resolution.

The compiler is a single pass that type-checks and emits C at the same time.
Its behaviour is split over mixins:

========================  =================================================
mixin                     responsibility
========================  =================================================
``Compiler`` (here)       modules, declaration registration, name lookup,
                          globals and `extern` declarations
``ComptimeMixin``         compile-time evaluation, generics, instances
``ExprMixin``             literals, names, operators, type expressions
``AccessMixin``           members, indexing, pointers, optionals, `try`
``CallMixin``             calls and type conversions
``IntrinsicMixin``        builtins (`import`, builtin.nox)
``CoerceMixin``           implicit conversions
``InferMixin``            integer widening rules, inference of untyped locals
``ArithMixin``            checked integer arithmetic, shifts and conversions
``StmtMixin``             procedure bodies and statements
``CTypesMixin``           C types, layout, format/equality helpers
``NicheMixin``            niches: null and union tags in unused bit patterns
``ProgramMixin``          entry points and the final C file
``ByRefMixin``            large parameters passed by pointer
``NoAliasMixin``          `noalias` parameters (C's `restrict`)
``SimdMixin``             SIMD vectors, `Vec(N, T)`
========================  =================================================

Top-level declarations are lazy: a module registers them as `lazy` symbols
and they are evaluated on first use, which makes declaration order
irrelevant and only compiles what is reachable from `main` (or the tests).
"""
from __future__ import annotations

import os
import re

from .. import grammar as G
from .. import target as target_mod
from ..errors import Cascade, CompileError, CycleError, Warning_, read_source
from ..sema import floats
from ..sema import types as T
from ..sema.values import GlobalAddr, GenericVal, Intrinsic, NamespaceVal, NotComptime, ProcVal, Scope, Sym, TypeExt, UnionVal, V
from ..syntax import ast as A
from .. import cheader
from ..lint import lint_module, member_calls
from ..syntax.parser import parse, parse_uncached
from .access import AccessMixin
from .arith import ArithMixin
from .byref import ByRefMixin
from .noalias import NoAliasMixin
from .simd import SimdMixin
from .calls import CallMixin
from .coerce import CoerceMixin
from .comptime import ComptimeMixin
from .context import FuncCtx, Inst, ModuleVal
from .ctypes import CTypesMixin, sanitize
from .expr import ExprMixin
from .infer import InferMixin
from .intrinsics import IntrinsicMixin
from .niche import NicheMixin
from .program import ProgramMixin
from .stmt import StmtMixin


def is_file_safety(e) -> bool:
    """`builtin.set_runtime_safety(true or false)`, as a file's top level
    has it."""
    return (isinstance(e, A.Call) and isinstance(e.func, A.Member) and e.func.name == 'set_runtime_safety'
            and isinstance(e.func.target, A.Name) and e.func.target.name == 'builtin'
            and len(e.args) == 1 and isinstance(e.args[0], A.BoolLit))


class Compiler(ComptimeMixin, ExprMixin, AccessMixin, CallMixin, IntrinsicMixin, CoerceMixin,
               InferMixin, ArithMixin, StmtMixin, CTypesMixin, NicheMixin, ProgramMixin, ByRefMixin,
               NoAliasMixin, SimdMixin):
    """Compiles a Nox program (a main file plus its imports) to one C file."""

    def __init__(self, lib_dirs: list[str] | None = None, target: 'target_mod.Target | None' = None,
                 mode: str = 'debug'):
        self.lib_dirs = lib_dirs or []
        self.warning_at: dict = {}           # position -> Warning_
        self.hover: dict | None = None       # for editors: (file, line, col) -> (name, kind, what, value)
        self.found = None                      # what the last member access found: (kind, what)
        self.last_generic = None               # the `with` declaration find_generic_method used
        for t in vars(T).values():             # the compiler's own types are shared between compilations:
            if isinstance(t, T.Type) and not T.is_primitive(t) and isinstance(getattr(t, 'ns', None), dict):
                t.ns = {}                          # what code attached to them (`Format.allocate`) starts over
        self.lint_only = None                  # the language server: the one file whose warnings matter
        self.recover = False                   # `check`: go on after an error, to report every one
        self.errors: list = []                 # what `recover` collected, in the order found
        self.failed_lines: set = set()         # (file, line) of statements that failed: no warnings there
        self.tgt = target or target_mod.resolve()
        self.mode = mode                       # build mode: debug, safe, fast, small
        self.line_directives = mode == 'debug'  # `#line`s: debuggers show the Nox source
        self.kind = 'exe'                      # what is built: exe, test, lib, check
        self.test_filter = ''                  # `noxc test --filter`: only the tests whose name contains it
        self.runtime_safety = mode in ('debug', 'safe')
        self.error_traces = self.runtime_safety  # error return traces, in debug and safe builds, as in Zig
        self.try_operand = False               # generating the call `try` applies to
        for t in (T.ISIZE, T.USIZE):           # pointer-sized integers follow the target
            t.bits = self.tgt.pointer_bits
        # f80 is C's long double where that is the x87 format; f128 is a quad
        # long double, or __float128 where the C compiler has it
        f16, f80, f128 = T.BUILTIN_TYPES['f16'], T.BUILTIN_TYPES['f80'], T.BUILTIN_TYPES['f128']
        f16.ctype = '_Float16' if self.tgt.float16 else None
        f80.ctype, f80.suffix = ('long double', 'L') if self.tgt.long_double == 80 else (None, '')
        if self.tgt.long_double == 128:
            f128.ctype, f128.suffix = 'long double', 'L'
        elif self.tgt.float128:
            f128.ctype, f128.suffix = '__float128', 'Q'
        else:
            f128.ctype, f128.suffix = None, ''
        self.sources: dict[str, str] = {}
        self.modules: dict[str, ModuleVal] = {}
        self.pending: list = []            # (Decl, Scope) attachments X.name := ...
        self.generic_methods: dict[str, list[GenericVal]] = {}
        self.import_targets: dict[tuple[str, str], str] = {}     # (file, name) -> the module it imports
        self.format_zero_helpers: set = set()   # see `intrinsic_format_from`
        self.format_inline_helpers: dict = {}   # see `format_inline`
        self.generic_structs: list = []    # struct types made by type functions (`List(u8)`)
        self.member_clashes: list = []     # (struct type, declared name, pos): checked once types are known
        self.method_modules: dict[str, set[str]] = {}            # module -> methods it gives to others' types
        self.member_calls: dict[str, set[str]] = {}              # file -> the names called as `x.name(...)`
        self.module_attached: dict[str, list] = {}                # module -> (owner, name, scope) of `X.name := ...`

        self.fn: FuncCtx | None = None
        self.init_fn = FuncCtx('nox_init_globals', T.VOID)
        self.instances: list[Inst] = []
        self.closures: list = []            # Closure, see `make_closure`
        self.outer_fn = None                # the run-time procedure around a compile-time evaluation
        self.queue: list[Inst] = []
        self.globals: list[str] = []
        self.extern_protos: list[str] = []
        self.strings: dict[bytes, str] = {}
        self.string_defs: list[str] = []
        self.pending_types: list = []
        self.names_used: set[str] = set()
        self.link_libs: set[str] = set()
        self.extern_libs: dict[str, str] = {}   # C name of an `extern "lib"` procedure -> its library
        self.ct_depth = 0
        self.meta_read = False          # generating `x.len` / `x.type`: not a read of x
        self.undef_cache: dict = {}     # id(ProcLit) -> the parameters it leaves undefined
        self.ct_rets: list = []         # return types of the procedures being interpreted
        self.call_site = None           # position of the call whose default arguments are being generated
        self.folding = False            # gen_ct_value inside runtime code: builtin.compile_time() is false
        self.func_defs: list[str] = []
        self.uses_args = False
        self.leak_check = None          # `noxc test`: std.testing.leaked, when used
        self.skip_check = None          # `noxc test`: std.testing.skipped, when used
        self.ct_unsafe: dict = {}       # procedures found not to run at compile time (calls.call_proc)
        # `require(ok)`: why `ok` is false. While a `compl bool` argument is
        # evaluated, compile-time calls returning false are noted (only those
        # made directly in the argument or in a `return`), as a tree.
        self.trail_parent: list | None = None
        self.trail_on = False
        self.arg_trail = None           # (trail, argument text) for the next ct_call
        self.init_ctypes()
        self.init_infer()
        self.universe = Scope(None, 'universe')
        for name, t in T.BUILTIN_TYPES.items():
            self.universe.define(Sym('const', name, value=t))
        self.universe.define(Sym('const', 'import', value=Intrinsic('import')))
        self.intrinsic_types: dict[str, T.ProcT] = {}
        self.provided_types: dict = {}       # builtin procedure -> (its type in lib/builtin.nox, scope)
        self.generic_builtins: set = set()   # those declared in a `with` block: no single type
        self.export_sites: list = []       # (name, module scope, position) of `export { ... }` names
        self.top_level_runs: list = []     # (expression, position, scope) of top-level `f(...);`
        self.file_safety: dict = {}        # file -> its top-level `builtin.set_runtime_safety(b);` (compile_body)
        self.arith_namespaces: dict = {}   # (type, mode) -> `i32.wrapping` namespace
        self.global_asm: list[str] = []    # texts given to builtin.assemble
        self.exports: list = []            # symbols of `extern f := proc ...` not compiled yet
        self.c_symbols: dict = {}          # (C header module, name) -> its C symbol (asm labels)
        self.builtin_module = self.make_builtin_module()
        self.c_module: ModuleVal | None = None
        self.audit_sites: dict | None = None   # `noxc audit`: (file, line, col, kind) -> detail
        self.stack_info = None                 # `noxc stack`: a noxc.stack.StackInfo

    def audit(self, kind: str, pos, detail: str = '', top_level: bool = False):
        """Records a use of a feature whose mistakes nothing checks
        (docs/reference/safety.md, section 3), for `noxc audit`: only in code
        that runs (a procedure body, or `top_level` for global assembly)."""
        if self.audit_sites is None or pos is None or (self.fn is None and not top_level):
            return
        self.audit_sites[(pos.file, pos.line, pos.col, kind)] = detail

    def stack_taken(self, cname: str, pt, name: str | None = None, pos=None):
        """For `noxc stack`: the C function `cname` is used as a pointer of
        procedure type `pt` (a T.ProcT, or the C type of the pointer), so a
        call through such a pointer can reach it."""
        if self.stack_info is not None:
            self.stack_info.take(cname, self.stack_key(pt), name, pos, self.fn.name if self.fn else None)

    def stack_call(self, pt) -> str:
        """For `noxc stack`: a comment put in front of a call through a
        pointer of procedure type `pt`, saying which procedures it can reach."""
        return '' if self.stack_info is None else self.stack_info.marker(self.stack_key(pt))

    def stack_key(self, pt) -> str:
        if isinstance(pt, T.OptT):
            pt = pt.elem
        if isinstance(pt, T.PtrT):
            pt = pt.elem
        return pt if isinstance(pt, str) else self.ctype(T.ptr(pt))

    @staticmethod
    def is_proc_pointer(t) -> bool:
        if isinstance(t, T.OptT):
            t = t.elem
        return isinstance(t, T.ProcT) or isinstance(t, T.PtrT) and isinstance(t.elem, T.ProcT)

    def err(self, msg, pos=None, notes=None):
        raise CompileError(msg, pos, notes)

    def note_hover(self, pos, name, kind, what, value=None):
        """Records what a name at `pos` is, when an editor asked (`noxc ide`):
        kind 'sym' (a declaration's symbol), 'field', 'variant', 'generic'
        (a method of a `with` block), 'property' (a builtin property of a
        type, `T.size`), with the value it gave (a V) when known."""
        if self.hover is not None and pos is not None and isinstance(name, str):
            key = (pos.file, pos.line, pos.col)
            old = self.hover.get(key)
            if value is None and old is not None and old[1] == kind and old[2] is what:
                value = old[3]
            self.hover[key] = (name, kind, what, value)

    def record_error(self, e: CompileError):
        """Keeps an error found while recovering (once per place: bodies are
        compiled several times, and a later pass may word it with the types
        it settled, `{integer}` then `i32`); cascades of an earlier one are
        dropped."""
        if isinstance(e, Cascade):
            return
        if all(x.pos != e.pos for x in self.errors):
            self.errors.append(e)

    def warn(self, msg, pos=None, notes=None):
        """Records a warning, once per place: a body can be generated several
        times (type inference, generic instances); the last one's words stand."""
        self.warning_at[pos] = Warning_(msg, pos, notes)

    @property
    def warnings(self) -> list:
        return [w for w in self.warning_at.values()
                if (w.pos is None or (w.pos.file, w.pos.line) not in self.failed_lines)
                and not self.import_used_for_methods(w)]

    def import_used_for_methods(self, w) -> bool:
        """An import that no name uses can still be what brings methods: a
        module with `with` blocks gives methods to types it doesn't own
        (`mem := import("mem.nox");` for `text.starts_with(p)`), and so does
        one attaching them to a type it imports (`S := a.S; S.two := ...`). The lint
        works on the syntax and can't see those calls, so an import of such
        a module is never reported unused."""
        m = re.match(r"unused import '(\w+)'", w.msg) if w.pos is not None else None
        if m is None:
            return False
        target = self.import_targets.get((os.path.abspath(w.pos.file), m.group(1)))
        if target is None:
            return False
        calls = self.member_calls.get(os.path.abspath(w.pos.file), set())
        if any(n in calls for n in self.method_modules.get(target, ())):
            return True
        # a module that attaches methods to a type it imports (`S := a.S;
        # S.two := ...`), so that one type's methods can be split over files
        for owner, name, scope in self.module_attached.get(target, ()):
            sym = scope.syms.get(owner)
            node = getattr(sym, 'node', None) if sym is not None else None
            if name in calls and isinstance(node, A.Decl) and isinstance(node.value, (A.Member, A.Name)):
                return True
        return False

    def make_builtin_module(self, source: str | None = None) -> ModuleVal:
        """`import("builtin")`: the compiler's procedures plus lib/builtin.nox
        (or `source` in its place, for an editor checking that file)."""
        sc = Scope(self.universe, 'module')
        mv = ModuleVal(sc, 'builtin')
        path = next((os.path.join(d, 'builtin.nox') for d in self.lib_dirs
                     if os.path.isfile(os.path.join(d, 'builtin.nox'))), None)
        self.builtin_path = path and os.path.abspath(path)
        if path is not None:                          # its Nox part, lib/builtin.nox
            path = self.builtin_path
            if source is not None:
                src = source
            else:
                src = read_source(path)
            self.sources[path] = src
            sc.module = path
            self.modules[path] = mv
            mod_ast = parse_uncached(src, path)       # (its tree is changed below: never shared)
            lint_module(mod_ast, self.warn)
            mod_ast.body = self.bind_provided(mod_ast.body, sc)
            self.register(mod_ast.body, sc)
            self.check_exports(sc)
        mv.exports = sc.exports or set()
        return mv

    def builtin_type(self, name: str) -> T.Type:
        """A type that lib/builtin.nox declares (`TypeKind`, `Operation`)."""
        sym = self.resolve_sym(self.builtin_module.scope.syms[name], None)
        return sym.value

    def builtin_variant(self, type_name: str, variant: str, pos) -> V:
        """A variant of a union of lib/builtin.nox, as a compile-time value."""
        t = self.builtin_type(type_name)
        if t.variant(variant) is None:
            self.err(f"lib/builtin.nox: '{type_name}' has no variant '{variant}', which the compiler uses", pos)
        uv = UnionVal(t, variant)
        return V(None if self.fn is None else self.union_ct_code(uv), t, ct=uv)

    # what lib/builtin.nox declares without a value (see bind_provided)
    COMPILER_TYPES = {'Field': T.FIELD_INFO, 'Variant': T.VARIANT_INFO, 'Decl': T.DECL_INFO, 'Format': T.FORMAT}
    # the builtin conversions (`T.from(x)`): a struct or union may declare its own `from`
    CONVERSIONS = ('from', 'bitcast', 'truncate')
    TYPE_PROPERTIES = {'size', 'align', 'name', 'kind', 'type', 'decls', 'has', 'supports', 'from',
                       'bitcast', 'bits', 'signed', 'min', 'max', 'truncate', 'unconst', 'inf', 'nan', 'len', 'child',
                       'mutable', 'volatile', 'fields', 'variants', 'tag_type', 'tag_of', 'params',
                       'return_type', 'sentinel', *G.ARITH_MODES}

    def bind_provided(self, body: list, sc: Scope) -> list:
        """The declarations without a value of lib/builtin.nox are what the
        compiler provides: its procedures (`compile_error: proc(message: str)
        -> Never;`, each implemented by an `intrinsic_<name>` method), its
        types, the primitive types and the properties of types (`with T:
        type { T.size: int; }`). They are bound here, at those declarations,
        so that editors find and document them; the rest of the body is
        returned, to be registered as ordinary code. Both sides must agree:
        a name the compiler doesn't provide, or a procedure it implements
        that isn't declared, is an error."""
        implemented = {n[len('intrinsic_'):] for n in dir(type(self)) if n.startswith('intrinsic_')}
        declared, rest = set(), []
        for s in body:
            if isinstance(s, A.Decl) and s.value is None and not s.is_extern and isinstance(s.target, A.Name):
                name = s.target.name
                declared.add(name)
                if name in implemented:
                    sym = Sym('const', name, value=Intrinsic(name), node=s, scope=sc, pos=s.target.pos)
                    sc.define(sym)
                    self.provided_types[name] = (s.type, sc)
                    if name == 'import':
                        u = self.universe.syms['import']
                        u.node, u.pos = s, s.target.pos
                elif name in self.COMPILER_TYPES:
                    sc.define(Sym('const', name, value=self.COMPILER_TYPES[name], type=T.TYPE, node=s, scope=sc,
                                  pos=s.target.pos))
                elif name in self.universe.syms:
                    u = self.universe.syms[name]           # visible everywhere: documented here
                    u.node, u.pos = s, s.target.pos
                else:
                    self.err(f"lib/builtin.nox declares '{name}' without a value, but the compiler doesn't "
                             'provide it', s.target.pos)
            elif isinstance(s, A.With):
                inner = s.body.stmts if isinstance(s.body, A.Block) else [s.body]
                kept = []
                for d in inner:
                    if isinstance(d, A.Decl) and d.value is None and isinstance(d.target, A.Name) \
                            and d.target.name in implemented:
                        # a generic builtin procedure: `with T: type { atomic_load: proc(ptr: *T, ...) -> T; }`
                        name = d.target.name
                        declared.add(name)
                        sc.define(Sym('const', name, value=Intrinsic(name), node=d, scope=sc, pos=d.target.pos))
                        self.provided_types[name] = (d.type, sc)
                        self.generic_builtins.add(name)
                        continue
                    if isinstance(d, A.Decl) and d.value is None and isinstance(d.target, A.Member):
                        inner = d.target.target              # `T.has.field`: a member of `T.has`
                        nested = isinstance(inner, A.Member) and inner.name == 'has'
                        if not (d.target.name in ('field', 'decl', 'method') if nested
                                else d.target.name in self.TYPE_PROPERTIES):
                            p = d.target.pos
                            self.err(f"types have no builtin property '{d.target.name}'",
                                     type(p)(p.file, p.line, p.col + 1))
                    else:
                        kept.append(d)
                if kept:
                    if isinstance(s.body, A.Block):
                        s.body.stmts = kept
                    rest.append(s)
            else:
                rest.append(s)
        missing = sorted(implemented - declared)
        if missing:
            self.err(f"lib/builtin.nox doesn't declare the compiler's {', '.join(missing)}",
                     None, ['declare each without a value: `name: proc(...) -> T;`'])
        return rest

    def target(self) -> 'target_mod.Target':
        """The machine the program is built for (bootstrap/noxc/target.py): given by
        `--target`, or the one the C compiler builds for. Everything
        target-dependent goes through here: `import("c")`, `usize`, layouts
        and `builtin.target`."""
        return self.tgt

    def make_c_module(self) -> ModuleVal:
        """`import("c")`: C's types (`c.int`, `c.long`, `c.double`, ...) as the
        Nox types of the same size on the target (grammar/backend.json)."""
        tgt = self.target()

        def bits(b):
            if isinstance(b, int):
                return b
            return 8 if b == 'char' else tgt.sizes[b] * 8

        sc = Scope(self.universe, 'module')
        for name, d in G.C_TYPES.items():
            if 'alias' in d:
                t = self.universe.lookup_local(d['alias']).value
            elif 'float' in d:
                fmt = tgt.long_double if d['float'] == 'long double' else d['float']
                like = T.BUILTIN_TYPES[f"f{fmt}"]
                t = T.FloatT(f'c.{name}', like.bits, d['c'], 'L' if d['c'] == 'long double' else like.suffix)
                t.precision, t.max_exp = like.precision, like.max_exp
            else:
                signed = tgt.char_signed if d['signed'] == 'char' else d['signed']
                t = T.IntT(f'c.{name}', bits(d['bits']), signed, d['c'])
                t.range = tuple(d['range'])               # bits C guarantees on every target
                t.sign_varies = d['signed'] == 'char'
            # set directly: `int` and `bool` are fine here, they are only reached as `c.int`
            sc.syms[name] = Sym('const', name, value=t, type=T.TYPE)
        mv = ModuleVal(sc, 'c')
        mv.exports = set(sc.syms)
        return mv

    def find_module(self, path: str, from_file: str | None, pos) -> str:
        """Absolute path of an imported module: next to the importing file, then in the library dirs."""
        if not path.endswith('.nox') and path != 'root':
            self.err(f"a module is imported by its file name: `import(\"{path}.nox\")`", pos,
                     ['the names without `.nox` are the compiler\'s modules, `import("builtin")` and '
                      '`import("c")`, and `.h` files are C headers'])
        candidates = []
        if from_file:
            candidates.append(os.path.join(os.path.dirname(os.path.abspath(from_file)), path))
        candidates += [os.path.join(d, path) for d in self.lib_dirs]
        for c in candidates:
            if os.path.isfile(c):
                return os.path.abspath(c)
        self.err(f"cannot find module '{path}'", pos,
                 [f'searched: {", ".join(candidates)}'])

    def import_module(self, path: str, from_file: str | None, pos) -> ModuleVal:
        """Loads (once) and returns the module for an `import("...")` path."""
        if path == 'builtin':
            return self.builtin_module
        if path == 'root':
            # the program's own file, the first loaded: what it exports (the
            # Nox compiler's rule; the frozen compiler only needs it to load
            # std, which asks `import("root").has.decl("options")`)
            for mv in self.modules.values():
                return mv
        if path == 'c':
            if self.c_module is None:
                self.c_module = self.make_c_module()
            return self.c_module
        if path.endswith('.h'):
            return self.import_c_header(path, from_file, pos)
        full = self.find_module(path, from_file, pos)
        mv = self.modules.get(full)
        if mv is None:
            mv = self.load_source(read_source(full), full)
        if mv.scope.exports is None:
            self.err(f"'{os.path.basename(full)}' has no `export {{ ... }}` list, so importing it gives nothing",
                     pos, ['a file lists what other files can use in `export { ... }`'])
        return mv

    def import_c_header(self, path: str, from_file: str | None, pos) -> ModuleVal:
        """`import("stdio.h")`: a C header, translated into a Nox namespace by
        bootstrap/noxc/cheader.py (next to the importing file, else the C compiler's)."""
        local = os.path.join(os.path.dirname(os.path.abspath(from_file)), path) if from_file else None
        if local and os.path.isfile(local):
            include, name = '"' + local.replace('\\', '/') + '"', os.path.abspath(local)
        else:
            include, name = f'<{path}>', f'<{path}>'
        mv = self.modules.get(name)
        if mv is not None:
            return mv
        if self.tgt.cc is None:
            self.err(f"importing '{path}' needs a C compiler for {self.tgt.name}", pos)
        try:
            src, symbols = cheader.import_header(self.tgt.cc, include, local if include.startswith('"') else None,
                                                 self.tgt)
        except (RuntimeError, OSError) as e:
            self.err(f"cannot import the C header '{path}': {e}", pos)
        # a header's asm label is the symbol itself, with the target's prefix
        # for C names (macOS: `_accept`); the C names it without (NOX_SYM)
        prefixed = self.tgt.name.endswith('-macos')
        for n, label in symbols.items():
            self.c_symbols[(name, n)] = label[1:] if prefixed and label.startswith('_') else label
        mv = self.load_source(src, name, lint=False)
        mv.name = path
        return mv

    def load_source(self, src: str, filename: str, lint: bool = True) -> ModuleVal:
        """Parses a source file and registers its top-level declarations."""
        self.sources[filename] = src
        mod_ast = parse(src, filename)
        if lint and (self.lint_only is None or os.path.abspath(filename) == self.lint_only):
            lint_module(mod_ast, self.warn)
            self.member_calls[os.path.abspath(filename)] = member_calls(mod_ast.body)
        sc = Scope(self.universe, 'module')
        sc.module = filename
        name = os.path.splitext(os.path.basename(filename))[0]
        mv = ModuleVal(sc, name)
        self.modules[filename] = mv
        self.register(mod_ast.body, sc)
        mv.exports = sc.exports or set()        # without `export { ... }`, importers see nothing
        self.check_exports(sc)
        self.load_imports(mod_ast.body, filename)
        return mv

    def load_imports(self, body: list, filename: str):
        """Loads the modules a module imports at its top level, as soon as it
        is loaded: the methods their `with` blocks give to types (`x.hash()`,
        `i32.parse(text)`) exist once their module is imported, not once one
        of its names happens to be used. A bad path is reported where it is
        used."""
        def walk(node):
            if isinstance(node, A.Call) and isinstance(node.func, A.Name) and node.func.name == 'import' \
                    and node.args and isinstance(node.args[0], A.StrLit):
                path = node.args[0].value
                if isinstance(path, bytes):
                    path = path.decode()
                try:
                    self.import_module(path, filename, node.pos)
                except CompileError:
                    pass
                return
            if isinstance(node, A.Member):
                walk(node.target)
        for st in body:
            if isinstance(st, A.Decl) and st.value is not None:
                walk(st.value)
                v = st.value
                if isinstance(st.target, A.Name) and isinstance(v, A.Call) and isinstance(v.func, A.Name) \
                        and v.func.name == 'import' and v.args and isinstance(v.args[0], A.StrLit):
                    path = v.args[0].value
                    path = path.decode() if isinstance(path, bytes) else path
                    try:                       # for the unused-import warning (see `warnings`)
                        self.import_targets[(os.path.abspath(filename), st.target.name)] = \
                            self.find_module(path, filename, v.pos)
                    except CompileError:
                        pass
            elif isinstance(st, A.Using):
                walk(getattr(st, 'expr', None) or getattr(st, 'value', None))

    def check_exports(self, sc: Scope):
        """Every exported name must be declared in the module."""
        for name, scope, pos in self.export_sites:
            if scope is sc and name not in sc.syms:
                self.err(f"'{name}' is exported but not declared in this file", pos)

    def load_file(self, path: str) -> ModuleVal:
        full = os.path.abspath(path)
        return self.load_source(read_source(full), full)

    def register(self, stmts: list, scope: Scope, gparams=None, constraints=()):
        """Registers declarations of a module/namespace body (order independent).
        Inside `with` blocks, `gparams` are the generic parameters and
        `constraints` the statements checked when a declaration is instantiated."""
        if gparams:
            # guards: the calls (`require(...)`); anything else is a no-op, warned about below
            constraints = list(constraints) + [s for s in stmts if isinstance(s, A.ExprStmt)
                                               and isinstance(s.expr, A.Call)]
        for s in stmts:
            if isinstance(s, A.Decl):
                self.register_decl(s, scope, gparams, constraints)
            elif isinstance(s, A.With):
                params = []
                for it in s.items:
                    if isinstance(it, A.Decl) and isinstance(it.target, A.Name) and it.value is None:
                        params.append((it.target.name, it.type))
                    elif isinstance(it, A.Using):
                        self.err('`with using` scopes names in a procedure body', it.pos,
                                 ['at declaration level, put `using` inside the procedure, '
                                  'or `using` the namespace for the whole file'])
                    else:
                        self.err('`with` at declaration level only takes generic parameters like `T: type`', it.pos)
                body = s.body.stmts if isinstance(s.body, A.Block) else [s.body]
                self.register(body, scope, (gparams or []) + params, constraints)
            elif isinstance(s, A.Using):
                scope.usings.append([s.value, scope, None])
            elif isinstance(s, A.Export):
                if scope.exports is not None:
                    self.err('a file has at most one `export { ... }` list', s.pos,
                             ['put every exported name in one list'])
                scope.exports = set()
                for n in s.names:
                    if isinstance(n, A.Name):
                        scope.exports.add(n.name)
                        self.export_sites.append((n.name, scope, n.pos))
            elif isinstance(s, A.ExprStmt) and gparams:
                if not isinstance(s.expr, A.Call):         # a guard is a call: `require(...)`
                    self.warn(f'this expression does nothing: did you mean `require({self.source_text(s.expr)})`?',
                              s.pos, ['`require(ok)` stops compilation when `ok` is false; '
                                      'a value on its own is just discarded'])
            elif isinstance(s, A.ExprStmt) and is_file_safety(s.expr):
                # checks on or off in the whole file
                self.file_safety[s.pos.file] = s.expr.args[0].value
                if not s.expr.args[0].value:
                    self.audit('safety off', s.pos, 'set_runtime_safety(false) at the top level: checks off in the whole file',
                               top_level=True)
            elif isinstance(s, A.ExprStmt):
                self.top_level_runs.append((s.expr, s.pos, scope))   # `check(...);`: run at compile time
            else:
                self.err('expected a declaration at this level (statements must be inside a procedure)', s.pos)

    def register_decl(self, d: A.Decl, scope: Scope, gparams, constraints=()):
        if isinstance(d.target, A.Name) and d.target.name == '_' and not gparams:
            self.err('a top-level `_ := ...` is written without the `_ :=`', d.pos,
                     ['a call at the top level runs at compile time as it is: `check(...);`'])
        if isinstance(d.target, A.Name):
            name = d.target.name
            if gparams:
                gv = GenericVal(gparams, d, scope, name, constraints=constraints)
                existing = scope.syms.get(name)
                if existing is not None and existing.kind == 'generic':
                    existing.value.append(gv)
                else:
                    if existing is not None:
                        self.err(f"'{name}' is already declared", d.pos)
                    scope.define(Sym('generic', name, value=[gv], pos=d.pos))
                return
            if T.primitive(name) is not None and not (isinstance(d.value, A.Member) and d.value.name == name):
                self.err(f"'{name}' is a builtin type: it can't be declared again, only extended "
                         f"(`{name}.name := ...`) or imported extended (`{name} := import(\"m\").{name}`)", d.pos)
            prev = scope.syms.get(name)
            if prev is not None and not (prev.ext is not None and prev.node is None):
                self.err(f"'{name}' is already declared", d.pos,
                         [f'previous declaration at {prev.pos}'])
            sym = scope.define(Sym('lazy', name, node=d, scope=scope, pos=d.pos))
            if prev is not None:                 # `i32 := import("m").i32;` after `i32.x := ...`
                sym.ext = prev.ext
            if d.is_extern and d.value is not None:
                self.exports.append(sym)         # `extern f := proc ...`: compiled even if unused
        elif isinstance(d.target, A.Member):
            name = d.target.name
            owner = d.target.target
            if not gparams and isinstance(owner, A.Name) and T.primitive(owner.name) is not None \
                    and owner.name not in scope.syms:
                # `i32.m := ...`: this module gets its own `i32` (importable) carrying `m`
                self.ext_sym(scope, T.primitive(owner.name), d.pos)
            if gparams and name in self.CONVERSIONS and isinstance(owner, A.Name) \
                    and any(g[0] == owner.name for g in gparams):
                self.err(f"'{owner.name}.{name}' would give every type a second '{name}': the builtin "
                         f"conversion is '{name}' on numbers, pointers and optionals", d.pos,
                         [f'declare `{name}` on a struct or union of your own'])
            if gparams:
                gv = GenericVal(gparams, d, scope, str(name), owner=d.target.target, constraints=constraints)
                self.generic_methods.setdefault(name, []).append(gv)
                if scope.module:
                    self.method_modules.setdefault(os.path.abspath(scope.module), set()).add(name)
            else:
                self.pending.append((d, scope))
                if scope.module and isinstance(owner, A.Name):
                    # `S.two := ...` with `S := a.S`: methods for a type of another
                    # module (checked when an import of this one looks unused)
                    self.module_attached.setdefault(os.path.abspath(scope.module), []).append(
                        (owner.name, name, scope))
        else:
            self.err('invalid declaration target', d.pos)

    def resolve_pending(self):
        while self.pending:
            d, scope = self.pending.pop(0)
            owner = self.ct(d.target.target, scope)
            name = d.target.name
            if isinstance(owner, NamespaceVal):
                target_scope = owner.scope
                sub = Scope(scope, 'namespace')
                sub.self_type = scope.get_self_type()
                ns = target_scope.syms
            elif isinstance(owner, T.Type):
                sub = Scope(scope, 'namespace')
                sub.self_type = owner
                ns = owner.ns
                if T.is_primitive(owner):        # scoped: see TypeExt
                    ns = self.ext_sym(scope, owner, d.pos).ext.ns
            else:
                self.err(f"cannot attach '{name}' to a value of this kind", d.pos)
            if name in ns:
                if ns[name].pos == d.pos:        # the same file loaded twice (`check lib/builtin.nox`)
                    continue
                self.err(f"'{name}' is already declared on '{owner}'", d.pos)
            if name in self.CONVERSIONS and isinstance(owner, T.Type) \
                    and not isinstance(owner, (T.StructT, T.UnionT)) and owner is not T.FORMAT:
                self.err(f"'{owner}.{name}' is the builtin conversion: it can't be declared again", d.pos,
                         [f'a struct or union of your own can declare `{name}` (`String.from(a, text)`)'])
            ns[name] = Sym('lazy', name, node=d, scope=sub, pos=d.pos)
            if isinstance(owner, T.StructT):
                self.member_clashes.append((owner, name, d.pos))

    def find_sym(self, name: str, scope: Scope) -> Sym | None:
        """`lookup` without the error: None when the name isn't declared."""
        try:
            return self.lookup(name, scope, None)
        except CompileError:
            return None

    def check_member_clashes(self):
        """A declaration attached to a struct can't have the name of one of its
        fields: `x.name` would be ambiguous (Zig's rule)."""
        while self.generic_structs:            # methods of `with` blocks, for every instance
            t = self.generic_structs.pop(0)
            for f in t.fields:
                for gv in self.generic_methods.get(f.name, []):
                    if gv.owner is not None and not self.is_bare_param(gv) \
                            and self.unify(gv.owner, t, {n for n, _ in gv.params}, {}, gv.scope):
                        self.member_clashes.append((t, f.name, gv.decl.pos))
        while self.member_clashes:
            t, name, pos = self.member_clashes.pop(0)
            if isinstance(t, T.StructT) and t.field(name) is not None:
                e = CompileError(f"'{name}' is a field of '{t}': a declaration attached to it can't "
                                 f"have the same name", pos, ['rename one of them'])
                if not self.recover:
                    raise e
                self.record_error(e)

    def ext_sym(self, scope: Scope, t: T.Type, pos) -> Sym:
        """The symbol of a primitive type in `scope` that carries the
        declarations attached to it there (made on the first `t.name := ...`)."""
        sym = scope.syms.get(t.name)
        if sym is None:
            sym = scope.define(Sym('const', t.name, value=t, type=T.TYPE, scope=scope, pos=pos))
        if sym.ext is None:
            sym.ext = TypeExt()
        if sym.scope is None:
            sym.scope = scope
        return sym

    def ext_base(self, sym: Sym) -> Sym | None:
        """The `i32` that `sym` extends: the imported one, or the next outer one."""
        if sym.ext is not None and sym.ext.base is not None:
            return sym.ext.base
        if sym.scope is None or sym.scope.parent is None:
            return None
        return self.find_sym(sym.name, sym.scope.parent)

    def attached(self, t: T.Type, name: str, scope: Scope | None) -> Sym | None:
        """A declaration attached to type `t`. Those of a primitive type depend
        on the scope (see TypeExt); those of other types are visible everywhere."""
        self.resolve_pending()
        if not T.is_primitive(t):
            return t.ns.get(name)
        return self.attached_from(self.find_sym(t.name, scope) if scope is not None else None, name)

    def attached_from(self, sym: Sym | None, name: str) -> Sym | None:
        """`name` attached to a primitive type, starting from one of its symbols."""
        self.resolve_pending()
        seen = set()
        while sym is not None and id(sym) not in seen:
            seen.add(id(sym))
            if sym.ext is not None and name in sym.ext.ns:
                return sym.ext.ns[name]
            sym = self.ext_base(sym)
        return None

    def ns_member_sym(self, node: A.Member, scope: Scope) -> Sym | None:
        """The symbol `ns.name` refers to, when `ns` is a namespace or module."""
        try:
            owner = self.ct(node.target, scope)
        except (CompileError, NotComptime):
            return None
        return self.ns_lookup(owner, node.name) if isinstance(owner, NamespaceVal) else None

    def attached_names(self, t: T.Type, scope: Scope | None, start: Sym | None = None) -> list[str]:
        """The names of the declarations attached to `t`, as seen from scope
        (or from one of its symbols, `start`)."""
        self.resolve_pending()
        if not T.is_primitive(t):
            return list(t.ns)
        sym = start if start is not None else (self.find_sym(t.name, scope) if scope is not None else None)
        names, seen = [], set()
        while sym is not None and id(sym) not in seen:
            seen.add(id(sym))
            if sym.ext is not None:
                names += [n for n in sym.ext.ns if n not in names]
            sym = self.ext_base(sym)
        return names

    def rebind_primitive(self, sym: Sym, value_node, scope: Scope, pos):
        """`i32 := import("ext").i32;`: a primitive name may only be bound to
        that same type, which then brings the declarations attached to it."""
        prim = T.primitive(sym.name)
        if sym.value is not prim:
            self.err(f"'{sym.name}' is a builtin type: it can only be bound to '{sym.name}' itself "
                     f"(an extended one, `{sym.name} := import(\"m\").{sym.name}`)", pos)
        source = None
        if isinstance(value_node, A.Member):
            owner = self.ct(value_node.target, scope)
            if isinstance(owner, NamespaceVal):
                source = self.ns_lookup(owner, value_node.name)
        if source is not None and source is not sym:
            if sym.ext is None:
                sym.ext = TypeExt()
            sym.ext.base = source
        if sym.scope is None:
            sym.scope = scope

    def lookup(self, name: str, scope: Scope, pos) -> Sym:
        """Finds a name through the scope chain, its `using` namespaces and the universe."""
        s = scope
        while s is not None:
            sym = s.syms.get(name)
            if sym is not None:
                return sym
            for u in s.usings:
                ns = self.using_target(u)
                sym = self.ns_lookup(ns, name)
                if sym is not None:
                    return sym
            s = s.parent
        odd = T.odd_int(name)
        if odd is not None:
            return self.universe.define(Sym('const', name, value=odd))
        self.err(f"use of undeclared identifier '{name}'", pos)

    def using_target(self, u):
        """The namespace of a `using` (evaluated once). While it is being
        evaluated, or while what it names is itself still being resolved,
        the `using` is skipped so that lookups can fall through to outer scopes."""
        if u[2] is None:
            u[2] = 'busy'
            try:
                u[2] = self.ct(u[0], u[1])
            except CycleError:
                u[2] = None
                return None
            except BaseException:
                u[2] = None
                raise
        if u[2] == 'busy':
            return None
        return u[2]

    def ns_lookup(self, ns, name: str):
        if isinstance(ns, NamespaceVal):
            if isinstance(ns, ModuleVal) and name not in ns.exports:
                return None
            sym = ns.scope.syms.get(name)
            if sym is None:
                for u in ns.scope.usings:
                    if isinstance(ns, ModuleVal):
                        continue
                    sym = self.ns_lookup(self.using_target(u), name)
                    if sym is not None:
                        break
            return sym
        if isinstance(ns, T.Type):
            self.resolve_pending()
            return ns.ns.get(name)
        return None

    def resolve_sym(self, sym: Sym, pos) -> Sym:
        """Evaluates a lazy top-level symbol into a constant or a global variable."""
        if sym.kind == 'poison':
            raise Cascade(f"'{sym.name}' failed to compile", pos)
        if sym.kind != 'lazy':
            return sym
        if sym.state == 'resolving':
            raise CycleError(f"'{sym.name}' depends on itself", pos)
        sym.state = 'resolving'
        try:
            self.eval_global_decl(sym)
        except CompileError as e:
            if self.recover and not isinstance(e, CycleError):
                # reported now, even if whoever asked catches it: its uses are then silent
                self.record_error(e)
                sym.kind, sym.state = 'poison', None
            raise
        finally:
            if sym.kind == 'lazy':
                sym.state = None
        if T.primitive(sym.name) is not None and sym.node is not None and isinstance(sym.node.target, A.Name):
            self.rebind_primitive(sym, sym.node.value, sym.scope, sym.pos)
        if self.hover is not None and isinstance(sym.node, A.Decl) and isinstance(sym.node.target, A.Name):
            self.note_hover(sym.node.target.pos, sym.name, 'sym', sym)     # the declaration itself
        return sym

    def eval_global_decl(self, sym: Sym):
        """Evaluates a top-level declaration: compile-time constant if possible, else a global."""
        d: A.Decl = sym.node
        scope = sym.scope
        if d.is_extern and d.value is None:
            self.declare_extern(sym, d, scope)
            return
        if d.is_extern:
            self.export_proc(sym, d, scope)
            return
        type_node, align = self.split_align(d.type, scope)
        declared = self.eval_type(type_node, scope) if type_node is not None else None
        if align is not None and not d.is_static:
            self.err('`align(N)` on a global needs `static` (a constant has no address of its own)', d.pos)
        if declared is T.TYPE and d.value is None:
            # forward declared type: `Frog: type;` filled in later by assignment
            st = T.StructT(sym.name)
            st.pending = True
            st._resolved = True
            sym.kind, sym.value, sym.type = 'const', st, T.TYPE
            return
        if d.value is None:
            if declared is None:
                self.err(f"global '{sym.name}' needs a type or a value", d.pos)
            if d.is_static:
                self.err(f"static '{sym.name}' needs a value", d.pos,
                         ['nothing is zero-initialized implicitly; write `static name: T = value;`'])
            self.err(f"top-level constant '{sym.name}' needs a value", d.pos)
        if isinstance(d.value, A.Undefined):
            if not d.is_static or declared is None:
                self.err('only a `static` with a type can start undefined: `static x: T = undefined;`',
                         d.value.pos)
            self.make_global_var(sym, declared, None, True, align, d.is_thread)
            return
        if not d.is_static:
            try:
                v = self.gen_ct_value(d.value, scope, declared, name_hint=sym.name)
            except NotComptime as e:
                v = None
                if not self.is_constant_data(d.value, scope):
                    self.err(f"top-level constant '{sym.name}' must be known at compile time", d.value.pos,
                             [e.msg, 'declare it `static` to compute it when the program starts'])
            if v is not None:
                val = v.ct
                vt = v.type
                if declared is not None and not declared.is_comptime_only:
                    self.check_coercible(v, declared, d.value.pos)
                    vt = declared
                    if isinstance(val, (int, *floats.FLOATS)) and isinstance(declared, (T.IntT, T.FloatT)):
                        val = self.ct_convert_number(val, declared, d.value.pos)
                sym.kind, sym.value, sym.type = 'const', val, vt
                self.name_value(val, sym.name)
                return
        self.make_global_var(sym, declared, d.value, True if d.is_static else False, align, d.is_thread)

    def is_constant_data(self, node, scope) -> bool:
        """Literal data built from constants (`[1, 2]`, `Point{ .x = N }`): fine
        for a top-level constant even though the C code initializes it at
        startup. Calls must be evaluable at compile time."""
        if isinstance(node, (A.IntLit, A.FloatLit, A.StrLit, A.CharLit, A.BoolLit, A.NullLit, A.EnumLit)):
            return True
        if isinstance(node, (A.ArrayLit, A.TupleLit)):
            return all(self.is_constant_data(e, scope) for e in node.elems)
        if isinstance(node, (A.AnonLit, A.TypedLit)):
            return all(self.is_constant_data(f.value, scope) for f in node.items)
        if isinstance(node, A.Unary):
            return self.is_constant_data(node.operand, scope)
        if isinstance(node, A.Binary):
            return self.is_constant_data(node.left, scope) and self.is_constant_data(node.right, scope)
        if isinstance(node, (A.Name, A.Member)):
            root = node
            while isinstance(root, A.Member):
                root = root.target
            if isinstance(root, A.Name):
                sym = self.lookup(root.name, scope, root.pos)
                if sym.kind == 'lazy':
                    sym = self.resolve_sym(sym, root.pos)
                return not (sym.kind == 'var' and sym.mut)     # statics may change
            return self.is_constant_data(root, scope)
        if isinstance(node, A.AddrOf) and not node.mut:
            return self.is_constant_data(node.target, scope)
        if isinstance(node, A.Call) and isinstance(node.func, A.Member) and node.func.name in ('repeat', 'cat'):
            return self.is_constant_data(node.func.target, scope) \
                and all(self.is_constant_data(a, scope) for a in node.args)   # `[0].repeat(N)`
        return self.is_ct_node(node, scope)

    def name_value(self, val, name):
        if isinstance(val, (T.StructT, T.UnionT)) and val.name in ('struct', 'union'):
            val.name = name
        elif isinstance(val, ProcVal) and val.name == 'proc':
            val.name = name
        elif isinstance(val, NamespaceVal) and val.name == 'namespace':
            val.name = name
            val.scope.ns_name = name        # `is.integer` in messages

    def constant_address(self, sym: Sym, pos) -> V:
        """`table&` with `table` a constant struct: the constant gets a C
        global of its own (once), read-only and set by C when its value is a
        C constant (else when the program starts), and its address is a
        constant (usable in other constants)."""
        addr = getattr(sym, 'addr_code', None)
        t = sym.value.type
        if addr is None:
            cname = self.unique_name('k_' + sanitize(sym.name))
            saved = self.fn
            self.fn = self.init_fn
            try:
                self.complete(t)
                code = self.coerce(self.ct_to_v(sym.value, t, pos), t, pos)
                if self.is_c_constant(code):
                    self.globals.append(f'static const {self.ctype(t)} {cname} = {code};')
                    addr = f'(({self.ctype(t)}*)&{cname})'
                else:
                    self.globals.append(f'static {self.ctype(t)} {cname};')
                    self.init_fn.emit(f'{cname} = {code};')
                    addr = f'(&{cname})'
                sym.addr_code = addr
            finally:
                self.fn = saved
        pt = T.ptr(t, False)
        return V(addr, pt, ct=GlobalAddr(addr, pt))

    # C names whose value (not address) a static initializer can't read: globals,
    # C globals, a read-only global read through its address
    NOT_CONSTANT = re.compile(r'(?<![&\w])(?:g|k|nox_ext)_\w|\*\([^()]*\)&|\(\{')
    CALL = re.compile(r'\b[A-Za-z_]\w*\s*\(')

    def is_c_constant(self, code) -> bool:
        """Whether C code made from a compile-time value is a C constant
        expression, so a global can be initialized with it by C (`.rodata`,
        `.data`, or `.bss` when it's all zeros) instead of at start-up.
        Compound literals are constants to GCC and Clang."""
        if code is None:
            return False
        bare = re.sub(r'"(?:[^"\\]|\\.)*"', '""', code)    # string literals' contents
        return not self.NOT_CONSTANT.search(bare) and not self.CALL.search(bare)

    def global_addr(self, sym: Sym) -> str:
        """The C code of a global variable's address (a C constant)."""
        return getattr(sym, 'addr_code', None) or f'(&{sym.cname})'

    def make_global_var(self, sym: Sym, declared, value_node, mutable: bool, align=None, thread=False):
        """Declares a C global and emits its initializer into `nox_init_globals`
        (a `static.thread` one is initialized by C, in every thread, so its
        value must be known at compile time)."""
        cname = self.unique_name('g_' + sanitize(sym.name))
        saved = self.fn
        self.fn = self.init_fn
        try:
            init_scope = Scope(sym.scope, 'block', func=self.init_fn)
            if value_node is not None:
                v = self.gen(value_node, init_scope, declared)
                t = declared or self.default_type(v, value_node.pos)
                code = self.coerce(v, t, value_node.pos)
            else:
                t = declared
                code = None
            if t.is_comptime_only or t is T.VOID:
                self.err(f"global '{sym.name}' cannot have type '{t}' at runtime", sym.pos)
            self.no_kept_format(t, sym.pos, f"global '{sym.name}'")
            self.complete(t)
            self.check_align(align, t, sym.pos)
            sym.kind, sym.type, sym.cname, sym.mut = 'var', t, cname, mutable
            sym.align = align
            if thread and value_node is None:
                self.globals.append(f'static _Thread_local {self.ctype(t)} {cname}{self.align_attr(align)};')
                return
            if thread:
                if not v.is_ct and not self.is_constant_data(value_node, sym.scope):
                    self.err(f"the value of 'static.thread {sym.name}' must be known at compile time",
                             value_node.pos, ['each thread starts with its own copy of it, set before any code runs'])
                self.globals.append(f'static _Thread_local {self.ctype(t)} {cname}{self.align_attr(align)} = {code};')
                return
            if code is not None and (v.is_ct or self.is_constant_data(value_node, sym.scope)) \
                    and self.is_c_constant(code):
                if mutable:
                    self.globals.append(f'static {self.ctype(t)} {cname}{self.align_attr(align)} = {code};')
                else:       # read-only: reads and addresses drop C's `const`
                    self.globals.append(f'static const {self.ctype(t)} {cname}{self.align_attr(align)} = {code};')
                    sym.addr_code = f'(({self.ctype(t)}*)&{cname})'
                    sym.cname = f'(*{sym.addr_code})'
                return
            self.globals.append(f'static {self.ctype(t)} {cname}{self.align_attr(align)};')
            if code is not None:
                self.init_fn.emit(f'{cname} = {code};')
        finally:
            self.fn = saved

    def export_proc(self, sym: Sym, d: A.Decl, scope: Scope):
        """`extern name := proc(...) { ... };`: a procedure defined as the C
        symbol `name`, for C (and anything linking with C) to call."""
        if not isinstance(d.value, A.ProcLit) or d.value.body is None:
            self.err('`extern name := ...` defines a C function: its value must be a procedure with a body',
                     d.pos, ['`extern name: T;` declares a C function or variable defined elsewhere'])
        if d.extern:
            self.err('an exported procedure has no library name', d.pos)
        in_lib = any(os.path.abspath(d.pos.file).startswith(os.path.abspath(ld) + os.sep) for ld in self.lib_dirs)
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', sym.name) or sym.name in G.C_KEYWORDS \
                or sym.name == 'main' or (sym.name.startswith(('nox_', 'f_')) and not in_lib):
            self.err(f"'{sym.name}' can't be a C symbol", d.pos,
                     ['names starting with `nox_` or `f_`, `main` and C keywords are taken'])
        v = self.gen_ct_value(d.value, scope, None, name_hint=sym.name)
        pv = v.ct
        if not isinstance(pv, ProcVal) or any(self.is_type_param(p, scope) for p in pv.node.params):
            self.err('an exported procedure takes no compile-time parameters', d.pos)
        if pv.node.inline:
            self.err('an exported procedure can\'t be `proc.inline`: C code calls it by its address', d.pos)
        pv.export_name = sym.name
        sym.kind, sym.value, sym.type = 'const', pv, T.COMPTIME
        self.name_value(pv, sym.name)

    def compile_exports(self):
        """Instances of every `extern f := proc ...` met so far."""
        while self.exports:
            sym = self.exports.pop(0)
            if sym.kind == 'poison':
                continue
            sym = self.resolve_sym(sym, sym.pos)
            self.instance(sym.value, (), sym.pos)

    def declare_extern(self, sym: Sym, d: A.Decl, scope: Scope):
        if d.type is None:
            self.err('extern declarations need a type', d.pos)
        t = self.eval_type(d.type, scope)
        if isinstance(t, T.ProcT):
            for pt in list(t.params) + [t.ret]:
                if T.is_zero_ptr(pt) or isinstance(pt, T.OptT) and T.is_zero_ptr(pt.elem):
                    self.err(f"'{pt}' points to a zero-sized type and has no bits, so C can't take or "
                             f"give it", d.pos, ['for an untyped C pointer, use `[*]u8` or `[*mut]u8`'])
            pv = ProcVal(None, scope, sym.name)
            pv.extern_name = sym.name
            pv.extern_lib = d.extern
            pv.extern_type = t
            cname = self.unique_name('nox_ext_' + sanitize(sym.name))   # two modules may declare one C symbol
            if d.extern and d.extern not in ('c', 'C'):
                self.extern_libs[cname] = d.extern      # linked only if the program uses it
            link = self.c_symbols.get((scope.module, sym.name), sym.name)
            params = ', '.join([self.ctype(p) for p in t.params] + (['...'] if t.variadic else [])) or 'void'
            cc = self.callconv_attr(t.callconv)
            self.extern_protos.append(
                f'extern {self.ctype(t.ret)} {cc}{cname}({params}) __asm__(NOX_SYM("{link}"));')
            pv.instances[()] = inst = Inst(pv, (), cname)
            inst.ret = t.ret
            inst.ptype = t
            inst.params = [(None, p, None) for p in t.params]
            inst.compiled = True
            inst.extern = True
            sym.kind, sym.value, sym.type = 'const', pv, T.COMPTIME
        else:
            cname = self.unique_name('nox_ext_' + sanitize(sym.name))   # two modules may declare one C symbol
            link = self.c_symbols.get((scope.module, sym.name), sym.name)
            self.extern_protos.append(f'extern {self.ctype(t)} {cname} __asm__(NOX_SYM("{link}"));')
            sym.kind, sym.type, sym.cname, sym.mut = 'var', t, cname, True

    def unique_name(self, base: str) -> str:
        """A C identifier based on `base` that is unique in the whole program."""
        name = base
        n = 1
        while name in self.names_used:
            n += 1
            name = f'{base}_{n}'
        self.names_used.add(name)
        return name
